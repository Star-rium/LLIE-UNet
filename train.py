import torch
import torch.nn as nn
import numpy as np
import copy
import pandas as pd
import os
from pathlib import Path
import cv2

from src.metrics import calculate_metrics, calculate_fidelity
from src.losses import LLIELoss
from src.models.direct_cnn import DirectCNN
from src.models.unet import UNet
from seed import set_seed

PROJECT_ROOT = Path(__file__).resolve().parent

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

def apply_clahe(img, clip_limit=2.0, tile_grid=(8, 8)):
    arr = (img.clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid).apply(l)
    out = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2RGB)

    return torch.from_numpy(out.astype(np.float32) / 255.0).permute(2, 0, 1)

def train(seed, train_loader, val_loader, epochs, eta, train_len, val_len,
          load=False, model_cls=DirectCNN, tag="d_cnn",
          criterion=None, use_scheduler=True):
    out_root = Path(os.environ.get("LLIE_OUT_DIR", str(PROJECT_ROOT / "output")))
    ckpt_dir = out_root / "checkpoints"

    if load:
        ckpt_file = ckpt_dir / f"{tag}_seed_{seed}.pth"
        if not ckpt_file.exists():
            ckpt_file = PROJECT_ROOT / "output" / "checkpoints" / f"{tag}_seed_{seed}.pth"
        ckpt = torch.load(
            ckpt_file,
            map_location=device,
            weights_only=True,
        )
        # new checkpoints are dicts; very old ones were a raw state_dict
        state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt

        model = model_cls().to(device)
        model.load_state_dict(state)
        model.eval()

        best_val = ckpt.get("best_val_loss") if "model_state_dict" in ckpt else None
        return model, None, best_val
    
    print("\n" + "=" * 60)
    print(f"START TRAINING - SEED {seed} | TAG: {tag}")
    print("=" * 60)

    set_seed(seed)

    model = model_cls().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {model_cls.__name__} | params: {n_params:,}")

    if criterion is None:
        criterion = LLIELoss(
            w_pixel=1.0,
            w_ssim=0.25,
            w_color=0.2,
            w_edge=0.2,
            use_charbonnier=True,
        ).to(device)
    else:
        criterion = criterion.to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=eta
    )
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=eta * 0.01)
        if use_scheduler
        else None
    )

    best_val_loss = float("inf")
    best_state = None

    history = []

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for low, normal in train_loader:
            low = low.to(device)
            normal = normal.to(device)

            optimizer.zero_grad()
            output = model(low)
            loss = criterion(output, normal)

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * low.size(0)

        train_loss /= train_len

        # validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for low, normal in val_loader:
                low = low.to(device)
                normal = normal.to(device)
                output = model(low)

                loss = criterion(output, normal)
                val_loss += loss.item() * low.size(0)
            val_loss /= val_len

        if scheduler is not None:
            scheduler.step()

        history.append({
            "Seed": seed,
            "Epoch": epoch + 1,
            "Train_Loss": train_loss,
            "Val_Loss": val_loss,
            "LR": optimizer.param_groups[0]["lr"],
        })

        # save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())

        print(
            f"Seed {seed} | "
            f"Epoch {epoch + 1:03d}/{epochs} | "
            f"Train: {train_loss:.6f} | "
            f"Val: {val_loss:.6f} | "
            f"Best Val: {best_val_loss:.6f}"
        )

    model.load_state_dict(best_state)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{tag}_seed_{seed}.pth"
    torch.save(
        {
            "seed": seed,
            "tag": tag,
            "model_state_dict": best_state,
            "best_val_loss": best_val_loss
        },
        ckpt_path
    )
    print(f"Saved best checkpoint to: {ckpt_path}")
    return model, history, best_val_loss

METRICS = ["PSNR", "SSIM", "MLI", "CI", "E", "AG", "CF"]
METHOD_ORDER = ["Input", "Output", "Output+CLAHE", "Ground Truth"]

def evaluate_model(model, seed, test_dataset, clahe=False, clahe_clip=2.0, clahe_tiles=(8, 8)):
    print(f"\nEvaluating seed {seed}...")
    assert len(test_dataset) == 100, f"Expected 100 test images, got {len(test_dataset)}"
    model.eval()

    results = []
    with torch.no_grad():
        for idx in range(len(test_dataset)):
            low, normal = test_dataset[idx]
            low_batch = low.unsqueeze(0).to(device)

            output = model(low_batch)

            output = output.squeeze(0).cpu()
            output = output.clamp(0, 1)

            methods = [
                ("Input", low),
                ("Output", output),
                ("Ground Truth", normal)
            ]
            if clahe:
                methods.insert(
                    2,
                    ("Output+CLAHE", apply_clahe(output, clahe_clip, clahe_tiles))
                )

            for method_name, image in methods:

                metrics = calculate_metrics(image)

                if method_name == "Ground Truth":
                    fidelity = {"PSNR": float("nan"), "SSIM": float("nan")}
                else:
                    fidelity = calculate_fidelity(image, normal)

                results.append({
                    "Seed": seed,
                    "Image": idx,
                    "Method": method_name,
                    **metrics,
                    **fidelity
                })

    return pd.DataFrame(results)

def summarize_metrics(results_df, ddof=1):
    """Mean ± SD across test images, per method.
    ddof=1 -> sample SD (pandas default), ddof=0 -> population SD."""
    present_metrics = [m for m in METRICS if m in results_df.columns]
    grouped = results_df.groupby("Method")[present_metrics]
    raw_mean = grouped.mean()
    raw_std = grouped.std(ddof=ddof)

    order = [m for m in METHOD_ORDER if m in raw_mean.index]
    mean = raw_mean.loc[order]
    std = raw_std.loc[order]

    display = pd.DataFrame(index=mean.index)
    for m in present_metrics:
        col_vals = []
        for k in mean.index:
            if pd.isna(mean.loc[k, m]):
                col_vals.append("N/A")
            else:
                col_vals.append(f"{mean.loc[k, m]:.4f} ± {std.loc[k, m]:.4f}")
        display[f"{m} Mean ± SD"] = col_vals

    print(display.to_string())
    return display