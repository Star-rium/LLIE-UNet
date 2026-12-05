import argparse
import os
import time
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import DataLoader, Subset, random_split
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.dataset import LOLv2Dataset
from src.models.direct_cnn import DirectCNN
from src.models.unet import UNet
from src.losses import LLIELoss
from train import train, evaluate_model, summarize_metrics, METRICS

PROJECT_ROOT = Path(__file__).resolve().parent
SEED = 42
EPOCHS = 100
LR = 1e-3

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_REGISTRY = {
    "direct_cnn": (DirectCNN, "d_cnn"),
    "unet": (UNet, "unet"),
}


def resolve_dataset_root() -> Path:
    for candidate in [
        PROJECT_ROOT / "LOL-v2" / "Real_captured",
        PROJECT_ROOT / "dataset" / "LOL-v2" / "Real_captured",
    ]:
        if candidate.exists():
            return candidate
    raise FileNotFoundError("Cannot find LOL-v2/Real_captured directory.")


def build_dataloaders(root: Path, seed: int = 42):
    train_aug_base = LOLv2Dataset(
        root=root, split="Train", patch_size=256, augment=True, cache_in_memory=True
    )
    val_clean_base = LOLv2Dataset(
        root=root, split="Train", patch_size=256, augment=False, cache_in_memory=True
    )
    test_dataset = LOLv2Dataset(
        root=root, split="Test", augment=False, cache_in_memory=True
    )

    print("Caching dataset into RAM for fast training...")
    for i in range(len(train_aug_base)):
        low_p, norm_p = train_aug_base.pairs[i]
        im_l = Image.open(low_p).convert("RGB")
        im_n = Image.open(norm_p).convert("RGB")
        train_aug_base._cache[i] = (im_l, im_n)
        val_clean_base._cache[i] = (im_l, im_n)

    train_size = int(0.9 * len(train_aug_base))
    val_size = len(train_aug_base) - train_size
    split_gen = torch.Generator().manual_seed(seed)
    train_sub_tmp, val_sub_tmp = random_split(
        range(len(train_aug_base)), [train_size, val_size], generator=split_gen
    )

    train_dataset = Subset(train_aug_base, list(train_sub_tmp))
    val_dataset = Subset(val_clean_base, list(val_sub_tmp))

    train_loader = DataLoader(
        train_dataset,
        batch_size=8,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        pin_memory=(device.type == "cuda"),
    )
    return train_loader, val_loader, train_dataset, val_dataset, test_dataset


def extract_output_row(df: pd.DataFrame, exp_name: str, ddof: int = 1) -> dict:
    sub = df[df["Method"] == "Output"]
    row = {"Experiment": exp_name}
    for m in METRICS:
        if m in sub.columns:
            row[m] = f"{sub[m].mean():.4f} ± {sub[m].std(ddof=ddof):.4f}"
    return row


def main():
    parser = argparse.ArgumentParser(description="Ablation study for LLIE loss functions")
    parser.add_argument("--model", choices=["direct_cnn", "unet"], default="unet")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--out-dir", type=str, default=None)
    args = parser.parse_args()

    if args.out_dir:
        os.environ["LLIE_OUT_DIR"] = args.out_dir

    model_cls, base_tag = MODEL_REGISTRY[args.model]
    root = resolve_dataset_root()

    t0 = time.time()
    train_loader, val_loader, train_ds, val_ds, test_ds = build_dataloaders(root, SEED)
    print(f"Data ready in {time.time() - t0:.1f}s (from {root})")

    comparison_rows = []

    # 1. Đánh giá checkpoint Baseline L1 sẵn có (nếu tồn tại)
    baseline_ckpt = PROJECT_ROOT / "output" / "checkpoints" / f"{base_tag}_seed_{SEED}.pth"
    baseline_model = None
    if baseline_ckpt.exists():
        baseline_model, _, _ = train(
            SEED, train_loader, val_loader, args.epochs, args.lr,
            len(train_ds), len(val_ds), load=True, model_cls=model_cls, tag=base_tag
        )
        df_base = evaluate_model(baseline_model, SEED, test_ds, clahe=False)
        print(f"\n--- [1] BASELINE: {model_cls.__name__} + L1Loss (Existing Checkpoint) ---")
        summarize_metrics(df_base)

        for ref_method in ["Input", "Ground Truth"]:
            sub = df_base[df_base["Method"] == ref_method]
            r = {"Experiment": f"[{ref_method}]"}
            for m in METRICS:
                r[m] = "N/A" if sub[m].isna().all() else f"{sub[m].mean():.4f} ± {sub[m].std(ddof=1):.4f}"
            comparison_rows.append(r)

        comparison_rows.append(extract_output_row(df_base, f"{model_cls.__name__} + L1 (Baseline)"))

    # 2. Huấn luyện với Charbonnier + SSIM
    crit_ssim = LLIELoss(w_pixel=1.0, w_ssim=0.25, w_color=0.0, w_edge=0.0, use_charbonnier=True)
    model_ssim, _, _ = train(
        SEED, train_loader, val_loader, args.epochs, args.lr,
        len(train_ds), len(val_ds),
        load=False, model_cls=model_cls, tag=f"{base_tag}_charb_ssim",
        criterion=crit_ssim, use_scheduler=True,
    )
    df_ssim = evaluate_model(model_ssim, SEED, test_ds, clahe=False)
    comparison_rows.append(extract_output_row(df_ssim, f"{model_cls.__name__} + Charb + SSIM"))

    # 3. Huấn luyện với LLIELoss đầy đủ (Charbonnier + SSIM + Color + Edge)
    crit_full = LLIELoss(w_pixel=1.0, w_ssim=0.25, w_color=0.2, w_edge=0.2, use_charbonnier=True)
    model_full, _, _ = train(
        SEED, train_loader, val_loader, args.epochs, args.lr,
        len(train_ds), len(val_ds),
        load=False, model_cls=model_cls, tag=f"{base_tag}_llie_composite",
        criterion=crit_full, use_scheduler=True,
    )
    df_full = evaluate_model(model_full, SEED, test_ds, clahe=False)
    print(f"\n--- [3] IMPROVED: {model_cls.__name__} + LLIELoss (Full) ---")
    summarize_metrics(df_full)
    comparison_rows.append(extract_output_row(df_full, f"{model_cls.__name__} + LLIELoss (Full)"))

    comp_df = pd.DataFrame(comparison_rows).set_index("Experiment")
    print("\n" + "=" * 95)
    print(f"ABLATION COMPARISON ({model_cls.__name__}) ON LOL-v2 REAL_CAPTURED TEST SET")
    print("=" * 95)
    print(comp_df.to_string())

    out_dir = Path(os.environ.get("LLIE_OUT_DIR", str(PROJECT_ROOT / "output")))
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"loss_ablation_{base_tag}.csv"
    comp_df.to_csv(csv_path)

    # 4. Lưu ảnh so sánh trực quan trên 3 ảnh Test tiêu biểu
    sample_indices = [0, 15, 42]
    n_cols = 4 if baseline_model is not None else 3
    fig, axes = plt.subplots(len(sample_indices), n_cols, figsize=(4 * n_cols, 4 * len(sample_indices)))
    col_titles = (
        ["Input (Low-light)", "Baseline (L1 Loss)", "Improved (LLIELoss)", "Ground Truth (Normal)"]
        if baseline_model is not None
        else ["Input (Low-light)", "Improved (LLIELoss)", "Ground Truth (Normal)"]
    )

    with torch.no_grad():
        for row_idx, test_idx in enumerate(sample_indices):
            low, gt = test_ds[test_idx]
            inp = low.unsqueeze(0).to(device)
            out_full = model_full(inp).squeeze(0).cpu().clamp(0, 1)
            if baseline_model is not None:
                out_base = baseline_model(inp).squeeze(0).cpu().clamp(0, 1)
                imgs = [low, out_base, out_full, gt]
            else:
                imgs = [low, out_full, gt]

            for col_idx, img in enumerate(imgs):
                ax = axes[row_idx, col_idx]
                ax.imshow(img.permute(1, 2, 0).numpy())
                if row_idx == 0:
                    ax.set_title(col_titles[col_idx], fontsize=12, fontweight="bold")
                ax.axis("off")

    plt.tight_layout()
    vis_path = out_dir / f"loss_comparison_{base_tag}.png"
    plt.savefig(vis_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved summary CSV to: {csv_path}")
    print(f"Saved visual comparison to: {vis_path}")


if __name__ == "__main__":
    main()
