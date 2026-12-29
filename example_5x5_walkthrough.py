"""Vi du minh hoa tung buoc tren ma tran anh RGB 5x5 cho mo hinh Zero-DCE + CLAHE.

Script su dung truc tiep trong so da huan luyen cua du an:
    output/checkpoints/zero_dce_all_seed_42.pth
va in chi tiet tung buoc tinh toan (chuan hoa, tich chap DCE-Net tai pixel trung tam,
8 vong lap LE-curve, chuyen doi RGB -> CIE-LAB, tinh tay histogram/clip/CDF/LUT cua CLAHE,
ghep kenh LAB -> RGB va cac chi so MLI, CI, E, AG) truoc khi hien thi ket qua cuoi cung.

Luu y ky thuat:
    Voi anh that 400x600 trong du an, CLAHE dung tile_grid=(8, 8).
    Voi ma tran minh hoa 5x5 (< 8), script dung tile_grid=(1, 1) (1 o toan cuc 5x5 = 25 pixel)
    de tranh loi kich thuoc o bang 0 trong OpenCV va de doi chieu khop tung pixel voi phep tinh tay.

Chay:
    python example_5x5_walkthrough.py
"""

from pathlib import Path
import cv2
import numpy as np
import torch

from src.models.z_dce import ZeroDCE
from src.models.direct_cnn import DirectCNN
from src.models.unet import UNet
from src.metrics import calculate_metrics
from train import apply_clahe


CHECKPOINT_DIR = Path(__file__).resolve().parent / "output" / "checkpoints"
CHECKPOINT_PATH = CHECKPOINT_DIR / "zero_dce_all_seed_42.pth"
DCNN_CHECKPOINT_PATH = CHECKPOINT_DIR / "d_cnn_seed_42.pth"
UNET_CHECKPOINT_PATH = CHECKPOINT_DIR / "unet_seed_42.pth"
CLIP_LIMIT = 2.0
TILE_GRID_5X5 = (1, 1)


def print_matrix_int(name: str, mat: np.ndarray) -> None:
    print(f"  {name}:")
    for row in mat:
        print("    [" + "  ".join(f"{int(v):3d}" for v in row) + "]")


def print_matrix_float(name: str, mat: np.ndarray, decimals: int = 4) -> None:
    print(f"  {name}:")
    fmt = f"{{:.{decimals}f}}"
    for row in mat:
        print("    [" + "  ".join(fmt.format(float(v)) for v in row) + "]")


def manual_clahe_single_tile(l_channel: np.ndarray, clip_limit: float = 2.0):
    """Mo phong chinh xac thuat toan CLAHE 1 o (tileGridSize=(1,1)) cua OpenCV."""
    assert l_channel.dtype == np.uint8 and l_channel.ndim == 2
    area = l_channel.size
    hist_size = 256

    # 1. Histogram goc
    hist_orig = np.bincount(l_channel.ravel(), minlength=hist_size).astype(np.int32)

    # 2. Nguong cat theo OpenCV: max(int(clipLimit * tileArea / histSize), 1)
    limit = max(1, int(clip_limit * area / hist_size))

    # 3. Cat phan vuot nguong
    hist_clipped = hist_orig.copy()
    excess = 0
    for k in range(hist_size):
        if hist_clipped[k] > limit:
            excess += int(hist_clipped[k] - limit)
            hist_clipped[k] = limit

    # 4. Phan phoi lai phan du theo OpenCV (redistBatch + residual voi step)
    hist_redist = hist_clipped.copy()
    redist_batch = excess // hist_size
    residual = excess - redist_batch * hist_size
    hist_redist += redist_batch

    residual_bins = []
    residual_step = 0
    if residual != 0:
        residual_step = max(hist_size // residual, 1)
        idx = 0
        while idx < hist_size and residual > 0:
            hist_redist[idx] += 1
            residual_bins.append(idx)
            residual -= 1
            idx += residual_step

    # 5. Tinh CDF va bang anh xa LUT
    cdf = np.cumsum(hist_redist)
    lut = np.clip(np.round(cdf * (255.0 / area)), 0, 255).astype(np.uint8)
    out = lut[l_channel]

    details = {
        "area": area,
        "limit": limit,
        "excess": excess,
        "redist_batch": redist_batch,
        "residual_init": excess - redist_batch * hist_size,
        "residual_step": residual_step,
        "residual_bins": residual_bins,
        "hist_orig": hist_orig,
        "hist_clipped": hist_clipped,
        "hist_redist": hist_redist,
        "cdf": cdf,
        "lut": lut,
    }
    return out, details


def build_sample_5x5_rgb() -> np.ndarray:
    """Tao ma tran anh RGB 5x5 thieu sang mo phong mot vung toi chuyen tiep sang nhe."""
    R = np.array([
        [10, 10, 12, 14, 18],
        [10, 12, 14, 18, 24],
        [12, 14, 18, 24, 34],
        [14, 18, 24, 34, 48],
        [18, 24, 34, 48, 62],
    ], dtype=np.uint8)
    G = np.array([
        [11, 11, 13, 16, 20],
        [11, 13, 16, 20, 26],
        [13, 16, 20, 26, 36],
        [16, 20, 26, 36, 50],
        [20, 26, 36, 50, 64],
    ], dtype=np.uint8)
    B = np.array([
        [14, 14, 16, 18, 22],
        [14, 16, 18, 22, 28],
        [16, 18, 22, 28, 38],
        [18, 22, 28, 38, 52],
        [22, 28, 38, 52, 66],
    ], dtype=np.uint8)
    return np.stack([R, G, B], axis=-1)


def main():
    print("=" * 78)
    print("VI DU MINH HOA TUNG BUOC: ZERO-DCE + CLAHE TREN MA TRAN ANH 5x5")
    print("=" * 78)

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"Khong tim thay checkpoint: {CHECKPOINT_PATH}")

    # Nap trong so da huan luyen
    ckpt = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
    state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    model = ZeroDCE(n_iters=8)
    model.load_state_dict(state_dict)
    model.eval()

    n_params = sum(p.numel() for p in model.parameters())
    best_val = ckpt.get("best_val_loss", None)
    best_epoch = ckpt.get("epoch", None)
    print(f"Checkpoint : {CHECKPOINT_PATH.name}")
    print(f"So tham so : {n_params:,}")
    if best_val is not None:
        print(f"Best val   : {best_val:.6f}" + (f" (epoch {best_epoch})" if best_epoch is not None else ""))

    # ------------------------------------------------------------------
    # BUOC 1: MA TRAN DAU VAO 5x5 VA CHUAN HOA VE [0, 1]
    # ------------------------------------------------------------------
    print("\n" + "-" * 78)
    print("BUOC 1. MA TRAN DAU VAO 5x5 (RGB uint8) VA CHUAN HOA [0, 1]")
    print("-" * 78)
    rgb_u8 = build_sample_5x5_rgb()
    print_matrix_int("R (uint8)", rgb_u8[:, :, 0])
    print_matrix_int("G (uint8)", rgb_u8[:, :, 1])
    print_matrix_int("B (uint8)", rgb_u8[:, :, 2])

    x_np = rgb_u8.astype(np.float32) / 255.0
    print("\nSau khi chia 255.0 de dua ve float32 trong [0, 1]:")
    print_matrix_float("I0_R", x_np[:, :, 0], 4)
    print_matrix_float("I0_G", x_np[:, :, 1], 4)
    print_matrix_float("I0_B", x_np[:, :, 2], 4)

    x_tensor = torch.from_numpy(x_np).permute(2, 0, 1).unsqueeze(0)  # (1, 3, 5, 5)
    print(f"\nKich thuoc tensor dau vao x: {tuple(x_tensor.shape)} (B, C, H, W)")
    print(f"Gia tri tai pixel trung tam (2, 2): RGB_u8={tuple(int(v) for v in rgb_u8[2, 2])}, "
          f"I0=({x_np[2, 2, 0]:.4f}, {x_np[2, 2, 1]:.4f}, {x_np[2, 2, 2]:.4f})")

    # ------------------------------------------------------------------
    # BUOC 2: TRUYEN XUOI QUA 7 LOP DCE-NET (VOI TRONG SO THAT)
    # ------------------------------------------------------------------
    print("\n" + "-" * 78)
    print("BUOC 2. TRUYEN XUOI QUA 7 LOP DCE-NET (TRONG SO THAT)")
    print("-" * 78)
    with torch.no_grad():
        x1 = model.relu(model.e_conv1(x_tensor))
        x2 = model.relu(model.e_conv2(x1))
        x3 = model.relu(model.e_conv3(x2))
        x4 = model.relu(model.e_conv4(x3))
        cat_34 = torch.cat([x3, x4], dim=1)
        x5 = model.relu(model.e_conv5(cat_34))
        cat_25 = torch.cat([x2, x5], dim=1)
        x6 = model.relu(model.e_conv6(cat_25))
        cat_16 = torch.cat([x1, x6], dim=1)
        z7 = model.e_conv7(cat_16)
        x_r = torch.tanh(z7)

    # Chon kenh dau tien cua e_conv1 co dau ra > 0 tai pixel (2, 2) de minh hoa ReLU ro rang
    z1_all = model.e_conv1(x_tensor).detach()
    pos_channels = [c for c in range(z1_all.shape[1]) if float(z1_all[0, c, 2, 2]) > 0.0]
    demo_ch = pos_channels[0] if pos_channels else 0

    print(f"\n[Minh hoa chi tiet e_conv1 - Kenh loc out_channel={demo_ch}, tai pixel trung tam (2, 2)]")
    w1 = model.e_conv1.weight[demo_ch].detach().numpy()  # (3, 3, 3)
    b1 = float(model.e_conv1.bias[demo_ch].detach().item())
    patch_3x3 = x_np[1:4, 1:4, :]  # (3, 3, 3) theo H, W, C

    ch_names = ["R", "G", "B"]
    partial_sums = []
    for ci, cname in enumerate(ch_names):
        p = patch_3x3[:, :, ci]
        k = w1[ci]
        s = float(np.sum(p * k))
        partial_sums.append(s)
        print(f"  Kenh {cname}:")
        print_matrix_float(f"    Cua so anh 3x3 quanh (2,2)", p, 4)
        print_matrix_float(f"    Kernel W[{demo_ch}, {cname}]", k, 5)
        print(f"    Tich chap sum(P * W_{cname}) = {s:+.6f}")

    z1_manual = sum(partial_sums) + b1
    a1_manual = max(0.0, z1_manual)
    a1_torch = float(x1[0, demo_ch, 2, 2].item())
    print(f"  Bias b[{demo_ch}]               = {b1:+.6f}")
    print(f"  Tong truoc kich hoat z = {partial_sums[0]:+.6f} + ({partial_sums[1]:+.6f}) + ({partial_sums[2]:+.6f}) + ({b1:+.6f}) = {z1_manual:+.6f}")
    print(f"  Sau ReLU(z) = max(0, z) = {a1_manual:.6f}")
    print(f"  Gia tri PyTorch x1[0,{demo_ch},2,2] = {a1_torch:.6f} (sai lech: {abs(a1_manual - a1_torch):.2e})")

    print("\n[Tom tat cac tang DCE-Net tren ma tran 5x5]")
    layer_summaries = [
        ("e_conv1 + ReLU", x1),
        ("e_conv2 + ReLU", x2),
        ("e_conv3 + ReLU", x3),
        ("e_conv4 + ReLU", x4),
        ("cat([x3, x4])", cat_34),
        ("e_conv5 + ReLU", x5),
        ("cat([x2, x5])", cat_25),
        ("e_conv6 + ReLU", x6),
        ("cat([x1, x6])", cat_16),
        ("e_conv7 (pre-tanh)", z7),
        ("x_r = tanh(e_conv7)", x_r),
    ]
    for name, t in layer_summaries:
        arr = t.detach().numpy()
        print(f"  {name:<20s} | shape={str(tuple(arr.shape)):<16s} | "
              f"min={arr.min():+.4f} | mean={arr.mean():+.4f} | max={arr.max():+.4f}")

    # Minh hoa tanh cho kenh 0 (alpha_1, kenh R) tai pixel (2, 2)
    z7_val = float(z7[0, 0, 2, 2].item())
    a_val_manual = float(np.tanh(z7_val))
    a_val_torch = float(x_r[0, 0, 2, 2].item())
    print(f"\n[Minh hoa ham tanh tai pixel (2, 2), kenh 0 (alpha_1_R)]")
    print(f"  z7[0, 0, 2, 2] = {z7_val:+.6f}")
    print(f"  tanh({z7_val:+.6f}) = {a_val_manual:+.6f} | PyTorch = {a_val_torch:+.6f}")

    alphas = torch.split(x_r, 3, dim=1)  # 8 tensor (1, 3, 5, 5)
    print("\n[8 bo tham so alpha_1..alpha_8 tai pixel trung tam (2, 2)]")
    print(f"  {'Vong':>4s} | {'alpha_R':>10s} | {'alpha_G':>10s} | {'alpha_B':>10s}")
    for n, alpha in enumerate(alphas, start=1):
        ar, ag, ab = (float(alpha[0, c, 2, 2].item()) for c in range(3))
        print(f"  {n:4d} | {ar:+10.6f} | {ag:+10.6f} | {ab:+10.6f}")

    print("\n[Ma tran 5x5 day du cua alpha_1 (kenh R)]")
    print_matrix_float("alpha_1_R", alphas[0][0, 0].numpy(), 4)

    # ------------------------------------------------------------------
    # BUOC 3: LAP 8 VONG DUONG CONG LE-CURVE
    # ------------------------------------------------------------------
    print("\n" + "-" * 78)
    print("BUOC 3. LAP 8 VONG LE-CURVE: I_n = I_{n-1} + alpha_n * (I_{n-1}^2 - I_{n-1})")
    print("-" * 78)

    enhanced = x_tensor.clone()
    print("\n[Chi tiet tung vong lap tai pixel trung tam (2, 2) cho kenh R, G, B]")
    for n, alpha in enumerate(alphas, start=1):
        prev = enhanced.clone()
        curve_term = torch.pow(prev, 2) - prev
        delta = alpha * curve_term
        enhanced = prev + delta

        print(f"  Vong {n}:")
        for ci, cname in enumerate(ch_names):
            p0 = float(prev[0, ci, 2, 2].item())
            al = float(alpha[0, ci, 2, 2].item())
            ct = float(curve_term[0, ci, 2, 2].item())
            dl = float(delta[0, ci, 2, 2].item())
            p1 = float(enhanced[0, ci, 2, 2].item())
            print(f"    {cname}: I_{n-1}={p0:.6f}, alpha_{n}={al:+.6f}, "
                  f"(I^2-I)={ct:+.6f}, delta={dl:+.6f} -> I_{n}={p1:.6f}")

    # Kiem chung khop voi model(x_tensor)
    with torch.no_grad():
        direct_out = model(x_tensor)
    max_diff_model = float((enhanced - direct_out).abs().max().item())
    print(f"\nKiem chung khop voi model.forward(x): max |diff| = {max_diff_model:.2e}")

    zdce_tensor = enhanced.squeeze(0).clamp(0, 1)  # (3, 5, 5)
    zdce_f32 = zdce_tensor.permute(1, 2, 0).numpy()
    zdce_u8 = (zdce_f32 * 255.0).round().astype(np.uint8)

    print("\n[Ket qua sau Zero-DCE (I_8, float32 trong [0, 1])]")
    print_matrix_float("I8_R", zdce_f32[:, :, 0], 4)
    print_matrix_float("I8_G", zdce_f32[:, :, 1], 4)
    print_matrix_float("I8_B", zdce_f32[:, :, 2], 4)

    print("\n[Quy doi sang uint8: round(clip(I_8, 0, 1) * 255)]")
    print_matrix_int("ZeroDCE_R (uint8)", zdce_u8[:, :, 0])
    print_matrix_int("ZeroDCE_G (uint8)", zdce_u8[:, :, 1])
    print_matrix_int("ZeroDCE_B (uint8)", zdce_u8[:, :, 2])

    # ------------------------------------------------------------------
    # BUOC 4: CHUYEN DOI RGB (uint8) -> CIE-LAB (uint8)
    # ------------------------------------------------------------------
    print("\n" + "-" * 78)
    print("BUOC 4. CHUYEN DOI SANG KHONG GIAN MAU CIE-LAB (OpenCV uint8)")
    print("-" * 78)
    print("Quy uoc OpenCV 8-bit: L_cv = round(L* * 255/100), a_cv = a* + 128, b_cv = b* + 128")
    lab = cv2.cvtColor(zdce_u8, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    print_matrix_int("L_cv (do choi)", l_ch)
    print_matrix_int("a_cv (xanh la - do)", a_ch)
    print_matrix_int("b_cv (xanh duong - vang)", b_ch)
    print(f"Pixel (2, 2): RGB={tuple(int(v) for v in zdce_u8[2, 2])} -> "
          f"LAB_cv=({int(l_ch[2, 2])}, {int(a_ch[2, 2])}, {int(b_ch[2, 2])}) "
          f"[tuong duong L*={int(l_ch[2, 2])*100/255:.2f}, a*={int(a_ch[2, 2])-128}, b*={int(b_ch[2, 2])-128}]")

    # ------------------------------------------------------------------
    # BUOC 5: TINH TAY TUNG BUOC CLAHE TREN KENH L_cv
    # ------------------------------------------------------------------
    print("\n" + "-" * 78)
    print(f"BUOC 5. TINH TAY CLAHE TREN KENH L_cv (clipLimit={CLIP_LIMIT}, tileGridSize={TILE_GRID_5X5})")
    print("-" * 78)
    print("Luu y: Anh that 400x600 dung tileGridSize=(8, 8). Tren ma tran nho 5x5 (< 8),")
    print("dung tileGridSize=(1, 1) (1 o duy nhat 5x5 = 25 pixel) de phep chia o hop le.")

    l_manual, info = manual_clahe_single_tile(l_ch, clip_limit=CLIP_LIMIT)
    print(f"\n  5a. Tong so pixel trong o : N = {info['area']}")
    print(f"  5b. Nguong cat (ClipLimit): limit = max(1, int({CLIP_LIMIT} * {info['area']} / 256)) = {info['limit']}")
    print(f"  5c. Tong phan vuot nguong : excess = {info['excess']}")
    print(f"      Phan phoi deu moi muc : redist_batch = {info['excess']} // 256 = {info['redist_batch']}")
    print(f"      Phan du con lai       : residual = {info['residual_init']}, step = 256 // {info['residual_init']} = {info['residual_step']}")
    print(f"      Cac muc xam duoc +1   : {info['residual_bins']}")

    print("\n  5d. Bang histogram, cat nguong, phan phoi lai, CDF va anh xa LUT (cac muc xam co mat):")
    print(f"  {'k':>3s} | {'h_goc':>5s} | {'h_cat':>5s} | {'h_moi':>5s} | {'CDF(k)':>6s} | {'CDF*255/25':>10s} | {'LUT(k)':>6s}")
    unique_vals = sorted(int(v) for v in np.unique(l_ch))
    for k in unique_vals:
        c_val = int(info["cdf"][k])
        scaled = c_val * (255.0 / info["area"])
        print(f"  {k:3d} | {int(info['hist_orig'][k]):5d} | {int(info['hist_clipped'][k]):5d} | "
              f"{int(info['hist_redist'][k]):5d} | {c_val:6d} | {scaled:10.2f} | {int(info['lut'][k]):6d}")
    print(f"  (Tong h_goc = {int(info['hist_orig'].sum())}, Tong h_moi = {int(info['hist_redist'].sum())}, "
          f"CDF(255) = {int(info['cdf'][255])})")

    print("\n  5e. Ma tran L_cv sau khi ap dung LUT (tinh tay):")
    print_matrix_int("L_CLAHE (manual)", l_manual)

    l_opencv = cv2.createCLAHE(clipLimit=CLIP_LIMIT, tileGridSize=TILE_GRID_5X5).apply(l_ch)
    print_matrix_int("L_CLAHE (OpenCV)", l_opencv)
    print(f"  Kiem chung khop OpenCV: {np.array_equal(l_manual, l_opencv)} "
          f"(max |diff| = {int(np.abs(l_manual.astype(int) - l_opencv.astype(int)).max())})")

    # ------------------------------------------------------------------
    # BUOC 6: GHEP (L_CLAHE, a_cv, b_cv) -> RGB KET QUA CUOI CUNG
    # ------------------------------------------------------------------
    print("\n" + "-" * 78)
    print("BUOC 6. GHEP KENH (L_CLAHE, a_cv, b_cv) -> CHUYEN NGUOC VE RGB")
    print("-" * 78)
    out_u8 = cv2.cvtColor(cv2.merge((l_manual, a_ch, b_ch)), cv2.COLOR_LAB2RGB)
    out_f32 = out_u8.astype(np.float32) / 255.0

    # Kiem chung voi ham apply_clahe trong train.py
    out_train_fn = apply_clahe(zdce_tensor, clip_limit=CLIP_LIMIT, tile_grid=TILE_GRID_5X5)
    out_train_u8 = (out_train_fn.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    print(f"Kiem chung khop train.apply_clahe: {np.array_equal(out_u8, out_train_u8)}")

    print("\n[KET QUA CUOI CUNG - ZERO-DCE + CLAHE (uint8)]")
    print_matrix_int("Out_R (uint8)", out_u8[:, :, 0])
    print_matrix_int("Out_G (uint8)", out_u8[:, :, 1])
    print_matrix_int("Out_B (uint8)", out_u8[:, :, 2])

    print("\n[KET QUA CUOI CUNG - FLOAT32 [0, 1]]")
    print_matrix_float("Out_R (f32)", out_f32[:, :, 0], 4)
    print_matrix_float("Out_G (f32)", out_f32[:, :, 1], 4)
    print_matrix_float("Out_B (f32)", out_f32[:, :, 2], 4)

    # ------------------------------------------------------------------
    # BUOC 7: TONG HOP CHI SO MINH HOA (KHONG THAM CHIEU)
    # ------------------------------------------------------------------
    print("\n" + "-" * 78)
    print("BUOC 7. BANG TONG HOP CHI SO TREN MA TRAN MINH HOA 5x5")
    print("-" * 78)
    m_in = calculate_metrics(torch.from_numpy(x_np).permute(2, 0, 1))
    m_zdce = calculate_metrics(zdce_tensor)
    m_out = calculate_metrics(out_train_fn)

    print(f"  {'Trang thai':<20s} | {'MLI':>8s} | {'CI':>8s} | {'E (bit)':>8s} | {'AG':>8s}")
    print("  " + "-" * 62)
    for label, m in [
        ("Input (goc)", m_in),
        ("Zero-DCE", m_zdce),
        ("Zero-DCE + CLAHE", m_out),
    ]:
        print(f"  {label:<20s} | {m['MLI']:8.4f} | {m['CI']:8.4f} | {m['E']:8.4f} | {m['AG']:8.4f}")

    print("\nGhi chu: Cac chi so tren duoc tinh tren 25 pixel (5x5) nen chi mang y nghia")
    print("minh hoa thu tu tinh toan; ket qua danh gia chinh thuc tinh tren 100 anh 400x600.")

    # ------------------------------------------------------------------
    # BUOC 8: DOI CHIEU HAI MO HINH DOI CHUNG (DirectCNN va U-Net)
    # ------------------------------------------------------------------
    print("\n" + "-" * 78)
    print("BUOC 8. DOI CHIEU DirectCNN VA U-Net TREN CUNG MA TRAN 5x5")
    print("-" * 78)
    baseline_results = []
    for label, cls, ck_path in [
        ("DirectCNN", DirectCNN, DCNN_CHECKPOINT_PATH),
        ("U-Net", UNet, UNET_CHECKPOINT_PATH),
    ]:
        if not ck_path.exists():
            print(f"  [Bo qua] Khong tim thay checkpoint: {ck_path.name}")
            continue
        ck = torch.load(ck_path, map_location="cpu", weights_only=True)
        sd = ck["model_state_dict"] if "model_state_dict" in ck else ck
        bm = cls()
        bm.load_state_dict(sd)
        bm.eval()
        with torch.no_grad():
            by = bm(x_tensor).squeeze(0).clamp(0, 1)
        bu8 = (by.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
        bmet = calculate_metrics(by)
        baseline_results.append((label, bu8, bmet, sum(p.numel() for p in bm.parameters()), ck.get("best_val_loss")))
        print(f"\n[{label} | {ck_path.name} | {sum(p.numel() for p in bm.parameters()):,} tham so]")
        print(f"  Pixel (2, 2): RGB_u8={tuple(int(v) for v in bu8[2, 2])} | "
              f"f32=({float(by[0,2,2]):.4f}, {float(by[1,2,2]):.4f}, {float(by[2,2,2]):.4f})")
        print_matrix_int(f"{label}_R (uint8)", bu8[:, :, 0])
        print_matrix_int(f"{label}_G (uint8)", bu8[:, :, 1])
        print_matrix_int(f"{label}_B (uint8)", bu8[:, :, 2])

    if baseline_results:
        print("\n[Bang so sanh nhanh 5 trang thai tren cung ma tran 5x5]")
        print(f"  {'Mo hinh':<20s} | {'(2,2) RGB_u8':<15s} | {'MLI':>7s} | {'CI':>7s} | {'E (bit)':>7s} | {'AG':>7s}")
        print("  " + "-" * 74)
        rows_cmp = [("Input (goc)", tuple(int(v) for v in rgb_u8[2, 2]), m_in)]
        for lbl, bu8, bmet, _, _ in baseline_results:
            rows_cmp.append((lbl, tuple(int(v) for v in bu8[2, 2]), bmet))
        rows_cmp.append(("Zero-DCE", tuple(int(v) for v in zdce_u8[2, 2]), m_zdce))
        rows_cmp.append(("Zero-DCE + CLAHE", tuple(int(v) for v in out_u8[2, 2]), m_out))
        for lbl, pix, met in rows_cmp:
            print(f"  {lbl:<20s} | {str(pix):<15s} | {met['MLI']:7.4f} | {met['CI']:7.4f} | {met['E']:7.4f} | {met['AG']:7.4f}")

    print("=" * 78)


if __name__ == "__main__":
    main()
