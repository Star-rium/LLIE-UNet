import numpy as np
from skimage.color import rgb2lab
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def calculate_metrics(image):
    # Chuyển sang kênh độ chói L* của không gian CIE-LAB và chuẩn hóa về [0, 1]
    rgb = image.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
    L = rgb2lab(rgb)[:, :, 0] / 100.0

    # 1. Mean Lightness / Intensity
    mli = np.mean(L)

    # 2. Contrast Index (độ lệch chuẩn)
    ci = np.std(L)

    # 3. Shannon Entropy (trên 256 mức xám)
    L_u8 = np.clip(np.round(L * 255), 0, 255).astype(np.uint8)
    hist = np.bincount(L_u8.ravel(), minlength=256)
    probabilities = hist / hist.sum()
    probabilities = probabilities[probabilities > 0]
    entropy = -np.sum(probabilities * np.log2(probabilities))

    # 4. Average Gradient
    dx = np.diff(L, axis=1)[:-1, :]
    dy = np.diff(L, axis=0)[:, :-1]
    ag = np.mean(np.sqrt(dx ** 2 + dy ** 2))

    return {
        "MLI": float(mli),
        "CI": float(ci),
        "E": float(entropy),
        "AG": float(ag),
    }


def calculate_fidelity(image, reference):
    a = image.detach().cpu().numpy().transpose(1, 2, 0)
    b = reference.detach().cpu().numpy().transpose(1, 2, 0)

    psnr = peak_signal_noise_ratio(b, a, data_range=1.0)
    ssim = structural_similarity(b, a, data_range=1.0, channel_axis=2)

    return {"PSNR": float(psnr), "SSIM": float(ssim)}
