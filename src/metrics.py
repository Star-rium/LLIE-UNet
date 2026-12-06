import numpy as np
from skimage.color import rgb2lab
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

def to_grayscale(image):
    image = image.detach().cpu().numpy()
    image = np.transpose(image, (1, 2, 0))

    gray = (
        0.299 * image[:, :, 0]
        + 0.587 * image[:, :, 1]
        + 0.114 * image[:, :, 2]
    )

    return gray

def calculate_metrics(image, mode="lab"):
    """
    Tính bộ 4 chỉ số chuẩn trên kênh độ chói CIE-LAB L* (mode='lab', khớp 100% với mốc chuẩn AWF):
      - Input LOL-v2-real: MLI 0.0500 ± 0.0314 | CI 0.0443 ± 0.0286 | E 4.5533 ± 0.7764 | AG 0.0129 ± 0.0067
    Hoặc mode='gray' nếu muốn dùng thang xám ITU-R BT.601 cũ.
    """
    if mode == "lab":
        rgb = image.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
        lum = rgb2lab(rgb)[:, :, 0] / 100.0

        mli = np.mean(lum)
        ci = np.std(lum)

        lum_u8 = np.clip(np.round(lum * 255), 0, 255).astype(np.uint8)
        hist = np.bincount(lum_u8.ravel(), minlength=256)
        probabilities = hist / hist.sum()
        probabilities = probabilities[probabilities > 0]
        entropy = -np.sum(probabilities * np.log2(probabilities))

        dx = np.diff(lum, axis=1)[:-1, :]
        dy = np.diff(lum, axis=0)[:, :-1]
        ag = np.mean(np.sqrt(dx ** 2 + dy ** 2))
    else:
        gray = to_grayscale(image)
        mli = np.mean(gray)
        ci = np.std(gray)
        hist, _ = np.histogram(gray, bins=256, range=(0, 1))
        probabilities = hist / hist.sum()
        probabilities = probabilities[probabilities > 0]
        entropy = -np.sum(probabilities * np.log2(probabilities))
        dx = np.diff(gray, axis=1)[:-1, :]
        dy = np.diff(gray, axis=0)[:, :-1]
        ag = np.mean(np.sqrt((dx ** 2 + dy ** 2) / 2))

    cf = calculate_colorfulness(image)

    return {
        "MLI": float(mli),
        "CI": float(ci),
        "E": float(entropy),
        "AG": float(ag),
        "CF": float(cf),
    }

def calculate_colorfulness(image):
    image = image.detach().cpu().numpy()
    image = np.transpose(image, (1, 2, 0))

    R = image[:, :, 0]
    G = image[:, :, 1]
    B = image[:, :, 2]

    rg = R - G
    yb = 0.5 * (R + G) - B

    std_rg = np.std(rg)
    std_yb = np.std(yb)

    mean_rg = np.mean(rg)
    mean_yb = np.mean(yb)

    std_root = np.sqrt(std_rg**2 + std_yb**2)
    mean_root = np.sqrt(mean_rg**2 + mean_yb**2)

    return float(std_root + 0.3 * mean_root)

def calculate_fidelity(image, reference):
    a = image.detach().cpu().numpy().transpose(1, 2, 0)
    b = reference.detach().cpu().numpy().transpose(1, 2, 0)

    psnr = peak_signal_noise_ratio(b, a, data_range=1.0)
    ssim = structural_similarity(b, a, data_range=1.0, channel_axis=2)

    return {"PSNR": float(psnr), "SSIM": float(ssim)}