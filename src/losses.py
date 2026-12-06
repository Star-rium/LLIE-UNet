import torch
import torch.nn as nn
import torch.nn.functional as F


def ssim_loss(pred, target, window_size=11):
    """Tính 1 - SSIM trên cửa sổ trung bình cục bộ 11x11."""
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2
    pad = window_size // 2

    mu_x = F.avg_pool2d(pred, window_size, stride=1, padding=pad)
    mu_y = F.avg_pool2d(target, window_size, stride=1, padding=pad)

    mu_x2 = mu_x ** 2
    mu_y2 = mu_y ** 2
    mu_xy = mu_x * mu_y

    sigma_x2 = torch.clamp(F.avg_pool2d(pred * pred, window_size, stride=1, padding=pad) - mu_x2, min=0.0)
    sigma_y2 = torch.clamp(F.avg_pool2d(target * target, window_size, stride=1, padding=pad) - mu_y2, min=0.0)
    sigma_xy = F.avg_pool2d(pred * target, window_size, stride=1, padding=pad) - mu_xy

    ssim_map = ((2 * mu_xy + C1) * (2 * sigma_xy + C2)) / (
        (mu_x2 + mu_y2 + C1) * (sigma_x2 + sigma_y2 + C2)
    )
    return 1.0 - ssim_map.mean()


def color_loss(pred, target):
    """Giữ hướng vector màu RGB giữa ảnh dự đoán và ảnh gốc (tránh ám màu)."""
    cos_sim = F.cosine_similarity(pred + 1e-4, target + 1e-4, dim=1)
    return (1.0 - cos_sim).mean()


def gradient_loss(pred, target):
    """So khớp biên ngang và dọc giúp giảm nhiễu vùng phẳng và giữ nét cạnh."""
    pred_dx = pred[:, :, :, 1:] - pred[:, :, :, :-1]
    pred_dy = pred[:, :, 1:, :] - pred[:, :, :-1, :]

    target_dx = target[:, :, :, 1:] - target[:, :, :, :-1]
    target_dy = target[:, :, 1:, :] - target[:, :, :-1, :]

    return F.l1_loss(pred_dx, target_dx) + F.l1_loss(pred_dy, target_dy)


class LLIELoss(nn.Module):
    def __init__(self, w_l1=1.0, w_ssim=0.25, w_color=0.2, w_grad=0.2):
        super().__init__()
        self.w_l1 = w_l1
        self.w_ssim = w_ssim
        self.w_color = w_color
        self.w_grad = w_grad
        self.l1 = nn.L1Loss()

    def forward(self, pred, target):
        loss = self.w_l1 * self.l1(pred, target)
        loss = loss + self.w_ssim * ssim_loss(pred, target)
        loss = loss + self.w_color * color_loss(pred, target)
        loss = loss + self.w_grad * gradient_loss(pred, target)
        return loss
