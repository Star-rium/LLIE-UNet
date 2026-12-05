import torch
import torch.nn as nn
import torch.nn.functional as F


class CharbonnierLoss(nn.Module):
    """
    Smooth L1 variant: sqrt((pred - target)^2 + eps^2).
    Khắc phục điểm không khả vi tại 0 của L1 truyền thống, giúp hội tụ ổn định hơn
    trên vùng tối nhiều nhiễu mà vẫn giữ biên tốt hơn MSE (L2).
    """
    def __init__(self, eps: float = 1e-3):
        super().__init__()
        self.eps2 = eps * eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return torch.mean(torch.sqrt((pred - target) ** 2 + self.eps2))


class SSIMLoss(nn.Module):
    """
    Structural Similarity Loss: 1 - SSIM(pred, target)
    Tham khảo: Zhao et al., "Loss Functions for Image Restoration with Neural Networks", IEEE TCI 2017.
    Giữ cấu trúc cục bộ, độ tương phản (CI) và chi tiết kết cấu (lông, vải, biên vật thể).
    """
    def __init__(self, window_size: int = 11, sigma: float = 1.5, channels: int = 3):
        super().__init__()
        self.window_size = window_size
        self.channels = channels
        window = self._create_gaussian_window(window_size, sigma, channels)
        self.register_buffer("window", window)

    @staticmethod
    def _create_gaussian_window(window_size: int, sigma: float, channels: int) -> torch.Tensor:
        coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
        g_1d = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        g_1d = g_1d / g_1d.sum()
        g_2d = g_1d.unsqueeze(1) @ g_1d.unsqueeze(0)  # outer product -> (K, K)
        window = g_2d.unsqueeze(0).unsqueeze(0).repeat(channels, 1, 1, 1)  # (C, 1, K, K)
        return window

    def ssim(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        C1 = 0.01 ** 2
        C2 = 0.03 ** 2
        pad = self.window_size // 2
        window = self.window.to(dtype=pred.dtype, device=pred.device)

        mu_x = F.conv2d(pred, window, padding=pad, groups=self.channels)
        mu_y = F.conv2d(target, window, padding=pad, groups=self.channels)

        mu_x2 = mu_x ** 2
        mu_y2 = mu_y ** 2
        mu_xy = mu_x * mu_y

        sigma_x2 = F.conv2d(pred * pred, window, padding=pad, groups=self.channels) - mu_x2
        sigma_y2 = F.conv2d(target * target, window, padding=pad, groups=self.channels) - mu_y2
        sigma_xy = F.conv2d(pred * target, window, padding=pad, groups=self.channels) - mu_xy

        # Tránh sai số dấu phẩy động âm rất nhỏ ở vùng phẳng
        sigma_x2 = torch.clamp(sigma_x2, min=0.0)
        sigma_y2 = torch.clamp(sigma_y2, min=0.0)

        ssim_map = ((2 * mu_xy + C1) * (2 * sigma_xy + C2)) / (
            (mu_x2 + mu_y2 + C1) * (sigma_x2 + sigma_y2 + C2)
        )
        return ssim_map.mean()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return 1.0 - self.ssim(pred, target)


class ColorCosineLoss(nn.Module):
    """
    Color Consistency Loss dựa trên Cosine Similarity giữa vector RGB từng pixel.
    Tham khảo: Wang et al., "Underexposed Photo Enhancement Using Deep Illumination Estimation", CVPR 2019.
    Ép vector màu (R, G, B) của Output cùng hướng với Ground Truth -> khử ám màu & bạc màu.
    """
    def __init__(self, stab: float = 1e-4):
        super().__init__()
        self.stab = stab

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        cos_sim = F.cosine_similarity(pred + self.stab, target + self.stab, dim=1, eps=1e-6)
        return torch.mean(1.0 - cos_sim)


class EdgeGradientLoss(nn.Module):
    """
    Gradient Matching Loss sử dụng toán tử Sobel theo phương ngang và dọc.
    - Ở vùng nền phẳng (grad(target) ~ 0): đóng vai trò khử nhiễu hạt/loang lổ.
    - Ở vùng biên thật (|grad(target)| lớn): ép mô hình khôi phục cạnh sắc nét (cải thiện AG).
    """
    def __init__(self, channels: int = 3):
        super().__init__()
        self.channels = channels
        sobel_x = torch.tensor(
            [[-1.0, 0.0, 1.0],
             [-2.0, 0.0, 2.0],
             [-1.0, 0.0, 1.0]], dtype=torch.float32
        ).view(1, 1, 3, 3).repeat(channels, 1, 1, 1) / 8.0
        sobel_y = sobel_x.transpose(2, 3).contiguous()

        self.register_buffer("sobel_x", sobel_x)
        self.register_buffer("sobel_y", sobel_y)

    def _gradients(self, img: torch.Tensor):
        kx = self.sobel_x.to(dtype=img.dtype, device=img.device)
        ky = self.sobel_y.to(dtype=img.dtype, device=img.device)
        gx = F.conv2d(img, kx, padding=1, groups=self.channels)
        gy = F.conv2d(img, ky, padding=1, groups=self.channels)
        return gx, gy

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_gx, pred_gy = self._gradients(pred)
        target_gx, target_gy = self._gradients(target)
        return F.l1_loss(pred_gx, target_gx) + F.l1_loss(pred_gy, target_gy)


class LLIELoss(nn.Module):
    """
    Hàm mất mát tổng hợp (Composite Loss) cho bài toán Tăng cường & Khử nhiễu ảnh thiếu sáng:
        L_total = w_pixel * L_charbonnier + w_ssim * L_ssim + w_color * L_color + w_edge * L_edge
    """
    def __init__(
        self,
        w_pixel: float = 1.0,
        w_ssim: float = 0.25,
        w_color: float = 0.2,
        w_edge: float = 0.2,
        use_charbonnier: bool = True,
    ):
        super().__init__()
        self.w_pixel = w_pixel
        self.w_ssim = w_ssim
        self.w_color = w_color
        self.w_edge = w_edge

        self.pixel_loss = CharbonnierLoss(eps=1e-3) if use_charbonnier else nn.L1Loss()
        self.ssim_loss = SSIMLoss(window_size=11, sigma=1.5, channels=3)
        self.color_loss = ColorCosineLoss(stab=1e-4)
        self.edge_loss = EdgeGradientLoss(channels=3)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        loss = self.w_pixel * self.pixel_loss(pred, target)
        if self.w_ssim > 0:
            loss = loss + self.w_ssim * self.ssim_loss(pred, target)
        if self.w_color > 0:
            loss = loss + self.w_color * self.color_loss(pred, target)
        if self.w_edge > 0:
            loss = loss + self.w_edge * self.edge_loss(pred, target)
        return loss

    @torch.no_grad()
    def breakdown(self, pred: torch.Tensor, target: torch.Tensor) -> dict:
        """Trả về giá trị từng thành phần loss để theo dõi/debug khi huấn luyện."""
        l_pix = self.pixel_loss(pred, target).item()
        l_ssim = self.ssim_loss(pred, target).item()
        l_col = self.color_loss(pred, target).item()
        l_edge = self.edge_loss(pred, target).item()
        total = (
            self.w_pixel * l_pix
            + self.w_ssim * l_ssim
            + self.w_color * l_col
            + self.w_edge * l_edge
        )
        return {
            "total": total,
            "pixel": l_pix,
            "ssim": l_ssim,
            "color": l_col,
            "edge": l_edge,
        }
