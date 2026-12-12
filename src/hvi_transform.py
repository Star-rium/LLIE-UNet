import math
import torch
import torch.nn as nn

class RGB_HVI(nn.Module):
    def __init__(self):
        super().__init__()
        self.density_k = nn.Parameter(torch.tensor([1.0]))

    def HVIT(self, img):
        """Chuyển đổi sRGB (B, 3, H, W) [0, 1] -> HVI (B, 3, H, W)."""
        eps = 1e-8
        r, g, b = img[:, 0:1, :, :], img[:, 1:2, :, :], img[:, 2:3, :, :]

        # 1. Tính kênh Intensity (I = max(R, G, B))
        value, max_idx = torch.max(img, dim=1, keepdim=True)
        min_val, _ = torch.min(img, dim=1, keepdim=True)
        diff = value - min_val

        # 2. Tính góc sắc độ Hue [0, 1] và độ bão hòa Saturation [0, 1]
        hue = torch.zeros_like(value)
        mask_diff = diff > eps

        mask_r = (max_idx == 0) & mask_diff
        mask_g = (max_idx == 1) & mask_diff
        mask_b = (max_idx == 2) & mask_diff

        hue[mask_r] = (((g - b) / (diff + eps)) % 6.0)[mask_r]
        hue[mask_g] = (((b - r) / (diff + eps)) + 2.0)[mask_g]
        hue[mask_b] = (((r - g) / (diff + eps)) + 4.0)[mask_b]
        hue = hue / 6.0

        saturation = torch.where(value > eps, diff / (value + eps), torch.zeros_like(value))

        # 3. Hàm thu gọn vùng tối C_k (ép nhiễu màu ở vùng tối về tâm 0)
        k = torch.clamp(self.density_k, min=0.1, max=10.0)
        color_sensitive = torch.sin((math.pi / 2.0) * torch.pow(value.clamp(min=eps), 1.0 / k))

        # 4. Chiếu lên mặt phẳng ngang/dọc (H, V)
        angle = 2.0 * math.pi * hue
        h = color_sensitive * saturation * torch.cos(angle)
        v = color_sensitive * saturation * torch.sin(angle)

        return torch.cat([h, v, value], dim=1)

    def PHVIT(self, hvi):
        """Chuyển đổi ngược HVI (B, 3, H, W) -> sRGB (B, 3, H, W) [0, 1]."""
        eps = 1e-8
        h, v, value = hvi[:, 0:1, :, :], hvi[:, 1:2, :, :], hvi[:, 2:3, :, :]
        value = torch.clamp(value, 0.0, 1.0)

        # 1. Khôi phục góc Hue [0, 1] từ mặt phẳng (H, V)
        hue = (torch.atan2(v, h + eps) / (2.0 * math.pi)) % 1.0

        # 2. Khôi phục độ bão hòa Saturation
        k = torch.clamp(self.density_k, min=0.1, max=10.0)
        color_sensitive = torch.sin((math.pi / 2.0) * torch.pow(value.clamp(min=eps), 1.0 / k)) + eps
        radius = torch.sqrt(h ** 2 + v ** 2 + eps)
        saturation = torch.clamp(radius / color_sensitive, 0.0, 1.0)

        # 3. Chuyển đổi chuẩn HSV -> RGB
        h6 = hue * 6.0
        i = torch.floor(h6)
        f = h6 - i
        p = value * (1.0 - saturation)
        q = value * (1.0 - f * saturation)
        t = value * (1.0 - (1.0 - f) * saturation)

        i_mod = i.long() % 6
        r = torch.where(i_mod == 0, value,
            torch.where(i_mod == 1, q,
            torch.where(i_mod == 2, p,
            torch.where(i_mod == 3, p,
            torch.where(i_mod == 4, t, value)))))

        g = torch.where(i_mod == 0, t,
            torch.where(i_mod == 1, value,
            torch.where(i_mod == 2, value,
            torch.where(i_mod == 3, q,
            torch.where(i_mod == 4, p, p)))))

        b = torch.where(i_mod == 0, p,
            torch.where(i_mod == 1, p,
            torch.where(i_mod == 2, t,
            torch.where(i_mod == 3, value,
            torch.where(i_mod == 4, value, q)))))

        return torch.cat([r, g, b], dim=1)


