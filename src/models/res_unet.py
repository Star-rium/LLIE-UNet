import torch
import torch.nn as nn
import torch.nn.functional as F

class SEBlock(nn.Module):
    """Channel Attention gọn nhẹ giúp cân bằng 3 kênh H, V, I và lọc nhiễu."""
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // reduction, 1),
            nn.GELU(),
            nn.Conv2d(channels // reduction, channels, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.fc(x)

class ResBlock(nn.Module):
    """Khối tích chập có Residual connection + GELU + Channel Attention."""
    def __init__(self, in_c, out_c):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(out_c, affine=True),
            nn.GELU(),
            nn.Conv2d(out_c, out_c, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(out_c, affine=True),
        )
        self.shortcut = nn.Conv2d(in_c, out_c, kernel_size=1) if in_c != out_c else nn.Identity()
        self.se = SEBlock(out_c)
        self.act = nn.GELU()

    def forward(self, x):
        out = self.conv(x)
        out = self.se(out)
        return self.act(out + self.shortcut(x))

class UpBlock(nn.Module):
    """Upsample mượt bằng Bilinear + Conv để tránh lỗi vân caro."""
    def __init__(self, in_c, skip_c, out_c):
        super().__init__()
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(in_c, out_c, kernel_size=3, padding=1)
        )
        self.block = ResBlock(out_c + skip_c, out_c)

    def forward(self, x, skip):
        x = self.up(x)
        # Xử lý lệch kích thước nếu chiều ảnh không chia hết cho 8
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.block(x)

class UNet(nn.Module):
    """U-Net 3 tầng nâng cấp (ResBlock + SE Attention + Linear Head cho HVI)."""
    def __init__(self, in_channels=3, out_channels=3, base_c=32):
        super().__init__()
        # Encoder (3 tầng)
        self.enc1 = ResBlock(in_channels, base_c)          # 32
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = ResBlock(base_c, base_c * 2)           # 64
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = ResBlock(base_c * 2, base_c * 4)       # 128
        self.pool3 = nn.MaxPool2d(2)

        # Bottleneck
        self.bottleneck = ResBlock(base_c * 4, base_c * 8) # 256

        # Decoder (3 tầng)
        self.up3 = UpBlock(base_c * 8, base_c * 4, base_c * 4)
        self.up2 = UpBlock(base_c * 4, base_c * 2, base_c * 2)
        self.up1 = UpBlock(base_c * 2, base_c, base_c)

        # Đầu ra tuyến tính (không dùng tanh để không bóp méo phần bù HVI)
        self.head = nn.Conv2d(base_c, out_channels, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))

        b = self.bottleneck(self.pool3(e3))

        d3 = self.up3(b, e3)
        d2 = self.up2(d3, e2)
        d1 = self.up1(d2, e1)

        return self.head(d1)