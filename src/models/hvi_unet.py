import torch
import torch.nn as nn
from src.hvi_transform import RGB_HVI
from src.models.res_unet import UNet

class HVI_UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.hvi_trans = RGB_HVI()
        self.unet = UNet()

    def forward(self, x):
        # 1. sRGB -> HVI
        hvi_in = self.hvi_trans.HVIT(x)

        # 2. Xử lý trên không gian HVI bằng U-Net
        # Dùng residual learning (hvi_in + delta) giúp mạng học độ lệch sáng/màu ổn định hơn
        hvi_out = hvi_in + self.unet(hvi_in)

        # 3. HVI -> sRGB
        rgb_out = self.hvi_trans.PHVIT(hvi_out)
        return rgb_out