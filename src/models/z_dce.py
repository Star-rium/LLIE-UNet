import torch
import torch.nn as nn
import torch.nn.functional as F

class ZeroDCE(nn.Module):
    def __init__(self, n_iters=8):
        super().__init__()
        self.n_iters = n_iters
        number_f = 32

        # (in_channel, out_channel, kernel_size, stride, padding)
        self.e_conv1 = nn.Conv2d(3, number_f, 3, 1, 1, bias=True)
        self.e_conv2 = nn.Conv2d(number_f, number_f, 3, 1, 1, bias=True)
        self.e_conv3 = nn.Conv2d(number_f, number_f, 3, 1, 1, bias=True)
        self.e_conv4 = nn.Conv2d(number_f, number_f, 3, 1, 1, bias=True)

        # Concat layers
        self.e_conv5 = nn.Conv2d(number_f * 2, number_f, 3, 1, 1, bias=True)
        self.e_conv6 = nn.Conv2d(number_f * 2, number_f, 3, 1, 1, bias=True)

        # Output: 3 * n_iters channel for each R, G, B channel
        self.e_conv7 = nn.Conv2d(number_f * 2, 3 * self.n_iters, 3, 1, 1, bias=True)

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x1 = self.relu(self.e_conv1(x))
        x2 = self.relu(self.e_conv2(x1))
        x3 = self.relu(self.e_conv3(x2))
        x4 = self.relu(self.e_conv4(x3))

        x5 = self.relu(self.e_conv5(torch.cat([x3, x4], dim=1)))
        x6 = self.relu(self.e_conv6(torch.cat([x2, x5], dim=1)))

        # Tanh activation layer to normalize alpha curve to range [-1, 1]
        x_r = torch.tanh(self.e_conv7(torch.cat([x1, x6], dim=1)))

        # Light enhancer formula (pixel-wise):
        # I_n = I_{n-1} + alpha_n * (I_{n-1}^2 - I_{n-1})
        alphas = torch.split(x_r, 3, dim=1)
        enhanced = x
        for alpha in alphas:
            enhanced = enhanced + alpha * (torch.pow(enhanced, 2) - enhanced)

        # helper function for training (it needs the curve result)
        if self.training and getattr(self, "return_curve", False):
            return enhanced, x_r
        return enhanced