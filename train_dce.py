import os
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.models.z_dce import ZeroDCE
from seed import set_seed

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Color loss: tránh ám màu sau khi kéo sáng
class L_color(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        mean_rgb = torch.mean(x, [2, 3], keepdim=True)
        mr, mg, mb = torch.split(mean_rgb, 1, dim=1)
        d_rg = torch.pow(mr - mg, 2)
        d_rb = torch.pow(mr - mb, 2)
        d_gb = torch.pow(mb - mg, 2)
        return torch.pow(torch.pow(d_rg, 2) + torch.pow(d_rb, 2) + torch.pow(d_gb, 2), 0.5).mean()

# Spatial Consistency Loss: Bảo toàn độ tương phản cục bộ giữa ảnh gốc và ảnh tăng sáng
class L_spa(nn.Module):
    def __init__(self):
        super().__init__()
        # (I_i - I_left)
        kernel_left  = torch.FloatTensor([[0, 0, 0],
                                         [-1, 1, 0],
                                         [0, 0, 0]]).unsqueeze(0).unsqueeze(0)
        # (I_i - I_right)
        kernel_right = torch.FloatTensor([[0, 0, 0],
                                          [0, 1, -1],
                                          [0, 0, 0]]).unsqueeze(0).unsqueeze(0)
        # (I_i - I_up)
        kernel_up    = torch.FloatTensor([[0, -1, 0],
                                          [0, 1, 0],
                                          [0, 0, 0]]).unsqueeze(0).unsqueeze(0)
        # (I_i - I_down)
        kernel_down  = torch.FloatTensor([[0, 0, 0],
                                          [0, 1, 0],
                                          [0, -1, 0]]).unsqueeze(0).unsqueeze(0)
        
        self.register_buffer('weight_left', kernel_left)
        self.register_buffer('weight_right', kernel_right)
        self.register_buffer('weight_up', kernel_up)
        self.register_buffer('weight_down', kernel_down)
        self.pool = nn.AvgPool2d(4)

    def forward(self, org, enhance):
        org_mean = torch.mean(org, 1, keepdim=True)
        enhance_mean = torch.mean(enhance, 1, keepdim=True)

        org_pool = self.pool(org_mean)
        enhance_pool = self.pool(enhance_mean)

        D_org_left  = F.conv2d(org_pool, self.weight_left, padding=1)
        D_org_right = F.conv2d(org_pool, self.weight_right, padding=1)
        D_org_up    = F.conv2d(org_pool, self.weight_up, padding=1)
        D_org_down  = F.conv2d(org_pool, self.weight_down, padding=1)

        D_enh_left  = F.conv2d(enhance_pool, self.weight_left, padding=1)
        D_enh_right = F.conv2d(enhance_pool, self.weight_right, padding=1)
        D_enh_up    = F.conv2d(enhance_pool, self.weight_up, padding=1)
        D_enh_down  = F.conv2d(enhance_pool, self.weight_down, padding=1)

        D_left  = torch.pow(D_org_left - D_enh_left, 2)
        D_right = torch.pow(D_org_right - D_enh_right, 2)
        D_up    = torch.pow(D_org_up - D_enh_up, 2)
        D_down  = torch.pow(D_org_down - D_enh_down, 2)
        return (D_left + D_right + D_up + D_down).mean()

# Exposure Control Loss: ép độ sáng trung bình các vùng 16x16 tiến về mức chuẩn E
class L_exp(nn.Module):
    def __init__(self, patch_size=16, mean_val=0.37):
        super().__init__()
        self.pool = nn.AvgPool2d(patch_size)
        self.mean_val = mean_val

    def forward(self, x):
        x = torch.mean(x, 1, keepdim=True)
        mean = self.pool(x)
        return torch.mean(torch.pow(mean - self.mean_val, 2))

# Illumination Smoothness Loss: làm mượt bản đồ tham số đường cong alpha, giảm nhiễu hạt
class L_TV(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        batch_size, _, h_x, w_x = x.size()
        count_h = (h_x - 1) * w_x
        count_w = h_x * (w_x - 1)
        h_tv = torch.pow((x[:, :, 1:, :] - x[:, :, :h_x - 1, :]), 2).sum()
        w_tv = torch.pow((x[:, :, :, 1:] - x[:, :, :, :w_x - 1]), 2).sum()
        return 2 * (h_tv / count_h + w_tv / count_w) / batch_size

# Sum tất cả các loss lại theo bài gốc (nên thay đổi param để tìm tối ưu cho các chỉ số cần thiết)
class ZeroDCELoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.l_color = L_color().to(device)
        self.l_spa = L_spa().to(device)
        self.l_exp = L_exp(patch_size=32, mean_val=0.6).to(device)
        self.l_tv = L_TV().to(device)

    def forward(self, low, enhanced, curve_params):
        loss_tv  = 600 * self.l_tv(curve_params)
        loss_spa = 1   * self.l_spa(low, enhanced)
        loss_col = 15  * self.l_color(enhanced)
        loss_exp = 10  * self.l_exp(enhanced)
        return loss_tv + loss_spa + loss_col + loss_exp

def train_dce(seed, train_loader, val_loader, epochs, eta, train_len, val_len,
              load=False, model_cls=ZeroDCE, tag="zero_dce_all"):
    if load:
        ckpt = torch.load(
            f"./output/checkpoints/{tag}_seed_{seed}.pth",
            map_location=device,
            weights_only=True,
        )
        state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt

        model = model_cls().to(device)
        model.load_state_dict(state)
        model.eval()

        best_val = ckpt.get("best_val_loss") if "model_state_dict" in ckpt else None
        return model, None, best_val

    print("\n" + "=" * 60)
    print(f"START TRAINING ZERO-DCE - SEED {seed}")
    print("=" * 60)

    set_seed(seed)

    model = model_cls().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {model_cls.__name__} | params: {n_params:,}")

    criterion = ZeroDCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=eta, weight_decay=1e-4)

    best_val_loss = float("inf")
    best_state = None
    history = []

    for epoch in range(epochs):
        model.train()
        model.return_curve = True  # Bật chế độ trả về cả tham số đường cong x_r
        train_loss = 0.0

        # Vẫn unpack (low, normal) từ DataLoader, nhưng KHÔNG dùng tới normal
        for low, normal in train_loader:
            if tag == "zero_dce_all" or tag == "zero_dce_all_0.46_mean_val":
                inputs = torch.cat([low, normal], dim=0).to(device)
            else: inputs = low.to(device)

            optimizer.zero_grad()
            enhanced, curve_params = model(inputs)
            loss = criterion(inputs, enhanced, curve_params)

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * inputs.size(0)

        if tag == "zero_dce_all":
            train_loss /= (train_len * 2)
        else: train_loss /= train_len


        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for low, _ in val_loader:
                low = low.to(device)
                # Tạm lấy cả curve_params để tính ZeroDCELoss
                model.train()
                enhanced, curve_params = model(low)
                model.eval()

                loss = criterion(low, enhanced, curve_params)
                val_loss += loss.item() * low.size(0)
            val_loss /= val_len

        history.append({
            "Seed": seed,
            "Epoch": epoch + 1, 
            "Train_Loss": train_loss,
            "Val_Loss": val_loss
        })

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())

        print(
            f"Seed {seed} | "
            f"Epoch {epoch + 1:03d}/{epochs} | "
            f"Train: {train_loss:.6f} | "
            f"Val: {val_loss:.6f} | "
            f"Best Val: {best_val_loss:.6f}"
        )

    model.load_state_dict(best_state)
    model.return_curve = False # Tắt cờ để chạy inference/eval bình thường
    model.eval()

    os.makedirs("./output/checkpoints", exist_ok=True)
    torch.save(
        {
            "seed": seed,
            "model_state_dict": best_state,
            "best_val_loss": best_val_loss
        },
        f"./output/checkpoints/{tag}_seed_{seed}.pth"
    )
    return model, history, best_val_loss