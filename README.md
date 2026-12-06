# LLIE-UNet — Tăng Cường Ảnh Thiếu Sáng trên Tập Dữ Liệu LOL-v2

Dự án môn **Xử lý ảnh**, thử nghiệm và so sánh các hướng tiếp cận tăng cường ảnh thiếu sáng & khử nhiễu trên bộ dữ liệu **LOL-v2 (`Real_captured`)**:
- **Học sâu có giám sát:** `DirectCNN` (mạng CNN cơ sở) và `UNet` (mạng Encoder–Decoder đa tỷ lệ).
- **Học sâu không tham chiếu (Zero-Reference):** `Zero-DCE` (ước lượng đường cong ánh sáng).
- **Hậu xử lý tương phản cục bộ:** `CLAHE` trên kênh độ chói $L^*$ của không gian màu `LAB`.

---

## 1. Cấu trúc thư mục

```text
LLIE-UNet/
├── dataset/
│   └── LOL-v2/
│       ├── Real_captured/     # 689 cặp ảnh Train, 100 cặp ảnh Test
│       └── Synthetic/
├── output/
│   └── checkpoints/           # Trọng số mô hình đã huấn luyện (.pth)
├── src/
│   ├── models/
│   │   ├── direct_cnn.py      # Mạng CNN phẳng (Baseline)
│   │   ├── unet.py            # Mạng U-Net + Bilinear Upsampling
│   │   └── z_dce.py           # Mạng Zero-DCE ước lượng đường cong bậc 2
│   ├── dataset.py             # Đọc cặp ảnh Low/Normal và cắt patch 256x256
│   ├── losses.py              # Hàm mất mát tổng hợp LLIELoss
│   └── metrics.py             # Tính chỉ số đánh giá (MLI, CI, E, AG, PSNR, SSIM)
├── train.py                   # Huấn luyện & đánh giá DirectCNN / UNet
├── train_dce.py               # Huấn luyện Zero-DCE không dùng ảnh Ground Truth
├── seed.py                    # Cố định seed (SEED = 42) để tái lập kết quả
├── test.ipynb                 # Kiểm tra nhanh kích thước đầu vào/đầu ra của mạng
└── main.ipynb                 # Notebook chính: chạy huấn luyện, hiển thị ảnh và xuất bảng chỉ số
```

---

## 2. Những cải tiến chính trong nhánh này

1. **Bổ sung hàm mất mát tổng hợp (`src/losses.py`):**
   Thay vì chỉ dùng `L1Loss` (dễ làm mờ chi tiết biên và lệch màu), lớp `LLIELoss` kết hợp 4 thành phần đơn giản:
   - `L1Loss`: giữ độ sáng và giá trị pixel bám sát ảnh chuẩn.
   - `ssim_loss`: tính $1 - \text{SSIM}$ trên cửa sổ $11 \times 11$ để giữ cấu trúc cục bộ và độ tương phản.
   - `color_loss`: dùng Cosine Similarity giữa vector $(R, G, B)$ để tránh hiện tượng ám màu sau khi tăng sáng.
   - `gradient_loss`: so khớp độ chênh lệch pixel ngang/dọc (`dx`, `dy`) giúp giảm nhiễu hạt ở vùng phẳng và giữ nét biên.

2. **Chuẩn hóa cách tính bộ chỉ số đánh giá (`src/metrics.py`):**
   - Chuyển ảnh sang kênh độ chói $L^* \in [0, 1]$ của không gian màu **CIE-LAB** trước khi tính 4 chỉ số không tham chiếu: **MLI** (độ sáng trung bình), **CI** (độ tương phản), **E** (Entropy) và **AG** (đạo hàm trung bình $\sqrt{dx^2 + dy^2}$), khớp chuẩn với bảng mốc thực nghiệm (`Input`: `MLI = 0.0500 ± 0.0314 | CI = 0.0443 ± 0.0286 | E = 4.5533 ± 0.7764 | AG = 0.0129 ± 0.0067`).
   - Đo kèm hai chỉ số có tham chiếu **PSNR** và **SSIM** so với ảnh gốc đủ sáng (`Normal`).

3. **Hiệu chỉnh tham số phơi sáng và hậu xử lý (`train.py`, `train_dce.py`, `main.ipynb`):**
   - Trong `train.py`: tích hợp sẵn `LLIELoss` làm hàm mất mát mặc định khi huấn luyện mới (vẫn có thể truyền `criterion=nn.L1Loss()` khi cần chạy baseline) và sửa bảng tổng hợp `summarize_metrics` cho cả hai chế độ bật/tắt `CLAHE`.
   - Trong `train_dce.py`: điều chỉnh ngưỡng độ sáng mục tiêu `mean_val` của `L_exp` từ `0.6` xuống `0.37` (sát mức sáng thực tế của tập `LOL-v2-real`), giúp ảnh bớt cháy sáng và giảm khuếch đại nhiễu vùng tối.
   - Trong `main.ipynb`: giảm `clahe_clip` về `1.5` để tăng tương phản tự nhiên hơn.

---

## 3. Cách chạy thử nghiệm

Mở và chạy lần lượt các ô trong `main.ipynb`. Ví dụ huấn luyện `UNet` với hàm mất mát mới:

```python
from src.losses import LLIELoss
from src.models.unet import UNet
from train import train, evaluate_model, summarize_metrics

model_u, history_u, best_u = train(
    SEED, train_loader, val_loader,
    epochs=200, eta=1e-3,
    train_len=len(train_dataset),
    val_len=len(val_dataset),
    load=False,
    model_cls=UNet,
    tag="unet_llie",
    criterion=LLIELoss()
)

df_u = evaluate_model(model_u, SEED, test_dataset, clahe=True, clahe_clip=1.5)
summarize_metrics(df_u)
```
