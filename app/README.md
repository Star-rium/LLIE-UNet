# LLIE Visualizer (`app/`)

Giao diện web tối giản chạy trên `localhost` (thiết kế **2 màu**: Trắng `#FFFFFF` & Xanh Teal `#0E7C7B`) để trực quan hóa và so sánh các mô hình tăng cường ảnh thiếu sáng trên bộ dữ liệu **LOL-v2 `Real_captured`**.

## Cách chạy

```bash
/home/star_rium/projects/ml-env/bin/python app/server.py
```

Sau đó mở trình duyệt tại **`http://127.0.0.1:8000`**.

Tùy chọn:
```bash
/home/star_rium/projects/ml-env/bin/python app/server.py --port 8080 --device cpu
```

## Tính năng
- **2 chế độ chuyển đổi nhanh bằng tab trên thanh tiêu đề:**
  - **`Đối chiếu`:** Bên trái là ảnh khôi phục của mô hình (có nút chuyển nhanh `Input gốc`), bên phải là `Ground Truth`; dưới mỗi ảnh là đủ 6 chỉ số `MLI`, `CI`, `E`, `AG`, `PSNR` (dB), `SSIM` (tính bằng `src/metrics.py`).
  - **`Soi lớp mạng` (động bằng PyTorch `forward_hook` — không hardcode):** Tự động phát hiện mọi lớp `Conv2d` thực thi, hàm kích hoạt (`ReLU`, `Tanh`, `Sigmoid`, ...), phép nối tắt `torch.cat` (vẽ đường cong SVG động), `kernel_size / stride / padding / dilation / groups`, và chuỗi **`LE-curve`** (nếu có) — hoạt động cho cả **`Zero-DCE`**, **`U-Net`**, **`DirectCNN`** lẫn biến thể kiến trúc mới! Hiển thị ảnh **feature map grayscale thô (`mode='L'`)** không nhuộm màu giao diện, và **cột `Output (mô hình)`** ngay sau lớp cuối cùng (`model(x)`) kèm 6 chỉ số và 2 ảnh tham chiếu nhỏ (`CLAHE`, `Ground Truth`).
- **Chọn mô hình:** 5 checkpoint trong `output/checkpoints/` (`Zero-DCE All E=0.6`, `Zero-DCE All E=0.46`, `Zero-DCE Low-only`, `U-Net`, `DirectCNN`).
- **Danh sách ảnh:** Đọc trực tiếp từ `dataset/LOL-v2/Real_captured/{Test, Train}` (100 cặp Test, 689 cặp Train), hỗ trợ tìm kiếm theo ID và phím `↑` / `↓`.
- **Tự động chuẩn hóa kích thước:** Tái sử dụng `LOLv2Dataset._resize_image` (`--max-side 600`, `multiple_of=4`) và `ImageOps.exif_transpose` để tránh tràn VRAM.
- **Cấu hình CLAHE:** Bật/tắt hậu xử lý trên kênh `L*` (CIE-LAB), chỉnh `clipLimit` (`0.5–5.0`) và `tileGridSize` (`2×2` đến `16×16`). Có cache đầu ra mạng thô nên chỉnh CLAHE phản hồi rất nhanh.

## API endpoints
- `GET /api/meta` — thiết bị, danh sách mô hình & tập `Real_captured`.
- `GET /api/images?split=real_test|real_train` — danh sách cặp ảnh.
- `GET /api/thumb?split=...&image_id=...` — thumbnail JPEG.
- `GET /api/image?split=...&image_id=...&kind=low|normal` — ảnh gốc `Low` / `Normal`.
- `POST /api/enhance` — chạy mô hình (+ tùy chọn CLAHE) và trả về ảnh PNG + 6 chỉ số.
- `POST /api/inspect/overview` — truy vết động mọi lớp `Conv2d`, skip links, chuỗi `LE-curve` (nếu có), và `Output` của mô hình kèm 6 chỉ số (giữ alias `/api/zdce/overview`).
- `POST /api/inspect/neuron` — chi tiết 1 kênh (`pre`/`post`, top-K kênh đầu vào & kernel `kh×kw`) hoặc bước `le_curve` (alias `/api/zdce/neuron`).
- `POST /api/inspect/pixel` — phép tính tích chập tổng quát `kh×kw` + `bias` + hàm kích hoạt (hỗ trợ `stride`, `padding`, `dilation`, `groups`) tại `(y, x)` (alias `/api/zdce/pixel`).
