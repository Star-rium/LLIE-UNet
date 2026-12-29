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
  - **`Soi lớp Zero-DCE` (kiểu CNN Explainer):** Hiển thị toàn bộ **7 lớp `e_conv1..e_conv7`**, **3 đường cong ghép kênh đối xứng (`torch.cat`)**, **8 bản đồ tham số `α₁..α₈`**, và chuỗi **`I₀ → I₁ → … → I₈ → CLAHE`**. Mặc định hiển thị 8 kênh năng lượng cao nhất/lớp (có nút **"Xem đủ 32 kênh"**). Bấm vào bất kỳ ô kênh nào để soi **kernel `3×3` thật**, kênh đầu vào (`skip`/`main`) và **phép tính tích chập trực tiếp tại từng tọa độ pixel `(y, x)`** (khớp PyTorch); bấm vào `I₀..I₈` để xem đồ thị đường cong sáng **RGB LE-curve** và bảng 8 bước.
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
- `POST /api/zdce/overview` — trích xuất thumbnail toàn bộ `e_conv1..7`, `α₁..α₈`, `I₀..I₈` (+ `CLAHE`).
- `POST /api/zdce/neuron` — chi tiết 1 kênh (`pre`/`post`, top-K kênh đầu vào & kernel `3×3`) hoặc bước `le_curve`.
- `POST /api/zdce/pixel` — phép tính tích chập `3×3` + `bias` + `ReLU`/`Tanh` (hoặc 8 vòng `LE-curve`) tại tọa độ `(y, x)`, kèm sai lệch so với PyTorch.
