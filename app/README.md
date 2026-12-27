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
- **Hiển thị song song:** Bên trái là ảnh khôi phục của mô hình (có nút chuyển nhanh `Input gốc`), bên phải là `Ground Truth`.
- **Chọn mô hình:** 5 checkpoint trong `output/checkpoints/` (`Zero-DCE All E=0.6`, `Zero-DCE All E=0.46`, `Zero-DCE Low-only`, `U-Net`, `DirectCNN`).
- **Danh sách ảnh:** Đọc trực tiếp từ `dataset/LOL-v2/Real_captured/{Test, Train}` (100 cặp Test, 689 cặp Train), hỗ trợ tìm kiếm theo ID và phím `↑` / `↓`.
- **Cấu hình CLAHE:** Bật/tắt hậu xử lý trên kênh `L*` (CIE-LAB), chỉnh `clipLimit` (`0.5–5.0`) và `tileGridSize` (`2×2` đến `16×16`). Có cache đầu ra mạng thô nên chỉnh CLAHE phản hồi rất nhanh.
- **Thông số dưới mỗi ảnh:** `MLI`, `CI`, `E`, `AG`, `PSNR` (dB) và `SSIM` tính bằng đúng hàm trong `src/metrics.py`.

## API endpoints
- `GET /api/meta` — thiết bị, danh sách mô hình & tập `Real_captured`.
- `GET /api/images?split=real_test|real_train` — danh sách cặp ảnh.
- `GET /api/thumb?split=...&image_id=...` — thumbnail JPEG.
- `GET /api/image?split=...&image_id=...&kind=low|normal` — ảnh gốc `Low` / `Normal`.
- `POST /api/enhance` — chạy mô hình (+ tùy chọn CLAHE) và trả về ảnh PNG + 6 chỉ số.
