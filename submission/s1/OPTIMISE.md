# Tối ưu pipeline một GPU · S1

> Lưu ý: Kiểm tra lại từng số đo và giải thích để tự tin trả lời vấn đáp 2 phút.

## 1. Profile baseline (`--tag baseline`)

Chạy `python run.py s1 profile --tag baseline` trước khi sửa code:
- `waiting for data` (median/step): **15.5 ms** (~27% thời gian step; `enumerate(DataLoader)` chiếm **22.93%** CPU total).
- `move+compute` (median/step): **41.8 ms** (~73% thời gian step).
- `bench --tag baseline`:
  - **Train:** `691 img/s` · `epoch 14.5s` (loss step 600: `1.944`)
  - **Infer:** `2019 img/s` · `p50 3.61 ms` · `p95 5.39 ms` · `cold 0.1s` · `agreement 1.000`

---

## 2. Nhật ký các lượt thay đổi trong `lab/s1/pipeline.py`

### Lượt 1: `--tag batch128`
- **Nút thắt thấy được:** `BATCH_SIZE = 16` và `INFER_BATCH = 16` quá nhỏ so với 4 GB VRAM của RTX 2050, làm GPU chưa bão hòa (SM occupancy thấp) và phải lặp 625 bước/epoch trong Python (tốn overhead launch kernel + 625 lần `.item()` sync CPU–GPU).
- **Thay đổi:** Tăng `BATCH_SIZE = 128` và `INFER_BATCH = 128`.
- **Số trước → sau:**
  - Train: `691 img/s (14.5s)` → **`1526 img/s (6.6s)`** (**2.21×**)
  - Infer: `2019 img/s (p95 5.39 ms)` → **`3010 img/s (p95 15.99 ms)`** (**1.49×**, `agreement 1.000`)
- **Giải thích:** Batch lớn hơn giúp GPU xử lý song song hiệu quả hơn và giảm số bước Python/epoch từ 625 xuống 79. Tuy nhiên `p95` latency tăng từ 5.39 ms lên 15.99 ms vì mỗi batch lớn gấp 8 lần (đánh đổi throughput vs latency).

### Lượt 2: `--tag gpu_prep` *(thay đổi không giúp ích cho train)*
- **Nút thắt thấy được:** `Dataset.__getitem__` dùng `PIL.Image.fromarray().resize((64, 64))` + `ToTensor()` + `Normalize()` trên CPU cho từng ảnh, rồi truyền tensor `float32 (64×64)` qua PCIe (nặng gấp 16× so với `uint8 (32×32)`).
- **Thay đổi:** Trả tensor `uint8 (32×32)` từ `ParcelImages`, chuyển resize (`F.interpolate`) và chuẩn hóa lên GPU trong `_preprocess_on_device()`.
- **Số trước → sau:**
  - Train: `1526 img/s (6.6s)` → **`507 img/s (19.7s)`** (**0.73×** so với baseline — chậm đi rõ rệt!)
  - Infer: `3010 img/s` → **`7196 img/s`** (**3.56×**, `p95 16.72 ms`, `agreement 0.997`)
- **Vì sao không giúp ích cho train:** Inference tăng mạnh vì không còn nghẽn CPU PIL, nhưng trong pha train, `x.permute(0, 3, 1, 2)` trên GPU tạo tensor **non-contiguous** (stride NHWC) đưa vào ResNet-18 đang để layout NCHW mặc định, làm kernel cuDNN trong pha backward chạy chậm đi đáng kể.

### Lượt 3: `--tag amp`
- **Nút thắt thấy được:** Toàn bộ forward/backward ResNet-18 vẫn chạy ở `fp32`, chưa tận dụng **Tensor Core fp16** trên RTX 2050 (`sm_86`).
- **Thay đổi:** Bật `torch.autocast("cuda", dtype=torch.float16)` + `torch.amp.GradScaler("cuda")` trong `train_one_epoch` và `torch.autocast` trong `infer_step`.
- **Số trước → sau:**
  - Train: `507 img/s (19.7s)` → **`573 img/s (17.4s)`**
  - Infer: `7196 img/s (p95 16.72 ms)` → **`13105 img/s (p95 8.53 ms)`** (**6.49×**, `agreement 0.998`)
- **Giải thích:** Tensor Core fp16 giúp inference tăng gần gấp đôi so với `gpu_prep` và giảm một nửa `p95` latency (`16.72 ms → 8.53 ms`) trong khi vẫn giữ `agreement = 0.998 ≥ 0.98`.

### Lượt 4: `--tag pin_mem` *(thay đổi gần như không giúp ích cho train)*
- **Nút thắt thấy được:** `DataLoader` dùng bộ nhớ pageable (`pin_memory=False`) và `train_one_epoch` gọi `.to(device)` đồng bộ.
- **Thay đổi:** Bật `pin_memory=True` cho `train_loader()`/`infer_loader()` và `non_blocking=True` trong `train_one_epoch`.
- **Số trước → sau:**
  - Train: `573 img/s (17.4s)` → **`580 img/s (17.2s)`** (gần như không đổi)
  - Infer: `13105 img/s` → **`13423 img/s`** (**6.65×**, `p95 8.56 ms`, `agreement 0.998`)
- **Vì sao gần như không đổi ở train:** Với `NUM_WORKERS = 0`, dữ liệu vẫn được nạp tuần tự trên main thread và `loss.item()` được gọi ở mỗi step khiến CPU vẫn phải đồng bộ chờ GPU sau từng batch.

### Lượt 5: `--tag contig_nchw` *(lượt được export)*
- **Nút thắt thấy được:** Pha train ở lượt 2–4 bị chậm do tensor `uint8` sau `permute(0, 3, 1, 2)` bị non-contiguous khi vào backward của ResNet-18.
- **Thay đổi:** Chuyển mảng `self.x` sang layout contiguous `(N, 3, 32, 32)` ngay trong `ParcelImages.__init__` bằng `np.ascontiguousarray(d[f"x_{split}"].transpose(0, 3, 1, 2))`.
- **Số trước → sau:**
  - Train: `580 img/s (17.2s)` → **`1272 img/s (7.9s)`** (**1.84×** so với baseline)
  - Infer: `13423 img/s` → **`4587 img/s`** (**2.27×** so với baseline, `p95 26.88 ms`, `cold 0.506s`, `agreement 0.994`)
- **Giải thích:** Khắc phục triệt để nút thắt non-contiguous ở pha train giúp cả **train (1.84×)** lẫn **infer (2.27×)** đều vượt ngưỡng mục tiêu (≥ 1.2× train, ≥ 2.0× infer) và giữ `agreement = 0.994`. Đây là lượt cân bằng nhất để export ra `results/s1.json`.

---

## 3. Tự kiểm cuối phần S1
- Nếu chỉ được sửa 1 thứ: tăng `BATCH_SIZE = 128` vì giảm overhead Python/kernel launch mạnh nhất cho train (2.21×).
- Khi batch tăng (16 → 128), throughput tăng nhưng `p95` latency tăng (`5.39 ms → 15.99 ms`). Để giữ SLO 200 ms ở S3, `batch = 128` (`p95 = 26.88 ms`) vẫn rất an toàn.
- Cold start ở lượt export (`contig_nchw`): **`0.506 s`** (gồm `build_model()`, nạp `state_dict`, `prepare_for_inference()`, và chạy batch đầu tiên).
