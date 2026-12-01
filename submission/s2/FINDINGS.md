# Phân tích cụm worker trên laptop · S2

> Lưu ý: Kiểm tra lại từng con số từ `results/s2.json` để nắm vững khi vấn đáp.

## 1. Dự đoán vs Số đo Matrix (`n_workers = 8`)

File dự đoán [predictions.yaml](predictions.yaml) được lưu và commit trước khi chạy `python run.py s2 matrix`.

| Workload | Bản chất | Mode | Dự đoán | Đo được | Thời gian (s) | Giải thích sai lệch |
|---|---|---|---:|---:|---:|---|
| **W1** (tuyến đường Python) | CPU-bound (Python thuần) | `sequential` | 1.0 | 1.00× | 2.23 | Mốc chuẩn. |
| | | `threads` | 1.0 | 1.11× | 2.01 | Khớp dự đoán: GIL tuần tự hóa bytecode Python nên thêm 8 thread không tăng tốc đáng kể. |
| | | `processes` | 5.0 | **2.25×** | 0.99 | **Đoán cao hơn thực tế (5.0 vs 2.25×):** Trên Windows dùng `spawn`, mỗi lượt chạy trả chi phí khởi động 8 process mới và pickle/IPC nên phần tuần tự lớn hơn kỳ vọng. |
| | | `async` | 1.0 | 0.93× | 2.40 | Khớp dự đoán: CPU-bound chạy trên 1 event loop, thêm overhead coroutine nên hơi chậm hơn tuần tự. |
| **W2** (`sha256` 160 MB) | CPU-bound (thư viện C) | `sequential` | 1.0 | 1.00× | 1.65 | Mốc chuẩn. |
| | | `threads` | 5.0 | **5.18×** | 0.32 | Khớp rất sát: `hashlib.sha256` nhả GIL trong C và dùng chung bộ nhớ nên threads đạt hiệu quả cao nhất. |
| | | `processes` | 4.0 | **2.37×** | 0.69 | **Đoán cao hơn thực tế (4.0 vs 2.37×):** Ngoài chi phí `spawn`, việc truyền/nạp dữ liệu qua ranh giới process tốn băng thông bộ nhớ/IPC hơn nhiều so với threads dùng chung RAM. |
| | | `async` | 1.0 | 1.05× | 1.56 | Khớp dự đoán: tác vụ C đồng bộ không nhường event loop. |
| **W3** (server cục bộ 60 ms) | IO-bound | `sequential` | 1.0 | 1.00× | 7.18 | Mốc chuẩn. |
| | | `threads` | 7.5 | **8.81×** | 0.82 | Gần dự đoán: threads nhả GIL khi chờ socket IO, chạy song song gần tuyến tính với 8 worker. |
| | | `processes` | 5.0 | **6.27×** | 1.15 | Đạt tốt nhưng thấp hơn threads/async do chi phí tạo process `spawn`. |
| | | `async` | 7.8 | **8.46×** | 0.85 | Khớp sát: `asyncio.Semaphore(8)` giữ 8 kết nối IO đồng thời trên 1 thread với overhead cực nhỏ. |

---

## 2. Định luật Amdahl trên `w1` (`processes`, `n = 1, 2, 4, 8`)

Kết quả đo từ `python run.py s2 scale --w w1 --mode processes --ns 1,2,4,8`:
- `n = 1`: `S = 1.00×` (`2.79s`, efficiency `100%`)
- `n = 2`: `S = 2.18×` (`1.28s`, efficiency `109%`)
- `n = 4`: `S = 2.56×` (`1.09s`, efficiency `64%`)
- `n = 8`: `S = 2.65×` (`1.05s`, efficiency `33%`)

Áp dụng công thức Amdahl $S(n) = \frac{1}{s + (1 - s)/n}$ tại $n = 8$ với $S(8) = 2.65$:
$$s = \frac{1/2.65 - 1/8}{1 - 1/8} \approx 0.288 \text{ (~28.8\%)}$$

**Ý nghĩa:** Gần **29%** thời gian chạy là phần không song song hóa được (khởi tạo process `spawn` trên Windows, import module, pickle task và gom kết quả qua pipe). Vì vậy từ `n=4` lên `n=8`, speed-up gần như bão hòa (`2.56× → 2.65×`) và hiệu suất mỗi worker rơi từ 64% xuống 33%.

---

## 3. Chia dữ liệu (`shard.py`)

- **Hai lỗi ban đầu:** (1) `hash(key)` thay đổi ngẫu nhiên giữa các process Python (`PYTHONHASHSEED`) làm 6.000 kiện bị trùng 2.399 và mất 278; (2) chia theo mã kho `parcel_id.split("-")[0]` gây lệch tải `3.59×`.
- **Sau khi sửa** (dùng toàn bộ `parcel_id` + `zlib.crc32`): **6.000/6.000** kiện xử lý đúng 1 lần, **0 trùng, 0 mất**, `imbalance = 1.02×` (rank 0–3 lần lượt: 1535, 1474, 1464, 1527).

---

## 4. So sánh Autoscaler: `policy_cpu` vs `policy_queue`

Chạy trên cùng `seed = 1050`, `T_cold = 0.506 s` (từ `results/s1.json`):

| Policy | p95 wait (s) | Worker-seconds | Nhận xét |
|---|---:|---:|---|
| `policy_cpu` (HPA CPU 60%) | **147.0 s** | 231 | Worker IO-bound dù bận 100% cũng chỉ dùng **15% CPU** (< 60% target), nên `policy_cpu` giữ nguyên 1 worker suốt chu kỳ tải, hàng đợi dồn lên >1.200 tác vụ. |
| `policy_queue` (tự viết) | **1.0 s** | 445 | Phản ứng trực tiếp theo `waiting` và `running`, tính cả `starting` để không cấp dư và giữ cửa sổ ổn định `max(20s, cold_s)` khi scale-down. Đạt SLO < 2.0 s (`1.0 s`). |

Trên 6 seed công khai của `grade`, chi phí `policy_queue` đạt **0.61× – 0.94×** so với policy tham chiếu (tốt hơn ngưỡng ≤ 1.25×).
