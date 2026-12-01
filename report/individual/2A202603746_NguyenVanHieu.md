# Báo cáo cá nhân · Lab 17

## 1. Thông tin học viên

- **Họ và tên:** Nguyễn Văn Hiếu
- **MSSV:** `2A202603746`
- **Lớp:** K5 · L3/L4 · Track 2
- **Link repo bài nộp:** `K5-L3L4-Track2-DAY17-NguyenVanHieu-2A202603746-GPU-Platform`
- **Ngày học Day17 theo lịch lớp:** 01/12/2026
- **Môi trường S1 và laptop S2:** Windows 10, Python 3.11.9, PyTorch `2.5.1+cu121`, CUDA 12.1, cuDNN 90100, NVIDIA Driver `546.80`, GPU **NVIDIA GeForce RTX 2050 (4096 MiB, `sm_86`)**.
- **Nguồn S1:** Số đo trực tiếp trên GPU local **NVIDIA GeForce RTX 2050** (`results/env.json`, `results/s1.json` với `valid: true`).

## 2. Tóm tắt cách làm

Bài lab đi qua 3 phần liên kết số liệu từ dưới lên trên:
1. **S1 (Một GPU):** Đo và profile baseline trước, phát hiện nút thắt ở batch nhỏ (`16`), tiền xử lý ảnh bằng PIL trên CPU và tính toán `fp32`. Thực hiện 5 lượt tối ưu (giữ lại cả lượt làm chậm để phân tích nguyên nhân) và export `results/s1.json`.
2. **S2 (Cụm worker trên laptop):** Khai báo và commit dự đoán trước khi chạy `matrix`, sửa lỗi `spawn` và pickle `lambda`, hoàn thiện `run_async`, đo đường cong Amdahl trên `w1`, sửa 2 lỗi `shard.py` và viết `policy_queue` dựa trên hàng đợi.
3. **S3 (Thiết kế scale 100×):** Dùng `X_gpu`, `T_cold` từ S1 và bằng chứng `policy_queue` vs `policy_cpu` từ S2 để thiết kế hệ thống phân loại ảnh kiện hàng LogiX-VN ở mức `10,000 req/s`.

Cả 5 checkpoint (CP1–CP5) đều đã hoàn thành và kiểm tra qua `run.py status`, `run.py s3 check`, `run.py grade`.

## 3. Kết quả và bằng chứng

### S1 — GPU
- Stack & câu hỏi tương thích: [STACK.md](../../submission/s1/STACK.md)
- Nhật ký tối ưu (nút thắt → thay đổi → số đo → giải thích): [OPTIMISE.md](../../submission/s1/OPTIMISE.md)
- Kết quả export: [s1.json](../../results/s1.json) (từ tag `contig_nchw`: Train `1272 img/s`, Infer `4586.95 img/s`, `p95 = 26.88 ms`, `T_cold = 0.506 s`, `agreement = 0.994`).
- Các file raw: `results/env.json`, `results/s1/bench_baseline.json`, `bench_batch128.json`, `bench_gpu_prep.json`, `bench_amp.json`, `bench_pin_mem.json`, `bench_contig_nchw.json`, `profile_baseline_summary.json`.

### S2 — Cụm worker
- Dự đoán ban đầu (commit trước matrix): [predictions.yaml](../../submission/s2/predictions.yaml)
- Phân tích matrix, Amdahl, shard và policy: [FINDINGS.md](../../submission/s2/FINDINGS.md)
- Kết quả export: [s2.json](../../results/s2.json) (cùng `matrix.json`, `scale_w1_processes.json`, `shard.json`, `autoscale_cpu_sim.json`, `autoscale_queue_sim.json`).

### S3 — Thiết kế scale
- File cấu hình máy kiểm: [design.yaml](../../submission/s3/design.yaml)
- Tài liệu trả lời 8 câu hỏi: [DESIGN.md](../../submission/s3/DESIGN.md)
- Manifest Kubernetes (3 file): [01-deployment.yaml](../../submission/s3/manifests/01-deployment.yaml), [02-service.yaml](../../submission/s3/manifests/02-service.yaml), [03-hpa.yaml](../../submission/s3/manifests/03-hpa.yaml).

## 4. Quyết định kỹ thuật

- **Chọn tag `contig_nchw` thay vì `pin_mem` để export S1:** Dù `pin_mem` đạt infer cao nhất (`13,423 img/s`), pha train lại chậm (`580 img/s`) do tensor `uint8` sau `permute` bị non-contiguous. `contig_nchw` đưa mảng về NCHW contiguous từ đầu, giúp **cả train (1.84×) lẫn infer (2.27×)** đều đạt tốc độ cao và vượt ngưỡng kiểm tra.
- **Con số bảo vệ khi vấn đáp:** `X_gpu = 4586.95 img/s` (đơn vị: ảnh/giây), đo trực tiếp trên RTX 2050 ở lượt `bench --tag contig_nchw` với `INFER_BATCH = 128`. Khi giảm `BATCH_SIZE` xuống 16, throughput giảm xuống ~`2019 img/s` nhưng `p95` latency giảm từ `26.88 ms` xuống `5.39 ms`.

## 5. Khó khăn và cách xử lý

- Khi chuyển tiền xử lý ảnh từ CPU PIL sang GPU (`gpu_prep`), tốc độ inference tăng vọt (`7196 img/s`) nhưng tốc độ train lại giảm từ `1526 img/s` xuống `507 img/s`. Bằng cách kiểm tra lại layout bộ nhớ của `x.permute(0, 3, 1, 2)` và chuyển sang `np.ascontiguousarray` trong `ParcelImages.__init__`, tốc độ train đã phục hồi lên `1272 img/s`.
- Trên Windows với `spawn`, `run_processes` gặp lỗi pickle `lambda` và `demo_spawn.py` cần `if __name__ == "__main__":` để tránh import đệ quy.

## 6. Tự đánh giá

- **Đối chiếu CP1–CP5 và Rubric:**
  - `python run.py status`: **14/14**.
  - `python run.py s3 check`: **19/19 checks pass**.
  - `python run.py grade`: **67/67 điểm script ước tính** (phần 33 điểm còn lại do TA chấm nội dung và vấn đáp 2 phút; ngưỡng GPU hiện ở trạng thái provisional chưa hiệu chuẩn chính thức).
- **Sử dụng AI:** Có sử dụng trợ lý AI để hướng dẫn từng bước lệnh chạy, gợi ý sửa lỗi code (`pipeline.py`, `executors.py`, `demo_spawn.py`, `shard.py`, `policy_queue`), tạo cấu trúc YAML/manifest và tổng hợp nháp tài liệu từ số đo thực tế; toàn bộ số đo đều do tự chạy trên máy local và đã kiểm chứng lại bằng `run.py`.

## 7. Tài liệu tham khảo

- Tài liệu đề bài trong repo: `README.md`, `docs/setup.md`, `docs/s1-gpu.md`, `docs/s2-cluster.md`, `docs/s3-design.md`.
- PyTorch Documentation: `torch.autocast`, `torch.amp.GradScaler`, `torch.nn.functional.interpolate`.
- Python Standard Library Documentation: `concurrent.futures.ProcessPoolExecutor`, `asyncio.Semaphore`, `zlib.crc32`.
