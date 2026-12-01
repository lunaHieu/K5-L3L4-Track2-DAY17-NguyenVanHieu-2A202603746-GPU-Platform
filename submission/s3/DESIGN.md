# Thiết kế scale 100×: LogiX-VN Parcel Image Classification

> Mọi con số dưới đây khớp với [design.yaml](design.yaml), [results/s1.json](../../results/s1.json) và [results/s2.json](../../results/s2.json).

## 1. Ứng dụng và tải
- **Ứng dụng:** Dịch vụ phân loại ảnh kiện hàng theo thời gian thực cho các trạm phân loại của **LogiX-VN**, sử dụng model ResNet-18 từ Phần ①.
- **Tải giả định (scale 100×):** Mở rộng từ 1 trạm/laptop (~100 kiện/giây) lên **100 trạm toàn quốc**:
  - `peak_rps` ($\lambda_{\text{peak}}$) = **10,000 req/s** (100 trạm × 100 kiện/s vào ca cao điểm buổi tối).
  - `peak_to_avg` = **4.0** (trung bình ngày ~2,500 req/s).
  - `slo_p95_ms` = **150 ms** (băng chuyền phân loại cần quyết định kịp trước khi kiện tới cửa chia).

## 2. Nút thắt nằm ở đâu, và biết bằng cách nào
- **Tầng `api-preprocess` (IO-bound):** Nhận ảnh HTTP, kiểm tra kích thước/định dạng và đẩy sang tầng GPU. Từ S2, công việc IO-bound có CPU tối đa ~15% dù đang nghẽn, nên `policy_cpu` để `p95 wait = 147.0 s`, trong khi `policy_queue` giảm xuống **`1.0 s`**.
- **Tầng `gpu-classifier` (GPU-bound):** Chạy suy luận ResNet-18 batch=128. Từ S1 trên RTX 2050, một replica đạt `X_gpu = 4586.95 img/s`, `p95 = 26.88 ms`, `T_cold = 0.506 s`.

## 3. Sizing (theo [design.yaml](design.yaml))
Công thức: $\text{replicas}_{\text{peak}} = \lceil \lambda \cdot \text{share} / (X \cdot \rho) \rceil$ với $\rho = 0.7$, và định luật Little $L = \lambda W$:

| Tầng | Loại | $\lambda$ (req/s) | $X$ (req/s) | $\rho$ | Replicas (min / peak) | $W$ (s) | $L = \lambda W$ | Cold start |
|---|---|---:|---:|---:|---|---:|---:|---:|
| `api-preprocess` | Deployment (IO) | 10,000 | 1,000 | 0.7 | **4 / 15** (`ceil(14.29)`) | 0.015 | **150** | 2.0 s |
| `gpu-classifier` | Deployment (GPU) | 10,000 | 4,586.95 | 0.7 | **2 / 4** (`ceil(3.11)`) | 0.027 | **270** | 0.51 s |

- **Headroom khi scale:** Với $T_{\text{cold}} \approx 0.51\text{ s}$ (riêng model) hoặc ~10–15 s nếu tính cả khởi tạo pod, hàng đợi cần hấp thụ $\lambda \cdot T_{\text{cold}} \approx 5,100$ ảnh (ở mức 0.51 s), được bù bằng `target_util = 0.7` (dư 30% công suất tức thời) và giữ `replicas_min = 2`.

## 4. Kiến trúc

```text
[100 trạm camera] ──HTTP──▶ [Ingress / LB]
                                │
                                ▼
                     [api-preprocess (Deployment, 4..15 pods)]
                        (scale theo concurrency; kiểm tra ảnh)
                                │  gRPC / Queue (parcel_queue_depth)
                                ▼
                     [gpu-classifier (Deployment, 2..4 pods, 1 GPU/pod)]
                        (HPA v2 scale theo parcel_queue_depth, KHÔNG dùng CPU)
```

- **Tín hiệu scale:** `api-preprocess` scale theo `concurrency`; `gpu-classifier` scale theo `parcel_queue_depth` (metric hàng đợi). **Không** dùng CPU HPA vì kết quả S2 chứng minh worker IO/GPU không làm CPU đạt ngưỡng 60%, khiến HPA CPU không phản ứng (`p95 wait 147.0 s`).

## 5. GPU: loại nào, bao nhiêu, chia sẻ thế nào
- **Loại & số lượng:** 2 đến 4 GPU lớp **RTX 2050 / T4** (`1` GPU/replica).
- **Chế độ chia sẻ:** **`dedicated`** (mỗi pod giữ 1 GPU riêng) để đảm bảo `p95 = 26.88 ms` ổn định khi chạy batch=128, tránh nhiễu latency từ time-slicing.
- **Multi-team / Quota:** Nếu dùng chung cluster với các đội khác, áp dụng **Kueue** với `ClusterQueue` tách quota riêng cho `serving-prod` (ưu tiên cao, không bị preempt bởi job train batch).

## 6. Manifest ([submission/s3/manifests/](manifests/))
1. [01-deployment.yaml](manifests/01-deployment.yaml): Deployment `gpu-classifier` khai báo `nvidia.com/gpu: 1` (số nguyên), `readinessProbe` gọi `/readyz` chỉ trả 200 khi model đã load xong vào VRAM.
2. [02-service.yaml](manifests/02-service.yaml): Service `ClusterIP` cổng 8080 định tuyến tới các pod đã Ready.
3. [03-hpa.yaml](manifests/03-hpa.yaml): `HorizontalPodAutoscaler` v2 (`minReplicas: 2`, `maxReplicas: 4`) scale theo external metric `parcel_queue_depth` với `stabilizationWindowSeconds: 30`.

## 7. Khi nó hỏng (Failure Modes)
1. **Burst camera > 3× peak làm tràn hàng đợi, vượt SLO 150 ms:**
   - *Phát hiện:* `parcel_queue_depth > 500` hoặc `p95_wait_s > 0.1 s` trong 15 s.
   - *Phản ứng:* HPA scale `gpu-classifier` lên mức max và tạm drop/delay các request quét lại (low-priority).
2. **Ảnh camera lỗi hoặc quá khổ (> 5 MB) gây OOM trên GPU pod:**
   - *Phát hiện:* `http_4xx_5xx_rate > 1%` hoặc sự kiện `OOMKilled`.
   - *Phản ứng:* `api-preprocess` chặn ảnh quá khổ/lỗi trước khi gửi vào GPU, đẩy vào Dead-Letter Queue (DLQ).
3. **GPU quá nhiệt (thermal throttling) hoặc lỗi CUDA Xid làm throughput giảm dưới 3,000 img/s:**
   - *Phát hiện:* `gpu_classifier_img_s < 3000` hoặc `/readyz` fail.
   - *Phản ứng:* Drain/cordon node lỗi, Service tự ngắt pod khỏi endpoint và dồn tải sang các replica khỏe.

## 8. Chi phí và phương án rẻ hơn
- **Đơn giá tham chiếu:** `$0.35 / GPU-giờ` (lớp T4/RTX).
- **GPU-giờ/ngày:** Mức tối thiểu `2 × 24 = 48 GPU-h/ngày`; mức có cao điểm (4h peak × 4 GPU + 20h thấp điểm × 2 GPU) = **`56 GPU-h/ngày`**.
- **Chi phí / 1,000 request:** Với trung bình `2,500 req/s` (`216,000` nghìn req/ngày) và `$19.60/ngày` → **`$0.00009 / 1,000 requests`**.
- **Phương án rẻ hơn:** Dùng **GPU Spot/Preemptible** hoặc **Time-slicing (2 pod/GPU)** cho tầng thấp điểm để giảm ~50% chi phí GPU giờ thường; **cái giá phải trả** là tăng rủi ro bị thu hồi node (phải trả cold start lại) và biến động `p95` latency khi 2 pod tranh chấp GPU.
