# Stack GPU · S1

> Lưu ý: Kiểm tra lại nội dung và tự nắm vững từng tầng để trả lời vấn đáp 2 phút.

## 1. Chuỗi từ phần cứng đến framework (máy local)

```text
Hardware:           NVIDIA GeForce RTX 2050 (4096 MiB VRAM, Compute Capability 8.6 / sm_86 - Ampere)
  ↓
OS / Kernel Driver: Windows 10 · NVIDIA Driver 546.80 (hỗ trợ tối đa CUDA 12.3)
  ↓
CUDA Runtime:       CUDA 12.1 (đóng gói trong wheel PyTorch cu121)
  ↓
GPU Libraries:      cuDNN 9.1.0 (cudnn 90100)
  ↓
Framework:          PyTorch 2.5.1+cu121 (Python 3.11.9)
  ↓
Application:        lab/s1/pipeline.py (ResNet-18 trên 10k ảnh 64×64)
```

## 2. Verification Ladder (cài đặt GPU local)

1. `nvidia-smi` / Driver `546.80` nhận diện phần cứng `NVIDIA GeForce RTX 2050` (4096 MiB).
2. Cài PyTorch wheel `2.5.1+cu121` khớp với mức CUDA mà driver 546.80 hỗ trợ.
3. Chạy `python run.py check env` → `torch.cuda.is_available() == True`, nhận thiết bị `NVIDIA GeForce RTX 2050`, `capability [8, 6]`, lưu bằng chứng tại `results/env.json`.

## 3. Trả lời hai câu hỏi về tương thích tầng

### Câu 1: Một wheel PyTorch build cho CUDA mới hơn mức driver hỗ trợ sẽ báo lỗi gì, và lỗi đó nằm ở tầng nào?
- **Thông báo lỗi thường gặp:** `RuntimeError: The NVIDIA driver on your system is too old (found version ...). Please update your GPU driver...` hoặc `CUDA driver version is insufficient for CUDA runtime version` (mã lỗi CUDA `cudaErrorInsufficientDriver` / error 35).
- **Tầng xảy ra lỗi:** Nằm ở **ranh giới giữa CUDA Runtime (user-space trong wheel PyTorch) và NVIDIA Kernel Driver (tầng hệ điều hành)**. CUDA Runtime yêu cầu Driver API tối thiểu tương ứng; khi driver cũ hơn, lời gọi khởi tạo CUDA (`cuInit` / `cudaGetDeviceCount`) thất bại ngay ở tầng Driver–Runtime trước khi kernel GPU được chạy.

### Câu 2: Một image chỉ build cho `sm_90` chạy trên GPU của bạn sẽ ra sao?
- **GPU hiện tại:** RTX 2050 có kiến trúc **Ampere (`sm_86`)**, thấp hơn `sm_90` (Hopper, ví dụ H100).
- **Điều gì xảy ra:** Binary SASS biên dịch riêng cho `sm_90` **không tương thích** với `sm_86` (CUDA chỉ tương thích tiến từ PTX nếu có PTX phù hợp, còn SASS của kiến trúc cao hơn không chạy được trên SM thấp hơn). Khi chạy kernel trên RTX 2050 sẽ báo lỗi:
  `RuntimeError: CUDA error: no kernel image is available for execution on the device` (hoặc cảnh báo PyTorch ngay lúc khởi tạo rằng GPU có compute capability `8.6` không nằm trong danh sách kiến trúc mà bản build hỗ trợ).
