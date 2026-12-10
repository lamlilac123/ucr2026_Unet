# UIT Car Racing 2026 - Lane Segmentation & Autonomous Control (Map 1)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-SMP-EE4C2C?logo=pytorch&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-Optimized-005CED?logo=onnx&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer_Vision-5C3EE8?logo=opencv&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)

Giải pháp xe tự hành cho vòng sơ loại (**Map 1**) cuộc thi **UIT Car Racing 2026**, sử dụng mô hình phân đoạn ngữ nghĩa **U-Net** (`segmentation-models-pytorch`) tối ưu hóa với **ONNX Runtime** để nhận diện làn đường thời gian thực và tính toán góc lái/tốc độ điều khiển xe trong môi trường giả lập Unity.

---

## Kiến trúc hệ thống

Hệ thống hoạt động theo cơ chế bất đồng bộ (Asynchronous / Multi-threading) nhằm tách biệt tác vụ suy luận AI nặng khỏi vòng lặp điều khiển, đảm bảo độ trễ thấp nhất và phản hồi mượt mà:

1. **AI Inference Thread** (`ucr_main.py` & `mobile_Unet_class.py`): Liên tục nhận khung hình từ simulator, tiền xử lý (cắt ROI, resize, chuẩn hóa), chạy suy luận qua mô hình ONNX U-Net, tính toán góc lái (`angle`) và tốc độ (`speed`), sau đó đẩy bộ kết quả mới nhất vào hàng đợi (`Queue`).
2. **Control Loop** (`ucr_main.py`): Vòng lặp điều khiển chính liên tục đọc giá trị `(speed, angle)` từ `Queue` để gửi lệnh điều khiển về Unity (`ucr_lib.so`), giữ xe chạy ổn định mà không bị nghẽn (blocking) trong thời gian chờ mô hình AI xử lý khung hình tiếp theo.

![ROI Visualization](roi_preview.png)
*(Minh họa vùng quan tâm ROI và kết quả phân đoạn làn đường khi chạy thực tế trên Unity Map 1)*

---

## Thông số kỹ thuật mô hình

| Thành phần | Chi tiết cấu hình |
| :--- | :--- |
| **Kiến trúc mạng** | U-Net (`segmentation_models_pytorch`) |
| **Backbone / Encoder** | Lightweight Encoder (tối ưu cho suy luận thời gian thực trên CPU/GPU) |
| **Định dạng triển khai** | ONNX (`.onnx`) chạy trên `ONNX Runtime` |
| **Đầu vào (Input)** | Ảnh RGB vùng quan tâm (ROI) đã được resize theo kích thước chuẩn của model |
| **Đầu ra (Output)** | Segmentation Mask làn đường → tính toán `(speed, angle)` |

---

## Cấu trúc thư mục

```text
ucr2026_Unet/
├── data_preparation/           # Thu thập và xử lý dữ liệu huấn luyện
│   ├── combine_all_frames.py   # Gộp ngẫu nhiên ảnh từ nhiều thư mục (có giới hạn số lượng tối đa)
│   └── record_frame.py         # Ghi lại từng frame khi lái tay & tiền xử lý trước khi lưu
├── kaggle_train/               # Script huấn luyện trên Kaggle và xuất mô hình sang định dạng ONNX
├── model_weights/              # Chứa trọng số mô hình U-Net đã huấn luyện (.pth và .onnx)
├── mobile_Unet_class.py        # Class khởi tạo model ONNX, tối ưu tốc độ infer và tính toán (speed, angle)
├── ucr_main.py                 # Chương trình chính: quản lý luồng infer AI, Queue và vòng lặp điều khiển
├── ucr_lib.so                  # Thư viện giao tiếp với môi trường giả lập Unity UCR 2026
├── roi_preview.png             # Ảnh minh họa trực quan vùng ROI và mask dự đoán trong Unity
├── Dockerfile                  # Cấu hình đóng gói môi trường chạy tự động cho hệ thống chấm thi
└── .dockerignore

```

---

## Hướng dẫn cài đặt & Chạy với Docker

### Yêu cầu hệ thống
* Đã cài đặt [Git](https://git-scm.com/) và [Docker](https://www.docker.com/).
* Môi trường giả lập **UIT Car Racing 2026 (Unity Simulator)** đang mở hoặc sẵn sàng kết nối.

### Các bước thực hiện

**1. Clone repository về máy và di chuyển vào thư mục dự án**
```bash
git clone https://github.com/lamlilac123/ucr2026_Unet.git
cd ucr2026_Unet
```

**2. Build Docker image**
```bash
docker build -t ucr2026-unet .
```

**3. Khởi chạy container**
Sử dụng cờ `--network host` (trên Linux/WSL2) để container giao tiếp trực tiếp với cổng kết nối của Unity Simulator trên máy host:
```bash
docker run --rm --network host ucr2026-unet
```
*(Lưu ý: Nếu chạy trên Windows/macOS không hỗ trợ `--network host`, hãy mở cổng tương ứng bằng cờ `-p <port>:<port>` theo cấu hình trong `ucr_main.py` hoặc kết nối qua `host.docker.internal`).*
