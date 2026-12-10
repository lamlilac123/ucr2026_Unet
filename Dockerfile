# 1. Thay bằng tên image bạn vừa lấy ở Bước 1
FROM ahatuna/ucr2026:nvi

# 2. Tạo thư mục làm việc bên trong container
WORKDIR /workspace

# 3. Cài đặt thư viện onnx
RUN pip install onnxruntime

# 4. Copy toàn bộ code từ thư mục hiện tại vào container
COPY . /workspace

