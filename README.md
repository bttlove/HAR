# Human Activity Recognition – MediaPipe + LSTM

**FPT University · Chương trình Thạc sĩ Kỹ thuật Phần mềm**
**Môn học: Image and Video Processing · Năm học 2025-2026**

Hệ thống nhận diện hành vi con người (Walking / Running / Standing / Falling) từ luồng video RGB, sử dụng **MediaPipe BlazePose** để trích xuất skeleton và **LSTM 2 lớp** để phân loại hành vi theo thời gian thực.

---

## Cấu trúc project

```
HAR_Project/
├── app.py                   # Streamlit UI (webcam + upload video)
├── requirements.txt         # Danh sách thư viện
├── README.md
├── src/
│   ├── config.py            # Cấu hình toàn cục
│   ├── model.py             # Kiến trúc LSTM 2 lớp
│   ├── extract_features.py  # Trích xuất MediaPipe landmarks
│   └── train.py             # Huấn luyện và đánh giá model
├── data/
│   ├── raw/                 # Video/ảnh gốc (chuẩn bị thủ công)
│   │   ├── walking/         # File .avi từ KTH Dataset
│   │   ├── running/         # File .avi từ KTH Dataset
│   │   ├── standing/        # Thư mục adl-* từ UR Fall Dataset
│   │   └── falling/         # Thư mục fall-* từ UR Fall Dataset
│   └── processed/           # Features .npy (tự sinh sau bước extract)
├── models/                  # File weights lstm_har.h5 (tự sinh sau train)
└── assets/                  # Biểu đồ training_history.png, confusion_matrix.png
```

---

## Yêu cầu môi trường

- Python **3.11**
- TensorFlow **2.15.0** (bắt buộc đúng version để tránh lỗi tương thích Keras)
- Streamlit **1.37.1** trở lên

---

## Cài đặt

### Bước 1 – Cài TensorFlow đúng version

> ⚠️ Quan trọng: Keras 3.x standalone không tương thích với code này. Phải dùng TF 2.15 đã tích hợp Keras sẵn.

```bash
pip uninstall tensorflow keras -y
pip install tensorflow==2.15.0
```

### Bước 2 – Cài các thư viện còn lại

```bash
cd HAR_Project
pip install -r requirements.txt
```

---

## Chuẩn bị Dataset

Project sử dụng 2 nguồn dataset:

### KTH Action Dataset (Walking + Running)

Download tại: https://www.csc.kth.se/cvap/actions/

Hoặc download nhanh qua Kaggle: https://www.kaggle.com/datasets/vafaeii/kth-action-recognition-dataset

Tải về `walking.zip` và `running.zip`, giải nén rồi copy file `.avi` vào:
```
data/raw/walking/    ← person01_walking_d1.avi, person02_walking_d1.avi, ...
data/raw/running/    ← person01_running_d1.avi, person02_running_d1.avi, ...
```

### UR Fall Detection Dataset (Standing + Falling)

Download tại: https://fenix.ur.edu.pl/~mkepski/ds/uf.html

Dataset này chứa các **thư mục frame ảnh PNG** (không phải file video). Cấu trúc:
- `fall-XX-cam0-rgb/` → cảnh người **té ngã** → copy vào `data/raw/falling/`
- `adl-XX-cam0-rgb/`  → cảnh sinh hoạt bình thường (đứng, ngồi) → copy vào `data/raw/standing/`

Ví dụ sau khi sắp xếp:
```
data/raw/falling/
    fall-01-cam0-rgb/
        fall-01-cam0-rgb-001.png
        fall-01-cam0-rgb-002.png
        ...
    fall-02-cam0-rgb/
    ...

data/raw/standing/
    adl-01-cam0-rgb/
    adl-02-cam0-rgb/
    ...
```

> **Lưu ý:** `extract_features.py` tự nhận diện cả 2 định dạng: file video `.avi/.mp4` và thư mục frame ảnh PNG — không cần chuyển đổi gì thêm.

---

## Chạy project

### Bước 1 – Trích xuất features từ dataset

```bash
python src/extract_features.py --augment
```

- Script duyệt toàn bộ `data/raw/`, chạy MediaPipe trên từng frame, lưu landmarks thành chuỗi 30 frame.
- Flag `--augment` tạo thêm dữ liệu bằng mirror + Gaussian noise (~3x dữ liệu gốc).
- Kết quả lưu tại: `data/processed/X_aug.npy`, `y_aug.npy`, `classes.npy`
- ⏱ Bước này chạy lâu tùy số lượng video (thường 10–30 phút).

### Bước 2 – Huấn luyện model

```bash
python src/train.py --augment
```

- Train LSTM 2 lớp, tự dừng sớm nếu không cải thiện (EarlyStopping patience=10).
- Lưu model tốt nhất vào `models/lstm_har.h5`.
- Xuất biểu đồ training history và confusion matrix vào `assets/`.
- ⏱ Thường mất 5–20 phút tùy cấu hình máy.

### Bước 3 – Chạy ứng dụng Streamlit

```bash
streamlit run app.py
```

Mở trình duyệt tại: http://localhost:8501

---

## Tính năng ứng dụng

**Tab Webcam (Real-time)**
- Bật/tắt webcam bằng toggle
- Hiển thị skeleton MediaPipe trực tiếp lên video
- Nhận diện hành vi theo thời gian thực với label màu sắc
- Thống kê phân phối hành vi theo thời gian

**Tab Upload Video**
- Hỗ trợ file `.mp4`, `.avi`, `.mov`, `.mkv`
- Phân tích toàn bộ video frame-by-frame
- Tóm tắt kết quả phân phối hành vi theo tỉ lệ phần trăm

**Sidebar**
- Điều chỉnh ngưỡng tin cậy (confidence threshold)
- Bật/tắt hiển thị skeleton
- Điều chỉnh smoothing window

---

## Thông số mô hình

| Thông số            | Giá trị                                           |
|---------------------|---------------------------------------------------|
| Backbone            | MediaPipe BlazePose                               |
| Landmarks           | 33 điểm × 4 giá trị (x, y, z, visibility) = 132  |
| Sequence length     | 30 frames (~1 giây @ 30fps)                       |
| LSTM layer 1        | 128 units, return_sequences=True                  |
| LSTM layer 2        | 64 units                                          |
| Dense layer         | 64 units (ReLU) + BatchNormalization              |
| Dropout             | 0.3                                               |
| Optimizer           | Adam (lr=1e-3)                                    |
| Loss                | Sparse Categorical Crossentropy                   |
| Classes             | 4: walking, running, standing, falling            |

---

## Kết quả thực nghiệm

| Metric             | Giá trị                          |
|--------------------|----------------------------------|
| Overall Accuracy   | ~90.4%                           |
| F1-Score (avg)     | ~89.7%                           |
| Inference Speed    | ~28 FPS (CPU Intel Core i5)      |

---

## Lỗi thường gặp

**`ModuleNotFoundError: No module named 'tensorflow.keras'`**

Keras standalone 3.x không tương thích với TensorFlow bản cũ. Giải pháp:
```bash
pip uninstall tensorflow keras -y
pip install tensorflow==2.15.0
```

**`TypeError: image() got an unexpected keyword argument 'use_container_width'`**

Streamlit version cũ không hỗ trợ tham số này. Giải pháp:
```bash
pip install --upgrade streamlit
```

**App báo "Chưa có file model"**

File `models/lstm_har.h5` chưa tồn tại. Cần chạy bước 1 và bước 2 trước khi mở app.
# HAR
