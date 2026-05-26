# =============================================================
#  config.py  –  Cấu hình toàn cục cho dự án HAR
# =============================================================

import os

# ── Thư mục ──────────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_RAW_DIR    = os.path.join(BASE_DIR, "data", "raw")        # video gốc KTH
DATA_PROC_DIR   = os.path.join(BASE_DIR, "data", "processed")  # features .npy
MODEL_DIR       = os.path.join(BASE_DIR, "models")             # lưu weights
ASSETS_DIR      = os.path.join(BASE_DIR, "assets")

# ── Nhãn hành vi ─────────────────────────────────────────────
# Tên thư mục con trong data/raw/ phải khớp với các nhãn này
CLASSES = ["walking", "running", "standing", "falling"]
NUM_CLASSES = len(CLASSES)

# ── MediaPipe ────────────────────────────────────────────────
NUM_LANDMARKS   = 33    # BlazePose trả về 33 điểm mốc
FEATURES_PER_LM = 4     # x, y, z, visibility
FEATURE_DIM     = NUM_LANDMARKS * FEATURES_PER_LM   # 132

# ── Sliding window ───────────────────────────────────────────
SEQUENCE_LENGTH = 30    # số frame mỗi chuỗi (≈1 giây @ 30 fps)
STEP_SIZE       = 10    # bước trượt khi tạo chuỗi từ video dài

# ── Huấn luyện ───────────────────────────────────────────────
BATCH_SIZE      = 32
EPOCHS          = 60
LEARNING_RATE   = 1e-3
VALIDATION_SPLIT = 0.15
TEST_SPLIT      = 0.15
RANDOM_SEED     = 42

# ── LSTM ─────────────────────────────────────────────────────
LSTM_UNITS_1    = 128
LSTM_UNITS_2    = 64
DROPOUT_RATE    = 0.3
DENSE_UNITS     = 64

# ── Inference (app) ──────────────────────────────────────────
CONFIDENCE_THRESHOLD = 0.60   # tin cậy tối thiểu để hiển thị nhãn
MODEL_PATH = os.path.join(MODEL_DIR, "lstm_har.h5")
