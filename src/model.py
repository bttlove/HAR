# =============================================================
#  model.py  –  Kiến trúc LSTM 2 lớp cho Human Activity Recognition
# =============================================================

import os
import sys
import tensorflow as tf
try:
    from tensorflow import keras
    from tensorflow.keras import layers, models, optimizers, callbacks
except ImportError:
    import keras
    from keras import layers, models, optimizers, callbacks

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import (
    SEQUENCE_LENGTH, FEATURE_DIM, NUM_CLASSES,
    LSTM_UNITS_1, LSTM_UNITS_2, DROPOUT_RATE,
    DENSE_UNITS, LEARNING_RATE, MODEL_DIR
)


def build_lstm_model(summary: bool = True):
    """
    Xây dựng mô hình LSTM 2 lớp theo kiến trúc mô tả trong báo cáo.

    Input shape : (SEQUENCE_LENGTH, FEATURE_DIM) = (30, 132)
    Output shape: (NUM_CLASSES,)  — softmax probabilities
    """
    model = models.Sequential(name="HAR_LSTM")

    # ── Lớp 1: LSTM với return_sequences=True (đưa toàn bộ chuỗi sang lớp 2) ──
    model.add(layers.Input(shape=(SEQUENCE_LENGTH, FEATURE_DIM)))
    model.add(layers.LSTM(LSTM_UNITS_1, return_sequences=True, name="lstm_1"))
    model.add(layers.Dropout(DROPOUT_RATE, name="dropout_1"))

    # ── Lớp 2: LSTM chỉ trả về hidden state cuối cùng ──────────────────────────
    model.add(layers.LSTM(LSTM_UNITS_2, return_sequences=False, name="lstm_2"))
    model.add(layers.Dropout(DROPOUT_RATE, name="dropout_2"))

    # ── Fully-connected + output ────────────────────────────────────────────────
    model.add(layers.Dense(DENSE_UNITS, activation="relu", name="dense_1"))
    model.add(layers.BatchNormalization(name="bn_1"))
    model.add(layers.Dense(NUM_CLASSES, activation="softmax", name="output"))

    # ── Compile ─────────────────────────────────────────────────────────────────
    model.compile(
        optimizer=optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    if summary:
        model.summary()

    return model


def get_callbacks(checkpoint_path: str = None) -> list:
    """
    Trả về danh sách callbacks dùng khi huấn luyện:
      - ModelCheckpoint : lưu model tốt nhất theo val_accuracy
      - EarlyStopping   : dừng sớm nếu val_accuracy không cải thiện 10 epoch
      - ReduceLROnPlateau: giảm learning rate khi plateau
    """
    os.makedirs(MODEL_DIR, exist_ok=True)
    if checkpoint_path is None:
        checkpoint_path = os.path.join(MODEL_DIR, "lstm_har.h5")

    cb_list = [
        callbacks.ModelCheckpoint(
            filepath=checkpoint_path,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=10,
            restore_best_weights=True,
            verbose=1,
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1,
        ),
    ]
    return cb_list


if __name__ == "__main__":
    m = build_lstm_model(summary=True)
    print(f"\nTotal params: {m.count_params():,}")
