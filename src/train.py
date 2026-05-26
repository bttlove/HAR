# =============================================================
#  train.py  –  Huấn luyện mô hình LSTM cho HAR
# =============================================================
#
#  Chạy:
#    python src/train.py
#    python src/train.py --augment          # dùng data đã augment
#    python src/train.py --epochs 80
# =============================================================

import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import (
    DATA_PROC_DIR, MODEL_DIR, ASSETS_DIR, CLASSES,
    BATCH_SIZE, EPOCHS, VALIDATION_SPLIT, TEST_SPLIT,
    RANDOM_SEED, MODEL_PATH
)
from src.model import build_lstm_model, get_callbacks


# ── Load dữ liệu ─────────────────────────────────────────────

def load_data(use_augment: bool = False):
    prefix = "aug" if use_augment else ""
    X_file = os.path.join(DATA_PROC_DIR, f"X{'_aug' if use_augment else ''}.npy")
    y_file = os.path.join(DATA_PROC_DIR, f"y{'_aug' if use_augment else ''}.npy")

    if not os.path.exists(X_file):
        raise FileNotFoundError(
            f"Không tìm thấy {X_file}.\n"
            "Hãy chạy: python src/extract_features.py trước."
        )

    X = np.load(X_file)
    y = np.load(y_file)
    print(f"[DATA] X.shape={X.shape}  y.shape={y.shape}")
    return X, y


# ── Vẽ biểu đồ training history ──────────────────────────────

def plot_history(history, save_dir: str = ASSETS_DIR):
    os.makedirs(save_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy
    axes[0].plot(history.history["accuracy"],     label="Train Acc",  linewidth=2)
    axes[0].plot(history.history["val_accuracy"], label="Val Acc",    linewidth=2, linestyle="--")
    axes[0].set_title("Accuracy theo epoch", fontsize=13)
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Accuracy")
    axes[0].legend(); axes[0].grid(True, alpha=0.3)

    # Loss
    axes[1].plot(history.history["loss"],     label="Train Loss", linewidth=2)
    axes[1].plot(history.history["val_loss"], label="Val Loss",   linewidth=2, linestyle="--")
    axes[1].set_title("Loss theo epoch", fontsize=13)
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Loss")
    axes[1].legend(); axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(save_dir, "training_history.png")
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[PLOT] Đã lưu: {save_path}")


# ── Vẽ confusion matrix ───────────────────────────────────────

def plot_confusion_matrix(y_true, y_pred, classes, save_dir: str = ASSETS_DIR):
    os.makedirs(save_dir, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm_norm, annot=True, fmt=".2f", cmap="Blues",
        xticklabels=classes, yticklabels=classes, ax=ax,
        linewidths=0.5
    )
    ax.set_title("Confusion Matrix (normalized)", fontsize=13)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    plt.tight_layout()
    save_path = os.path.join(save_dir, "confusion_matrix.png")
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[PLOT] Đã lưu: {save_path}")


# ── Main ─────────────────────────────────────────────────────

def main(args):
    np.random.seed(RANDOM_SEED)

    # 1. Load dữ liệu
    X, y = load_data(use_augment=args.augment)

    # 2. Chia tập train / val / test
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=TEST_SPLIT, random_state=RANDOM_SEED, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val,
        test_size=VALIDATION_SPLIT / (1 - TEST_SPLIT),
        random_state=RANDOM_SEED, stratify=y_train_val
    )

    print(f"[SPLIT] Train={len(X_train)}  Val={len(X_val)}  Test={len(X_test)}")

    # 3. Xây dựng model
    model = build_lstm_model(summary=True)

    # 4. Huấn luyện
    os.makedirs(MODEL_DIR, exist_ok=True)
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=BATCH_SIZE,
        callbacks=get_callbacks(MODEL_PATH),
        verbose=1,
    )

    # 5. Đánh giá trên tập test
    print("\n[EVAL] Đánh giá trên tập test...")
    model.load_weights(MODEL_PATH)     # load weights tốt nhất
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"       Test Loss     : {test_loss:.4f}")
    print(f"       Test Accuracy : {test_acc:.4f}  ({test_acc*100:.2f}%)")

    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    print("\n[REPORT] Classification Report:")
    print(classification_report(y_test, y_pred, target_names=CLASSES))

    # 6. Vẽ biểu đồ
    plot_history(history)
    plot_confusion_matrix(y_test, y_pred, CLASSES)

    print(f"\n[DONE] Model đã lưu tại: {MODEL_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Huấn luyện LSTM cho HAR")
    parser.add_argument("--augment", action="store_true", help="Dùng dữ liệu đã augment")
    parser.add_argument("--epochs",  type=int, default=EPOCHS, help="Số epoch")
    args = parser.parse_args()
    main(args)
