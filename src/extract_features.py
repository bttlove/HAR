# =============================================================
#  extract_features.py  –  Trích xuất MediaPipe landmarks từ video
# =============================================================
#
#  Cấu trúc thư mục đầu vào (data/raw/):
#    data/raw/
#      walking/   ← chứa file .avi/.mp4 (KTH dataset)
#      running/   ← chứa file .avi/.mp4 (KTH dataset)
#      standing/  ← chứa thư mục ảnh PNG (UR Fall adl-*) HOẶC file video
#      falling/   ← chứa thư mục ảnh PNG (UR Fall fall-*) HOẶC file video
#
#  Hỗ trợ 2 định dạng đầu vào:
#    1. File video  : .avi, .mp4, .mov, .mkv
#    2. Thư mục ảnh : chứa các frame .png/.jpg đánh số thứ tự
#                     (cấu trúc của UR Fall Detection Dataset)
#
#  Đầu ra (data/processed/):
#    X.npy  –  shape (N, SEQUENCE_LENGTH, FEATURE_DIM)
#    y.npy  –  shape (N,)  — nhãn số nguyên
#    classes.npy  –  danh sách tên class
# =============================================================

import os
import sys
import argparse
import numpy as np
import cv2
import mediapipe as mp
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import (
    DATA_RAW_DIR, DATA_PROC_DIR, CLASSES,
    NUM_LANDMARKS, FEATURES_PER_LM, FEATURE_DIM,
    SEQUENCE_LENGTH, STEP_SIZE
)

# ── Khởi tạo MediaPipe Pose ──────────────────────────────────
mp_pose = mp.solutions.pose


def extract_landmarks_from_frame(results) -> np.ndarray | None:
    """
    Trích xuất vector đặc trưng 132 chiều từ kết quả MediaPipe.
    Trả về None nếu không phát hiện được người.
    """
    if not results.pose_landmarks:
        return None

    landmarks = results.pose_landmarks.landmark
    frame_features = []
    for lm in landmarks:
        frame_features.extend([lm.x, lm.y, lm.z, lm.visibility])

    return np.array(frame_features, dtype=np.float32)  # (132,)


def frames_from_buffer(frame_buffer: list) -> list[np.ndarray]:
    """Tạo sequences bằng sliding window từ buffer frames."""
    sequences = []
    for start in range(0, len(frame_buffer) - SEQUENCE_LENGTH + 1, STEP_SIZE):
        seq = np.stack(frame_buffer[start: start + SEQUENCE_LENGTH])  # (30, 132)
        sequences.append(seq)
    return sequences


def process_video(video_path: str, pose) -> list[np.ndarray]:
    """
    Đọc file video (.avi/.mp4/...), chạy MediaPipe trên từng frame.
    Trả về danh sách các sequence (sliding window).
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  [WARNING] Không mở được: {video_path}")
        return []

    frame_buffer = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = pose.process(rgb)
        rgb.flags.writeable = True
        feats = extract_landmarks_from_frame(results)
        if feats is not None:
            frame_buffer.append(feats)

    cap.release()
    return frames_from_buffer(frame_buffer)


def process_image_folder(folder_path: str, pose) -> list[np.ndarray]:
    """
    Đọc thư mục chứa các frame ảnh PNG/JPG (cấu trúc UR Fall Detection Dataset).
    Ví dụ: fall-30-cam0-rgb/ chứa fall-30-cam0-rgb-001.png, 002.png, ...
    Trả về danh sách các sequence (sliding window).
    """
    # Lấy tất cả ảnh, sắp xếp theo thứ tự
    img_files = sorted([
        f for f in os.listdir(folder_path)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ])

    if not img_files:
        return []

    frame_buffer = []
    for img_name in img_files:
        img_path = os.path.join(folder_path, img_name)
        frame = cv2.imread(img_path)
        if frame is None:
            continue
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = pose.process(rgb)
        rgb.flags.writeable = True
        feats = extract_landmarks_from_frame(results)
        if feats is not None:
            frame_buffer.append(feats)

    return frames_from_buffer(frame_buffer)


def build_dataset(raw_dir: str = DATA_RAW_DIR,
                  proc_dir: str = DATA_PROC_DIR,
                  classes: list[str] = CLASSES) -> tuple:
    """
    Duyệt toàn bộ thư mục raw/, trích xuất features, trả về X, y.
    """
    os.makedirs(proc_dir, exist_ok=True)

    all_X, all_y = [], []

    with mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as pose:

        for label_idx, class_name in enumerate(classes):
            class_dir = os.path.join(raw_dir, class_name)
            if not os.path.isdir(class_dir):
                print(f"[SKIP] Thư mục không tồn tại: {class_dir}")
                continue

            # Lấy file video
            video_files = [
                f for f in os.listdir(class_dir)
                if f.lower().endswith((".avi", ".mp4", ".mov", ".mkv"))
            ]
            # Lấy thư mục con chứa frame ảnh (UR Fall style)
            image_folders = [
                f for f in os.listdir(class_dir)
                if os.path.isdir(os.path.join(class_dir, f))
            ]

            print(f"\n[{class_name.upper()}] {len(video_files)} video files, "
                  f"{len(image_folders)} image folders")

            for vf in tqdm(video_files, desc=f"  {class_name} (video)"):
                video_path = os.path.join(class_dir, vf)
                seqs = process_video(video_path, pose)
                for seq in seqs:
                    all_X.append(seq)
                    all_y.append(label_idx)

            for folder in tqdm(image_folders, desc=f"  {class_name} (frames)"):
                folder_path = os.path.join(class_dir, folder)
                seqs = process_image_folder(folder_path, pose)
                for seq in seqs:
                    all_X.append(seq)
                    all_y.append(label_idx)

    if not all_X:
        print("[ERROR] Không có dữ liệu nào được trích xuất!")
        return None, None

    X = np.stack(all_X)               # (N, 30, 132)
    y = np.array(all_y, dtype=np.int32)

    # Lưu file
    np.save(os.path.join(proc_dir, "X.npy"), X)
    np.save(os.path.join(proc_dir, "y.npy"), y)
    np.save(os.path.join(proc_dir, "classes.npy"), np.array(classes))

    print(f"\n[DONE] Đã lưu vào {proc_dir}")
    print(f"       X.shape = {X.shape}")
    print(f"       y.shape = {y.shape}")

    # Phân phối nhãn
    for idx, cls in enumerate(classes):
        count = np.sum(y == idx)
        print(f"       {cls:12s}: {count:5d} sequences")

    return X, y


# ── Augmentation đơn giản ────────────────────────────────────

def augment_sequence(seq: np.ndarray) -> list[np.ndarray]:
    """
    Tạo thêm mẫu bằng cách:
    1. Lật ngang (mirror) tọa độ x
    2. Thêm nhiễu Gaussian nhỏ
    """
    augmented = [seq]

    # Mirror: đảo x (chỉ tọa độ x, index 0, 4, 8, ... trong mỗi frame)
    mirrored = seq.copy()
    for lm_i in range(33):
        base = lm_i * 4
        mirrored[:, base] = 1.0 - mirrored[:, base]   # x = 1 - x
    augmented.append(mirrored)

    # Gaussian noise
    noisy = seq + np.random.normal(0, 0.005, seq.shape).astype(np.float32)
    noisy = np.clip(noisy, 0.0, 1.0)
    augmented.append(noisy)

    return augmented


def augment_dataset(X: np.ndarray, y: np.ndarray) -> tuple:
    """Áp dụng augmentation, trả về X_aug, y_aug đã bao gồm dữ liệu gốc."""
    aug_X, aug_y = [], []
    for seq, label in zip(X, y):
        for aug_seq in augment_sequence(seq):
            aug_X.append(aug_seq)
            aug_y.append(label)
    return np.stack(aug_X), np.array(aug_y, dtype=np.int32)


# ── Main ─────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Trích xuất MediaPipe landmarks từ video")
    parser.add_argument("--raw_dir",  default=DATA_RAW_DIR,  help="Thư mục chứa video gốc")
    parser.add_argument("--proc_dir", default=DATA_PROC_DIR, help="Thư mục lưu features .npy")
    parser.add_argument("--augment",  action="store_true",   help="Áp dụng data augmentation")
    args = parser.parse_args()

    X, y = build_dataset(args.raw_dir, args.proc_dir)

    if X is not None and args.augment:
        print("\n[AUG] Đang augment dữ liệu...")
        X_aug, y_aug = augment_dataset(X, y)
        np.save(os.path.join(args.proc_dir, "X_aug.npy"), X_aug)
        np.save(os.path.join(args.proc_dir, "y_aug.npy"), y_aug)
        print(f"[AUG] X_aug.shape = {X_aug.shape}")
