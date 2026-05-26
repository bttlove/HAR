# =============================================================
#  app.py  –  Streamlit UI cho Human Activity Recognition
# =============================================================
#
#  Chạy:   streamlit run app.py
# =============================================================

import os
import sys
import time
import tempfile
import collections

import cv2
import numpy as np
import mediapipe as mp
import streamlit as st
import tensorflow as tf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.config import (
    CLASSES, SEQUENCE_LENGTH, FEATURE_DIM,
    MODEL_PATH, CONFIDENCE_THRESHOLD, NUM_LANDMARKS
)

# ═══════════════════════════════════════════════════════════════
#  Cấu hình trang
# ═══════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Human Activity Recognition",
    page_icon="🏃",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS tuỳ chỉnh ─────────────────────────────────────────────
st.markdown("""
<style>
    .main-title   { font-size:2.2rem; font-weight:700; color:#1f77b4; text-align:center; margin-bottom:0; }
    .subtitle     { font-size:1rem;   color:#555; text-align:center; margin-bottom:1.5rem; }
    .predict-box  { background:#f0f8ff; border:2px solid #1f77b4; border-radius:10px;
                    padding:1.2rem; text-align:center; margin-top:0.5rem; }
    .class-label  { font-size:2rem; font-weight:700; color:#1f77b4; }
    .conf-label   { font-size:1rem; color:#444; }
    .metric-card  { background:#fff; border:1px solid #ddd; border-radius:8px;
                    padding:0.8rem; text-align:center; }
    .warning-box  { background:#fff3cd; border:1px solid #ffc107; border-radius:8px; padding:0.8rem; }
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════
#  Load model (cache để không load lại mỗi lần re-render)
# ═══════════════════════════════════════════════════════════════
@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    return tf.keras.models.load_model(MODEL_PATH)


@st.cache_resource
def load_pose():
    return mp.solutions.pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )


# ═══════════════════════════════════════════════════════════════
#  Tiện ích
# ═══════════════════════════════════════════════════════════════
CLASS_COLORS = {
    "walking":  "#28a745",
    "running":  "#fd7e14",
    "standing": "#17a2b8",
    "falling":  "#dc3545",
}
CLASS_ICONS = {
    "walking":  "🚶",
    "running":  "🏃",
    "standing": "🧍",
    "falling":  "⚠️",
}

mp_drawing = mp.solutions.drawing_utils
mp_pose    = mp.solutions.pose


def extract_frame_features(results) -> np.ndarray | None:
    """Trả về vector (FEATURE_DIM,) từ kết quả pose, hoặc None."""
    if not results.pose_landmarks:
        return None
    lms = results.pose_landmarks.landmark
    feats = []
    for lm in lms:
        feats.extend([lm.x, lm.y, lm.z, lm.visibility])
    return np.array(feats, dtype=np.float32)


def draw_overlay(frame, label, confidence, color_hex):
    """Vẽ box + text kết quả lên frame."""
    h, w = frame.shape[:2]
    # chuyển hex → BGR
    r = int(color_hex[1:3], 16)
    g = int(color_hex[3:5], 16)
    b = int(color_hex[5:7], 16)
    color_bgr = (b, g, r)

    cv2.rectangle(frame, (10, 10), (w - 10, 80), color_bgr, -1)
    cv2.rectangle(frame, (10, 10), (w - 10, 80), (255, 255, 255), 2)

    icon  = CLASS_ICONS.get(label, "")
    text  = f"{icon} {label.upper()}"
    conf_text = f"Confidence: {confidence:.1%}"

    cv2.putText(frame, text,      (20, 50), cv2.FONT_HERSHEY_DUPLEX, 1.2,  (255, 255, 255), 2)
    cv2.putText(frame, conf_text, (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 1)
    return frame


# ═══════════════════════════════════════════════════════════════
#  Sidebar
# ═══════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## ⚙️ Cài đặt")
    conf_threshold = st.slider(
        "Ngưỡng tin cậy", 0.3, 0.99, CONFIDENCE_THRESHOLD, 0.01
    )
    show_skeleton = st.checkbox("Hiển thị skeleton", value=True)
    smooth_window = st.slider("Smoothing (frames)", 1, 15, 5)

    st.markdown("---")
    st.markdown("### 📌 Thông tin mô hình")
    st.markdown(f"- **Backbone**: MediaPipe BlazePose")
    st.markdown(f"- **Classifier**: 2-layer LSTM")
    st.markdown(f"- **Sequence length**: {SEQUENCE_LENGTH} frames")
    st.markdown(f"- **Feature dim**: {FEATURE_DIM}")
    st.markdown(f"- **Classes**: {', '.join(CLASSES)}")

    st.markdown("---")
    st.markdown("### 🎨 Nhãn màu")
    for cls in CLASSES:
        color = CLASS_COLORS.get(cls, "#888")
        icon  = CLASS_ICONS.get(cls, "")
        st.markdown(
            f'<span style="color:{color}; font-size:1.1rem;">■</span> {icon} {cls.capitalize()}',
            unsafe_allow_html=True
        )


# ═══════════════════════════════════════════════════════════════
#  Header
# ═══════════════════════════════════════════════════════════════
st.markdown('<p class="main-title">🏃 Human Activity Recognition</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="subtitle">Nhận diện hành vi con người qua video sử dụng MediaPipe + LSTM<br>'
    'FPT University – Thạc sĩ Kỹ thuật Phần mềm – Image & Video Processing 2025-2026</p>',
    unsafe_allow_html=True
)

# ── Kiểm tra model ────────────────────────────────────────────
model = load_model()
if model is None:
    st.markdown("""
    <div class="warning-box">
    <b>⚠️ Chưa có file model!</b><br>
    File <code>models/lstm_har.h5</code> chưa tồn tại.<br>
    Vui lòng chạy lần lượt:<br>
    <code>python src/extract_features.py</code><br>
    <code>python src/train.py</code>
    </div>
    """, unsafe_allow_html=True)
    st.stop()


# ═══════════════════════════════════════════════════════════════
#  Chọn nguồn đầu vào
# ═══════════════════════════════════════════════════════════════
st.markdown("---")
tab_webcam, tab_video = st.tabs(["📷 Webcam (Real-time)", "📂 Upload Video"])


# ─────────────────────────────────────────────────────────────
#  Tab 1: Webcam
# ─────────────────────────────────────────────────────────────
with tab_webcam:
    st.markdown("#### Nhận diện hành vi trực tiếp từ webcam")
    col1, col2 = st.columns([2, 1])

    with col1:
        run_webcam  = st.toggle("🔴 Bật webcam", value=False)
        frame_placeholder = st.empty()

    with col2:
        result_placeholder = st.empty()
        stats_placeholder  = st.empty()

    if run_webcam:
        pose      = load_pose()
        cap       = cv2.VideoCapture(0)
        buf       = collections.deque(maxlen=SEQUENCE_LENGTH)
        history_q = collections.deque(maxlen=smooth_window)
        frame_count = 0
        class_counts = {c: 0 for c in CLASSES}

        while run_webcam:
            ret, frame = cap.read()
            if not ret:
                st.error("Không kết nối được webcam.")
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = pose.process(rgb)
            rgb.flags.writeable = True

            # Vẽ skeleton
            if show_skeleton and results.pose_landmarks:
                mp_drawing.draw_landmarks(
                    frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=3),
                    mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=2),
                )

            feats = extract_frame_features(results)
            if feats is not None:
                buf.append(feats)

            label, conf = None, 0.0
            if len(buf) == SEQUENCE_LENGTH:
                seq    = np.expand_dims(np.stack(list(buf)), 0)   # (1, 30, 132)
                probs  = model.predict(seq, verbose=0)[0]
                top_idx = int(np.argmax(probs))
                conf    = float(probs[top_idx])
                history_q.append(top_idx)

                # Smoothing: chọn nhãn xuất hiện nhiều nhất
                smoothed = max(set(history_q), key=list(history_q).count)
                if conf >= conf_threshold:
                    label = CLASSES[smoothed]
                    class_counts[label] += 1

                    color = CLASS_COLORS.get(label, "#888")
                    frame = draw_overlay(frame, label, conf, color)

                    result_placeholder.markdown(f"""
                    <div class="predict-box">
                        <div class="class-label" style="color:{color};">
                            {CLASS_ICONS[label]} {label.upper()}
                        </div>
                        <div class="conf-label">Confidence: {conf:.1%}</div>
                    </div>
                    """, unsafe_allow_html=True)

            frame_count += 1
            frame_placeholder.image(
                cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                channels="RGB", use_column_width=True
            )

            # Cập nhật thống kê mỗi 30 frame
            if frame_count % 30 == 0:
                total = max(sum(class_counts.values()), 1)
                stats_md = "**📊 Phân phối hành vi:**\n"
                for cls, cnt in class_counts.items():
                    pct = cnt / total * 100
                    stats_md += f"- {CLASS_ICONS[cls]} **{cls}**: {pct:.1f}%\n"
                stats_placeholder.markdown(stats_md)

        cap.release()


# ─────────────────────────────────────────────────────────────
#  Tab 2: Upload video
# ─────────────────────────────────────────────────────────────
with tab_video:
    st.markdown("#### Phân tích hành vi từ file video")
    uploaded = st.file_uploader(
        "Chọn file video (.mp4, .avi, .mov)",
        type=["mp4", "avi", "mov", "mkv"]
    )

    if uploaded is not None:
        # Lưu file tạm
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(uploaded.read())
        tfile.close()

        col_v, col_r = st.columns([2, 1])

        with col_v:
            vid_placeholder = st.empty()
        with col_r:
            res_placeholder = st.empty()
            bar_placeholder = st.empty()
            log_placeholder = st.empty()

        if st.button("▶ Bắt đầu phân tích", type="primary"):
            pose    = load_pose()
            cap     = cv2.VideoCapture(tfile.name)
            fps     = cap.get(cv2.CAP_PROP_FPS) or 30
            total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            buf     = collections.deque(maxlen=SEQUENCE_LENGTH)
            history_q = collections.deque(maxlen=smooth_window)
            timeline  = []   # (frame_idx, label, conf)
            frame_count = 0

            progress_bar = bar_placeholder.progress(0, text="Đang xử lý video...")

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                results = pose.process(rgb)
                rgb.flags.writeable = True

                if show_skeleton and results.pose_landmarks:
                    mp_drawing.draw_landmarks(
                        frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                        mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=3),
                        mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=2),
                    )

                feats = extract_frame_features(results)
                if feats is not None:
                    buf.append(feats)

                label = None
                if len(buf) == SEQUENCE_LENGTH:
                    seq   = np.expand_dims(np.stack(list(buf)), 0)
                    probs = model.predict(seq, verbose=0)[0]
                    top_i = int(np.argmax(probs))
                    conf  = float(probs[top_i])
                    history_q.append(top_i)
                    smoothed = max(set(history_q), key=list(history_q).count)

                    if conf >= conf_threshold:
                        label = CLASSES[smoothed]
                        timeline.append((frame_count, label, conf))
                        color = CLASS_COLORS.get(label, "#888")
                        frame = draw_overlay(frame, label, conf, color)

                        res_placeholder.markdown(f"""
                        <div class="predict-box">
                            <div class="class-label" style="color:{color};">
                                {CLASS_ICONS[label]} {label.upper()}
                            </div>
                            <div class="conf-label">Confidence: {conf:.1%} | Frame {frame_count}</div>
                        </div>
                        """, unsafe_allow_html=True)

                vid_placeholder.image(
                    cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                    channels="RGB", use_column_width=True
                )

                frame_count += 1
                pct = min(frame_count / max(total_f, 1), 1.0)
                progress_bar.progress(pct, text=f"Đang xử lý: frame {frame_count}/{total_f}")

            cap.release()
            progress_bar.progress(1.0, text="✅ Hoàn tất!")

            # Tóm tắt timeline
            if timeline:
                st.markdown("---")
                st.markdown("### 📋 Tóm tắt kết quả")
                from collections import Counter
                label_counter = Counter(l for _, l, _ in timeline)
                total = max(sum(label_counter.values()), 1)

                cols = st.columns(len(CLASSES))
                for i, cls in enumerate(CLASSES):
                    cnt = label_counter.get(cls, 0)
                    pct = cnt / total * 100
                    cols[i].markdown(f"""
                    <div class="metric-card">
                        <div style="font-size:1.8rem;">{CLASS_ICONS[cls]}</div>
                        <div style="font-weight:700; color:{CLASS_COLORS[cls]};">{cls.upper()}</div>
                        <div style="font-size:1.4rem; font-weight:600;">{pct:.1f}%</div>
                    </div>
                    """, unsafe_allow_html=True)

        os.unlink(tfile.name)


# ═══════════════════════════════════════════════════════════════
#  Footer
# ═══════════════════════════════════════════════════════════════
st.markdown("---")
st.markdown(
    "<p style='text-align:center; color:#888; font-size:0.85rem;'>"
    "FPT University · MSE · Image &amp; Video Processing 2025-2026 · "
    "MediaPipe BlazePose + LSTM</p>",
    unsafe_allow_html=True
)
