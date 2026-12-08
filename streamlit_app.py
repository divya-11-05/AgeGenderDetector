import streamlit as st
import cv2
import numpy as np
from PIL import Image
from collections import deque
from insightface.app import FaceAnalysis

# 1. Page Configuration
st.set_page_config(page_title="Real-Time Age & Gender Detector", layout="centered")
st.title("Real-Time Age & Gender Detector")
st.write("Detects gender and estimated age range (1–80 yrs) from a live webcam or photo.")

if "preds" not in st.session_state:
    st.session_state.preds = deque(maxlen=15)

# 2. Load Pre-Trained InsightFace Model (Cached in Memory)
@st.cache_resource
def load_face_analyzer():
    app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(320, 320))
    return app

analyzer = load_face_analyzer()

def format_age_range(raw_age):
    age = int(np.clip(np.round(raw_age), 1, 80))
    if age <= 3:
        return "1-4 yrs"
    elif age <= 12:
        return f"{max(1, age - 2)}-{age + 2} yrs"
    else:
        return f"{max(1, age - 3)}-{min(80, age + 3)} yrs"

# 3. Helper Function to Detect & Predict
def analyze_frame(frame_bgr, smooth=True):
    # Resize large photos so processing stays fast
    h_img, w_img = frame_bgr.shape[:2]
    if w_img > 800:
        frame_bgr = cv2.resize(frame_bgr, (800, int(h_img * (800.0 / w_img))))

    faces = analyzer.get(frame_bgr)

    if len(faces) != 1:
        st.session_state.preds.clear()

    for face in faces:
        x1, y1, x2, y2 = face.bbox.astype(int)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(frame_bgr.shape[1], x2), min(frame_bgr.shape[0], y2)

        # InsightFace gender: 1 = Male, 0 = Female
        gender_num = float(face.gender)
        age_val = float(face.age)

        # Smooth prediction across recent frames during live webcam
        if smooth and len(faces) == 1:
            st.session_state.preds.append((gender_num, age_val))
            gender_num = np.mean([p[0] for p in st.session_state.preds])
            age_val = np.mean([p[1] for p in st.session_state.preds])

        gender = "Male" if gender_num >= 0.5 else "Female"
        age_text = format_age_range(age_val)

        label = f"{gender}, {age_text}"
        text_y = y1 - 10 if y1 > 30 else y1 + 30
        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            frame_bgr, label, (x1, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 0), 2
        )

    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB), len(faces)

# 4. Sidebar Mode Selection
st.sidebar.header("Choose Input Mode")
mode = st.sidebar.radio("Select Source:", ["Live Webcam", "Upload an Image"])

# --- MODE 1: LIVE WEBCAM ---
if mode == "Live Webcam":
    st.subheader("Live Webcam Feed")
    run_webcam = st.toggle("Start Webcam", value=False)
    frame_placeholder = st.empty()

    if run_webcam:
        st.session_state.preds.clear()
        cap = cv2.VideoCapture(0)
        try:
            for _ in range(300):
                ret, frame = cap.read()
                if not ret:
                    break
                processed_rgb, _ = analyze_frame(frame, smooth=True)
                frame_placeholder.image(processed_rgb, channels="RGB", use_container_width=True)
        finally:
            cap.release()
    else:
        st.session_state.preds.clear()
        st.info("Turn on **Start Webcam** above to begin real-time detection.")

# --- MODE 2: UPLOAD AN IMAGE ---
elif mode == "Upload an Image":
    st.subheader("Upload a Photo")
    uploaded_file = st.file_uploader("Choose a JPG or PNG image...", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        frame_bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

        if st.button("Detect Age & Gender", type="primary"):
            with st.spinner("Analyzing face..."):
                processed_rgb, face_count = analyze_frame(frame_bgr, smooth=False)
                st.image(processed_rgb, caption=f"Detected {face_count} face(s)", use_container_width=True)
