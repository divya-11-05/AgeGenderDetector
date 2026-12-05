import streamlit as st
import cv2
import numpy as np
from PIL import Image
from collections import deque

# 1. Page Configuration
st.set_page_config(page_title="Real-Time Age & Gender Detector", layout="centered")
st.title("Real-Time Age & Gender Detector")
st.write("Detect age and gender from a live webcam feed or an uploaded photo.")

# Keep a rolling buffer of 15 frames so predictions stabilize and stay steady
if "preds" not in st.session_state:
    st.session_state.preds = deque(maxlen=15)

# 2. Load ONNX Model & Face Detector
@st.cache_resource
def load_resources():
    net = cv2.dnn.readNetFromONNX("age_gender_model.onnx")
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    return net, face_cascade

net, face_cascade = load_resources()
out_names = net.getUnconnectedOutLayersNames()
gender_labels = ["Male", "Female"]

# 3. Helper Function to Detect, Smooth & Predict
def detect_age_gender(frame_bgr, smooth=True):
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.15, minNeighbors=9, minSize=(70, 70)
    )

    # Reset buffer if no face or multiple faces are present
    if len(faces) != 1:
        st.session_state.preds.clear()

    for (x, y, w, h) in faces:
        face_crop = frame_bgr[y : y + h, x : x + w]
        face_rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
        face_resized = cv2.resize(face_rgb, (128, 128)).astype("float32")
        blob = np.expand_dims(face_resized, axis=0)

        net.setInput(blob)
        outputs = net.forward(out_names)

        if "gender" in out_names[0].lower():
            gender_val, age_val = float(outputs[0][0][0]), float(outputs[1][0][0])
        else:
            age_val, gender_val = float(outputs[0][0][0]), float(outputs[1][0][0])

        # Lock/average over 15 frames during live webcam detection
        if smooth and len(faces) == 1:
            if len(st.session_state.preds) < 15:
                st.session_state.preds.append((gender_val, age_val))
            gender_val = np.mean([p[0] for p in st.session_state.preds])
            age_val = np.mean([p[1] for p in st.session_state.preds])

        gender = gender_labels[int(np.round(gender_val))]
        age = int(np.round(age_val))

        label = f"{gender}, {age} yrs"
        text_y = y - 10 if y > 30 else y + 30
        cv2.rectangle(frame_bgr, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(
            frame_bgr, label, (x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2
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
        while run_webcam:
            ret, frame = cap.read()
            if not ret:
                continue
            processed_rgb, _ = detect_age_gender(frame, smooth=True)
            frame_placeholder.image(processed_rgb, channels="RGB", use_container_width=True)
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
            processed_rgb, face_count = detect_age_gender(frame_bgr, smooth=False)
            st.image(processed_rgb, caption=f"Detected {face_count} face(s)", use_container_width=True)
