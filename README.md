# Real-Time Age and Gender Detector
https://age-gender-detector.streamlit.app/

##	**Live Demo: ** - https://age-gender-detector.streamlit.app/


A real-time computer vision web application built with **Python**, **OpenCV**, **InsightFace (ONNX Runtime)**, and **Streamlit** that detects faces and estimates gender and age ranges (1–80 years) from a live webcam feed or uploaded photos.

## Features
- **Live Webcam Detection:** Real-time face bounding boxes with 15-frame temporal smoothing (deque) to stabilize predictions.
- **Image Upload Mode:** Upload .jpg, .jpeg, or .png photos for instant multi-face analysis.
- **Pure ONNX Runtime Inference:** Runs lightweight .onnx models locally on CPU without heavy GPU or TensorFlow dependencies.

## Engineering & Model Progression
1. **Custom CNN & MobileNetV2 Experiments:** Trained dual-output models on the UTKFace dataset (achieving **89.34% validation gender accuracy** and **6.44 yrs age MAE** with PyTorch MobileNetV2) and exported to .onnx.
2. **Production Inference (InsightFace):** Integrated uffalo_l (det_10g.onnx + genderage.onnx) via ONNX Runtime for landmark-aligned face detection and stronger real-world generalization.

## Known Limitations
- **Webcam Optics & Lighting:** Standard laptop webcams apply low-light compression and skin smoothing, which can shift age estimates by 5–15 years compared to well-lit, high-resolution photos.
- **Dataset Demographic Skew:** Public training datasets under-represent certain age and demographic groups, affecting real-world calibration.

## How to Run Locally
1. Install dependencies:
   `ash
   python -m pip install -r requirements.txt
   `
2. Launch the app:
   `ash
   python -m streamlit run streamlit_app.py
   `
