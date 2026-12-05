# Real-Time Age and Gender Detector

A real-time Computer Vision web application built with **Python**, **OpenCV**, **NumPy, **Tensorflow**, and **Streamlit** that predicts age and gender from a live webcam feed or upload photos.

## Tech Stack
- **Model Training:** Tensorflow/ Keras (trained on UTKFace in Google Colab)
- **Inference and Face Detection:** OpenCV (cv2.dnn+Haar Cascade) & NumPy
- **WebUI:**Streamlit & Pillow

## How to run locally
1. Install dependencies:
   `ash
 python -m pip install -r requirements.txt
   `
2. Launch the app:
 `ash
   python -m streamlit run streamlit_app.py
   `
