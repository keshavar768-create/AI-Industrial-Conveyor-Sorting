import os
import tempfile
import streamlit as st
from PIL import Image
import cv2
import pandas as pd

from src.detector import ProductDetector
from src.counter import count_video_tracks
from src.classifier import route_label

st.set_page_config(page_title="AI Industrial Conveyor Sorting", page_icon="🏭", layout="wide")
st.title("🏭 AI-Based Industrial Conveyor Belt Sorting")
st.caption("Computer vision prototype for product detection, counting and sorting assistance")

with st.sidebar:
    st.header("Model settings")
    weights = st.text_input("Model weights", value=os.getenv("YOLO_WEIGHTS", "yolov8n.pt"))
    confidence = st.slider("Detection confidence", 0.10, 0.95, 0.35, 0.05)
    st.info("Default weights detect common objects. Use custom-trained weights for your own products and defect classes.")

@st.cache_resource(show_spinner="Loading AI model...")
def load_detector(model_path):
    return ProductDetector(model_path)

try:
    detector = load_detector(weights)
except Exception as exc:
    st.error(f"Could not load model: {exc}")
    st.code("pip install -r requirements.txt")
    st.stop()

tab_image, tab_video, tab_info = st.tabs(["Image inspection", "Video inspection", "About"])

with tab_image:
    uploaded = st.file_uploader("Upload a conveyor-belt image", type=["jpg", "jpeg", "png"], key="image")
    if uploaded:
        image = Image.open(uploaded).convert("RGB")
        col1, col2 = st.columns(2)
        with col1:
            st.image(image, caption="Input image", use_container_width=True)
        with st.spinner("Running AI detection..."):
            annotated, detections = detector.predict_image(image, confidence)
        with col2:
            st.image(annotated, caption="AI detections", use_container_width=True)
        if detections:
            df = pd.DataFrame(detections)
            df["sorting_route"] = df["class_name"].apply(route_label)
            st.subheader("Detection results")
            st.dataframe(df, use_container_width=True, hide_index=True)
            st.metric("Objects detected", len(df))
            st.download_button("Download detection CSV", df.to_csv(index=False), "image_detections.csv", "text/csv")
        else:
            st.warning("No objects detected. Try another image or lower the confidence threshold.")

with tab_video:
    video = st.file_uploader("Upload a conveyor-belt video", type=["mp4", "avi", "mov", "mkv"], key="video")
    if video:
        suffix = os.path.splitext(video.name)[1] or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(video.getbuffer())
            video_path = tmp.name
        try:
            with st.spinner("Analyzing video and tracking objects..."):
                summary, annotated_path = count_video_tracks(video_path, detector, confidence)
            st.subheader("Production summary")
            if not summary.empty:
                c1, c2 = st.columns(2)
                c1.metric("Unique tracked objects", int(summary["count"].sum()))
                c2.metric("Detected categories", int(summary["class_name"].nunique()))
                st.dataframe(summary, use_container_width=True, hide_index=True)
                st.download_button("Download production CSV", summary.to_csv(index=False), "production_summary.csv", "text/csv")
            else:
                st.warning("No objects were tracked in this video.")
            if annotated_path and os.path.exists(annotated_path):
                st.video(annotated_path)
        except Exception as exc:
            st.error(f"Video processing failed: {exc}")
        finally:
            try:
                os.remove(video_path)
            except OSError:
                pass

with tab_info:
    st.markdown("""
### What this prototype does
- Detects visible objects with a YOLO object-detection model.
- Tracks objects across video frames and estimates unique counts.
- Assigns a configurable sorting route based on detected class labels.
- Exports detection and production summaries as CSV files.

### Industrial deployment notes
This is a software prototype, not a safety-certified machine controller. A real conveyor requires a PLC or microcontroller interface, photoelectric sensors, an encoder, guarded actuators, emergency stops and interlocks. Do not connect the app directly to machinery without a qualified controls engineer.

The default COCO model does **not** identify manufacturing defects. Train a custom model with labelled examples (for example `good`, `scratch`, `crack`, `missing_part`) and provide its weights in the Model settings field.
""")
