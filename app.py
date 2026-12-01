from __future__ import annotations

import hashlib
import io
import os
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

from animal_detection.inference import detect_image, detect_video

st.set_page_config(
    page_title="Wildlife Lens | Animal Detection",
    page_icon="🐾",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { max-width: 1250px; padding-top: 2rem; padding-bottom: 3rem; }
    [data-testid="stSidebar"] { border-right: 1px solid rgba(128,128,128,.2); }
    .hero { padding: 1.4rem 1.6rem; border: 1px solid rgba(128,128,128,.24);
            border-radius: 18px; background: linear-gradient(120deg, rgba(30,90,66,.13), rgba(30,90,66,.025)); }
    .muted { opacity: .72; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading YOLO model…")
def load_model(model_source: str, custom_weights: bytes | None, weights_hash: str):
    """Load a YOLO model once; custom weights are kept in memory for this run."""
    del weights_hash  # Included in the cache key so changing weights reloads the model.
    if custom_weights is None:
        return YOLO(model_source)

    temp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as temp_file:
            temp_file.write(custom_weights)
            temp_path = temp_file.name
        return YOLO(temp_path)
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


with st.sidebar:
    st.title("🐾 Wildlife Lens")
    st.caption("Animal detection with YOLOv8")
    st.divider()

    st.subheader("Model")
    default_model = os.getenv("ANIMAL_MODEL_PATH", "yolov8n.pt")
    model_source = st.text_input(
        "Weights path or model name",
        value=default_model,
        help="Use yolov8n.pt for the pretrained COCO model, or enter a trained weights path such as runs/detect/train/weights/best.pt.",
    )
    custom_weights_file = st.file_uploader(
        "Or upload trained weights (.pt)",
        type=["pt"],
        help="An uploaded custom model takes precedence over the path above.",
    )
    standard_coco_models = {"yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolov8l.pt", "yolov8x.pt"}
    using_coco_model = (
        custom_weights_file is None
        and Path(model_source.strip()).name.lower() in standard_coco_models
    )
    if using_coco_model:
        st.warning(
            "The pretrained COCO model has no deer or fallow-deer class. "
            "It may label a deer as another class, such as bird. Confidence is not proof "
            "that the species label is correct. Use deer-trained custom weights for deer detection."
        )
    confidence = st.slider("Confidence threshold", min_value=0.05, max_value=0.95, value=0.55, step=0.05)

    st.divider()
    st.subheader("Input")
    input_mode = st.radio("Choose input", ["Image", "Camera", "Video"], horizontal=True)
    st.caption("Video processing runs locally and is limited to the selected number of frames.")
    frame_limit = st.slider("Maximum video frames", 30, 600, 300, 30) if input_mode == "Video" else 0


st.markdown(
    """
    <div class="hero">
      <h1 style="margin:0">Animal Detection</h1>
      <p class="muted" style="margin:.45rem 0 0">Upload an image or video, or capture a photo. YOLOv8 finds animals and marks each detection with a box and confidence score.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.write("")
st.info(
    "The default **yolov8n.pt** model predicts from its fixed COCO class list. "
    "Animals outside that list can be mislabeled, even when the confidence score looks high. "
    "For your project species, train on labeled animal images and load the resulting `best.pt` weights."
)

if input_mode == "Image":
    uploaded_image = st.file_uploader("Choose an animal image", type=["jpg", "jpeg", "png", "webp"], key="image_upload")
    if uploaded_image:
        try:
            image = Image.open(io.BytesIO(uploaded_image.getvalue())).convert("RGB")
            if st.button("Detect animals", type="primary", key="detect_image"):
                weight_bytes = custom_weights_file.getvalue() if custom_weights_file else None
                weight_hash = hashlib.sha256(weight_bytes).hexdigest() if weight_bytes else ""
                with st.spinner("Running animal detection…"):
                    model = load_model(model_source, weight_bytes, weight_hash)
                    annotated, detections = detect_image(image, model, confidence)
                st.session_state["image_result"] = (uploaded_image.name, image, annotated, detections)

            if st.session_state.get("image_result", (None,))[0] == uploaded_image.name:
                _, original, annotated, detections = st.session_state["image_result"]
                if using_coco_model:
                    st.caption("These are model predictions, not verified species identifications.")
                left, right = st.columns(2)
                with left:
                    st.subheader("Original")
                    st.image(original, use_container_width=True)
                with right:
                    st.subheader("Detections")
                    st.image(annotated, use_container_width=True)
                st.metric("Model detections", len(detections))
                if detections:
                    st.dataframe(pd.DataFrame(detections), hide_index=True, use_container_width=True)
                else:
                    st.warning("No objects passed the confidence threshold. Try lowering it or use weights trained for your animal classes.")
        except Exception as exc:
            st.error(f"Could not process this image: {exc}")

elif input_mode == "Camera":
    camera_image = st.camera_input("Take a photo")
    if camera_image:
        image = Image.open(io.BytesIO(camera_image.getvalue())).convert("RGB")
        if st.button("Detect animals", type="primary", key="detect_camera"):
            weight_bytes = custom_weights_file.getvalue() if custom_weights_file else None
            weight_hash = hashlib.sha256(weight_bytes).hexdigest() if weight_bytes else ""
            try:
                with st.spinner("Running animal detection…"):
                    model = load_model(model_source, weight_bytes, weight_hash)
                    annotated, detections = detect_image(image, model, confidence)
                st.session_state["camera_result"] = (annotated, detections)
            except Exception as exc:
                st.error(f"Could not run detection: {exc}")
        if "camera_result" in st.session_state:
            annotated, detections = st.session_state["camera_result"]
            if using_coco_model:
                st.caption("These are model predictions, not verified species identifications.")
            left, right = st.columns(2)
            left.image(image, caption="Captured image", use_container_width=True)
            right.image(annotated, caption="Detections", use_container_width=True)
            st.metric("Model detections", len(detections))
            if detections:
                st.dataframe(pd.DataFrame(detections), hide_index=True, use_container_width=True)

else:
    uploaded_video = st.file_uploader("Choose a video", type=["mp4", "mov", "avi", "mkv"], key="video_upload")
    if uploaded_video:
        st.video(uploaded_video.getvalue())
        if st.button("Process video", type="primary", key="detect_video"):
            weight_bytes = custom_weights_file.getvalue() if custom_weights_file else None
            weight_hash = hashlib.sha256(weight_bytes).hexdigest() if weight_bytes else ""
            try:
                with st.spinner("Loading model…"):
                    model = load_model(model_source, weight_bytes, weight_hash)

                progress = st.progress(0, text="Processing video frames…")

                def update_video_progress(done: int, total: int) -> None:
                    progress.progress(
                        min(done / max(total, 1), 1.0),
                        text=f"Processed {done} frame(s)…",
                    )

                result_bytes, preview_rgb, processed, totals, truncated = detect_video(
                    uploaded_video.getvalue(),
                    model,
                    confidence,
                    frame_limit,
                    progress_callback=update_video_progress,
                )
                progress.empty()
                st.session_state["video_result"] = (uploaded_video.name, result_bytes, preview_rgb, processed, totals, truncated)
            except Exception as exc:
                st.error(f"Could not process this video: {exc}")
        result = st.session_state.get("video_result")
        if result and result[0] == uploaded_video.name:
            _, result_bytes, preview_rgb, processed, totals, truncated = result
            st.success(f"Processed {processed} frame(s).")
            if truncated:
                st.warning("The frame limit was reached; the output contains the first part of the video.")
            st.image(preview_rgb, caption="Preview of the annotated video", use_container_width=True)
            st.download_button(
                "Download annotated video",
                data=result_bytes,
                file_name=f"{Path(uploaded_video.name).stem}_detected.avi",
                mime="video/x-msvideo",
            )
            st.subheader("Detections across processed frames")
            if totals:
                st.dataframe(
                    pd.DataFrame([{"Animal / class": name, "Detections": count} for name, count in sorted(totals.items())]),
                    hide_index=True,
                    use_container_width=True,
                )
            else:
                st.info("No objects passed the confidence threshold in the processed frames.")

with st.expander("About this project"):
    st.markdown(
        """
        This app follows the project workflow: YOLOv8 inference, OpenCV image/video handling, and a Streamlit interface.
        It supports image uploads, camera snapshots, and video uploads. To reproduce the custom-species results, train
        on a properly labeled dataset and provide the resulting `best.pt` weights. Model confidence is not the same as
        measured test accuracy; evaluate a held-out dataset separately using precision, recall, and mAP.
        """
    )

