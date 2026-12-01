"""Framework-independent helpers for YOLO image and video inference."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Callable

import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO


def detect_image(image: Image.Image, model: YOLO, confidence: float):
    """Return an RGB image with predictions and a flat list of detections."""
    result = model.predict(source=image, conf=confidence, verbose=False)[0]
    annotated_rgb = cv2.cvtColor(result.plot(), cv2.COLOR_BGR2RGB)
    detections = []

    if result.boxes is not None:
        for box in result.boxes:
            class_id = int(box.cls.item())
            x1, y1, x2, y2 = (float(value) for value in box.xyxy[0].tolist())
            detections.append(
                {
                    "Animal / class": result.names[class_id],
                    "Confidence": float(box.conf.item()),
                    "x1": round(x1),
                    "y1": round(y1),
                    "x2": round(x2),
                    "y2": round(y2),
                }
            )

    return annotated_rgb, detections


def detect_video(
    video_bytes: bytes,
    model: YOLO,
    confidence: float,
    frame_limit: int,
    progress_callback: Callable[[int, int], None] | None = None,
):
    """Annotate up to ``frame_limit`` frames and return an AVI plus summary."""
    input_path: str | None = None
    output_path: str | None = None
    capture = None
    writer = None

    try:
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as source:
            source.write(video_bytes)
            input_path = source.name

        capture = cv2.VideoCapture(input_path)
        if not capture.isOpened():
            raise ValueError("OpenCV could not open this video. Try an MP4 encoded with H.264 or MPEG-4.")

        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if width < 1 or height < 1:
            raise ValueError("The video does not contain readable frames.")
        fps = fps if np.isfinite(fps) and fps > 0 else 25.0

        with tempfile.NamedTemporaryFile(suffix=".avi", delete=False) as output:
            output_path = output.name
        writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height))
        if not writer.isOpened():
            raise RuntimeError("OpenCV could not initialize the output video encoder.")

        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        expected_frames = min(total_frames, frame_limit) if total_frames > 0 else frame_limit
        processed = 0
        class_totals: dict[str, int] = {}
        preview_rgb = None

        while processed < frame_limit:
            ok, frame_bgr = capture.read()
            if not ok:
                break

            result = model.predict(source=frame_bgr, conf=confidence, verbose=False)[0]
            annotated_frame = result.plot()
            writer.write(annotated_frame)
            if preview_rgb is None:
                preview_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)

            if result.boxes is not None:
                for class_id in result.boxes.cls.tolist():
                    class_name = result.names[int(class_id)]
                    class_totals[class_name] = class_totals.get(class_name, 0) + 1

            processed += 1
            if progress_callback and (processed % 5 == 0 or processed == expected_frames):
                progress_callback(processed, expected_frames)

        if processed == 0:
            raise ValueError("No video frames could be read.")

        writer.release()
        writer = None
        with open(output_path, "rb") as output:
            result_bytes = output.read()

        return result_bytes, preview_rgb, processed, class_totals, total_frames > frame_limit
    finally:
        if capture is not None:
            capture.release()
        if writer is not None:
            writer.release()
        for path in (input_path, output_path):
            if path and os.path.exists(path):
                os.remove(path)

