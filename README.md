# Animal Detection using YOLOv8

A local Streamlit app for animal detection in images, camera snapshots, and videos. It uses Ultralytics YOLOv8 for inference and training, OpenCV for frame processing, and pandas for detection tables.

`INPUT/` is for local media you select for manual testing. `OUTPUT/` is for results you choose to save. The app processes uploads in temporary files and offers annotated videos for download; it does not write user media into either folder automatically. Git keeps the folder placeholders but ignores media, checkpoints, and generated outputs.

## 1. Set up the environment

From this project folder, create and activate a virtual environment, then install the dependencies:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The first model run may download the pretrained `yolov8n.pt` weights. This model predicts only the classes it was trained on. For example, COCO has no deer/fallow-deer class, so it may label a deer as another class such as `bird`, even with a high confidence score. The app warns when using the standard COCO weights and describes outputs as model predictions. Use custom weights trained on your labeled species for species-specific detection.

## 2. Run the app

```powershell
streamlit run app.py
```

In the sidebar, leave `yolov8n.pt` selected for a quick demo, enter a weights path, or upload a trained `.pt` checkpoint. The confidence slider controls which predictions are shown; it does not certify that a label is correct. Image inference displays boxes and a table of model class, confidence, and bounding-box coordinates. Video inference processes up to the selected frame limit and creates a downloadable annotated AVI.

## 3. Prepare a custom animal dataset

Create a YOLO-format dataset and copy `configs/animals.yaml.example` to `configs/animals.yaml`. Edit its dataset path and class names so they exactly match the IDs in your label files. A typical layout is:

```text
datasets/animals/
  images/
    train/
    val/
    test/       # optional
  labels/
    train/
    val/
    test/       # optional
```

Each image needs a same-named `.txt` file containing YOLO detection labels (`class x_center y_center width height`, normalized from 0 to 1). Keep training, validation, and test images separate to avoid data leakage.

## 4. Train the detector

The default values follow the paper's reported setup of 25 epochs and 640-pixel images:

```powershell
python scripts/train.py --data configs/animals.yaml --model yolov8n.pt --epochs 25 --imgsz 640
```

The checkpoint is written to `runs/detect/animal_yolov8/weights/best.pt`. Load that file in the app sidebar. Use more epochs or a larger YOLOv8 model only when your dataset and hardware support it. Training time and memory use depend on the dataset and device.

## Evaluation notes

Detection confidence is the model's score for an individual prediction; it is not dataset-level accuracy. Report precision, recall, and mAP from a held-out test set when describing model performance. Keep a record of dataset source, class mapping, split sizes, model variant, training settings, and Ultralytics/PyTorch versions for reproducibility.

## Project structure

```text
ANIMAL DETECTION/
├── animal_detection/
│   ├── __init__.py
│   └── inference.py         # Image and video inference helpers
├── configs/
│   └── animals.yaml.example # Dataset configuration template
├── INPUT/                  # Local sample media; ignored by Git
├── OUTPUT/                 # Saved results; ignored by Git
├── scripts/
│   └── train.py             # YOLOv8 training command
├── .editorconfig             # Consistent indentation and line endings
├── .gitignore                # Excludes local data and model artifacts
├── pyproject.toml             # Ruff formatting and lint settings
├── app.py                   # Streamlit application
├── requirements.txt
└── README.md
```

`pyproject.toml` keeps Python formatting consistent with Ruff. The repository's `.gitignore` keeps local media, datasets, trained weights, and run artifacts out of GitHub.

