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

## 3. Prepare the animal and bird dataset

The local archive in `INPUT/test.zip` contains 6,505 images across 80 species folders, including birds. Its text labels use the format `species x1 y1 x2 y2` with pixel coordinates, rather than YOLO's normalized class IDs. The preparation script validates and converts those boxes to YOLO format. Keep the archive extracted to `INPUT/animal_species_source/` with each species folder and its `Label/` subfolder intact. The original archive and extracted files are not modified.

Run the preparation script from the project root:

```powershell
python scripts/prepare_dataset.py
```

By default, the script also adds the older African Wildlife source from `INPUT/african_wildlife_source/` when it is present. It unifies `Rhinoceros` with `Rhino`, and `Bull` with `Cattle`, drops conflicting exact duplicate photos, deduplicates same-class photos, and excludes classes with fewer than 40 unique images. These steps reduce label noise, prevent image leakage across splits, and avoid training a 80-class classifier from only one or two examples. Set `--min-images-per-class` to a different threshold or `--no-african` to skip the older source.

The resulting local dataset and its generated class map are `datasets/animal_species/` and `configs/animal_species.yaml`. Both are ignored by Git. It has stratified 70/15/15 train, validation, and test splits. Labels are written as normalized YOLO rows (`class_id x_center y_center width height`).

The archive's source counts are imbalanced (1 to 617 images per class before duplicate cleanup). The default threshold trades rare classes for more usable examples per retained class; it cannot guarantee a particular accuracy. Verify per-class precision, recall, and mAP on the held-out test split.

## 4. Train the detector

The training defaults use pretrained YOLOv8s weights, 60 epochs with early stopping, and a 768-pixel image size. These settings favor accuracy over speed and can take many hours on a CPU-only laptop.

```powershell
python scripts/train.py --data configs/animal_species.yaml --evaluate-test
```

The checkpoint is written to `runs/detect/animal_yolov8/weights/best.pt`. Load that file in the app sidebar. For a faster CPU run, use `--model yolov8n.pt --epochs 25 --imgsz 640 --batch 4`. Test metrics are calculated only when `--evaluate-test` is supplied; keep the test split untouched until final evaluation.

## Evaluation notes

Detection confidence is the model's score for an individual prediction; it is not dataset-level accuracy. Report precision, recall, and mAP from a held-out test set when describing model performance. Keep a record of dataset source, class mapping, split sizes, model variant, training settings, and Ultralytics/PyTorch versions for reproducibility.

## Project structure

```text
ANIMAL DETECTION/
├── animal_detection/
│   ├── __init__.py
│   └── inference.py         # Image and video inference helpers
├── configs/
│   ├── animal_species.yaml  # Generated class map; ignored by Git
│   └── animals.yaml.example # Four-class African Wildlife example
├── INPUT/                  # Local archives and images; ignored by Git
├── OUTPUT/                 # Saved results; ignored by Git
├── scripts/
│   ├── prepare_dataset.py   # Validates and splits the local dataset
│   └── train.py             # YOLOv8 training command
├── .editorconfig             # Consistent indentation and line endings
├── .gitignore                # Excludes local data and model artifacts
├── pyproject.toml             # Ruff formatting and lint settings
├── app.py                   # Streamlit application
├── requirements.txt
└── README.md
```

`pyproject.toml` keeps Python formatting consistent with Ruff. The repository's `.gitignore` keeps local media, datasets, trained weights, and run artifacts out of GitHub.
