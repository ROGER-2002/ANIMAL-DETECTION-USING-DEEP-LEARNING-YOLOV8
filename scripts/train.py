from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a YOLOv8 animal detector.")
    parser.add_argument("--data", required=True, help="Path to a YOLO dataset YAML file.")
    parser.add_argument(
        "--model",
        default="yolov8s.pt",
        help="Pretrained starting weights. yolov8s.pt is more capable; yolov8n.pt is faster.",
    )
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--imgsz", type=int, default=768)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--patience", type=int, default=20, help="Early-stop after this many stale epochs.")
    parser.add_argument("--workers", type=int, default=0, help="Data-loader workers; 0 is stable on Windows.")
    parser.add_argument(
        "--evaluate-test",
        action="store_true",
        help="Evaluate the best checkpoint on the held-out test split after training.",
    )
    parser.add_argument("--device", default=None, help="Optional device such as 0, cpu, or mps.")
    parser.add_argument(
        "--project",
        default=None,
        help="Output root. Defaults to Ultralytics' runs/<task> directory.",
    )
    parser.add_argument("--name", default="animal_yolov8")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_path = Path(args.data)
    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {data_path}")
    if args.epochs < 1 or args.imgsz < 32 or args.batch < 1:
        raise ValueError("epochs and batch must be positive, and imgsz must be at least 32.")
    if args.patience < 0 or args.workers < 0:
        raise ValueError("patience and workers cannot be negative.")

    model = YOLO(args.model)
    training_options = {
        "data": str(data_path),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "patience": args.patience,
        "workers": args.workers,
        "pretrained": True,
        "cos_lr": True,
        "close_mosaic": min(10, args.epochs - 1),
        "name": args.name,
        "exist_ok": True,
    }
    if args.project:
        training_options["project"] = args.project
    if args.device:
        training_options["device"] = args.device

    model.train(**training_options)
    output_root = Path(args.project) if args.project else Path("runs") / "detect"
    best_weights = output_root / args.name / "weights" / "best.pt"
    print(f"Training complete. Best weights: {best_weights}")
    if args.evaluate_test:
        best_model = YOLO(str(best_weights))
        validation_options = {
            "data": str(data_path),
            "split": "test",
            "imgsz": args.imgsz,
            "batch": args.batch,
            "workers": args.workers,
        }
        if args.device:
            validation_options["device"] = args.device
        metrics = best_model.val(**validation_options)
        print(f"Held-out test metrics: {metrics.results_dict}")


if __name__ == "__main__":
    main()
