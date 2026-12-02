from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a YOLOv8 animal detector.")
    parser.add_argument("--data", required=True, help="Path to a YOLO dataset YAML file.")
    parser.add_argument("--model", default="yolov8n.pt", help="Starting weights, for example yolov8n.pt.")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=-1, help="-1 lets Ultralytics choose an auto batch size.")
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
    if args.epochs < 1 or args.imgsz < 32:
        raise ValueError("epochs must be positive and imgsz must be at least 32.")

    model = YOLO(args.model)
    training_options = {
        "data": str(data_path),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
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


if __name__ == "__main__":
    main()
