from __future__ import annotations

import argparse
import hashlib
import random
import shutil
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "INPUT" / "african_wildlife_source"
DESTINATION = ROOT / "datasets" / "african_wildlife"
CONFIG = ROOT / "configs" / "animals.yaml"
CLASSES = ("buffalo", "elephant", "rhino", "zebra")
SPLITS = ("train", "val", "test")


def read_label(path: Path) -> str:
    text = path.read_text(encoding="utf-8").strip()
    for line_number, line in enumerate(text.splitlines(), start=1):
        columns = line.split()
        if len(columns) != 5:
            raise ValueError(f"{path}:{line_number}: expected 5 YOLO columns")
        class_id = int(columns[0])
        values = [float(value) for value in columns[1:]]
        if not 0 <= class_id < len(CLASSES):
            raise ValueError(f"{path}:{line_number}: class ID {class_id} is out of range")
        x_center, y_center, width, height = values
        if not all(0 <= value <= 1 for value in values) or width == 0 or height == 0:
            raise ValueError(f"{path}:{line_number}: invalid normalized box values")
    return text + "\n" if text else ""


def dataset_yaml() -> str:
    names = "\n".join(f"  {index}: {name}" for index, name in enumerate(CLASSES))
    return (
        "path: ../datasets/african_wildlife\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n\n"
        f"names:\n{names}\n"
    )


def prepare(seed: int) -> None:
    if not SOURCE.is_dir():
        raise FileNotFoundError(f"Expected extracted dataset at {SOURCE}")
    if DESTINATION.exists():
        raise FileExistsError(f"Refusing to overwrite existing dataset: {DESTINATION}")
    if CONFIG.exists():
        raise FileExistsError(f"Refusing to overwrite existing config: {CONFIG}")

    # Group byte-identical photos first so duplicates cannot leak across splits.
    by_class: dict[str, dict[str, tuple[Path, str]]] = {}
    for class_name in CLASSES:
        class_dir = SOURCE / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Missing class folder: {class_dir}")
        grouped: dict[str, tuple[Path, str]] = {}
        image_paths = sorted(class_dir.glob("*.jpg"))
        if not image_paths:
            raise ValueError(f"No JPG images found in {class_dir}")
        for image_path in image_paths:
            label_path = image_path.with_suffix(".txt")
            if not label_path.is_file():
                raise FileNotFoundError(f"Missing label for {image_path}")
            label_text = read_label(label_path)
            digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
            grouped.setdefault(digest, (image_path, label_text))
        by_class[class_name] = grouped

    counts: dict[str, Counter[str]] = {split: Counter() for split in SPLITS}
    DESTINATION.mkdir(parents=True)
    try:
        rng = random.Random(seed)
        for class_name, grouped in by_class.items():
            samples = list(grouped.values())
            rng.shuffle(samples)
            train_end = round(len(samples) * 0.70)
            val_end = train_end + round(len(samples) * 0.15)
            class_splits = {
                "train": samples[:train_end],
                "val": samples[train_end:val_end],
                "test": samples[val_end:],
            }
            for split, split_samples in class_splits.items():
                (DESTINATION / "images" / split).mkdir(parents=True, exist_ok=True)
                (DESTINATION / "labels" / split).mkdir(parents=True, exist_ok=True)
                for image_path, label_text in split_samples:
                    output_name = f"{class_name}_{image_path.stem}{image_path.suffix.lower()}"
                    shutil.copy2(image_path, DESTINATION / "images" / split / output_name)
                    (DESTINATION / "labels" / split / f"{Path(output_name).stem}.txt").write_text(
                        label_text, encoding="utf-8"
                    )
                    counts[split][class_name] += 1
        CONFIG.parent.mkdir(parents=True, exist_ok=True)
        CONFIG.write_text(dataset_yaml(), encoding="utf-8")
    except Exception:
        shutil.rmtree(DESTINATION, ignore_errors=True)
        raise

    print(f"Prepared dataset: {DESTINATION}")
    print(f"Created training config: {CONFIG}")
    for split in SPLITS:
        details = ", ".join(f"{name}={counts[split][name]}" for name in CLASSES)
        print(f"{split}: {sum(counts[split].values())} images; {details}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare the local African Wildlife dataset for YOLOv8.")
    parser.add_argument("--seed", type=int, default=42, help="Seed for repeatable train/val/test splits.")
    args = parser.parse_args()
    prepare(args.seed)


if __name__ == "__main__":
    main()
