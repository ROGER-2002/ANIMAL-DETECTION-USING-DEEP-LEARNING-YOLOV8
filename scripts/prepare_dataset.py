from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "INPUT" / "animal_species_source"
AFRICAN_SOURCE = ROOT / "INPUT" / "african_wildlife_source"
DESTINATION = ROOT / "datasets" / "animal_species"
CONFIG = ROOT / "configs" / "animal_species.yaml"
AFRICAN_CLASSES = ("buffalo", "elephant", "rhino", "zebra")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
SPLITS = ("train", "val", "test")
ALIASES = {"rhinoceros": "Rhino", "rhino": "Rhino", "bull": "Cattle"}


@dataclass(frozen=True)
class Sample:
    image: Path
    class_name: str
    boxes: tuple[tuple[str, tuple[float, float, float, float]], ...]


def canonical_name(name: str) -> str:
    clean = " ".join(name.split())
    return ALIASES.get(clean.casefold(), clean.title())


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def xyxy_to_yolo(
    x1: float, y1: float, x2: float, y2: float, width: int, height: int
) -> tuple[float, float, float, float]:
    if not (-3 <= x1 < x2 <= width + 3 and -3 <= y1 < y2 <= height + 3):
        raise ValueError(f"Box is outside {width}x{height} image bounds")
    x1, x2 = max(0.0, x1), min(float(width), x2)
    y1, y2 = max(0.0, y1), min(float(height), y2)
    x_center = ((x1 + x2) / 2) / width
    y_center = ((y1 + y2) / 2) / height
    box_width = (x2 - x1) / width
    box_height = (y2 - y1) / height
    return x_center, y_center, box_width, box_height


def read_species_label(path: Path, expected_name: str, width: int, height: int):
    boxes = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        columns = line.split()
        if not columns:
            continue
        if len(columns) < 5:
            raise ValueError(f"{path}:{line_number}: expected a class name and four box values")
        class_name = canonical_name(" ".join(columns[:-4]))
        if class_name != expected_name:
            raise ValueError(
                f"{path}:{line_number}: label class {class_name!r} does not match "
                f"folder class {expected_name!r}"
            )
        try:
            x1, y1, x2, y2 = map(float, columns[-4:])
        except ValueError as error:
            raise ValueError(f"{path}:{line_number}: box coordinates must be numeric") from error
        boxes.append((class_name, xyxy_to_yolo(x1, y1, x2, y2, width, height)))
    if not boxes:
        raise ValueError(f"{path}: no detection boxes found")
    return tuple(boxes)


def read_african_label(path: Path, expected_name: str, width: int, height: int):
    boxes = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        columns = line.split()
        if not columns:
            continue
        if len(columns) != 5:
            raise ValueError(f"{path}:{line_number}: expected five YOLO columns")
        try:
            class_id = int(columns[0])
            x_center, y_center, box_width, box_height = map(float, columns[1:])
        except ValueError as error:
            raise ValueError(f"{path}:{line_number}: malformed YOLO annotation") from error
        if not 0 <= class_id < len(AFRICAN_CLASSES):
            raise ValueError(f"{path}:{line_number}: class ID is out of range")
        if box_width <= 0 or box_height <= 0:
            raise ValueError(f"{path}:{line_number}: box width and height must be positive")
        x1 = (x_center - box_width / 2) * width
        x2 = (x_center + box_width / 2) * width
        y1 = (y_center - box_height / 2) * height
        y2 = (y_center + box_height / 2) * height
        box_class = canonical_name(AFRICAN_CLASSES[class_id])
        boxes.append(
            (
                box_class,
                xyxy_to_yolo(x1, y1, x2, y2, width, height),
            )
        )
    if not boxes:
        raise ValueError(f"{path}: no detection boxes found")
    return tuple(boxes)


def read_new_dataset(source: Path) -> list[Sample]:
    if not source.is_dir():
        raise FileNotFoundError(f"Expected extracted species dataset at {source}")
    samples = []
    class_dirs = sorted(path for path in source.iterdir() if path.is_dir())
    if not class_dirs:
        raise ValueError(f"No species folders found in {source}")
    for class_dir in class_dirs:
        label_dir = class_dir / "Label"
        if not label_dir.is_dir():
            raise FileNotFoundError(f"Missing Label folder: {label_dir}")
        class_name = canonical_name(class_dir.name)
        images = sorted(
            path for path in class_dir.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        if not images:
            raise ValueError(f"No images found in {class_dir}")
        expected_labels = {image.stem for image in images}
        actual_labels = {path.stem for path in label_dir.glob("*.txt")}
        if expected_labels != actual_labels:
            missing = sorted(expected_labels - actual_labels)[:3]
            extra = sorted(actual_labels - expected_labels)[:3]
            raise ValueError(f"Image/label mismatch in {class_dir}: missing={missing}, extra={extra}")
        for image in images:
            with Image.open(image) as opened:
                width, height = opened.size
                opened.verify()
            label = label_dir / f"{image.stem}.txt"
            boxes = read_species_label(label, class_name, width, height)
            samples.append(Sample(image, class_name, boxes))
    return samples


def read_african_dataset(source: Path) -> list[Sample]:
    if not source.is_dir():
        return []
    samples = []
    for source_name in AFRICAN_CLASSES:
        class_dir = source / source_name
        if not class_dir.is_dir():
            continue
        class_name = canonical_name(source_name)
        images = sorted(
            path for path in class_dir.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        if not images:
            continue
        for image in images:
            label = image.with_suffix(".txt")
            if not label.is_file():
                raise FileNotFoundError(f"Missing label for {image}")
            with Image.open(image) as opened:
                width, height = opened.size
                opened.verify()
            boxes = read_african_label(label, source_name, width, height)
            samples.append(Sample(image, class_name, boxes))
    return samples


def write_dataset_yaml(class_names: list[str]) -> str:
    names = "\n".join(
        f"  {index}: {json.dumps(name, ensure_ascii=False)}"
        for index, name in enumerate(class_names)
    )
    return (
        "path: ../datasets/animal_species\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n\n"
        f"names:\n{names}\n"
    )


def prepare(source: Path, min_images_per_class: int, seed: int, include_african: bool) -> None:
    if min_images_per_class < 1:
        raise ValueError("min_images_per_class must be at least 1")
    if DESTINATION.exists():
        raise FileExistsError(f"Refusing to overwrite existing dataset: {DESTINATION}")
    if CONFIG.exists():
        raise FileExistsError(f"Refusing to overwrite existing config: {CONFIG}")

    samples = read_new_dataset(source)
    if include_african:
        samples.extend(read_african_dataset(AFRICAN_SOURCE))

    # Hash across all sources. Conflicting duplicate photos have unreliable labels;
    # remove every copy of those photos to avoid label noise and split leakage.
    grouped: dict[str, list[Sample]] = defaultdict(list)
    for sample in samples:
        grouped[file_sha256(sample.image)].append(sample)

    unique_samples = []
    conflicting_duplicate_images = 0
    duplicate_images_removed = 0
    for digest, copies in grouped.items():
        class_names = {sample.class_name for sample in copies}
        if len(class_names) > 1:
            conflicting_duplicate_images += len(copies)
            continue
        unique_samples.append((digest, min(copies, key=lambda sample: str(sample.image))))
        duplicate_images_removed += len(copies) - 1

    counts: Counter[str] = Counter()
    for _, sample in unique_samples:
        counts.update({class_name for class_name, _ in sample.boxes})
    class_names = sorted(
        name for name, count in counts.items() if count >= min_images_per_class
    )
    if not class_names:
        raise ValueError(
            f"No classes meet the minimum of {min_images_per_class} unique images per class"
        )
    class_ids = {name: index for index, name in enumerate(class_names)}
    retained = [
        (digest, sample)
        for digest, sample in unique_samples
        if any(box_class in class_ids for box_class, _ in sample.boxes)
    ]

    per_stratum: dict[str, list[tuple[str, Sample]]] = defaultdict(list)
    for item in retained:
        digest, sample = item
        retained_box_classes = sorted(
            {box_class for box_class, _ in sample.boxes if box_class in class_ids}
        )
        stratum = sample.class_name if sample.class_name in class_ids else retained_box_classes[0]
        per_stratum[stratum].append(item)

    split_counts: dict[str, Counter[str]] = {split: Counter() for split in SPLITS}
    split_image_counts: Counter[str] = Counter()
    rng = random.Random(seed)
    for values in per_stratum.values():
        rng.shuffle(values)

    DESTINATION.mkdir(parents=True)
    try:
        for values in per_stratum.values():
            train_end = round(len(values) * 0.70)
            val_count = max(1, round(len(values) * 0.15))
            val_end = train_end + val_count
            partitions = {
                "train": values[:train_end],
                "val": values[train_end:val_end],
                "test": values[val_end:],
            }
            for split, split_samples in partitions.items():
                image_dir = DESTINATION / "images" / split
                label_dir = DESTINATION / "labels" / split
                image_dir.mkdir(parents=True, exist_ok=True)
                label_dir.mkdir(parents=True, exist_ok=True)
                for digest, sample in split_samples:
                    image_name = f"{digest}{sample.image.suffix.lower()}"
                    shutil.copy2(sample.image, image_dir / image_name)
                    label_text = "".join(
                        f"{class_ids[box_class]} "
                        + " ".join(f"{value:.8f}" for value in box)
                        + "\n"
                        for box_class, box in sample.boxes
                        if box_class in class_ids
                    )
                    (label_dir / f"{Path(image_name).stem}.txt").write_text(
                        label_text, encoding="utf-8"
                    )
                    split_image_counts[split] += 1
                    split_counts[split].update(
                        {
                            box_class
                            for box_class, _ in sample.boxes
                            if box_class in class_ids
                        }
                    )

        CONFIG.parent.mkdir(parents=True, exist_ok=True)
        CONFIG.write_text(write_dataset_yaml(class_names), encoding="utf-8")
    except Exception:
        shutil.rmtree(DESTINATION, ignore_errors=True)
        if CONFIG.exists():
            CONFIG.unlink()
        raise

    print(f"Prepared dataset: {DESTINATION}")
    print(f"Created training config: {CONFIG}")
    print(f"Classes retained: {len(class_names)} / {len(counts)}")
    print(f"Excluded images in conflicting cross-class duplicate groups: {conflicting_duplicate_images}")
    print(f"Same-class duplicate copies removed: {duplicate_images_removed}")
    print(f"Minimum unique images per class: {min_images_per_class}")
    for split in SPLITS:
        print(f"{split}: {split_image_counts[split]} images")
        print("  " + ", ".join(f"{name}={split_counts[split][name]}" for name in class_names))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert the animal species data to validated, deduplicated YOLO format."
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument(
        "--min-images-per-class",
        type=int,
        default=40,
        help="Drop classes with too few unique images to support validation and test splits.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Seed for deterministic splits.")
    parser.add_argument(
        "--no-african",
        action="store_true",
        help="Do not add the previously prepared African Wildlife source data.",
    )
    args = parser.parse_args()
    prepare(args.source, args.min_images_per_class, args.seed, not args.no_african)


if __name__ == "__main__":
    main()
