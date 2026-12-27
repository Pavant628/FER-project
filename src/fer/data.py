"""FER-2013 CSV loading and leakage-safe dataset preparation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from fer import CLASS_NAMES

IMAGE_SHAPE = (48, 48)
PIXEL_COUNT = IMAGE_SHAPE[0] * IMAGE_SHAPE[1]
RANDOM_SEED = 42


def _read_fer_csv(csv_path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(csv_path)
    required = {"emotion", "pixels", "Usage"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"FER-2013 CSV is missing required columns: {', '.join(sorted(missing))}")
    if frame.empty:
        raise ValueError("FER-2013 CSV contains no examples.")
    if frame["emotion"].isna().any() or frame["pixels"].isna().any() or frame["Usage"].isna().any():
        raise ValueError("FER-2013 CSV contains missing labels, pixels, or Usage values.")
    labels = pd.to_numeric(frame["emotion"], errors="coerce")
    if labels.isna().any() or not labels.between(0, len(CLASS_NAMES) - 1).all():
        raise ValueError("FER-2013 emotion labels must be integer IDs from 0 through 6.")
    if not np.equal(labels.to_numpy(), np.floor(labels.to_numpy())).all():
        raise ValueError("FER-2013 emotion labels must be integer IDs from 0 through 6.")
    return frame.assign(emotion=labels.astype(np.int64), Usage=frame["Usage"].astype(str).str.strip())


def _decode_pixels(pixels: pd.Series) -> np.ndarray:
    decoded: list[np.ndarray] = []
    for row_number, value in enumerate(pixels, start=1):
        try:
            row = np.fromstring(value, dtype=np.int16, sep=" ")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid pixel values on CSV data row {row_number}.") from exc
        if row.size != PIXEL_COUNT:
            raise ValueError(
                f"Expected {PIXEL_COUNT} pixel values on CSV data row {row_number}, got {row.size}."
            )
        if np.any((row < 0) | (row > 255)):
            raise ValueError(f"Pixel values must be between 0 and 255 on CSV data row {row_number}.")
        decoded.append(row.astype(np.uint8).reshape(IMAGE_SHAPE))
    return np.stack(decoded)


def prepare_dataset(
    csv_path: str | Path,
    output_dir: str | Path,
    validation_fraction: float = 0.1,
    seed: int = RANDOM_SEED,
) -> dict[str, object]:
    """Create train/validation arrays from Training and test arrays from PublicTest."""
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1.")
    frame = _read_fer_csv(csv_path)
    allowed = {"Training", "PublicTest"}
    unexpected = sorted(set(frame["Usage"]) - allowed)
    if unexpected:
        raise ValueError(
            "Unexpected FER-2013 Usage value(s): "
            f"{', '.join(unexpected)}. Expected Training and PublicTest; PrivateTest is intentionally excluded."
        )

    training = frame.loc[frame["Usage"] == "Training"].reset_index(drop=True)
    test = frame.loc[frame["Usage"] == "PublicTest"].reset_index(drop=True)
    if training.empty or test.empty:
        raise ValueError("CSV must include non-empty Training and PublicTest partitions.")
    if set(training["emotion"]) != set(range(len(CLASS_NAMES))):
        raise ValueError("The Training partition must contain all seven expression classes.")
    if set(test["emotion"]) != set(range(len(CLASS_NAMES))):
        raise ValueError("The PublicTest partition must contain all seven expression classes.")
    train_idx, val_idx = train_test_split(
        np.arange(len(training)),
        test_size=validation_fraction,
        random_state=seed,
        stratify=training["emotion"].to_numpy(),
    )
    splits = {
        "train": training.iloc[train_idx],
        "validation": training.iloc[val_idx],
        "test": test,
    }

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    counts: dict[str, dict[str, int]] = {}
    for name, split in splits.items():
        images = _decode_pixels(split["pixels"])
        labels = split["emotion"].to_numpy(dtype=np.int64)
        np.savez_compressed(destination / f"{name}.npz", images=images, labels=labels)
        counts[name] = {
            CLASS_NAMES[class_id]: int(np.count_nonzero(labels == class_id))
            for class_id in range(len(CLASS_NAMES))
        }

    metadata: dict[str, object] = {
        "dataset": "FER-2013",
        "image_shape": list(IMAGE_SHAPE),
        "class_names": list(CLASS_NAMES),
        "seed": seed,
        "validation_fraction_of_training": validation_fraction,
        "source_partitions": {
            "train": "Training",
            "validation": "stratified subset of Training",
            "test": "PublicTest",
            "excluded": ["PrivateTest"],
        },
        "counts": counts,
    }
    (destination / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def load_split(data_dir: str | Path, split: str) -> tuple[np.ndarray, np.ndarray]:
    """Load one prepared split and verify its structure."""
    if split not in {"train", "validation", "test"}:
        raise ValueError(f"Unknown dataset split: {split}")
    path = Path(data_dir) / f"{split}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"Prepared {split} split not found: {path}")
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != {"images", "labels"}:
            raise ValueError(f"{path} must contain exactly 'images' and 'labels'.")
        images = archive["images"]
        labels = archive["labels"]
    if images.ndim != 3 or images.shape[1:] != IMAGE_SHAPE or labels.ndim != 1:
        raise ValueError(f"{path} has incompatible image or label dimensions.")
    if len(images) != len(labels) or not len(labels):
        raise ValueError(f"{path} has mismatched or empty images and labels.")
    if not np.isin(labels, np.arange(len(CLASS_NAMES))).all():
        raise ValueError(f"{path} contains labels outside the FER-2013 class range.")
    return images, labels.astype(np.int64, copy=False)
