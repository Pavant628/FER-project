"""Training, test evaluation, plots, and reproducible result artifacts."""

from __future__ import annotations

import json
import platform
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from fer import CLASS_NAMES
from fer.data import load_split
from fer.models import build_model
from fer.preprocessing import normalize_images


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, object]:
    """Return accuracy and per-class, macro, and weighted classification metrics."""
    labels = np.arange(len(CLASS_NAMES))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    macro = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    weighted = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=list(CLASS_NAMES),
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(macro[0]),
        "recall_macro": float(macro[1]),
        "f1_macro": float(macro[2]),
        "precision_weighted": float(weighted[0]),
        "recall_weighted": float(weighted[1]),
        "f1_weighted": float(weighted[2]),
        "per_class": {
            name: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
            }
            for index, name in enumerate(CLASS_NAMES)
        },
        "classification_report": report,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def _save_history_plot(history: tf.keras.callbacks.History, path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    for axis, key, title in (
        (axes[0], "accuracy", "Accuracy"),
        (axes[1], "loss", "Loss"),
    ):
        axis.plot(history.history[key], label="Training")
        axis.plot(history.history[f"val_{key}"], label="Validation")
        axis.set(title=title, xlabel="Epoch", ylabel=title)
        axis.legend()
        axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _save_confusion_matrix(matrix: list[list[int]], path: Path) -> None:
    figure, axis = plt.subplots(figsize=(8, 7))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set(
        xticks=np.arange(len(CLASS_NAMES)),
        yticks=np.arange(len(CLASS_NAMES)),
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        xlabel="Predicted label",
        ylabel="True label",
        title="FER-2013 PublicTest confusion matrix",
    )
    plt.setp(axis.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")
    threshold = max(max(row) for row in matrix) / 2
    for row in range(len(CLASS_NAMES)):
        for column in range(len(CLASS_NAMES)):
            axis.text(
                column,
                row,
                str(matrix[row][column]),
                ha="center",
                va="center",
                color="white" if matrix[row][column] > threshold else "black",
            )
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def train_and_evaluate(
    data_dir: str | Path,
    artifact_dir: str | Path,
    epochs: int = 50,
    batch_size: int = 64,
    model_name: str = "baseline_cnn",
    seed: int = 42,
) -> dict[str, object]:
    """Train using train/validation only, then evaluate once on the held-out test split."""
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive integers.")
    tf.keras.utils.set_random_seed(seed)
    destination = Path(artifact_dir)
    destination.mkdir(parents=True, exist_ok=True)
    train_x, train_y = load_split(data_dir, "train")
    val_x, val_y = load_split(data_dir, "validation")
    test_x, test_y = load_split(data_dir, "test")

    model = build_model(model_name)
    checkpoint = destination / "best_model.keras"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            checkpoint, monitor="val_loss", save_best_only=True, verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=8, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.CSVLogger(destination / "training_log.csv"),
    ]
    history = model.fit(
        normalize_images(train_x),
        train_y,
        validation_data=(normalize_images(val_x), val_y),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        shuffle=True,
        verbose=2,
    )
    if not checkpoint.is_file():
        raise RuntimeError("Training finished without producing a best-validation checkpoint.")
    # Reload the best validation-loss checkpoint before the one-time held-out test evaluation.
    model = tf.keras.models.load_model(checkpoint)
    probabilities = model.predict(normalize_images(test_x), batch_size=batch_size, verbose=0)
    predictions = np.argmax(probabilities, axis=1)
    results = calculate_metrics(test_y, predictions)
    results["evaluation"] = {
        "dataset": "FER-2013 PublicTest",
        "examples": int(len(test_y)),
        "best_validation_loss_epoch": int(np.argmin(history.history["val_loss"]) + 1),
        "epochs_completed": int(len(history.history["loss"])),
        "epochs_requested": epochs,
        "batch_size": batch_size,
        "model": model_name,
        "seed": seed,
        "tensorflow_version": tf.__version__,
        "python_version": platform.python_version(),
        "visible_gpu_devices": [device.name for device in tf.config.list_physical_devices("GPU")],
    }
    (destination / "evaluation.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    report_text = classification_report(
        test_y,
        predictions,
        labels=np.arange(len(CLASS_NAMES)),
        target_names=list(CLASS_NAMES),
        zero_division=0,
    )
    (destination / "classification_report.txt").write_text(report_text, encoding="utf-8")
    _save_history_plot(history, destination / "training_history.png")
    _save_confusion_matrix(results["confusion_matrix"], destination / "confusion_matrix.png")
    return results
