"""Model registry for interchangeable FER architectures."""

from collections.abc import Callable

import tensorflow as tf

from fer.models.baseline import build_baseline_cnn

MODEL_BUILDERS: dict[str, Callable[..., tf.keras.Model]] = {
    "baseline_cnn": build_baseline_cnn,
}


def build_model(name: str, input_shape: tuple[int, int, int] = (48, 48, 1), num_classes: int = 7):
    """Construct a registered architecture by name."""
    try:
        builder = MODEL_BUILDERS[name]
    except KeyError as exc:
        raise ValueError(f"Unknown model '{name}'. Available models: {', '.join(MODEL_BUILDERS)}") from exc
    return builder(input_shape=input_shape, num_classes=num_classes)
