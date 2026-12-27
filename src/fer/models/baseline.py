"""A compact, modular convolutional baseline for FER-2013."""

import tensorflow as tf


def build_baseline_cnn(
    input_shape: tuple[int, int, int] = (48, 48, 1),
    num_classes: int = 7,
) -> tf.keras.Model:
    """Build and compile a baseline CNN with a multiclass softmax head."""
    inputs = tf.keras.Input(shape=input_shape, name="face")
    x = inputs
    for block, filters in enumerate((32, 64, 128), start=1):
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", use_bias=False, name=f"conv_{block}a")(x)
        x = tf.keras.layers.BatchNormalization(name=f"bn_{block}a")(x)
        x = tf.keras.layers.Activation("relu", name=f"relu_{block}a")(x)
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", use_bias=False, name=f"conv_{block}b")(x)
        x = tf.keras.layers.BatchNormalization(name=f"bn_{block}b")(x)
        x = tf.keras.layers.Activation("relu", name=f"relu_{block}b")(x)
        x = tf.keras.layers.MaxPooling2D(pool_size=2, name=f"pool_{block}")(x)
        x = tf.keras.layers.Dropout(0.25, name=f"dropout_{block}")(x)
    x = tf.keras.layers.GlobalAveragePooling2D(name="global_average_pool")(x)
    x = tf.keras.layers.Dense(128, activation="relu", name="dense_features")(x)
    x = tf.keras.layers.Dropout(0.4, name="classifier_dropout")(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="expression")(x)
    model = tf.keras.Model(inputs, outputs, name="fer_baseline_cnn")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
