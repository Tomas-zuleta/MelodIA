"""CNN architecture used as the primary MelodIA genre classifier."""

from __future__ import annotations

from . import __doc__ as _models_package_doc
from ..config import EXPECTED_LOG_MEL_SHAPE, NUM_CLASSES


def build_cnn_model(
    num_classes: int = NUM_CLASSES,
    input_shape: tuple[int, int, int] = EXPECTED_LOG_MEL_SHAPE,
    learning_rate: float = 1e-3,
):
    """Build and compile the baseline convolutional genre classifier.

    The architecture is an initial, documented baseline. Hyperparameters
    must be selected using the training and validation sets only; the test
    set must remain reserved for final evaluation.
    """
    if num_classes < 2:
        raise ValueError("The CNN requires at least two output classes.")
    if input_shape != EXPECTED_LOG_MEL_SHAPE:
        raise ValueError(
            f"CNN input shape must match {EXPECTED_LOG_MEL_SHAPE}; "
            f"received {input_shape}."
        )
    if learning_rate <= 0:
        raise ValueError("Learning rate must be greater than zero.")

    import tensorflow as tf

    inputs = tf.keras.Input(shape=input_shape, name="log_mel_input")
    x = inputs

    for block_index, filters in enumerate((32, 64, 128), start=1):
        x = tf.keras.layers.Conv2D(
            filters=filters,
            kernel_size=(3, 3),
            padding="same",
            use_bias=False,
            name=f"conv_{block_index}",
        )(x)
        x = tf.keras.layers.BatchNormalization(name=f"batch_norm_{block_index}")(x)
        x = tf.keras.layers.Activation("relu", name=f"relu_{block_index}")(x)
        x = tf.keras.layers.MaxPooling2D(
            pool_size=(2, 2),
            name=f"max_pool_{block_index}",
        )(x)

    x = tf.keras.layers.GlobalAveragePooling2D(name="global_average_pool")(x)
    x = tf.keras.layers.Dense(128, activation="relu", name="dense_features")(x)
    x = tf.keras.layers.Dropout(0.4, name="dropout")(x)
    outputs = tf.keras.layers.Dense(
        num_classes,
        activation="softmax",
        name="genre_probabilities",
    )(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="melodia_cnn")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
