"""Training loop shared by all four experiments."""

import os

from tensorflow.keras import callbacks, optimizers


def compile_and_train(
    model,
    X_train,
    y_train,
    X_val,
    y_val,
    learning_rate=1e-3,
    batch_size=64,
    epochs=35,
    patience=6,
    save_path=None,
    use_lr_scheduler=False,
):
    """Compile ``model`` and fit it with EarlyStopping (best weights restored).

    Args:
        use_lr_scheduler: also add ReduceLROnPlateau (Experiment 4).
        save_path: when given, the best model (by val_loss) is checkpointed there.

    Returns:
        The Keras ``History`` object.
    """
    model.compile(
        optimizer=optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    cb_list = [
        callbacks.EarlyStopping(
            monitor="val_loss", patience=patience, restore_best_weights=True, verbose=1
        )
    ]
    if use_lr_scheduler:
        cb_list.append(
            callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5, verbose=1
            )
        )
    if save_path:
        parent = os.path.dirname(save_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        cb_list.append(
            callbacks.ModelCheckpoint(
                filepath=save_path, monitor="val_loss", save_best_only=True, verbose=0
            )
        )

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        batch_size=batch_size,
        epochs=epochs,
        callbacks=cb_list,
        verbose=1,
    )
    return history
