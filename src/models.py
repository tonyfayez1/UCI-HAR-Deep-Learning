"""Model builders for the four mandatory HAR experiments.

All models take raw, normalised inertial windows of shape ``(128, 9)``
(128 time steps = 2.56 s at 50 Hz, 9 sensor channels) and output a softmax
over the 6 activity classes.

    Exp 1  build_cnn_baseline          1D-CNN baseline
    Exp 2  build_lstm_baseline         stacked-LSTM baseline
    Exp 3  build_cnn_lstm              proposed hybrid CNN-LSTM
    Exp 4  build_improved_cnn_lstm     CNN-BiLSTM + BatchNorm + SpatialDropout1D + L2

Run ``python -m src.models`` for a self-test (output shapes + parameter counts).
"""

from tensorflow.keras import layers, models, regularizers

DEFAULT_INPUT_SHAPE = (128, 9)
DEFAULT_NUM_CLASSES = 6


def build_cnn_baseline(input_shape=DEFAULT_INPUT_SHAPE, num_classes=DEFAULT_NUM_CLASSES):
    """Experiment 1 - pure 1D-CNN baseline.

    Captures local, short-term motion motifs across the 9 sensor channels.
    (128, 9) -> Conv1D(64) -> MaxPool (64, 64) -> Conv1D(128) -> GAP (128)
             -> Dropout -> Dense(64) -> Softmax(6)
    """
    return models.Sequential(
        [
            layers.Input(shape=input_shape),
            layers.Conv1D(64, kernel_size=3, activation="relu", padding="same"),
            layers.MaxPooling1D(pool_size=2),
            layers.Conv1D(128, kernel_size=3, activation="relu", padding="same"),
            layers.GlobalAveragePooling1D(),
            layers.Dropout(0.3),
            layers.Dense(64, activation="relu"),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="Exp1_1D_CNN_Baseline",
    )


def build_lstm_baseline(input_shape=DEFAULT_INPUT_SHAPE, num_classes=DEFAULT_NUM_CLASSES):
    """Experiment 2 - pure stacked-LSTM baseline.

    Models long-range temporal dependencies directly over all 128 raw steps.
    (128, 9) -> LSTM(64, seq) -> Dropout -> LSTM(64) -> Dropout
             -> Dense(64) -> Softmax(6)
    """
    return models.Sequential(
        [
            layers.Input(shape=input_shape),
            layers.LSTM(64, return_sequences=True),
            layers.Dropout(0.3),
            layers.LSTM(64, return_sequences=False),
            layers.Dropout(0.3),
            layers.Dense(64, activation="relu"),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="Exp2_LSTM_Baseline",
    )


def build_cnn_lstm(input_shape=DEFAULT_INPUT_SHAPE, num_classes=DEFAULT_NUM_CLASSES):
    """Experiment 3 - proposed hybrid CNN-LSTM.

    Conv1D + MaxPooling1D act as a local feature extractor / noise filter and
    compress 128 raw steps into 64 higher-level steps; an LSTM then models the
    sequence of transitions over those features.
    (128, 9) -> Conv1D(64) -> Conv1D(128) -> MaxPool (64, 128) -> Dropout
             -> LSTM(64) -> Dropout -> Dense(64) -> Softmax(6)
    """
    return models.Sequential(
        [
            layers.Input(shape=input_shape),
            layers.Conv1D(64, kernel_size=3, activation="relu", padding="same"),
            layers.Conv1D(128, kernel_size=3, activation="relu", padding="same"),
            layers.MaxPooling1D(pool_size=2),
            layers.Dropout(0.3),
            layers.LSTM(64, return_sequences=False),
            layers.Dropout(0.3),
            layers.Dense(64, activation="relu"),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="Exp3_Proposed_CNN_LSTM",
    )


def build_improved_cnn_lstm(input_shape=DEFAULT_INPUT_SHAPE, num_classes=DEFAULT_NUM_CLASSES):
    """Experiment 4 - improved CNN-BiLSTM.

    Wider receptive field (k=5), BatchNorm after each Conv1D (reduces covariate
    shift between subjects), SpatialDropout1D (prevents feature-map
    co-adaptation), a Bidirectional LSTM (forward + backward context inside the
    2.56 s window) and an L2-regularised dense head.
    Train with ReduceLROnPlateau (``use_lr_scheduler=True`` in train.py).
    """
    return models.Sequential(
        [
            layers.Input(shape=input_shape),
            layers.Conv1D(filters=64, kernel_size=5, padding="same", use_bias=False),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.SpatialDropout1D(0.2),
            layers.Conv1D(filters=128, kernel_size=3, padding="same", use_bias=False),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.MaxPooling1D(pool_size=2),
            layers.Dropout(0.3),
            layers.Bidirectional(layers.LSTM(64, return_sequences=False)),
            layers.Dropout(0.35),
            layers.Dense(64, activation="relu", kernel_regularizer=regularizers.l2(1e-4)),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="Exp4_Improved_CNN_BiLSTM",
    )


ARCHITECTURE_DIAGRAMS = {
    "Exp3_Proposed_CNN_LSTM": """\
Exp 3 - Proposed Hybrid CNN-LSTM
--------------------------------------------------------------
 Input                      (128, 9)
   | Conv1D(64, k=3, ReLU, same)
   v                        (128, 64)
   | Conv1D(128, k=3, ReLU, same)
   v                        (128, 128)
   | MaxPooling1D(2)        <- 128 raw steps compressed to 64
   v                        (64, 128)
   | Dropout(0.3)
   | LSTM(64)               <- sequence modelling over 64 feature steps
   v                        (64)
   | Dropout(0.3)
   | Dense(64, ReLU)
   v                        (64)
   | Dense(6, Softmax)
   v                        (6)
""",
    "Exp4_Improved_CNN_BiLSTM": """\
Exp 4 - Improved CNN-BiLSTM
--------------------------------------------------------------
 Input                      (128, 9)
   | Conv1D(64, k=5, same, no bias) -> BatchNorm -> ReLU
   v                        (128, 64)
   | SpatialDropout1D(0.2)
   | Conv1D(128, k=3, same, no bias) -> BatchNorm -> ReLU
   v                        (128, 128)
   | MaxPooling1D(2)        <- 128 steps compressed to 64
   v                        (64, 128)
   | Dropout(0.3)
   | Bidirectional(LSTM(64))  <- forward + backward context
   v                        (128)
   | Dropout(0.35)
   | Dense(64, ReLU, L2=1e-4)
   v                        (64)
   | Dense(6, Softmax)
   v                        (6)
""",
}


def get_architecture_diagram(name=None):
    """Return the ASCII flow diagram(s) with tensor shapes at every layer.

    ``name`` may be a model name (e.g. ``"Exp4_Improved_CNN_BiLSTM"``); with
    ``None`` all diagrams are returned, separated by a blank line.
    """
    if name is not None:
        return ARCHITECTURE_DIAGRAMS[name]
    return "\n".join(ARCHITECTURE_DIAGRAMS.values())


def print_model_summaries(model_list):
    """Print the diagram (when available) and ``model.summary()`` for each model."""
    for m in model_list:
        if m.name in ARCHITECTURE_DIAGRAMS:
            print(ARCHITECTURE_DIAGRAMS[m.name])
        m.summary()
        print()


if __name__ == "__main__":
    builders = [
        build_cnn_baseline,
        build_lstm_baseline,
        build_cnn_lstm,
        build_improved_cnn_lstm,
    ]
    for build in builders:
        net = build()
        assert net.output_shape == (None, DEFAULT_NUM_CLASSES), (net.name, net.output_shape)
        print(f"{net.name:28s} output={net.output_shape} params={net.count_params():,}")
    print(get_architecture_diagram())
    print("All 4 models built OK.")
