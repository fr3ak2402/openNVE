"""Rain detection with a small convolutional network on images of the events.

The rain model of opennve.events.rain_model sees nine features of a period; when rain in storm
and wind looks in these numbers like leaves moving in the wind, it cannot tell them apart. The
rain CNN looks at the events themselves: per period (default 1 s) an image of the sensor
downsampled to width x height (default 320 x 180) with 1 + slices channels:

    channel 0       all events of the period (log of the count per pixel, 0 .. 1)
    channels 1 ..   slices short time slices of slice_ms (default 8 x 10 ms), evenly spread over the
                    period: in 10 ms a drop is a short streak, a leaf a small blob, so the network
                    can learn their shape, size, direction and spread from the data

and a few strided convolutions (with batch normalization and ReLU), global average and max pooling
and one output (sigmoid): the probability of rain. About 40 M multiply-adds per period: a few
milliseconds per second of events on a Raspberry Pi. It is trained with TensorFlow (augmented with
mirror images, the classes balanced, the best epoch on the validation periods) and written as
<name>.keras, <name>.tflite, <name>_int8.tflite and <name>.json (settings, threshold, period; the
file to give the step rain, which runs the .tflite with LiteRT):

    opennve rain-train "data/rain/*.h5" --validation "data/rain_check/*.h5" --network cnn \\
        --output models/rain_cnn.json
    {"type": "rain", "model": "../models/rain_cnn.json"}      (or rain_cnn_int8.tflite)

Python: train_rain_model(..., network="cnn"), cnn_input(window), CnnRainModel.load(path).
"""

from __future__ import annotations

import contextlib
import io
import json
import pathlib
import threading
import typing

import numpy as np

KIND = "opennve rain cnn"
FORMAT = 1
DEFAULT_IMAGE = {"width": 320, "height": 180, "slices": 8, "slice_ms": 10.0}

Say = typing.Callable[[str], None]


def image_settings(settings: typing.Optional[dict] = None) -> dict:
    """The image settings (width, height, slices, slice_ms) with defaults, checked."""
    settings = {**DEFAULT_IMAGE, **(settings or {})}
    unknown = set(settings) - set(DEFAULT_IMAGE)
    if unknown:
        raise ValueError(f"rain cnn: unknown image setting(s) {', '.join(sorted(unknown))}")
    for name in ("width", "height", "slices"):
        value = settings[name]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"rain cnn: {name} must be a positive integer")
    if settings["width"] < 32 or settings["height"] < 32:
        raise ValueError("rain cnn: width and height must be at least 32")
    if isinstance(settings["slice_ms"], bool) or not settings["slice_ms"] > 0:
        raise ValueError("rain cnn: slice_ms must be a number > 0")
    return settings


def cnn_input(window, width: int = 320, height: int = 180, slices: int = 8, slice_ms: float = 10.0) -> np.ndarray:
    """The image of an EventWindow for the rain CNN (height x width x (1 + slices), float16)."""
    image = np.zeros((height, width, 1 + slices), np.float32)
    events = window.polarity_events
    if not len(events):
        return image.astype(np.float16)
    x = np.minimum(events["x"].astype(np.int64) * width // max(int(window.width), 1), width - 1)
    y = np.minimum(events["y"].astype(np.int64) * height // max(int(window.height), 1), height - 1)
    index = y * width + x
    counts = np.bincount(index, minlength=width * height).reshape(height, width)
    image[:, :, 0] = np.minimum(np.log1p(counts) / np.log1p(64.0), 1.0)
    t = events["t"]
    if len(t) > 1 and np.any(t[1:] < t[:-1]):
        order = np.argsort(t, kind="stable")
        t, index = t[order], index[order]
    duration = max(int(window.end_t) - int(window.start_t), 1)
    slice_us = slice_ms * 1000.0
    for number in range(slices):
        middle = window.start_t + (number + 0.5) * duration / slices
        first, last = np.searchsorted(t, [middle - slice_us / 2, middle + slice_us / 2])
        if last > first:
            part = np.bincount(index[first:last], minlength=width * height).reshape(height, width)
            image[:, :, 1 + number] = np.minimum(part, 4) / 4.0
    return image.astype(np.float16)


def build_rain_cnn(height: int, width: int, channels: int, filters: int = 16):
    """The network: 5 strided 3 x 3 convolutions (filters, 1.5 x, 2 x, 3 x, 4 x), global average and
    max pooling, dropout, one output (sigmoid)."""
    import keras
    from keras import layers

    inputs = keras.Input((height, width, channels), name="rain_image")
    x = inputs
    for number, factor in enumerate((1, 1.5, 2, 3, 4), start=1):
        x = layers.Conv2D(int(filters * factor), 3, strides=2, padding="same", use_bias=False,
                          kernel_initializer="he_normal", name=f"conv{number}")(x)
        x = layers.BatchNormalization(momentum=0.9, name=f"conv{number}_bn")(x)
        x = layers.ReLU(name=f"conv{number}_relu")(x)
    pooled = layers.Concatenate(name="pool")([layers.GlobalAveragePooling2D(name="average")(x),
                                              layers.GlobalMaxPooling2D(name="max")(x)])
    pooled = layers.Dropout(0.3, name="dropout")(pooled)
    outputs = layers.Dense(1, activation="sigmoid", name="rain")(pooled)
    return keras.Model(inputs, outputs, name="rain_cnn")


@contextlib.contextmanager
def _quiet_native():
    """Silences what TensorFlow's converter writes to stderr from C++ (file descriptor 2)."""
    import os
    import sys

    try:
        sys.stderr.flush()
        saved = os.dup(2)
    except (OSError, ValueError):
        yield
        return
    try:
        with open(os.devnull, "w") as devnull:
            os.dup2(devnull.fileno(), 2)
            yield
    finally:
        os.dup2(saved, 2)
        os.close(saved)


def _interpreter(path):
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:  # TensorFlow alone
        import tensorflow as tf

        Interpreter = tf.lite.Interpreter
    return Interpreter(model_path=str(path), num_threads=1)


class CnnRainModel:
    """The rain CNN: probability of rain per period (its events as an image). Either in memory
    after training (keras) or loaded from the .json / .tflite (LiteRT)."""

    def __init__(self, image: dict, threshold: float = 0.5, period_ms: float = 1000.0, info: typing.Optional[dict] = None,
                 keras_model=None, tflite: typing.Optional[pathlib.Path] = None,
                 calibration: typing.Optional[np.ndarray] = None):
        self.image = image_settings(image)
        self.threshold = threshold
        self.period_ms = period_ms
        self.info = info or {}
        self.keras_model = keras_model
        self.tflite = pathlib.Path(tflite) if tflite else None
        self.calibration = calibration  # a few training images for the int8 model (save)
        self._lock = threading.Lock()
        self._interpreter = None
        self._rows = None
        if self.tflite is not None:
            self._interpreter = _interpreter(self.tflite)
            self._input = self._interpreter.get_input_details()[0]
            self._output = self._interpreter.get_output_details()[0]
            shape = tuple(int(value) for value in self._input["shape"][1:])
            expected = (self.image["height"], self.image["width"], 1 + self.image["slices"])
            if shape != expected:
                raise ValueError(f"rain cnn {self.tflite}: input {shape}, the settings say {expected}")

    @property
    def shape(self) -> tuple:
        return self.image["height"], self.image["width"], 1 + self.image["slices"]

    def images(self, windows) -> np.ndarray:
        return np.stack([cnn_input(window, **self.image) for window in windows])

    def probabilities_images(self, images: np.ndarray) -> np.ndarray:
        images = np.asarray(images, np.float32).reshape((-1,) + self.shape)
        if self._interpreter is None:
            with contextlib.redirect_stdout(io.StringIO()):
                return np.asarray(self.keras_model.predict(images, batch_size=64, verbose=0)).reshape(-1)
        results = []
        with self._lock:
            for image in images:  # one at a time: the live view and the step judge one period
                if self._rows != 1:
                    self._interpreter.resize_tensor_input(self._input["index"], [1, *self.shape])
                    self._interpreter.allocate_tensors()
                    self._rows = 1
                self._interpreter.set_tensor(self._input["index"], image[None])
                self._interpreter.invoke()
                results.append(float(np.array(self._interpreter.get_tensor(self._output["index"])).reshape(-1)[0]))
        return np.array(results, np.float32)

    def probability_of(self, features: dict, window=None) -> float:
        """Probability of rain of a period (needs its window)."""
        if window is None:
            raise ValueError("the rain cnn needs the events of the period")
        return float(self.probabilities_images(cnn_input(window, **self.image)[None])[0])

    def row_probabilities(self, rows: typing.Sequence[dict]) -> np.ndarray:
        if not rows:
            return np.zeros(0, np.float32)
        return self.probabilities_images(np.stack([row["image"] for row in rows]))

    def to_dict(self, tflite_name: str) -> dict:
        return {"format": FORMAT, "kind": KIND, "tflite": tflite_name, "image": self.image,
                "threshold": float(self.threshold), "period_ms": float(self.period_ms), "info": self.info}

    def save(self, path) -> pathlib.Path:
        """Writes <name>.json, <name>.keras, <name>.tflite and <name>_int8.tflite (needs the keras
        model: after training)."""
        import tensorflow as tf

        if self.keras_model is None:
            raise ValueError("only a trained rain cnn can be saved (the files exist already)")
        path = pathlib.Path(path).with_suffix(".json")
        path.parent.mkdir(parents=True, exist_ok=True)
        stem = path.with_suffix("")
        self.keras_model.save(stem.with_suffix(".keras"))
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()), _quiet_native():
            converter = tf.lite.TFLiteConverter.from_keras_model(self.keras_model)
            stem.with_suffix(".tflite").write_bytes(converter.convert())
            files = {"keras": str(stem.with_suffix(".keras")), "tflite": str(stem.with_suffix(".tflite"))}
            if self.calibration is not None and len(self.calibration):
                calibration = np.asarray(self.calibration, np.float32)

                def representative():
                    for image in calibration:
                        yield [image[None]]

                converter = tf.lite.TFLiteConverter.from_keras_model(self.keras_model)
                converter.optimizations = [tf.lite.Optimize.DEFAULT]
                converter.representative_dataset = representative
                int8 = pathlib.Path(f"{stem}_int8.tflite")
                int8.write_bytes(converter.convert())
                files["int8"] = str(int8)
        self.info["files"] = files
        path.write_text(json.dumps(self.to_dict(stem.with_suffix(".tflite").name), indent=1) + "\n")
        return path

    @classmethod
    def load(cls, path, tflite: typing.Optional[pathlib.Path] = None) -> "CnnRainModel":
        """From the .json (its .tflite, or tflite: another one, for instance the int8 model)."""
        path = pathlib.Path(path)
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError) as error:
            raise ValueError(f"rain cnn {path}: {error}") from error
        if data.get("kind") != KIND or data.get("format") != FORMAT:
            raise ValueError(f"rain cnn {path}: not an openNVE rain cnn (format 1)")
        model_file = pathlib.Path(tflite) if tflite else path.parent / data["tflite"]
        if not model_file.exists():
            raise ValueError(f"rain cnn {path}: {model_file.name} not found")
        return cls(data["image"], float(data["threshold"]), float(data.get("period_ms", 1000.0)),
                   dict(data.get("info") or {}), tflite=model_file)


def train_rain_cnn(train_rows: typing.Sequence[dict], validation_rows: typing.Sequence[dict], image: dict,
                   period_ms: float, epochs: int = 20, batch_size: int = 32, filters: int = 16,
                   learning_rate: float = 1e-3, seed: int = 0, say: typing.Optional[Say] = None) -> CnnRainModel:
    """Trains the rain CNN on the images of the periods (row["image"]); the best epoch by the F1
    of the validation periods (by the loss without any)."""
    import keras
    import tensorflow as tf

    keras.utils.set_random_seed(seed)
    images = np.stack([row["image"] for row in train_rows])
    targets = np.array([row["target"] for row in train_rows], np.float32)
    positives = max(float(targets.sum()), 1.0)
    negatives = max(float(len(targets) - targets.sum()), 1.0)
    weights = {0: len(targets) / (2 * negatives), 1: len(targets) / (2 * positives)}
    check_images = np.stack([row["image"] for row in validation_rows]) if validation_rows else None
    check_targets = np.array([row["target"] for row in validation_rows], bool) if validation_rows else None

    network = build_rain_cnn(*images.shape[1:], filters=filters)
    steps = max(1, int(np.ceil(len(images) / batch_size)))
    schedule = keras.optimizers.schedules.CosineDecay(learning_rate, steps * epochs, alpha=0.05)
    network.compile(optimizer=keras.optimizers.Adam(schedule), loss="binary_crossentropy")

    def augment(image, target):
        image = tf.image.random_flip_left_right(image)  # rain slanted to either side
        return image, target

    data = (tf.data.Dataset.from_tensor_slices((images, targets)).shuffle(len(images), seed=seed)
            .map(lambda image, target: (tf.cast(image, tf.float32), target)).map(augment)
            .batch(batch_size).prefetch(2))
    best, best_weights = None, None
    model = CnnRainModel(image, 0.5, period_ms, keras_model=network)
    for epoch in range(1, epochs + 1):
        history = network.fit(data, epochs=1, class_weight=weights, verbose=0)
        loss = float(history.history["loss"][-1])
        if check_images is not None:
            predicted = model.probabilities_images(check_images) >= 0.5
            tp = float(np.sum(predicted & check_targets))
            precision = tp / max(float(predicted.sum()), 1.0)
            recall = tp / max(float(check_targets.sum()), 1.0)
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            accuracy = float(np.mean(predicted == check_targets))
            score = (f1 + accuracy) / 2
            text = f"F1 {f1 * 100:.1f} %, accuracy {accuracy * 100:.1f} %"
        else:
            score, text = -loss, ""
        if best is None or score > best:
            best, best_weights = score, network.get_weights()
        if say:
            say(f"epoch {epoch}/{epochs}: loss {loss:.4f}" + (f", checked: {text}" if text else ""))
    network.set_weights(best_weights)
    rng = np.random.default_rng(seed)
    model.calibration = images[rng.choice(len(images), min(200, len(images)), replace=False)].astype(np.float32)
    return model
