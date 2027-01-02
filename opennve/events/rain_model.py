"""Rain detection with a trained model: which periods of events are rainy.

The rule-based detection (opennve.events.rain) judges a period by thresholds on its features,
which have to be set by hand and depend on the sensor, the lens and the scene. A rain model
learns that decision from labeled recordings instead: the same features of a period (event rate,
coverage, alignment, angle, streaks, similarity, motion, verticality, fall) go through a small
neural network (an MLP with one hidden layer, in numpy: no TensorFlow to train or to run, fast
enough for the live view and a Raspberry Pi), which gives the probability of rain.

What is rain in the training data, per period (period_ms, default 1000):

- recordings with a table of sections (dataset "abschnitte" or "sections": t_start_us /
  start_us, t_ende_us / end_us, regen_mm_h / rain_mm_h): a period inside a section with at least
  min_mm_h of rain is rainy, one inside a dry section is dry; periods across two sections are left
  out (they are neither);
- otherwise recordings with event labels: a period is rainy if at least min_share of its events
  have a rain label (rain_labels, default 1);
- recordings given as rain=[...] or dry=[...] are rainy or dry as a whole (whatever their table
  or labels say).

The periods overlap (a new one every step_ms, default 250) for more training data. Validation:
on other recordings (validation) or on the last 20 % of each training recording (whole sections
of time, so that overlapping periods are not on both sides).

    model, report = train_rain_model(["rain1.h5"], validation=["rain2.h5"])
    model.save("models/rain.json")
    # in a workflow: {"type": "rain", "model": "../models/rain.json"}

The model can also be written as TensorFlow Lite (RainModel.to_tflite, opennve rain-export, or
opennve rain-train writes it next to the .json): a network of 9 inputs, a dense layer (tanh) and
one output (sigmoid), with the normalization of the features built into the first layer. The step
rain and load_rain_model take the .tflite as well (threshold and period from the .json of the same
name, if there is one).

Python: train_rain_model(...), RainModel.load(path).probability(features), evaluate_rain_model(...),
load_rain_model(path) (.json or .tflite).
"""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import datetime
import io
import json
import os
import pathlib
import threading
import typing

import numpy as np

from .rain import RainConfig, is_rainy, rain_features

FORMAT = 1
KIND = "opennve rain model"
# the features of a period as the model sees them (rate and streaks logarithmic, the angle as |angle|)
MODEL_FEATURES = ("log_rate", "coverage", "alignment", "abs_angle", "log_streaks", "similarity", "motion",
                  "verticality", "fall")
SECTION_FIELDS = {"start": ("t_start_us", "start_us", "start"), "end": ("t_ende_us", "end_us", "end"),
                  "rain": ("regen_mm_h", "rain_mm_h", "rain")}

Say = typing.Callable[[str], None]


def feature_vector(features: dict) -> np.ndarray:
    """The model's inputs from the features of rain_features."""
    get = lambda name: float(features.get(name, 0.0) or 0.0)  # noqa: E731
    return np.array([np.log1p(max(get("rate"), 0.0)), get("coverage"), get("alignment"), abs(get("angle")) / 90.0,
                     np.log1p(max(get("streaks"), 0.0)), get("similarity"), get("motion"), get("verticality"),
                     get("fall")], np.float32)


@dataclasses.dataclass
class RainModel:
    """Features -> MLP (one hidden layer, tanh) -> probability of rain; rainy from threshold."""

    mean: np.ndarray
    scale: np.ndarray
    w1: np.ndarray
    b1: np.ndarray
    w2: np.ndarray
    b2: float
    threshold: float = 0.5
    period_ms: float = 1000.0
    info: dict = dataclasses.field(default_factory=dict)

    def probabilities(self, vectors: np.ndarray) -> np.ndarray:
        hidden = np.tanh(((np.asarray(vectors, np.float32) - self.mean) / self.scale) @ self.w1 + self.b1)
        logits = hidden @ self.w2 + self.b2
        return 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))

    def probability(self, features: dict) -> float:
        """Probability of rain for the features of one period."""
        return float(self.probabilities(feature_vector(features)[None])[0])

    def rainy(self, features: dict, threshold: typing.Optional[float] = None) -> bool:
        return self.probability(features) >= (self.threshold if threshold is None else threshold)

    def probability_of(self, features: dict, window=None) -> float:
        """Probability of rain of a period (this model needs only its features)."""
        return self.probability(features)

    def row_probabilities(self, rows: typing.Sequence[dict]) -> np.ndarray:
        if not rows:
            return np.zeros(0, np.float32)
        return self.probabilities(np.stack([feature_vector(row["features"]) for row in rows]))

    def to_dict(self) -> dict:
        return {"format": FORMAT, "kind": KIND, "features": list(MODEL_FEATURES), "threshold": float(self.threshold),
                "period_ms": float(self.period_ms), "mean": self.mean.tolist(), "scale": self.scale.tolist(),
                "w1": self.w1.tolist(), "b1": self.b1.tolist(), "w2": self.w2.tolist(), "b2": float(self.b2),
                "info": self.info}

    def save(self, path) -> pathlib.Path:
        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=1) + "\n")
        return path

    @classmethod
    def from_dict(cls, data: dict) -> "RainModel":
        if data.get("kind") != KIND or data.get("format") != FORMAT:
            raise ValueError("not an openNVE rain model (format 1)")
        if list(data.get("features", [])) != list(MODEL_FEATURES):
            raise ValueError("the rain model was trained with other features; train it again")
        array = lambda key: np.asarray(data[key], dtype=np.float32)  # noqa: E731
        return cls(mean=array("mean"), scale=array("scale"), w1=array("w1"), b1=array("b1"), w2=array("w2"),
                   b2=float(data["b2"]), threshold=float(data["threshold"]),
                   period_ms=float(data.get("period_ms", 1000.0)), info=dict(data.get("info") or {}))

    @classmethod
    def load(cls, path) -> "RainModel":
        try:
            return cls.from_dict(json.loads(pathlib.Path(path).read_text()))
        except (OSError, ValueError, KeyError) as error:
            raise ValueError(f"rain model {path}: {error}") from error

    def to_keras(self):
        """The same network as a Keras model: 9 features -> Dense (tanh) -> Dense (1, sigmoid), the
        normalization of the features folded into the first layer."""
        import keras
        from keras import layers

        w1 = (self.w1 / self.scale[:, None]).astype(np.float32)
        b1 = (self.b1 - (self.mean / self.scale) @ self.w1).astype(np.float32)
        inputs = keras.Input((len(MODEL_FEATURES),), name="rain_features")
        hidden = layers.Dense(w1.shape[1], activation="tanh", name="hidden")(inputs)
        outputs = layers.Dense(1, activation="sigmoid", name="rain")(hidden)
        model = keras.Model(inputs, outputs, name="rain_model")
        model.get_layer("hidden").set_weights([w1, b1])
        model.get_layer("rain").set_weights([self.w2.reshape(-1, 1).astype(np.float32),
                                             np.array([self.b2], np.float32)])
        return model

    def to_tflite(self, path) -> pathlib.Path:
        """Writes the model as TensorFlow Lite (float32; needs TensorFlow)."""
        import tensorflow as tf

        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            converter = tf.lite.TFLiteConverter.from_keras_model(self.to_keras())
            path.write_bytes(converter.convert())
        return path


class TfliteRainModel:
    """A rain model as TensorFlow Lite (from RainModel.to_tflite): probability(features) as
    RainModel; threshold and period_ms from the .json of the same name, if there is one."""

    def __init__(self, path, threshold: float = 0.5, period_ms: float = 1000.0, info: typing.Optional[dict] = None):
        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError:  # TensorFlow alone
            import tensorflow as tf

            Interpreter = tf.lite.Interpreter
        self.path = pathlib.Path(path)
        self.threshold = threshold
        self.period_ms = period_ms
        self.info = info or {}
        self._interpreter = Interpreter(model_path=str(self.path), num_threads=1)
        self._input = self._interpreter.get_input_details()[0]
        self._output = self._interpreter.get_output_details()[0]
        if int(self._input["shape"][-1]) != len(MODEL_FEATURES):
            raise ValueError(f"rain model {path}: {self._input['shape'][-1]} inputs, not the "
                             f"{len(MODEL_FEATURES)} rain features")
        self._rows = None
        self._lock = threading.Lock()

    def probabilities(self, vectors: np.ndarray) -> np.ndarray:
        vectors = np.asarray(vectors, np.float32).reshape(-1, len(MODEL_FEATURES))
        with self._lock:
            if self._rows != len(vectors):
                self._interpreter.resize_tensor_input(self._input["index"], [len(vectors), len(MODEL_FEATURES)])
                self._interpreter.allocate_tensors()
                self._rows = len(vectors)
            self._interpreter.set_tensor(self._input["index"], vectors)
            self._interpreter.invoke()
            return np.array(self._interpreter.get_tensor(self._output["index"])).reshape(-1)

    def probability(self, features: dict) -> float:
        return float(self.probabilities(feature_vector(features)[None])[0])

    def rainy(self, features: dict, threshold: typing.Optional[float] = None) -> bool:
        return self.probability(features) >= (self.threshold if threshold is None else threshold)

    def probability_of(self, features: dict, window=None) -> float:
        return self.probability(features)

    def row_probabilities(self, rows: typing.Sequence[dict]) -> np.ndarray:
        if not rows:
            return np.zeros(0, np.float32)
        return self.probabilities(np.stack([feature_vector(row["features"]) for row in rows]))


def _kind(path: pathlib.Path) -> typing.Optional[str]:
    try:
        return json.loads(path.read_text()).get("kind")
    except (OSError, ValueError, AttributeError):
        return None


def load_rain_model(path):
    """A rain model from a file: RainModel (.json of the MLP), CnnRainModel (.json of the rain
    cnn, or one of its .tflite files) or TfliteRainModel (.tflite of the MLP); ValueError."""
    from .rain_cnn import KIND as CNN_KIND, CnnRainModel

    path = pathlib.Path(path)
    if not path.exists():
        raise ValueError(f"rain model {path}: not found")
    if path.suffix.lower() != ".tflite":
        if _kind(path) == CNN_KIND:
            return CnnRainModel.load(path)
        return RainModel.load(path)
    stem = path.with_suffix("").name
    for suffix in ("_int8", "_float16"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
    companions = [path.with_suffix(".json"), path.parent / f"{stem}.json"]
    for companion in companions:
        if companion.exists() and _kind(companion) == CNN_KIND:
            return CnnRainModel.load(companion, tflite=path)
    threshold, period_ms, info = 0.5, 1000.0, {}
    for companion in companions:
        if companion.exists() and _kind(companion) == KIND:
            data = RainModel.load(companion)
            threshold, period_ms, info = data.threshold, data.period_ms, data.info
            break
    try:
        return TfliteRainModel(path, threshold, period_ms, info)
    except (ValueError, RuntimeError) as error:
        raise ValueError(f"rain model {path}: {error} (a rain cnn needs its .json next to it)") from error


# ------------------------------------------------------------------ training data


def read_sections(path) -> typing.Optional[np.ndarray]:
    """The table of sections of an HDF5 recording as an array (start_us, end_us, rain_mm_h), or
    None if it has none."""
    if pathlib.Path(path).suffix.lower() not in (".h5", ".hdf5"):
        return None
    import h5py

    with h5py.File(path, "r") as file:
        for name in ("abschnitte", "sections"):
            if name in file and isinstance(file[name], h5py.Dataset) and file[name].dtype.names:
                data = file[name][()]
                columns = {}
                for key, names in SECTION_FIELDS.items():
                    found = [field for field in names if field in data.dtype.names]
                    if not found:
                        raise ValueError(f"{path}: the table {name} has no column {' / '.join(names)}")
                    columns[key] = data[found[0]].astype(np.float64)
                return np.stack([columns["start"], columns["end"], columns["rain"]], axis=1)
    return None


def _period_target(start: int, end: int, events, sections, rain_labels, min_share: float,
                   min_mm_h: float, whole: typing.Optional[bool]):
    """True (rain), False (dry) or None (left out) for one period."""
    if whole is not None:  # --rain / --dry: the whole recording, whatever its table or labels say
        return whole
    if sections is not None:
        inside = np.flatnonzero((sections[:, 0] <= start) & (sections[:, 1] >= end))
        if not len(inside):
            return None  # across a border between two sections, or outside the table
        return bool(sections[inside[0], 2] >= min_mm_h)
    if events.dtype.names is None or "l" not in events.dtype.names:
        raise ValueError("no rain targets: the recording has no table of sections and no event labels "
                         "(give recordings with rain and without rain instead)")
    if not len(events):
        return False
    return bool(np.mean(np.isin(events["l"], rain_labels)) >= min_share)


def collect_periods(paths: typing.Sequence, period_ms: float = 1000.0, step_ms: float = 250.0,
                    config: typing.Optional[RainConfig] = None, rain_labels: typing.Sequence[int] = (1,),
                    min_share: float = 0.05, min_mm_h: float = 0.01, whole: typing.Optional[bool] = None,
                    max_periods: typing.Optional[int] = None, say: typing.Optional[Say] = None,
                    image: typing.Optional[dict] = None, spread: bool = False) -> list[dict]:
    """The features and targets of overlapping periods of the recordings: [{file, start_s, end_s,
    features, target (True / False), rain_mm_h (with sections), image (with image: the input of the
    rain cnn)}]. Periods without a target are left out. max_periods: at most this many per
    recording, the first ones, or with spread evenly spread over the whole recording (HDF5 files
    jump to them: quick for long recordings, and more variety than their first minutes)."""
    from ..recordings import open_recording
    from .rain_cnn import cnn_input
    from .window import EventWindow

    if step_ms <= 0 or period_ms <= 0 or period_ms % step_ms > 1e-6:
        raise ValueError("period_ms must be a multiple of step_ms (both > 0)")
    if spread and not max_periods:
        raise ValueError("spread needs max_periods (how many periods per recording)")
    config = config or RainConfig()
    parts_per_period = int(round(period_ms / step_ms))
    rows: list[dict] = []

    def row_of(name, parts, sections):
        first, last = parts[0], parts[-1]
        events = np.concatenate([part.polarity_events for part in parts])
        target = _period_target(first.start_t, last.end_t, events, sections, rain_labels, min_share, min_mm_h, whole)
        if target is None:
            return None
        period = EventWindow(first.camera, first.start_t, last.end_t, first.width, first.height, events)
        row = {"file": name, "start_s": first.start_t / 1e6, "end_s": last.end_t / 1e6,
               "features": rain_features(period, config), "target": target}
        if image is not None:
            row["image"] = cnn_input(period, **image)
        if sections is not None and whole is None:
            inside = np.flatnonzero((sections[:, 0] <= first.start_t) & (sections[:, 1] >= last.end_t))
            row["rain_mm_h"] = float(sections[inside[0], 2])
        return row

    for path in paths:
        name = os.path.basename(os.fspath(path))
        sections = read_sections(path)
        if say:
            say(f"reading {name}" + (f" ({len(sections)} sections)" if sections is not None else "")
                + (f", up to {max_periods} periods spread over it" if spread else ""))
        count = 0
        if spread:
            options = {"chunk_events": 50_000, "estimate_size": True} if pathlib.Path(path).suffix.lower() in (".h5", ".hdf5", ".h") else {}
            with open_recording(path, window={"duration_ms": step_ms}, **options) as recording:
                first_t, last_t = recording.time_range()
                span = max(0, last_t - first_t - 2 * period_ms * 1000)
                # never closer than step_ms: a short recording gives what it has, not max_periods copies
                places = max(1, min(int(max_periods), int(span // (step_ms * 1000)) + 1))
                for position in range(places):
                    target_t = first_t + span * (position + 0.5) / places
                    recording.seek(target_t)
                    parts: list = []
                    while len(parts) < parts_per_period:
                        windows = recording.read_windows(step_ms)
                        if windows is None:
                            break
                        parts += [window for window in windows if window.start_t >= target_t]
                    if len(parts) < parts_per_period:
                        break
                    row = row_of(name, parts[:parts_per_period], sections)
                    if row is not None:
                        rows.append(row)
                        count += 1
                    if say and (position + 1) % 200 == 0:
                        say(f"  {name}: {position + 1} of {places} places")
            continue
        recent: collections.deque = collections.deque(maxlen=parts_per_period)
        with open_recording(path, window={"duration_ms": step_ms}) as recording:
            for window in recording.windows():
                recent.append(window)
                if len(recent) < parts_per_period:
                    continue
                row = row_of(name, list(recent), sections)
                if row is None:
                    continue
                rows.append(row)
                count += 1
                if say and count % 200 == 0:
                    say(f"  {name}: {count} periods, {recent[-1].end_t / 1e6:.0f} s")
                if max_periods is not None and count >= max_periods:
                    break
    return rows


# ------------------------------------------------------------------ training and evaluation


def _scores(probabilities: np.ndarray, targets: np.ndarray, threshold: float) -> dict:
    predicted = probabilities >= threshold
    return _counts(predicted, targets)


def _counts(predicted: np.ndarray, targets: np.ndarray) -> dict:
    predicted, targets = np.asarray(predicted, bool), np.asarray(targets, bool)
    tp = int(np.sum(predicted & targets))
    fp = int(np.sum(predicted & ~targets))
    fn = int(np.sum(~predicted & targets))
    tn = int(np.sum(~predicted & ~targets))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tp + tn) / len(targets) if len(targets) else 0.0
    return {"periods": int(len(targets)), "rainy": int(targets.sum()), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": precision, "recall": recall, "f1": f1, "accuracy": accuracy}


def _by_intensity(rows: typing.Sequence[dict], predicted: np.ndarray) -> list[dict]:
    """Share of the periods judged rainy, per rain intensity of the sections (mm/h)."""
    groups: dict = collections.defaultdict(list)
    for row, value in zip(rows, predicted):
        if "rain_mm_h" in row:
            groups[round(row["rain_mm_h"], 3)].append(bool(value))
    return [{"rain_mm_h": key, "periods": len(values), "judged_rainy": float(np.mean(values))}
            for key, values in sorted(groups.items())]


def evaluate_rain_model(model, rows: typing.Sequence[dict],
                        config: typing.Optional[RainConfig] = None) -> dict:
    """Precision, recall, F1 and accuracy per period of the model (and of the thresholds of config,
    the rule-based detection, for comparison), and per rain intensity."""
    config = config or RainConfig()
    targets = np.array([row["target"] for row in rows], bool)
    result: dict = {}
    if model is not None:
        probabilities = model.row_probabilities(rows)
        predicted = probabilities >= model.threshold
        result["model"] = _counts(predicted, targets)
        result["model_by_intensity"] = _by_intensity(rows, predicted)
    rules = np.array([is_rainy(row["features"], config) for row in rows], bool)
    result["thresholds"] = _counts(rules, targets)
    result["thresholds_by_intensity"] = _by_intensity(rows, rules)
    return result


def _split(rows: list[dict], share: float = 0.2) -> tuple[list[dict], list[dict]]:
    """Training and validation periods: the last share of the time of every recording (periods
    that reach into it go to validation, so that overlapping periods are not on both sides)."""
    train, validation = [], []
    by_file: dict = collections.defaultdict(list)
    for row in rows:
        by_file[row["file"]].append(row)
    for file_rows in by_file.values():
        start = min(row["start_s"] for row in file_rows)
        end = max(row["end_s"] for row in file_rows)
        border = end - share * (end - start)
        for row in file_rows:
            (validation if row["end_s"] > border else train).append(row)
    return train, validation


def train_rain_model(recordings: typing.Sequence = (), validation: typing.Optional[typing.Sequence] = None,
                     rain: typing.Sequence = (), dry: typing.Sequence = (), period_ms: float = 1000.0,
                     step_ms: float = 250.0, config: typing.Optional[RainConfig] = None,
                     rain_labels: typing.Sequence[int] = (1,), min_share: float = 0.05, min_mm_h: float = 0.01,
                     hidden: int = 16, epochs: typing.Optional[int] = None, seed: int = 0,
                     max_periods: typing.Optional[int] = None, say: typing.Optional[Say] = None,
                     network: str = "mlp", image: typing.Optional[dict] = None, filters: int = 16,
                     batch_size: int = 32, learning_rate: float = 1e-3, spread: bool = False):
    """Trains a rain model; returns it and the report (periods, validation of the model and of the
    rule-based thresholds, per rain intensity). network: "mlp" (the nine features, numpy; epochs
    default 300) or "cnn" (images of the events, TensorFlow, see opennve.events.rain_cnn; epochs
    default 20; image: width, height, slices, slice_ms; save the model with model.save(path))."""
    from ..workflows.tile_filter import fit_mlp
    from .rain_cnn import image_settings, train_rain_cnn

    if network not in ("mlp", "cnn"):
        raise ValueError("network must be mlp or cnn")
    config = config or RainConfig()
    image = image_settings(image) if network == "cnn" else None
    epochs = epochs or (20 if network == "cnn" else 300)
    options = dict(period_ms=period_ms, step_ms=step_ms, config=config, rain_labels=list(rain_labels),
                   min_share=min_share, min_mm_h=min_mm_h, max_periods=max_periods, say=say, image=image,
                   spread=spread)
    rows = collect_periods(list(recordings), **options)
    rows += collect_periods(list(rain), whole=True, **options)
    rows += collect_periods(list(dry), whole=False, **options)
    if validation:
        train_rows, validation_rows = rows, collect_periods(list(validation), **options)
    else:
        train_rows, validation_rows = _split(rows)
    targets = np.array([row["target"] for row in train_rows], bool)
    if not len(train_rows) or targets.all() or not targets.any():
        raise ValueError(f"the training needs rainy and dry periods ({int(targets.sum())} rainy, "
                         f"{int((~targets).sum())} dry of {len(train_rows)})")
    if say:
        say(f"training on {len(train_rows)} periods ({int(targets.sum())} rainy), "
            f"checking on {len(validation_rows)}")
    if network == "cnn":
        model = train_rain_cnn(train_rows, validation_rows, image, period_ms, epochs=epochs, batch_size=batch_size,
                               filters=filters, learning_rate=learning_rate, seed=seed, say=say)
    else:
        vectors = np.stack([feature_vector(row["features"]) for row in train_rows])
        mlp = fit_mlp(vectors, targets, hidden=hidden, epochs=epochs, seed=seed, batch_size=256, learning_rate=0.01)
        model = RainModel(mean=mlp.mean, scale=mlp.scale, w1=mlp.w1, b1=mlp.b1, w2=mlp.w2, b2=mlp.b2, threshold=0.5,
                          period_ms=period_ms)
    report = {
        "trained": datetime.datetime.now().isoformat(timespec="seconds"), "network": network,
        "image": image, "filters": filters if network == "cnn" else None,
        "period_ms": period_ms, "step_ms": step_ms, "hidden": hidden, "epochs": epochs,
        "recordings": [os.fspath(path) for path in (*recordings, *rain, *dry)],
        "validation_recordings": [os.fspath(path) for path in (validation or [])],
        "train": {"periods": len(train_rows), "rainy": int(targets.sum())},
        "train_scores": evaluate_rain_model(model, train_rows, config)["model"],
        "validation": evaluate_rain_model(model, validation_rows, config) if validation_rows else None,
    }
    model.info = {key: report[key] for key in ("trained", "network", "period_ms", "step_ms", "recordings", "train")}
    if report["validation"]:
        model.info["validation"] = report["validation"]["model"]
    return model, report


def rain_report(report: dict) -> str:
    """The report of train_rain_model as text."""
    if report.get("network") == "cnn":
        image = report["image"]
        network = (f"CNN on images of {image['width']} x {image['height']} with {image['slices']} slices of "
                   f"{image['slice_ms']:g} ms, {report['filters']} filters, {report['epochs']} epochs")
    else:
        network = f"MLP with {report['hidden']} hidden units"
    lines = [f"openNVE rain model, {report['trained']}: periods of {report['period_ms']:g} ms, "
             f"a new one every {report['step_ms']:g} ms, {network}",
             f"  trained on  {report['train']['periods']} periods ({report['train']['rainy']} rainy)"]
    validation = report.get("validation")
    where = "other recordings" if report.get("validation_recordings") else "the last 20 % of each recording"
    if not validation:
        lines.append("  no periods to check the model on")
        return "\n".join(lines)
    lines.append(f"  checked on  {validation['model']['periods']} periods ({validation['model']['rainy']} rainy) "
                 f"of {where}")
    lines.append("")
    lines.append(f"  {'':<22}{'precision':>10}{'recall':>9}{'F1':>8}{'accuracy':>10}")
    for key, title in (("model", "rain model"), ("thresholds", "thresholds (no model)")):
        values = validation[key]
        lines.append(f"  {title:<22}{values['precision'] * 100:>9.1f}%{values['recall'] * 100:>8.1f}%"
                     f"{values['f1'] * 100:>7.1f}%{values['accuracy'] * 100:>9.1f}%")
    if validation.get("model_by_intensity"):
        lines.append("")
        lines.append("  judged rainy per rain intensity (dry sections: 0 mm/h, should be 0 %):")
        rules = {entry["rain_mm_h"]: entry for entry in validation["thresholds_by_intensity"]}
        lines.append(f"  {'mm/h':>8}{'periods':>9}{'model':>9}{'thresholds':>12}")
        for entry in validation["model_by_intensity"]:
            rule = rules.get(entry["rain_mm_h"], {"judged_rainy": 0.0})
            lines.append(f"  {entry['rain_mm_h']:>8g}{entry['periods']:>9}{entry['judged_rainy'] * 100:>8.1f}%"
                         f"{rule['judged_rainy'] * 100:>11.1f}%")
    return "\n".join(lines)
