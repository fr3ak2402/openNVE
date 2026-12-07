"""Rain detection on event windows, without a trained model.

Rain looks different from other scenes on an event camera: many events, spread over the whole
image, as thin vertical streaks (a drop crosses many pixel rows in a few milliseconds) that move
downward. rain_features measures this for a window:

    rate          events per ms and megapixel of the sensor
    coverage      share of the image cells (cell x cell pixels) with structured activity (pixels
                  with active neighbours in the time slices) of at least cell_level times the mean
                  per cell: rain is everywhere, insects or a car only in a few cells
    verticality   -1 .. 1: orientation of the structures in short time slices (isolated pixels,
                  that is noise, left out); 1: only vertical streaks (rain), 0: no preferred
                  direction, -1: only horizontal lines
    fall          -1 .. 1: motion between consecutive slices; > 0: downward (rain), < 0: upward

RainConfig holds the thresholds; a window is rainy if every threshold that is set (not None) is
reached. RainDetector adds hysteresis over consecutive windows (on_windows rainy windows switch
rain on, off_windows dry windows switch it off again), so single windows do not flicker.

The features need about a second of events (time slices of 10 ms, streaks across the image).
RainMonitor therefore collects shorter windows or blocks (a workflow with blocks of 40 ms, the live
view) into periods of period_ms per camera and judges every full period; the state holds until
the next one.

The default thresholds are starting values: calibrate them with recordings with and without rain
(opennve rain --rain rain.h5 --dry dry.h5 suggests thresholds), the values depend on the sensor,
the lens, the distance and the noise filter.

    features = rain_features(window)
    detector = RainDetector(RainConfig(min_rate=150))
    raining = detector.update("left", features)
"""

from __future__ import annotations

import dataclasses
import typing

import numpy as np

FEATURES = ("rate", "coverage", "verticality", "fall")


@dataclasses.dataclass
class RainConfig:
    """Thresholds (None: not used) and how the features are measured."""

    min_rate: typing.Optional[float] = 20.0  # events per ms and megapixel (leaves out almost empty windows)
    min_coverage: typing.Optional[float] = 0.4  # share of active cells
    min_verticality: typing.Optional[float] = 0.1
    min_fall: typing.Optional[float] = 0.4  # downward motion
    cell: int = 16  # pixels per cell side (coverage)
    cell_level: float = 0.25  # active cell: at least this share of the mean events per cell
    slice_ms: float = 10.0  # time slices for verticality and fall
    max_slices: int = 24  # at most this many slices per window (speed)
    scale: int = 2  # slices are downsampled by this factor
    max_shift: int = 12  # fall: largest shift between slices (downsampled pixels)
    on_windows: int = 2  # rainy periods in a row that switch rain on
    off_windows: int = 3  # dry periods in a row that switch rain off
    period_ms: float = 1000.0  # RainMonitor: shorter windows are collected into periods of this length

    def validate(self):
        for name in ("min_rate", "min_coverage", "min_verticality", "min_fall"):
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))):
                raise ValueError(f"rain: {name} must be a number or null")
        for name in ("cell", "max_slices", "scale", "max_shift", "on_windows", "off_windows"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"rain: {name} must be an integer >= 1")
        for name in ("cell_level", "slice_ms", "period_ms"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
                raise ValueError(f"rain: {name} must be a number > 0")

    @classmethod
    def from_dict(cls, data: dict) -> "RainConfig":
        names = {field.name for field in dataclasses.fields(cls)}
        unknown = set(data) - names
        if unknown:
            raise ValueError(f"rain: unknown setting(s) {', '.join(sorted(unknown))}")
        config = cls(**data)
        config.validate()
        return config

    def thresholds(self) -> dict[str, typing.Optional[float]]:
        return {name: getattr(self, f"min_{name}") for name in FEATURES}


def _slices(t: np.ndarray, start_t: int, end_t: int, slice_us: float, count: int) -> list[tuple[int, int]]:
    """Index ranges of up to count pairs of consecutive slices (with events), spread over the window."""
    total = int((end_t - start_t) // slice_us)
    if total < 2:
        return []
    pairs = max(1, min(count // 2, total // 2))
    starts = np.linspace(0, total - 2, pairs).round().astype(int)
    slices = []
    for index in np.unique(np.concatenate([starts, starts + 1])):
        begin = start_t + int(index) * slice_us
        first, last = np.searchsorted(t, [begin, begin + slice_us])
        slices.append((int(first), int(last), begin))
    return slices


def _neighbours(image: np.ndarray) -> np.ndarray:
    """Number of set 8-neighbours of every pixel."""
    padded = np.pad(image, 1)
    h, w = image.shape
    total = np.zeros_like(image)
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            if dy != 1 or dx != 1:
                total += padded[dy:dy + h, dx:dx + w]
    return total


def rain_features(window, config: typing.Optional[RainConfig] = None) -> dict[str, float]:
    """rate, coverage, verticality, fall (see the module) and events of an EventWindow."""
    config = config or RainConfig()
    events = window.polarity_events
    width, height = int(window.width), int(window.height)
    duration_ms = max(window.duration_ms, 1e-3)
    count = len(events)
    result = {"events": count, "rate": count / duration_ms / (width * height / 1e6), "coverage": 0.0,
              "verticality": 0.0, "fall": 0.0}
    if count == 0:
        return result
    x = events["x"].astype(np.int64)
    y = events["y"].astype(np.int64)
    t = events["t"]
    scale = config.scale
    w, h = max(1, width // scale), max(1, height // scale)
    slices = _slices(t, window.start_t, window.end_t, config.slice_ms * 1000, config.max_slices)
    images = {}
    activity = np.zeros((h, w), np.float32)
    sxx = syy = 0.0
    for first, last, start in slices:
        if last - first < 4:
            continue
        sx, sy = np.minimum(x[first:last] // scale, w - 1), np.minimum(y[first:last] // scale, h - 1)
        image = np.zeros((h, w), np.float32)
        image[sy, sx] = 1.0
        image *= _neighbours(image) > 0  # isolated pixels: noise
        images[start] = image
        activity += image
        gx = np.diff(image, axis=1)
        gy = np.diff(image, axis=0)
        sxx += float(np.sum(gx * gx))
        syy += float(np.sum(gy * gy))
    if sxx + syy > 0:
        result["verticality"] = (sxx - syy) / (sxx + syy)
    cell = max(1, config.cell // scale)
    rows, columns = max(1, h // cell), max(1, w // cell)
    cells = activity[: rows * cell, : columns * cell].reshape(rows, cell, columns, cell).sum(axis=(1, 3))
    if cells.sum() > 0:
        result["coverage"] = float(np.mean(cells >= config.cell_level * cells.mean()))

    down = up = 0.0
    starts = sorted(images)
    step = config.slice_ms * 1000
    for a, b in zip(starts, starts[1:]):
        if abs(b - a - step) > 1:  # only consecutive slices
            continue
        first, second = images[a], images[b]
        shift = min(config.max_shift, h - 1)
        if shift < 1:
            continue
        best_down = max(float(np.sum(first[:-d] * second[d:])) for d in range(1, shift + 1))
        best_up = max(float(np.sum(first[d:] * second[:-d])) for d in range(1, shift + 1))
        down += best_down
        up += best_up
    if down + up > 0:
        result["fall"] = (down - up) / (down + up)
    return result


def is_rainy(features: dict[str, float], config: RainConfig) -> bool:
    """True if every set threshold is reached (False without any threshold)."""
    thresholds = {name: value for name, value in config.thresholds().items() if value is not None}
    return bool(thresholds) and all(features[name] >= value for name, value in thresholds.items())


class RainDetector:
    """Rain state with hysteresis, per key (for instance per camera, or one key for all)."""

    def __init__(self, config: typing.Optional[RainConfig] = None):
        self.config = config or RainConfig()
        self.config.validate()
        self._state: dict[str, list] = {}  # key -> [raining, rainy in a row, dry in a row]

    def raining(self, key: str = "") -> bool:
        return bool(self._state.get(key, [False])[0])

    def update(self, key: str, features: dict[str, float]) -> bool:
        """Adds a window; returns whether it rains now."""
        state = self._state.setdefault(key, [False, 0, 0])
        if is_rainy(features, self.config):
            state[1] += 1
            state[2] = 0
            if state[1] >= self.config.on_windows:
                state[0] = True
        else:
            state[2] += 1
            state[1] = 0
            if state[2] >= self.config.off_windows:
                state[0] = False
        return state[0]


class RainMonitor:
    """Rain state over windows of any length: add every window (or block) of a camera, ask
    raining(camera). Windows are collected per camera into periods of config.period_ms (a window
    of at least that length is a period of its own) and every full period is judged with
    rain_features and the hysteresis of RainDetector. scope: "all" (one state for all cameras) or
    "camera"."""

    def __init__(self, config: typing.Optional[RainConfig] = None, scope: str = "all"):
        if scope not in ("all", "camera"):
            raise ValueError("rain: scope must be all or camera")
        self.config = config or RainConfig()
        self.detector = RainDetector(self.config)
        self.scope = scope
        self._open: dict[str, list] = {}  # camera -> [start_t, width, height, [events, ...]]
        self.features: dict[str, dict] = {}  # last judged period per camera
        self.periods = 0
        self.changed: typing.Optional[tuple[bool, int, dict]] = None  # (raining, start_t, features) of the last change

    def _key(self, camera: str) -> str:
        return "" if self.scope == "all" else camera

    def raining(self, camera: str = "") -> bool:
        return self.detector.raining(self._key(camera))

    def add(self, camera: str, window) -> bool:
        """Adds a window of a camera; judges the period when it is full. Returns raining(camera).
        After a change of the state, changed holds (raining, start_t of the period, features)."""
        from .window import EventWindow

        self.changed = None
        current = self._open.get(camera)
        if current is not None and window.start_t < current[0]:  # a jump back: start again
            current = None
        if current is None:
            current = self._open[camera] = [window.start_t, window.width, window.height, []]
        current[3].append(window.polarity_events)
        if window.end_t - current[0] >= self.config.period_ms * 1000:
            parts = current[3]
            events = np.concatenate(parts) if len(parts) > 1 else parts[0]
            period = EventWindow(camera, current[0], window.end_t, current[1], current[2], events)
            features = rain_features(period, self.config)
            before = self.raining(camera)
            now = self.detector.update(self._key(camera), features)
            self.features[camera] = features
            self.periods += 1
            if now != before:
                self.changed = (now, current[0], features)
            del self._open[camera]
        return self.raining(camera)


def suggest_thresholds(rain: typing.Sequence[dict], dry: typing.Sequence[dict]) -> dict[str, dict]:
    """Thresholds from the features of rainy and dry windows: for each feature the value between the
    95th percentile of the dry and the 5th percentile of the rainy windows, and how well it
    separates them (share of the rainy windows above and of the dry windows below it)."""
    suggestions = {}
    for name in FEATURES:
        wet = np.array([features[name] for features in rain], float)
        dried = np.array([features[name] for features in dry], float)
        if not len(wet) or not len(dried):
            continue
        low, high = float(np.percentile(dried, 95)), float(np.percentile(wet, 5))
        threshold = (low + high) / 2
        suggestions[name] = {
            "threshold": threshold,
            "rain_above": float(np.mean(wet >= threshold)),
            "dry_below": float(np.mean(dried < threshold)),
            "separates": high > low,
            "dry_p95": low,
            "rain_p05": high,
        }
    return suggestions


def analyze_recordings(paths: typing.Sequence, block_ms: float = 1000.0, config: typing.Optional[RainConfig] = None,
                       max_blocks: typing.Optional[int] = None,
                       progress: typing.Optional[typing.Callable[[str], None]] = None) -> list[dict]:
    """The features of every block (block_ms) of the recordings: [{file, start_s, events, rate,
    coverage, verticality, fall, rainy (thresholds), raining (with hysteresis)}]."""
    import os

    from ..recordings import open_recording

    config = config or RainConfig()
    rows = []
    for path in paths:
        name = os.path.basename(os.fspath(path))
        detector = RainDetector(config)
        if progress:
            progress(f"reading {name}")
        with open_recording(path, window={"duration_ms": block_ms}) as recording:
            for index, window in enumerate(recording.windows()):
                if max_blocks is not None and index >= max_blocks:
                    break
                features = rain_features(window, config)
                rows.append({"file": name, "start_s": window.start_t / 1e6, **features,
                             "rainy": is_rainy(features, config), "raining": detector.update("", features)})
    return rows


def summarize(rows: typing.Sequence[dict]) -> dict[str, typing.Any]:
    """Blocks, rainy / raining blocks and the 5th, 50th and 95th percentile of every feature."""
    summary: dict[str, typing.Any] = {"blocks": len(rows), "rainy": sum(row["rainy"] for row in rows),
                                      "raining": sum(row["raining"] for row in rows)}
    for name in FEATURES:
        values = np.array([row[name] for row in rows], float)
        summary[name] = [float(np.percentile(values, q)) for q in (5, 50, 95)] if len(values) else None
    return summary
