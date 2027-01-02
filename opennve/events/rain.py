"""Rain detection on event windows, without a trained model.

On an event camera a falling drop changes the brightness of many pixels along its way within a few
milliseconds: in a short time slice it is a thin streak. Rain is many such streaks, everywhere in
the image, all with about the same direction and length (vertical, or slanted in the wind), that
move together along that direction. Insects, a car, swaying plants or noise are few compact
objects, no common direction, or no common motion. rain_features measures this for a window, on
time slices of slice_ms (images of the events, downsampled by scale, isolated pixels left out as
noise):

    rate          events per ms and megapixel of the sensor (rain gives many events)
    coverage      share of the image cells (cell x cell pixels) with structured activity of at
                  least cell_level times the mean per cell: rain is everywhere, insects in a few cells
    alignment     0 .. 1: how strongly one direction dominates the gradients of the slices
                  (structure tensor); 1: all structures parallel, 0: no common direction
    angle         direction of the structures in degrees from vertical (-90 .. 90; > 0: the
                  lower end to the right); rain: near 0, slanted in the wind
    streaks       elongated objects (connected pixels, at least streak_elongation times as long
                  as wide) along the common direction (within streak_angle degrees), per slice
                  and megapixel: rain gives many
    similarity    0 .. 1: share of all objects of the slices that are such similar streaks
    motion        -1 .. 1: motion between consecutive slices along the common direction; > 0:
                  towards its lower end (falling), < 0: upward, 0: none or across
    verticality   -1 .. 1: vertical (1) against horizontal (-1) structures (only vertical rain)
    fall          -1 .. 1: motion straight down (> 0) or up (< 0)

RainConfig holds the thresholds; a window is rainy if every threshold that is set (not None) is
reached (min_...; max_angle: |angle| at most). RainDetector adds hysteresis over consecutive
windows (on_windows rainy windows switch rain on, off_windows dry windows switch it off again), so
single windows do not flicker.

The features need about a second of events. RainMonitor therefore collects shorter windows or
blocks (a workflow with blocks of 40 ms, the live view) into periods of period_ms per camera and
judges every full period; the state holds until the next one.

The default thresholds are starting values: calibrate them with recordings with and without rain
(opennve rain --rain rain.h5 --dry dry.h5 suggests thresholds), the values depend on the sensor,
the lens, the distance and the noise filter.

    features = rain_features(window)
    detector = RainDetector(RainConfig(min_streaks=40))
    raining = detector.update("left", features)
"""

from __future__ import annotations

import dataclasses
import math
import typing

import numpy as np

# features with a minimum threshold (min_<feature>); angle has max_angle
FEATURES = ("rate", "coverage", "alignment", "streaks", "similarity", "motion", "verticality", "fall")


@dataclasses.dataclass
class RainConfig:
    """Thresholds (None: not used) and how the features are measured."""

    min_rate: typing.Optional[float] = 20.0  # events per ms and megapixel (leaves out almost empty windows)
    min_coverage: typing.Optional[float] = 0.4  # share of active cells
    min_alignment: typing.Optional[float] = 0.3  # one common direction
    min_streaks: typing.Optional[float] = 20.0  # similar streaks per slice and megapixel
    min_similarity: typing.Optional[float] = 0.3  # share of the objects that are similar streaks
    min_motion: typing.Optional[float] = 0.4  # motion along the streaks, towards their lower end
    max_angle: typing.Optional[float] = 45.0  # rain is at most this far from vertical
    min_verticality: typing.Optional[float] = None  # vertical structures (only vertical rain)
    min_fall: typing.Optional[float] = None  # motion straight down
    cell: int = 16  # pixels per cell side (coverage)
    cell_level: float = 0.25  # active cell: at least this share of the mean events per cell
    slice_ms: float = 10.0  # time slices
    max_slices: int = 24  # at most this many slices per window (speed)
    scale: int = 2  # slices are downsampled by this factor
    max_shift: int = 12  # motion: largest shift between slices (downsampled pixels)
    streak_elongation: float = 2.5  # a streak is at least this many times as long as wide
    streak_angle: float = 20.0  # a similar streak is within this many degrees of the common direction
    on_windows: int = 2  # rainy periods in a row that switch rain on
    off_windows: int = 3  # dry periods in a row that switch rain off
    period_ms: float = 1000.0  # RainMonitor: shorter windows are collected into periods of this length

    def validate(self):
        for name in [f"min_{feature}" for feature in FEATURES] + ["max_angle"]:
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))):
                raise ValueError(f"rain: {name} must be a number or null")
        for name in ("cell", "max_slices", "scale", "max_shift", "on_windows", "off_windows"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"rain: {name} must be an integer >= 1")
        for name in ("cell_level", "slice_ms", "period_ms", "streak_elongation", "streak_angle"):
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
        """Feature -> minimum (and "angle" -> the largest |angle|)."""
        return {**{name: getattr(self, f"min_{name}") for name in FEATURES}, "angle": self.max_angle}


def _slices(t: np.ndarray, start_t: int, end_t: int, slice_us: float, count: int) -> list[tuple[int, int, float]]:
    """Index ranges of up to count slices in consecutive pairs (with events), spread over the window."""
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


def _overlap(first: np.ndarray, second: np.ndarray, dx: int, dy: int) -> float:
    """Sum of first[y, x] * second[y + dy, x + dx] (second moved by (dx, dy) against first)."""
    h, w = first.shape
    if abs(dx) >= w or abs(dy) >= h:
        return 0.0
    a = first[max(0, -dy):h - max(0, dy), max(0, -dx):w - max(0, dx)]
    b = second[max(0, dy):h - max(0, -dy), max(0, dx):w - max(0, -dx)]
    return float(np.sum(a * b))


def _motion(images: dict, step: float, direction: tuple[float, float], max_shift: int) -> float:
    """-1 .. 1: consecutive slices fit better moved along direction (> 0) or against it (< 0)."""
    forward = backward = 0.0
    starts = sorted(images)
    shifts = []
    for d in range(1, max_shift + 1):
        shift = (round(d * direction[0]), round(d * direction[1]))
        if shift != (0, 0) and shift not in shifts:
            shifts.append(shift)
    if not shifts:
        return 0.0
    for a, b in zip(starts, starts[1:]):
        if abs(b - a - step) > 1:  # only consecutive slices
            continue
        forward += max(_overlap(images[a], images[b], dx, dy) for dx, dy in shifts)
        backward += max(_overlap(images[a], images[b], -dx, -dy) for dx, dy in shifts)
    return (forward - backward) / (forward + backward) if forward + backward > 0 else 0.0


def _objects(image: np.ndarray, angle: float, config: RainConfig) -> tuple[int, int]:
    """(objects, similar streaks) of a slice: connected pixels (at least 3), streaks are elongated
    and within streak_angle of angle (radians, direction of the structures)."""
    import cv2

    count, labels = cv2.connectedComponents(image.astype(np.uint8), connectivity=8)
    if count <= 1:
        return 0, 0
    ys, xs = np.nonzero(labels)
    label = labels[ys, xs]
    n = np.bincount(label, minlength=count).astype(float)
    sx = np.bincount(label, xs, count)
    sy = np.bincount(label, ys, count)
    sxx = np.bincount(label, xs * xs, count)
    syy = np.bincount(label, ys * ys, count)
    sxy = np.bincount(label, xs * ys, count)
    keep = n >= 3
    keep[0] = False
    if not keep.any():
        return 0, 0
    n, sx, sy, sxx, syy, sxy = (values[keep] for values in (n, sx, sy, sxx, syy, sxy))
    cxx = sxx / n - (sx / n) ** 2 + 1 / 12  # + the size of a pixel
    cyy = syy / n - (sy / n) ** 2 + 1 / 12
    cxy = sxy / n - (sx / n) * (sy / n)
    spread = np.sqrt(((cxx - cyy) / 2) ** 2 + cxy ** 2)
    major, minor = (cxx + cyy) / 2 + spread, np.maximum((cxx + cyy) / 2 - spread, 1e-6)
    orientation = 0.5 * np.arctan2(2 * cxy, cxx - cyy)  # of the long axis
    elongated = np.sqrt(major / minor) >= config.streak_elongation
    difference = np.abs((orientation - angle + np.pi / 2) % np.pi - np.pi / 2)
    similar = elongated & (difference <= math.radians(config.streak_angle))
    return int(len(n)), int(similar.sum())


def rain_features(window, config: typing.Optional[RainConfig] = None) -> dict[str, float]:
    """The features of an EventWindow (see the module) and its events."""
    import cv2

    config = config or RainConfig()
    events = window.polarity_events
    width, height = int(window.width), int(window.height)
    megapixels = width * height / 1e6
    duration_ms = max(window.duration_ms, 1e-3)
    count = len(events)
    result = {"events": count, "rate": count / duration_ms / megapixels, "coverage": 0.0, "alignment": 0.0,
              "angle": 0.0, "streaks": 0.0, "similarity": 0.0, "motion": 0.0, "verticality": 0.0, "fall": 0.0}
    if count == 0:
        return result
    x = events["x"].astype(np.int64)
    y = events["y"].astype(np.int64)
    t = events["t"]

    scale = config.scale
    w, h = max(1, width // scale), max(1, height // scale)
    images = {}
    activity = np.zeros((h, w), np.float32)
    j11 = j22 = j12 = 0.0
    for first, last, start in _slices(t, window.start_t, window.end_t, config.slice_ms * 1000, config.max_slices):
        if last - first < 4:
            continue
        sx, sy = np.minimum(x[first:last] // scale, w - 1), np.minimum(y[first:last] // scale, h - 1)
        image = np.zeros((h, w), np.float32)
        image[sy, sx] = 1.0
        image *= _neighbours(image) > 0  # isolated pixels: noise
        images[start] = image
        activity += image
        smooth = cv2.blur(image, (3, 3))
        gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
        j11 += float(np.sum(gx * gx))
        j22 += float(np.sum(gy * gy))
        j12 += float(np.sum(gx * gy))
    if not images:
        return result

    energy = j11 + j22
    if energy > 0:
        result["alignment"] = math.sqrt((j11 - j22) ** 2 + 4 * j12 ** 2) / energy
        result["verticality"] = (j11 - j22) / energy  # gradients across: vertical structures
    gradient = 0.5 * math.atan2(2 * j12, j11 - j22)  # main direction of the gradients
    structure = gradient + math.pi / 2  # the structures run across it
    # direction of the structures as a unit vector with its lower end first (y grows downward)
    dx, dy = math.cos(structure), math.sin(structure)
    if dy < 0 or (dy == 0 and dx < 0):
        dx, dy = -dx, -dy
    result["angle"] = math.degrees(math.atan2(dx, dy))  # 0: vertical, > 0: lower end to the right

    objects = similar = 0
    for image in images.values():
        found, streaks = _objects(image, structure, config)
        objects += found
        similar += streaks
    result["streaks"] = similar / len(images) / megapixels
    result["similarity"] = similar / objects if objects else 0.0

    step = config.slice_ms * 1000
    result["motion"] = _motion(images, step, (dx, dy), min(config.max_shift, max(h, w) - 1))
    result["fall"] = _motion(images, step, (0.0, 1.0), min(config.max_shift, h - 1))

    cell = max(1, config.cell // scale)
    rows, columns = max(1, h // cell), max(1, w // cell)
    cells = activity[: rows * cell, : columns * cell].reshape(rows, cell, columns, cell).sum(axis=(1, 3))
    if cells.sum() > 0:
        result["coverage"] = float(np.mean(cells >= config.cell_level * cells.mean()))
    return result


def is_rainy(features: dict[str, float], config: RainConfig) -> bool:
    """True if every set threshold is reached (False without any threshold)."""
    thresholds = {name: value for name, value in config.thresholds().items() if value is not None}
    if not thresholds:
        return False
    for name, value in thresholds.items():
        if name == "angle":
            if abs(features.get("angle", 0.0)) > value:
                return False
        elif features.get(name, 0.0) < value:
            return False
    return True


class RainDetector:
    """Rain state with hysteresis, per key (for instance per camera, or one key for all). judge:
    features -> rainy (default: the thresholds of config; a trained rain model:
    RainModel.rainy, see opennve.events.rain_model)."""

    def __init__(self, config: typing.Optional[RainConfig] = None,
                 judge: typing.Optional[typing.Callable[[dict], bool]] = None):
        self.config = config or RainConfig()
        self.config.validate()
        self.judge = judge or (lambda features: is_rainy(features, self.config))
        self._state: dict[str, list] = {}  # key -> [raining, rainy in a row, dry in a row]

    def raining(self, key: str = "") -> bool:
        return bool(self._state.get(key, [False])[0])

    def update(self, key: str, features: dict[str, float]) -> bool:
        """Adds a window; returns whether it rains now."""
        state = self._state.setdefault(key, [False, 0, 0])
        if self.judge(features):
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
    "camera". judge: see RainDetector (a trained rain model instead of the thresholds)."""

    def __init__(self, config: typing.Optional[RainConfig] = None, scope: str = "all",
                 judge: typing.Optional[typing.Callable[[dict], bool]] = None):
        if scope not in ("all", "camera"):
            raise ValueError("rain: scope must be all or camera")
        self.config = config or RainConfig()
        self.detector = RainDetector(self.config, judge)
        self.scope = scope
        self._open: dict[str, list] = {}  # camera -> [start_t, width, height, [events, ...]]
        self.features: dict[str, dict] = {}  # last judged period per camera
        self.periods = 0
        self.changed: typing.Optional[tuple[bool, int, dict]] = None  # (raining, start_t, features) of the last change
        self.current = None  # the period being judged (for a judge that looks at the events: the rain cnn)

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
            self.current = period
            now = self.detector.update(self._key(camera), features)
            self.current = None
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
        if any(name not in features for features in (*rain, *dry)):
            continue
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
    for name in FEATURES + ("angle",):
        values = np.array([row[name] for row in rows], float)
        summary[name] = [float(np.percentile(values, q)) for q in (5, 50, 95)] if len(values) else None
    return summary
