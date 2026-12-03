"""Step stereo: the blocks of two cameras with the same time, their detections compared.

Optional: a workflow with two cameras works without it (each camera on its own). With it, the
blocks of both cameras that cover the same time (with the sync cable: exactly the same) are
processed together:

    camera (left, right) ──► windows ──► frames ──► agent ──► stereo ──► require ──► label_events ──► write

Per window it finds the objects the agent detected in each camera (connected target pixels, or
neighbouring selected tiles) and

- without geometry: notes whether both cameras saw something at the same time;
- with "max_dy" (cameras side by side, rectified: an object lies in the same rows of both
  images): pairs the objects of both cameras and gives their disparity, and with "focal_px" and
  "baseline_mm" their distance.

"confirm": true keeps only what both cameras saw: detections without a partner are deselected,
so that "require" and "label_events" after it only see confirmed insects (fewer false positives).
The result is in item.data["stereo"] (also in the JSON lines of the write step).
"""

from __future__ import annotations

import collections
import typing

import numpy as np

from ..item import WorkItem
from .base import Step, _positive_number, register_step

CELL = 8  # pixels per cell when grouping target pixels into objects


def _components(cells: np.ndarray) -> np.ndarray:
    """Labels of the 8-connected components of a boolean grid (0 = background)."""
    labels = np.zeros(cells.shape, np.int32)
    rows, cols = cells.shape
    current = 0
    for start in zip(*np.nonzero(cells)):
        if labels[start]:
            continue
        current += 1
        stack = [start]
        labels[start] = current
        while stack:
            r, c = stack.pop()
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < rows and 0 <= nc < cols and cells[nr, nc] and not labels[nr, nc]:
                        labels[nr, nc] = current
                        stack.append((nr, nc))
    return labels


def find_objects(result, width: int, height: int, cell: int = CELL) -> list[dict]:
    """Objects of an AgentResult: groups of neighbouring target pixels (segmentation) or of
    neighbouring selected tiles (classification). Each: x, y (centre), pixels, box (x0, y0, x1, y1)
    and the selected predictions it contains."""
    selected = result.selected
    if not selected:
        return []
    points = []  # x, y, weight, prediction index
    for index, prediction in enumerate(selected):
        if prediction.pixels is not None:
            if len(prediction.pixels):
                points.append((prediction.pixels["x"].astype(np.int64), prediction.pixels["y"].astype(np.int64), index))
        elif prediction.tile is not None:
            tile = prediction.tile
            xs, ys = np.meshgrid(np.arange(tile.x, tile.x + tile.width, cell), np.arange(tile.y, tile.y + tile.height, cell))
            points.append((xs.ravel().astype(np.int64), ys.ravel().astype(np.int64), index))
        else:  # the whole frame
            points.append((np.array([width // 2]), np.array([height // 2]), index))
    if not points:
        return []
    xs = np.concatenate([p[0] for p in points])
    ys = np.concatenate([p[1] for p in points])
    owners = np.concatenate([np.full(len(p[0]), p[2]) for p in points])
    rows, cols = max(1, -(-height // cell)), max(1, -(-width // cell))
    cx, cy = np.clip(xs // cell, 0, cols - 1), np.clip(ys // cell, 0, rows - 1)
    grid = np.zeros((rows, cols), bool)
    grid[cy, cx] = True
    labels = _components(grid)[cy, cx]
    objects = []
    for label in np.unique(labels):
        mask = labels == label
        ox, oy = xs[mask], ys[mask]
        objects.append({
            "x": round(float(ox.mean()), 1),
            "y": round(float(oy.mean()), 1),
            "pixels": int(mask.sum()),
            "box": [int(ox.min()), int(oy.min()), int(ox.max()), int(oy.max())],
            "_predictions": sorted({int(i) for i in owners[mask]}),
        })
    return sorted(objects, key=lambda o: -o["pixels"])


def match_objects(left: list[dict], right: list[dict], max_dy: float, min_disparity: float = 0.0,
                  max_disparity: typing.Optional[float] = None) -> list[tuple[int, int]]:
    """Pairs of (left index, right index): objects in nearly the same rows (|dy| <= max_dy) whose
    disparity (x left - x right) lies between min_disparity and max_disparity; the closest rows
    and most similar sizes first, each object once."""
    candidates = []
    for i, a in enumerate(left):
        for j, b in enumerate(right):
            dy = abs(a["y"] - b["y"])
            disparity = a["x"] - b["x"]
            if dy > max_dy or disparity < min_disparity or (max_disparity is not None and disparity > max_disparity):
                continue
            size = abs(np.log((a["pixels"] + 1) / (b["pixels"] + 1)))
            candidates.append((dy / max(max_dy, 1e-9) + size, i, j))
    pairs, used_left, used_right = [], set(), set()
    for _, i, j in sorted(candidates):
        if i not in used_left and j not in used_right:
            pairs.append((i, j))
            used_left.add(i)
            used_right.add(j)
    return sorted(pairs)


@register_step("stereo")
class StereoStep(Step):
    """Optional, for two cameras (for instance with the sync cable): pairs their blocks of the same
    time and compares what the agent detected in both; confirm keeps only what both saw.

    Per window: whether both cameras detected something, and with max_dy (cameras side by side,
    rectified) the pairs of objects with disparity and, with focal_px and baseline_mm, distance.
    The result is in item.data["stereo"] (also in the JSON lines of the write step).

    agent: agent whose detections are compared.
    cameras: [left, right] (null: the first two cameras that come); left is the camera on the left
        (for the disparity).
    confirm: keep only detections both cameras saw (the others are deselected).
    max_dy: cameras side by side and rectified: pair objects whose rows differ by at most this many
        pixels (null: no pairing of objects, only "both cameras saw something").
    min_disparity, max_disparity: allowed x left - x right of a pair (pixels).
    focal_px, baseline_mm: focal length (pixels) and distance of the cameras: distance of each pair
        = focal_px * baseline_mm / disparity.
    max_offset_ms: blocks whose start times differ by at most this much belong together (0: the
        same start time, as with the sync cable).
    max_held: blocks of one camera kept while waiting for the other (then passed on alone).
    """

    MAX_THREADS = 1
    ORDERED = True
    PARAMETERS = {
        "agent": None,
        "cameras": None,
        "confirm": False,
        "max_dy": None,
        "min_disparity": 0.0,
        "max_disparity": None,
        "focal_px": None,
        "baseline_mm": None,
        "max_offset_ms": 0.0,
        "max_held": 32,
    }

    def validate(self):
        if not isinstance(self.params["agent"], str):
            raise ValueError("step stereo: agent (name) is required")
        cameras = self.params["cameras"]
        if cameras is not None and not (
            isinstance(cameras, list) and len(cameras) == 2 and all(isinstance(c, str) and c for c in cameras)
            and cameras[0] != cameras[1]
        ):
            raise ValueError("step stereo: cameras must be two different camera names [left, right] or null")
        if not isinstance(self.params["confirm"], bool):
            raise ValueError("step stereo: confirm must be true or false")
        for name in ("max_dy", "focal_px", "baseline_mm"):
            _positive_number(self, name)
        _positive_number(self, "max_held", allow_none=False, integer=True)
        for name in ("min_disparity", "max_offset_ms"):
            value = self.params[name]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
                raise ValueError(f"step stereo: {name} must be a number >= 0")
        if self.params["max_disparity"] is not None:
            _positive_number(self, "max_disparity")
            if self.params["max_disparity"] < self.params["min_disparity"]:
                raise ValueError("step stereo: max_disparity must not be smaller than min_disparity")
        if (self.params["focal_px"] is None) != (self.params["baseline_mm"] is None):
            raise ValueError("step stereo: give focal_px and baseline_mm together")
        if self.params["focal_px"] is not None and self.params["max_dy"] is None:
            raise ValueError("step stereo: distances need pairs of objects: set max_dy as well")
        self.cameras: typing.Optional[list[str]] = list(self.params["cameras"]) if self.params["cameras"] else None
        self._held: dict[str, collections.deque] = {}
        self._latest: dict[str, int] = {}
        self.pairs = 0
        self.alone = 0
        self.confirmed = 0
        self.unconfirmed = 0

    # pairing

    def process(self, item: WorkItem):
        if self.cameras is None:
            self._held.setdefault(item.camera, collections.deque())
            if len(self._held) == 2:
                self.cameras = list(self._held)
        if self.cameras is not None and item.camera not in self.cameras:
            return item  # a third camera: passed on unchanged
        names = self.cameras or [item.camera]
        for name in names:
            self._held.setdefault(name, collections.deque())
        self._latest[item.camera] = max(self._latest.get(item.camera, item.start_t), item.start_t)
        if len(names) < 2:
            self._held[item.camera].append(item)
            return self._overflow()
        other = names[1] if item.camera == names[0] else names[0]
        tolerance = self.params["max_offset_ms"] * 1000
        partner = None
        for held in self._held[other]:
            if abs(held.start_t - item.start_t) <= tolerance:
                partner = held
                break
        output: list = []
        if partner is None:
            self._held[item.camera].append(item)
        else:
            # what the other camera had before the partner has no partner any more
            while self._held[other] and self._held[other][0] is not partner:
                output.append(self._alone(self._held[other].popleft()))
            self._held[other].popleft()
            left, right = (item, partner) if item.camera == names[0] else (partner, item)
            self._compare(left, right)
            output.extend(sorted((left, right), key=lambda i: i.index))
        # blocks of this camera that the other camera has passed: no partner will come
        latest_other = self._latest.get(other)
        if latest_other is not None:
            for name, last in ((item.camera, latest_other), (other, self._latest[item.camera])):
                queue = self._held[name]
                while queue and queue[0].start_t + tolerance < last:
                    output.append(self._alone(queue.popleft()))
        output.extend(self._overflow())
        return sorted(output, key=lambda i: i.index)

    def _overflow(self):
        output = []
        for queue in self._held.values():
            while len(queue) > self.params["max_held"]:
                output.append(self._alone(queue.popleft()))
        return output

    def flush(self) -> list:
        """The blocks still waiting at the end, without partner."""
        output = [self._alone(item) for queue in self._held.values() for item in queue]
        for queue in self._held.values():
            queue.clear()
        return sorted(output, key=lambda i: i.index)

    def _alone(self, item: WorkItem):
        """A block without a block of the other camera."""
        self.alone += 1
        agent = self.params["agent"]
        windows = []
        for results in item.results:
            result = results.get(agent)
            found = bool(result is not None and result.selected)
            if found and self.params["confirm"]:
                for prediction in result.selected:
                    prediction.selected = False
                self.unconfirmed += 1
            windows.append({"seen": found, "both": False})
        item.data["stereo"] = {"partner": None, "windows": windows}
        return item

    # comparing

    def _compare(self, left: WorkItem, right: WorkItem):
        self.pairs += 1
        agent = self.params["agent"]
        max_dy = self.params["max_dy"]
        windows_left, windows_right = [], []
        for index in range(max(len(left.results), len(right.results))):
            a = left.results[index].get(agent) if index < len(left.results) else None
            b = right.results[index].get(agent) if index < len(right.results) else None
            window = left.windows[min(index, len(left.windows) - 1)]
            other_window = right.windows[min(index, len(right.windows) - 1)]
            objects_a = find_objects(a, window.width, window.height) if a is not None else []
            objects_b = find_objects(b, other_window.width, other_window.height) if b is not None else []
            both = bool(objects_a) and bool(objects_b)
            entry_a: dict = {"objects": len(objects_a), "both": both}
            entry_b: dict = {"objects": len(objects_b), "both": both}
            keep_a = keep_b = None  # prediction indices confirmed (None: all, if both)
            if max_dy is not None:
                pairs = match_objects(objects_a, objects_b, max_dy, self.params["min_disparity"], self.params["max_disparity"])
                matches = []
                for i, j in pairs:
                    oa, ob = objects_a[i], objects_b[j]
                    match = {
                        "left": {"x": oa["x"], "y": oa["y"], "pixels": oa["pixels"]},
                        "right": {"x": ob["x"], "y": ob["y"], "pixels": ob["pixels"]},
                        "disparity": round(oa["x"] - ob["x"], 1),
                    }
                    if self.params["focal_px"] is not None and match["disparity"] > 0:
                        match["distance_mm"] = round(self.params["focal_px"] * self.params["baseline_mm"] / match["disparity"], 1)
                    matches.append(match)
                entry_a["matches"] = entry_b["matches"] = matches
                entry_a["both"] = entry_b["both"] = both = bool(matches)
                keep_a = {p for i, _ in pairs for p in objects_a[i]["_predictions"]}
                keep_b = {p for _, j in pairs for p in objects_b[j]["_predictions"]}
            if objects_a or objects_b:
                if both:
                    self.confirmed += 1
                else:
                    self.unconfirmed += 1
            if self.params["confirm"]:
                for result, keep in ((a, keep_a), (b, keep_b)):
                    if result is None:
                        continue
                    for position, prediction in enumerate(result.selected):
                        if not both or (keep is not None and position not in keep):
                            prediction.selected = False
            windows_left.append(entry_a)
            windows_right.append(entry_b)
        left.data["stereo"] = {"partner": right.camera, "partner_index": right.index, "side": "left", "windows": windows_left}
        right.data["stereo"] = {"partner": left.camera, "partner_index": left.index, "side": "right", "windows": windows_right}

    def statistics_details(self):
        """pairs: blocks with a partner; alone: blocks without; confirmed / unconfirmed: windows
        with detections that both cameras / only one camera saw."""
        return {"pairs": self.pairs, "alone": self.alone, "confirmed": self.confirmed, "unconfirmed": self.unconfirmed}


__all__ = ["StereoStep", "find_objects", "match_objects"]
