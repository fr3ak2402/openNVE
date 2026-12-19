"""A small, fast filter in front of an agent: which tiles go to the model at all.

The model (for instance a U-Net) costs most of a workflow's time, and most tiles contain only
noise. The tile filter decides per tile, before the model, whether it could contain something:
a handful of features from a 4x smaller image of the tile (events, active cells, the densest
cell, how clustered the active cells are, their spread, the share of ON events, ...) and a tiny
neural network (an MLP with a few dozen weights) in numpy. It costs a fraction of a millisecond
per frame and needs no TensorFlow, neither to train nor to run.

It learns from the agent itself: the training runs the workflow up to its agent, and the tiles in
which the agent found something (selected predictions) are the ones the filter must keep. The
threshold of the filter is set on held-out blocks so that it keeps a share of them (recall,
default 99.5 %); the report compares it with a plain event threshold (min_events) at the same
recall.

    opennve tile-filter train config/workflows.json --workflow insects --recording data/a.h5 \\
        --output models/tile_filter.json
    # then in the workflow, before the agent:
    {"type": "tile_filter", "filter": "../models/tile_filter.json"}

Python: train_tile_filter(...), TileFilter.load(path).keep(tiles), tile_features(tiles).
"""

from __future__ import annotations

import copy
import dataclasses
import datetime
import json
import os
import pathlib
import threading
import typing

import numpy as np

from .steps.base import Step, register_step

Say = typing.Callable[[str], None]

FEATURES = ("log_events", "active_cells", "dense_cells", "max_cell", "top4_share", "clustered", "spread",
            "fill", "on_share")
CELLS = 20  # the tile becomes CELLS x CELLS cells (80 x 80 tiles: 4 x 4 pixels per cell)
FORMAT = 1


def _quiet(_: str) -> None:
    pass


# ------------------------------------------------------------------ features


def _block(tiles) -> tuple[np.ndarray, np.ndarray]:
    """The data of the tiles as one array (n x size x size x channels, edge tiles padded) and
    their event counts."""
    datas = [np.asarray(tile.data) for tile in tiles]
    datas = [data[:, :, None] if data.ndim == 2 else data for data in datas]
    size = max(max(data.shape[0], data.shape[1]) for data in datas)
    channels = datas[0].shape[2]
    if all(data.shape[:2] == (size, size) for data in datas):
        base = getattr(datas[0], "base", None)
        if (isinstance(base, np.ndarray) and base.ndim == 4 and len(base) == len(datas)
                and all(data.base is base for data in datas)):
            block = base  # the tiles of a frame are rows of one block already (split_into_tiles)
        else:
            block = np.stack(datas)
    else:
        block = np.zeros((len(datas), size, size, channels), dtype=np.float32)
        for index, data in enumerate(datas):
            block[index, : data.shape[0], : data.shape[1]] = data
    events = np.array([tile.event_count if tile.event_count is not None else -1 for tile in tiles], dtype=np.float64)
    if np.any(events < 0):  # unknown: count the events in the data
        events = block.reshape(len(block), -1).sum(axis=1).astype(np.float64)
    return block, events


def tile_features(tiles, cells: int = CELLS) -> np.ndarray:
    """The features (FEATURES) of the tiles, n x len(FEATURES), computed for all tiles at once."""
    if not len(tiles):
        return np.zeros((0, len(FEATURES)), dtype=np.float32)
    block, events = _block(tiles)
    return features_from_block(block, events, cells)


def _pool(values: np.ndarray, pool: int, side: int) -> np.ndarray:
    """Sums of pool x pool cells of n x size x size values (n x side x side): with additions of
    slices, many times faster than sum() over the interleaved axes of a reshaped array."""
    n = len(values)
    rows = values[:, : side * pool, : side * pool].reshape(n, side * pool, side, pool)
    columns = rows[..., 0].copy()
    for offset in range(1, pool):
        columns += rows[..., offset]
    cells = columns.reshape(n, side, pool, side)
    result = cells[:, :, 0].copy()
    for offset in range(1, pool):
        result += cells[:, :, offset]
    return result


def _pool_channels(data: np.ndarray, pool: int, side: int) -> np.ndarray:
    """Sums over pool x pool pixels and all channels (n x side x side). With OpenCV one area
    resize of the whole block: the channels of a row lie next to each other, so averaging pool x
    (pool * channels) values sums a cell over its channels (0.6 ms for 104 tiles of 80 x 80)."""
    n, size, _, channels = data.shape
    if size == side * pool and data.flags.c_contiguous:
        try:
            import cv2

            flat = data.reshape(n * size, size * channels)
            return cv2.resize(flat, (side, n * side), interpolation=cv2.INTER_AREA).reshape(n, side, side) * float(
                pool * pool * channels)
        except Exception:  # no OpenCV, or a size it cannot resize
            pass
    combined = data[..., 0].copy()
    for channel in range(1, channels):
        combined += data[..., channel]
    return _pool(combined, pool, side)


def features_from_block(block: np.ndarray, events: np.ndarray, cells: int = CELLS) -> np.ndarray:
    n, size, _, channels = block.shape
    pool = max(1, size // cells)
    side = min(cells, size // pool)
    data = block.astype(np.float32, copy=False)
    counts = _pool_channels(data, pool, side)  # events (or active pixels) per cell, n x side x side
    on_total = data[..., 1].sum(axis=(1, 2)) if channels >= 2 else None
    total = counts.reshape(n, -1).sum(axis=1)
    safe_total = np.maximum(total, 1e-6)
    active = counts > 0
    area = float(side * side)
    full = float(pool * pool * max(channels, 1))
    flat = counts.reshape(n, -1)
    top4 = -np.partition(-flat, min(3, flat.shape[1] - 1), axis=1)[:, :4].sum(axis=1)
    # clustered: share of the active cells that have an active neighbour (insects are blobs, noise is scattered)
    padded = np.pad(active, ((0, 0), (1, 1), (1, 1)))
    neighbours = padded[:, :-2, 1:-1] | padded[:, 2:, 1:-1] | padded[:, 1:-1, :-2] | padded[:, 1:-1, 2:]
    active_count = active.reshape(n, -1).sum(axis=1)
    clustered = (active & neighbours).reshape(n, -1).sum(axis=1) / np.maximum(active_count, 1)
    # spread: standard deviation of the event positions (in tiles), fill: active cells in their bounding box
    coordinates = np.arange(side, dtype=np.float32)
    rows = counts.sum(axis=2)
    columns = counts.sum(axis=1)
    mean_y = (rows * coordinates).sum(axis=1) / safe_total
    mean_x = (columns * coordinates).sum(axis=1) / safe_total
    var_y = (rows * coordinates**2).sum(axis=1) / safe_total - mean_y**2
    var_x = (columns * coordinates**2).sum(axis=1) / safe_total - mean_x**2
    spread = np.sqrt(np.maximum(var_x + var_y, 0)) / side
    any_row, any_column = active.any(axis=2), active.any(axis=1)
    height = np.where(any_row.any(axis=1), side - np.argmax(any_row[:, ::-1], axis=1) - np.argmax(any_row, axis=1), 0)
    width = np.where(any_column.any(axis=1), side - np.argmax(any_column[:, ::-1], axis=1) - np.argmax(any_column, axis=1), 0)
    fill = active_count / np.maximum(height * width, 1)
    on_share = (on_total / safe_total) if on_total is not None else np.full(n, 0.5)
    features = np.stack([
        np.log1p(np.maximum(events, 0)),
        active_count / area,
        (counts >= full / 4).reshape(n, -1).sum(axis=1) / area,
        flat.max(axis=1) / full,
        top4 / safe_total,
        clustered,
        spread,
        fill,
        on_share,
    ], axis=1)
    return features.astype(np.float32)


# ------------------------------------------------------------------ the filter


@dataclasses.dataclass
class TileFilter:
    """Features -> MLP (one hidden layer, tanh) -> probability; tiles with a probability of at
    least threshold are kept."""

    mean: np.ndarray
    scale: np.ndarray
    w1: np.ndarray
    b1: np.ndarray
    w2: np.ndarray
    b2: float
    threshold: float = 0.5
    cells: int = CELLS
    info: dict = dataclasses.field(default_factory=dict)

    def scores(self, features: np.ndarray) -> np.ndarray:
        hidden = np.tanh(((features - self.mean) / self.scale) @ self.w1 + self.b1)
        logits = hidden @ self.w2 + self.b2
        return 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))

    def keep(self, tiles, threshold: typing.Optional[float] = None) -> np.ndarray:
        """Which tiles to keep (bool array)."""
        if not len(tiles):
            return np.zeros(0, dtype=bool)
        return self.scores(tile_features(tiles, self.cells)) >= (self.threshold if threshold is None else threshold)

    def to_dict(self) -> dict:
        return {"format": FORMAT, "kind": "opennve tile filter", "features": list(FEATURES), "cells": self.cells,
                "threshold": float(self.threshold), "mean": self.mean.tolist(), "scale": self.scale.tolist(),
                "w1": self.w1.tolist(), "b1": self.b1.tolist(), "w2": self.w2.tolist(), "b2": float(self.b2),
                "info": self.info}

    def save(self, path) -> pathlib.Path:
        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=1) + "\n")
        return path

    @classmethod
    def from_dict(cls, data: dict) -> "TileFilter":
        if data.get("kind") != "opennve tile filter" or data.get("format") != FORMAT:
            raise ValueError("not an openNVE tile filter (format 1)")
        if list(data.get("features", [])) != list(FEATURES):
            raise ValueError("the tile filter was trained with other features; train it again")
        array = lambda key: np.asarray(data[key], dtype=np.float32)  # noqa: E731
        return cls(mean=array("mean"), scale=array("scale"), w1=array("w1"), b1=array("b1"), w2=array("w2"),
                   b2=float(data["b2"]), threshold=float(data["threshold"]), cells=int(data.get("cells", CELLS)),
                   info=dict(data.get("info") or {}))

    @classmethod
    def load(cls, path) -> "TileFilter":
        try:
            return cls.from_dict(json.loads(pathlib.Path(path).read_text()))
        except (OSError, ValueError, KeyError) as error:
            raise ValueError(f"tile filter {path}: {error}") from error


def fit_mlp(features: np.ndarray, labels: np.ndarray, hidden: int = 16, epochs: int = 60, seed: int = 0,
            batch_size: int = 1024, learning_rate: float = 0.01) -> TileFilter:
    """Trains the MLP (Adam, cross entropy, positives weighted to balance the classes)."""
    rng = np.random.default_rng(seed)
    x = features.astype(np.float64)
    y = labels.astype(np.float64)
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-6] = 1.0
    x = (x - mean) / scale
    count, width = x.shape
    positives = max(float(y.sum()), 1.0)
    weight_positive = min((count - positives) / positives, 100.0) if positives < count else 1.0
    params = {"w1": rng.normal(0, 1 / np.sqrt(width), (width, hidden)), "b1": np.zeros(hidden),
              "w2": rng.normal(0, 1 / np.sqrt(hidden), hidden), "b2": np.zeros(1)}
    moments = {key: (np.zeros_like(value), np.zeros_like(value)) for key, value in params.items()}
    step = 0
    for _ in range(epochs):
        order = rng.permutation(count)
        for start in range(0, count, batch_size):
            index = order[start : start + batch_size]
            xb, yb = x[index], y[index]
            hidden_values = np.tanh(xb @ params["w1"] + params["b1"])
            logits = hidden_values @ params["w2"] + params["b2"][0]
            p = 1 / (1 + np.exp(-np.clip(logits, -30, 30)))
            weights = np.where(yb > 0, weight_positive, 1.0)
            grad_logits = (p - yb) * weights / len(index)
            grads = {"w2": hidden_values.T @ grad_logits, "b2": np.array([grad_logits.sum()])}
            grad_hidden = np.outer(grad_logits, params["w2"]) * (1 - hidden_values**2)
            grads["w1"] = xb.T @ grad_hidden
            grads["b1"] = grad_hidden.sum(axis=0)
            step += 1
            for key, grad in grads.items():
                first, second = moments[key]
                first[...] = 0.9 * first + 0.1 * grad
                second[...] = 0.999 * second + 0.001 * grad**2
                params[key] -= learning_rate * (first / (1 - 0.9**step)) / (np.sqrt(second / (1 - 0.999**step)) + 1e-8)
    return TileFilter(mean=mean.astype(np.float32), scale=scale.astype(np.float32),
                      w1=params["w1"].astype(np.float32), b1=params["b1"].astype(np.float32),
                      w2=params["w2"].astype(np.float32), b2=float(params["b2"][0]))


def threshold_for_recall(scores: np.ndarray, labels: np.ndarray, recall: float) -> float:
    """The highest threshold that keeps at least recall of the positives."""
    positive_scores = np.sort(scores[labels.astype(bool)])
    if not len(positive_scores):
        return 0.5
    allowed = int(np.floor((1 - recall) * len(positive_scores)))  # positives that may be dropped
    return float(positive_scores[min(allowed, len(positive_scores) - 1)])


# ------------------------------------------------------------------ training data from a workflow


@register_step("tile_filter_data")
class TileFilterDataStep(Step):
    """Notes the filter features of every tile the agent saw and whether it selected it, and drops
    the items (used by train_tile_filter). agent: agent name."""

    kind = "sink"
    MAX_THREADS = 1
    PARAMETERS = {"agent": None, "cells": CELLS}

    def validate(self):
        if not isinstance(self.params["agent"], str):
            raise ValueError("step tile_filter_data: agent (name) is required")
        self.features: list[np.ndarray] = []
        self.labels: list[np.ndarray] = []
        self.events: list[np.ndarray] = []
        self.blocks: list[np.ndarray] = []
        self._lock = threading.Lock()

    def process(self, item):
        agent = self.params["agent"]
        for results in item.results:
            result = results.get(agent)
            if result is None or not result.predictions or result.predictions[0].tile is None:
                continue
            tiles = [prediction.tile for prediction in result.predictions]
            block, events = _block(tiles)
            features = features_from_block(block, events, self.params["cells"])
            labels = np.array([bool(prediction.selected) for prediction in result.predictions])
            with self._lock:
                self.features.append(features)
                self.labels.append(labels)
                self.events.append(events)
                self.blocks.append(np.full(len(tiles), item.index, dtype=np.int64))
        return None


def collect_tile_filter_data(workflows, name=None, recordings=None, blocks=None, cpus=None, say: Say = _quiet):
    """Runs the workflow up to its agent (once per recording) and returns the training data:
    {"features", "labels", "events", "blocks", "agent", "frame", "configured"}."""
    from .benchmark import _agents, _frame_config, _model_agent
    from .engine import Workflow, WorkflowConfig, load_workflow_config
    from .thresholds import _agent_step

    config = workflows if isinstance(workflows, WorkflowConfig) else load_workflow_config(workflows, name)
    index, agent_name, _ = _agent_step(config)
    agent, frame_name = _model_agent(config, _agents(config))
    frame = _frame_config(config, agent, frame_name)
    if frame.tiles is None:
        raise ValueError(f"agent {agent_name} works on whole frames ({frame.name} has no tiles): no tile filter")
    sources = [pathlib.Path(path).resolve() for path in (recordings or [])] or [None]
    parts = {"features": [], "labels": [], "events": [], "blocks": []}
    offset = 0
    for source in sources:
        if source is not None and not source.exists():
            raise ValueError(f"recording not found: {source}")
        steps = copy.deepcopy(config.steps[: index + 1])
        steps = [step for step in steps if step.get("type") != "tile_filter"]  # train on all tiles
        if source is not None:
            steps[0]["path"] = str(source)
        if blocks:
            steps[0]["max_blocks"] = int(blocks)
        steps.append({"type": "tile_filter_data", "name": "tile_filter_data", "agent": agent_name})
        workflow = Workflow(dataclasses.replace(config, steps=steps, cpus=cpus or config.cpus or "auto"))
        say(f"Running {config.name} up to agent {agent_name}" + (f" on {source.name}" if source else "") + " ...")
        workflow.run()
        steps_found = [instance for stage in workflow._stages for instance in stage.instances
                       if isinstance(instance, TileFilterDataStep)]
        count = 0
        for instance in steps_found:
            for key in parts:
                values = getattr(instance, key)
                if key == "blocks":
                    values = [value + offset for value in values]
                parts[key] += values
            count += sum(len(values) for values in instance.labels)
        offset += 10**9  # blocks of different recordings stay apart
        say(f"  {count} tiles")
    data = {key: (np.concatenate(values) if values else np.zeros((0, len(FEATURES)) if key == "features" else 0))
            for key, values in parts.items()}
    data.update({"agent": agent_name, "frame": frame.name, "configured": int(frame.tiles.min_events),
                 "workflow": config.name, "recordings": [str(source) for source in sources if source is not None]})
    return data


def train_tile_filter(
    workflows,
    name: typing.Optional[str] = None,
    recordings: typing.Optional[typing.Sequence] = None,
    output=None,
    recall: float = 0.995,
    validation: float = 0.2,
    blocks: typing.Optional[int] = None,
    cpus: typing.Optional[int] = None,
    hidden: int = 16,
    epochs: int = 60,
    data: typing.Optional[dict] = None,
    say: Say = _quiet,
) -> dict[str, typing.Any]:
    """Trains a tile filter for the agent of a workflow (see the module documentation).

    recordings: recordings to learn from (None: the workflow's source); the last validation share
    of the blocks (in time order, per recording) checks the filter and sets its threshold.
    recall: share of the tiles the agent selects that the filter must keep (default 0.995).
    output: path of the filter (.json; None: not saved). data: training data from
    collect_tile_filter_data (skips running the workflow).

    Returns the report: {"filter" (path), "recall", "threshold", "train", "validation"
    (tiles, selected, kept share, recall, compared with min_events at the same recall), ...}.
    """
    from .._version import version_string

    if not 0 < recall <= 1:
        raise ValueError("recall must be between 0 and 1")
    if not 0 < validation < 1:
        raise ValueError("validation must be between 0 and 1")
    if data is None:
        data = collect_tile_filter_data(workflows, name, recordings, blocks, cpus, say)
    features, labels, events, block_ids = data["features"], data["labels"].astype(bool), data["events"], data["blocks"]
    if len(labels) < 50 or labels.sum() < 10:
        raise ValueError(f"too little to learn from: {len(labels)} tiles, {int(labels.sum())} selected by the agent "
                         "(use more or longer recordings)")
    # the last blocks (in time) of each recording check the filter
    unique = np.unique(block_ids)
    recording_of = unique // 10**9
    held = set()
    for recording in np.unique(recording_of):
        ids = unique[recording_of == recording]
        held.update(ids[int(len(ids) * (1 - validation)) :].tolist())
    is_validation = np.isin(block_ids, list(held))
    if not labels[is_validation].any() or not labels[~is_validation].any():
        is_validation = np.random.default_rng(0).random(len(labels)) < validation  # too few blocks: random tiles
    train_x, train_y = features[~is_validation], labels[~is_validation]
    say(f"Training on {len(train_y)} tiles ({int(train_y.sum())} selected), checking on {int(is_validation.sum())} ...")
    model = fit_mlp(train_x, train_y, hidden=hidden, epochs=epochs)
    validation_scores = model.scores(features[is_validation])
    model.threshold = threshold_for_recall(validation_scores, labels[is_validation], recall)

    def summary(mask: np.ndarray) -> dict:
        kept = model.scores(features[mask]) >= model.threshold
        y = labels[mask]
        # a plain event threshold with at least the same recall
        event_threshold = threshold_for_recall(events[mask], y, max(recall, (kept & y).sum() / max(y.sum(), 1)))
        by_events = events[mask] >= event_threshold
        return {
            "tiles": int(mask.sum()), "selected": int(y.sum()),
            "kept": round(float(kept.mean()), 4), "recall": round(float((kept & y).sum() / max(y.sum(), 1)), 4),
            "dropped_selected": int((~kept & y).sum()),
            "min_events_same_recall": int(event_threshold), "kept_by_min_events": round(float(by_events.mean()), 4),
        }

    report = {
        "date": datetime.datetime.now().isoformat(timespec="seconds"), "openNVE": version_string(),
        "workflow": data.get("workflow"), "agent": data.get("agent"), "frame": data.get("frame"),
        "recordings": data.get("recordings"), "recall_target": recall, "threshold": round(model.threshold, 6),
        "train": summary(~is_validation), "validation": summary(is_validation), "filter": None,
    }
    model.info = {key: report[key] for key in ("date", "workflow", "agent", "frame", "recall_target", "validation")}
    report["step_filter"] = None
    if output is not None:
        saved = model.save(output)
        report["filter"] = str(saved)
        report["step_filter"] = str(saved)
        if workflows is not None:  # the step resolves the path relative to the workflows file
            try:
                base = pathlib.Path(workflows).resolve().parent
                report["step_filter"] = pathlib.Path(os.path.relpath(pathlib.Path(saved).resolve(), base)).as_posix()
            except (ValueError, OSError):  # another drive on Windows
                report["step_filter"] = str(pathlib.Path(saved).resolve())
    share = float(labels.mean())
    report["warning"] = (
        "the agent selected almost every tile: there is little to learn about which tiles to drop"
        if share > 0.95 else None)
    report["model"] = model
    return report


def tile_filter_report(report: dict[str, typing.Any]) -> str:
    lines = [f"openNVE tile filter, {report.get('date', '')}, workflow {report.get('workflow')}, agent {report.get('agent')}"]
    for name in ("train", "validation"):
        part = report[name]
        lines.append(
            f"  {name:<10} {part['tiles']:>8} tiles, {part['selected']:>6} selected by the agent: the filter keeps "
            f"{part['kept'] * 100:5.1f} % of the tiles and {part['recall'] * 100:6.2f} % of the selected "
            f"({part['dropped_selected']} dropped)")
    part = report["validation"]
    lines.append(f"\nModel work with the filter: {part['kept'] * 100:.1f} % of the tiles (held-out blocks); "
                 f"min_events {part['min_events_same_recall']} would keep {part['kept_by_min_events'] * 100:.1f} % "
                 f"for the same recall.")
    lines.append(f"Threshold {report['threshold']:.4g} (recall target {report['recall_target'] * 100:g} %).")
    if report.get("warning"):
        lines.append(f"Warning: {report['warning']}.")
    if report.get("filter"):
        lines.append(f"\nSaved: {report['filter']}")
        lines.append("Use it in the workflow, before the agent step: "
                     f'{{"type": "tile_filter", "filter": "{report.get("step_filter") or report["filter"]}"}}')
    lines.append("The filter learns what the agent finds: check the workflow with it on a labeled recording (evaluate).")
    return "\n".join(lines)


# ------------------------------------------------------------------ the workflow step


@register_step("tile_filter")
class TileFilterStep(Step):
    """Removes the tiles a tile filter rejects from the frames, before the agent step.

    filter: path of the filter (.json, opennve tile-filter train). frame: name of the frame
    configuration whose tiles are filtered (null: every frame with tiles). threshold: overrides the
    threshold of the filter (lower keeps more tiles).
    """

    PARAMETERS = {"filter": None, "frame": None, "threshold": None}

    def validate(self):
        path = self.params["filter"]
        if not isinstance(path, str) or not path:
            raise ValueError("step tile_filter: filter (path of the .json) is required")
        self.model = TileFilter.load(self.context.path(path))
        threshold = self.params["threshold"]
        if threshold is not None and (isinstance(threshold, bool) or not isinstance(threshold, (int, float))
                                      or not 0 <= threshold <= 1):
            raise ValueError("step tile_filter: threshold must be a number between 0 and 1")
        self.kept = 0
        self.seen = 0
        self._lock = threading.Lock()

    def process(self, item):
        wanted = self.params["frame"]
        kept_total = seen_total = 0
        for frames in item.frames:
            for name, frame in frames.items():
                if (wanted is not None and name != wanted) or not frame.tiles:
                    continue
                tiles = list(frame.tiles)
                block, events = _block(tiles)
                scores = self.model.scores(features_from_block(block, events, self.model.cells))
                keep = scores >= (self.model.threshold if self.params["threshold"] is None else self.params["threshold"])
                seen_total += len(tiles)
                kept_total += int(keep.sum())
                if keep.all():
                    continue
                indices = np.flatnonzero(keep)
                if block.shape[1:3] == np.asarray(tiles[0].data).shape[:2] and all(
                        np.asarray(tile.data).shape == np.asarray(tiles[0].data).shape for tile in tiles):
                    kept_block = block[indices]  # one copy: the agent takes it as its batch without stacking
                    frame.tiles = [dataclasses.replace(tiles[index], data=kept_block[position])
                                   for position, index in enumerate(indices)]
                else:
                    frame.tiles = [tiles[index] for index in indices]
        with self._lock:
            self.kept += kept_total
            self.seen += seen_total
        return item
