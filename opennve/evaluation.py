"""Evaluation: the events a workflow found (CSV or HDF5) against a labeled HDF5 recording.

The labeled recording is the reference (ground truth): its "l" column says which events belong to a
target (for instance 2 = insect). The predictions are the events a workflow wrote, for instance
with the steps label_events and write (CSV). Every event of the reference is matched with the
predictions by its time stamp, position and polarity:

    true positive (TP):  target in the reference, found by the workflow
    false positive (FP): no target in the reference, found by the workflow
    false negative (FN): target in the reference, not found
    true negative (TN):  no target, not found

    report = opennve.evaluate_events("output/insects_left.csv", "data/flight_labeled.h5")
    print(report.text())                    # TP, FP, FN, TN, precision, recall, F1, ...
    report.to_dict()                        # also per time bin and per reference label

On the command line: opennve evaluate output/insects_left.csv data/flight_labeled.h5
"""

from __future__ import annotations

import csv
import dataclasses
import json
import pathlib
import time
import typing

import numpy as np

PathLike = typing.Union[str, "pathlib.Path"]

_PREDICTION_ALIASES = {
    "x": ("x",),
    "y": ("y",),
    "p": ("p", "polarity", "pol", "on"),
    "t": ("t", "ts", "timestamp", "timestamps", "time"),
    "l": ("l", "label", "labels", "class", "class_id"),
}


def _ratio(a: int, b: int) -> typing.Optional[float]:
    return float(a / b) if b else None


@dataclasses.dataclass
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0

    def add(self, other: "Counts"):
        self.tp += other.tp
        self.fp += other.fp
        self.fn += other.fn
        self.tn += other.tn

    def metrics(self) -> dict[str, typing.Optional[float]]:
        """precision (found events that are targets), recall (target events found), f1, iou
        (TP / (TP + FP + FN)), accuracy, specificity (non-target events left out), fp_rate."""
        tp, fp, fn, tn = self.tp, self.fp, self.fn, self.tn
        precision, recall = _ratio(tp, tp + fp), _ratio(tp, tp + fn)
        f1 = (2 * precision * recall / (precision + recall)
              if precision is not None and recall is not None and precision + recall else
              (0.0 if precision is not None and recall is not None else None))
        return {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "iou": _ratio(tp, tp + fp + fn),
            "accuracy": _ratio(tp + tn, tp + fp + fn + tn),
            "specificity": _ratio(tn, tn + fp),
            "fp_rate": _ratio(fp, fp + tn),
        }

    def to_dict(self) -> dict:
        return {"tp": self.tp, "fp": self.fp, "fn": self.fn, "tn": self.tn}


@dataclasses.dataclass
class EvaluationReport:
    """Result of evaluate_events()."""

    predictions: str
    reference: str
    counts: Counts
    target_labels: typing.Optional[list[int]]  # None: every label other than 0
    reference_events: int
    reference_targets: int
    predicted_events: int  # events in the predictions counted as found
    unmatched: int  # predicted events without an equal event in the reference
    time_offset_us: int  # added to the time stamps of the predictions
    start_us: int
    end_us: int
    bin_ms: float
    bins: list[dict]  # per time bin: start_s, tp, fp, fn, tn
    labels: list[dict]  # per reference label: label, events, found, recall (target labels) / fp_rate
    width: int
    height: int
    maps: typing.Optional[dict[str, np.ndarray]] = None  # per pixel: tp, fp, fn (height x width)
    seconds: float = 0.0
    warnings: list[str] = dataclasses.field(default_factory=list)

    @property
    def metrics(self) -> dict:
        return self.counts.metrics()

    def to_dict(self, maps: bool = False) -> dict:
        result = {
            "predictions": self.predictions,
            "reference": self.reference,
            **self.counts.to_dict(),
            **self.metrics,
            "target_labels": self.target_labels,
            "reference_events": self.reference_events,
            "reference_targets": self.reference_targets,
            "predicted_events": self.predicted_events,
            "unmatched": self.unmatched,
            "time_offset_us": self.time_offset_us,
            "start_us": self.start_us,
            "end_us": self.end_us,
            "duration_s": (self.end_us - self.start_us) / 1e6 if self.end_us >= self.start_us else 0.0,
            "bin_ms": self.bin_ms,
            "bins": self.bins,
            "labels": self.labels,
            "resolution": {"width": self.width, "height": self.height},
            "seconds": self.seconds,
            "warnings": list(self.warnings),
        }
        if maps and self.maps is not None:
            result["maps"] = {name: value.tolist() for name, value in self.maps.items()}
        return result

    def save(self, path: PathLike) -> pathlib.Path:
        """Writes the report as JSON (without the pixel maps)."""
        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2))
        return path

    def text(self) -> str:
        def percent(value):
            return "-" if value is None else f"{value * 100:.2f} %"

        m = self.metrics
        c = self.counts
        targets = "all labels other than 0" if self.target_labels is None else ", ".join(map(str, self.target_labels))
        lines = [
            f"predictions  {self.predictions}",
            f"reference    {self.reference} ({self.width} x {self.height})",
            f"targets      label {targets}: {self.reference_targets:,} of {self.reference_events:,} events",
            f"time         {self.start_us / 1e6:.3f} s .. {self.end_us / 1e6:.3f} s"
            + (f" (predictions shifted by {self.time_offset_us / 1e6:+.6f} s)" if self.time_offset_us else ""),
            "",
            f"                 found      not found",
            f"target       TP {c.tp:>12,}  FN {c.fn:>12,}",
            f"no target    FP {c.fp:>12,}  TN {c.tn:>12,}",
            "",
            f"precision    {percent(m['precision'])}   (found events that are targets)",
            f"recall       {percent(m['recall'])}   (target events found)",
            f"F1           {percent(m['f1'])}",
            f"IoU          {percent(m['iou'])}",
            f"accuracy     {percent(m['accuracy'])}",
            f"FP rate      {percent(m['fp_rate'])}   (non-target events found)",
        ]
        if self.unmatched:
            lines.append(f"unmatched    {self.unmatched:,} predicted events are not in the reference")
        if self.labels:
            lines.append("")
            for entry in self.labels:
                if entry["target"]:
                    lines.append(f"label {entry['label']:<6} {entry['events']:>12,} events, found {entry['found']:,} "
                                 f"({percent(entry['recall'])})")
                else:
                    lines.append(f"label {entry['label']:<6} {entry['events']:>12,} events, found {entry['found']:,} "
                                 f"(false positives, {percent(entry['fp_rate'])})")
        for warning in self.warnings:
            lines.append(f"warning: {warning}")
        return "\n".join(lines)


# ------------------------------------------------------------------ predictions


def _match_names(names: typing.Sequence[str]) -> dict[str, int]:
    lowered = {name.strip().lower(): index for index, name in enumerate(names)}
    result = {}
    for column, aliases in _PREDICTION_ALIASES.items():
        for alias in aliases:
            if alias in lowered:
                result[column] = lowered[alias]
                break
    return result


def read_predictions(path: PathLike, labels: typing.Optional[typing.Iterable[int]] = None) -> np.ndarray:
    """The events of a prediction file (CSV with a header, as the write step writes it, or HDF5),
    as a structured array t, x, y, p (sorted by time). With a label column, only the events with a
    label other than 0 count as found (or with one of labels)."""
    path = pathlib.Path(path)
    from .recordings.hdf5 import HDF5_SUFFIXES, is_hdf5

    if path.suffix.lower() in HDF5_SUFFIXES or (path.suffix.lower() != ".csv" and is_hdf5(path)):
        from .recordings.hdf5 import read_hdf5

        events = read_hdf5(path)
        t, x, y, p = events["t"], events["x"], events["y"], events["on"].astype(np.uint8)
        label = events["l"] if "l" in (events.dtype.names or ()) else None
    else:
        with open(path, newline="", encoding="utf-8") as file:
            header = next(csv.reader([file.readline()]), [])
            columns = _match_names(header)
            missing = [name for name in ("x", "y", "t") if name not in columns]
            if missing:
                raise ValueError(
                    f"{path}: the CSV needs a header with the columns x, y, t (and p); found: {', '.join(header) or 'nothing'}"
                )
            wanted = [name for name in ("t", "x", "y", "p", "l") if name in columns]
            values = np.loadtxt(file, delimiter=",", dtype=np.int64, usecols=[columns[name] for name in wanted], ndmin=2)
        data = {name: values[:, index] for index, name in enumerate(wanted)}
        t, x, y = data["t"], data["x"], data["y"]
        p = (data["p"] > 0).astype(np.uint8) if "p" in data else None
        label = data.get("l")
    keep = np.ones(len(t), bool)
    if label is not None:
        keep = np.isin(label, list(labels)) if labels is not None else label != 0
    result = np.empty(int(keep.sum()), np.dtype([("t", "<i8"), ("x", "<u2"), ("y", "<u2"), ("p", "u1")]))
    result["t"], result["x"], result["y"] = t[keep], x[keep], y[keep]
    result["p"] = p[keep] if p is not None else 255  # 255: polarity unknown, matches both
    return result[np.argsort(result["t"], kind="stable")]


# ------------------------------------------------------------------ matching


def _match(ref: np.ndarray, positive: np.ndarray, ref_labels: typing.Optional[np.ndarray], pred: np.ndarray,
           any_polarity: bool):
    """Per unique event (t, x, y, p) of the chunk: positives, negatives, predicted.
    Returns t, x, y, tp, fp, fn, tn, unmatched per key, and per label: (labels, events, found)."""
    t_all = np.concatenate([ref["t"], pred["t"]])
    times = np.unique(t_all)
    width = int(max(ref["x"].max(initial=0), pred["x"].max(initial=0))) + 1
    height = int(max(ref["y"].max(initial=0), pred["y"].max(initial=0))) + 1

    def keys(events, polarity):
        rank = np.searchsorted(times, events["t"]).astype(np.int64)
        key = (rank * height + events["y"].astype(np.int64)) * width + events["x"].astype(np.int64)
        return key * 2 + (0 if polarity is None else polarity.astype(np.int64))

    ref_p = None if any_polarity else ref["p"]
    ref_keys = keys(ref, ref_p)
    pred_keys = keys(pred, None if any_polarity else pred["p"])
    unique, inverse = np.unique(np.concatenate([ref_keys, pred_keys]), return_inverse=True)
    ref_index, pred_index = inverse[: len(ref_keys)], inverse[len(ref_keys):]
    size = len(unique)
    pos = np.bincount(ref_index[positive], minlength=size)
    neg = np.bincount(ref_index[~positive], minlength=size)
    found = np.bincount(pred_index, minlength=size)
    tp = np.minimum(found, pos)
    fp = np.minimum(found - tp, neg)
    unmatched = found - tp - fp
    fn = pos - tp
    tn = neg - fp
    pixel = (unique // 2) % (width * height)
    key_t = times[(unique // 2) // (width * height)]
    per_label = None
    if ref_labels is not None:
        values = np.unique(ref_labels)
        events, hits = [], []
        for value in values:
            mask = ref_labels == value
            count = np.bincount(ref_index[mask], minlength=size)
            events.append(int(mask.sum()))
            hits.append(int(np.minimum(found, count).sum()))
        per_label = (values, events, hits)
    return key_t, pixel % width, pixel // width, tp, fp, fn, tn, unmatched, per_label


def evaluate_events(
    predictions: PathLike,
    reference: PathLike,
    *,
    labels: typing.Optional[typing.Iterable[int]] = None,
    predicted_labels: typing.Optional[typing.Iterable[int]] = None,
    bin_ms: float = 1000.0,
    start_s: typing.Optional[float] = None,
    end_s: typing.Optional[float] = None,
    time_offset: typing.Union[str, int] = "auto",
    any_polarity: bool = False,
    maps: bool = False,
    chunk_events: int = 2_000_000,
    progress: typing.Optional[typing.Callable[[float], None]] = None,
    **hdf5_options,
) -> EvaluationReport:
    """Compares the events a workflow found with a labeled HDF5 recording, event by event.

    predictions: CSV (header with t, x, y, p and optionally a label column) or HDF5 file of the
        found events, for instance from the steps label_events and write. With a label column only
        the events with a label other than 0 count as found (or with one of predicted_labels).
    reference: labeled HDF5 recording (column l). The events with one of labels are the targets
        (default: every label other than 0).
    bin_ms: duration of the time bins of report.bins.
    start_s, end_s: only this part of the reference (seconds in its time base), for instance the
        part a workflow processed.
    time_offset: µs added to the time stamps of the predictions; "auto" also tries the time base
        that starts at 0 (predictions of a recording opened with zero_time).
    any_polarity: match events without their polarity (also if the predictions have no p column).
    maps: also count TP, FP and FN per pixel (report.maps).
    progress: called with 0..1 while the reference is read.
    hdf5_options: options of opennve.open_hdf5 for the reference (dataset, time_unit, sort, ...).
    """
    from .recordings.hdf5 import open_hdf5

    started = time.perf_counter()
    target_labels = None if labels is None else sorted({int(value) for value in labels})
    if bin_ms <= 0:
        raise ValueError("bin_ms must be positive")
    pred = read_predictions(predictions, predicted_labels)
    warnings = []
    if len(pred) and np.all(pred["p"] == 255):
        any_polarity = True
    if any_polarity:
        pred["p"] = 0
    with open_hdf5(reference, window=None, **hdf5_options) as recording:
        if not recording.has_labels:
            raise ValueError(f"{reference}: the reference has no label column (l); label it first")
        source = recording.source
        total = len(source)

        def read(start, stop):
            if recording._sorted_events is not None:
                return recording._sorted_events[start:stop]
            return recording._convert(source.read(start, stop))

        width, height = recording.width, recording.height
        first_t = int(read(0, 1)["t"][0]) if total else 0
        last_t = int(read(total - 1, total)["t"][0]) if total else 0
        start_us = first_t if start_s is None else int(round(start_s * 1e6))
        end_us = last_t if end_s is None else int(round(end_s * 1e6))

        # time base of the predictions
        if time_offset == "auto":
            offset = 0
            if len(pred) and first_t > 0:
                sample = read(0, min(total, chunk_events))
                lo, hi = int(sample["t"][0]), int(sample["t"][-1])
                candidates = [0, first_t]
                best = -1
                for candidate in candidates:
                    shifted = pred["t"] + candidate
                    hits = int(np.isin(shifted[(shifted >= lo) & (shifted <= hi)], sample["t"]).sum())
                    if hits > best:
                        best, offset = hits, candidate
        else:
            offset = int(time_offset)
        if offset:
            pred["t"] = pred["t"] + offset

        in_range = (pred["t"] >= start_us) & (pred["t"] <= end_us)
        outside = int((~in_range).sum())
        pred = pred[in_range]
        counts = Counts()
        unmatched = 0
        reference_events = reference_targets = 0
        bin_us = bin_ms * 1000.0
        bin_count = max(1, int(np.floor((end_us - start_us) / bin_us)) + 1)
        bins = np.zeros((bin_count, 4), np.int64)
        label_events: dict[int, int] = {}
        label_found: dict[int, int] = {}
        pixel_maps = {name: np.zeros(height * width, np.int64) for name in ("tp", "fp", "fn")} if maps else None
        position = 0
        if start_s is not None and total:
            # first event at or after start_us (binary search over the file)
            low, high = 0, total
            while low < high:
                middle = (low + high) // 2
                if int(read(middle, middle + 1)["t"][0]) < start_us:
                    low = middle + 1
                else:
                    high = middle
            position = low
        carry = None
        pred_position = 0
        while True:
            stop = min(total, position + chunk_events)
            chunk = read(position, stop) if stop > position else None
            position = stop
            if carry is not None:
                chunk = carry if chunk is None else np.concatenate([carry, chunk])
                carry = None
            if chunk is None or not len(chunk):
                break
            if np.any(chunk["t"][1:] < chunk["t"][:-1]):
                raise ValueError(f"{reference}: the events are not sorted by time, use sort=True")
            last = position >= total or chunk["t"][-1] > end_us
            chunk = chunk[(chunk["t"] >= start_us) & (chunk["t"] <= end_us)]
            if not last and len(chunk):
                cut = int(np.searchsorted(chunk["t"], chunk["t"][-1], side="left"))
                if cut > 0:  # events with the last time stamp go to the next chunk
                    carry, chunk = chunk[cut:], chunk[:cut]
            if len(chunk):
                limit = int(chunk["t"][-1])
                pred_stop = len(pred) if last else int(np.searchsorted(pred["t"], limit, side="right"))
                part = pred[pred_position:pred_stop]
                pred_position = pred_stop
                ref = np.empty(len(chunk), part.dtype)
                ref["t"], ref["x"], ref["y"] = chunk["t"], chunk["x"], chunk["y"]
                ref["p"] = 0 if any_polarity else chunk["on"].astype(np.uint8)
                values = chunk["l"]
                positive = values != 0 if target_labels is None else np.isin(values, target_labels)
                reference_events += len(chunk)
                reference_targets += int(positive.sum())
                key_t, x, y, tp, fp, fn, tn, extra, per_label = _match(ref, positive, values, part, any_polarity)
                counts.add(Counts(int(tp.sum()), int(fp.sum()), int(fn.sum()), int(tn.sum())))
                unmatched += int(extra.sum())
                index = np.clip(((key_t - start_us) / bin_us).astype(np.int64), 0, bin_count - 1)
                for column, value in enumerate((tp, fp, fn, tn)):
                    bins[:, column] += np.bincount(index, weights=value, minlength=bin_count).astype(np.int64)
                if per_label is not None:
                    for value, events, hits in zip(*per_label):
                        label_events[int(value)] = label_events.get(int(value), 0) + events
                        label_found[int(value)] = label_found.get(int(value), 0) + hits
                if pixel_maps is not None:
                    inside = (x < width) & (y < height)
                    pixel = (y.astype(np.int64) * width + x)[inside]
                    for name, value in (("tp", tp), ("fp", fp), ("fn", fn)):
                        pixel_maps[name] += np.bincount(pixel, weights=value[inside], minlength=width * height).astype(np.int64)
            if progress is not None and total:
                progress(min(1.0, position / total))
            if last and carry is None:
                break
        unmatched += len(pred) - pred_position
    unmatched_total = unmatched + 0
    if outside:
        warnings.append(f"{outside:,} predicted events lie outside the evaluated time of the reference")
    predicted = int(counts.tp + counts.fp + unmatched_total)
    if predicted and unmatched_total > 0.5 * predicted:
        warnings.append(
            f"{unmatched_total:,} of {predicted:,} predicted events are not in the reference: "
            "is it the recording the workflow processed (time base, filters)?"
        )
    if reference_targets == 0:
        warnings.append("the reference has no target events (check the target labels)")
    label_rows = []
    for value in sorted(label_events):
        is_target = value != 0 if target_labels is None else value in target_labels
        label_rows.append({
            "label": value,
            "target": bool(is_target),
            "events": label_events[value],
            "found": label_found[value],
            "recall": _ratio(label_found[value], label_events[value]) if is_target else None,
            "fp_rate": None if is_target else _ratio(label_found[value], label_events[value]),
        })
    bin_rows = [
        {"start_s": (start_us + index * bin_us) / 1e6, "tp": int(row[0]), "fp": int(row[1]), "fn": int(row[2]), "tn": int(row[3])}
        for index, row in enumerate(bins)
    ]
    return EvaluationReport(
        predictions=str(predictions),
        reference=str(reference),
        counts=counts,
        target_labels=target_labels,
        reference_events=reference_events,
        reference_targets=reference_targets,
        predicted_events=predicted + outside,
        unmatched=unmatched_total + outside,
        time_offset_us=offset,
        start_us=start_us,
        end_us=end_us,
        bin_ms=float(bin_ms),
        bins=bin_rows,
        labels=label_rows,
        width=width,
        height=height,
        maps=None if pixel_maps is None else {name: value.reshape(height, width) for name, value in pixel_maps.items()},
        seconds=time.perf_counter() - started,
        warnings=warnings,
    )
