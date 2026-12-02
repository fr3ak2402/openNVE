"""Tests for opennve.evaluate_events (predictions against a labeled HDF5 recording)."""

import json

import numpy as np
import pytest

import opennve
from opennve.cli import main

h5py = pytest.importorskip("h5py")


def _reference(path, count=20000, seed=1, start=5_000_000, span=3_000_000):
    rng = np.random.default_rng(seed)
    events = {
        "t": np.sort(rng.integers(start, start + span, count)).astype(np.int64),
        "x": rng.integers(0, 64, count).astype(np.uint16),
        "y": rng.integers(0, 32, count).astype(np.uint16),
        "p": (rng.random(count) < 0.5).astype(np.uint8),
    }
    events["l"] = np.where(events["x"] < 16, 2, np.where(events["x"] > 60, 1, 0)).astype(np.int32)
    with h5py.File(path, "w") as file:
        group = file.create_group("events")
        for name, values in events.items():
            group.create_dataset(name, data=values)
        group.attrs["width"], group.attrs["height"] = 64, 32
    return events


def _write_csv(path, events, mask, label=2, extra=()):
    lines = ["t,x,y,p,l"]
    for t, x, y, p in zip(events["t"][mask], events["x"][mask], events["y"][mask], events["p"][mask]):
        lines.append(f"{t},{x},{y},{p},{label}")
    lines.extend(extra)
    path.write_text("\n".join(lines) + "\n")


def _brute(events, found, targets):
    positive = np.isin(events["l"], targets)
    return (int((positive & found).sum()), int((~positive & found).sum()),
            int((positive & ~found).sum()), int((~positive & ~found).sum()))


def test_counts_match_event_by_event(tmp_path):
    events = _reference(tmp_path / "ref.h5")
    rng = np.random.default_rng(2)
    # the "model" finds 80 % of the insects (label 2) and some background events
    found = ((events["l"] == 2) & (rng.random(len(events["t"])) < 0.8)) | (rng.random(len(events["t"])) < 0.05)
    _write_csv(tmp_path / "pred.csv", events, found, extra=["1,1,1,1,2"])  # one event that is not in the reference
    report = opennve.evaluate_events(tmp_path / "pred.csv", tmp_path / "ref.h5", labels=[2], chunk_events=3000, bin_ms=500)
    tp, fp, fn, tn = _brute(events, found, [2])
    assert (report.counts.tp, report.counts.fp, report.counts.fn, report.counts.tn) == (tp, fp, fn, tn)
    assert report.unmatched == 1
    assert report.metrics["precision"] == pytest.approx(tp / (tp + fp))
    assert report.metrics["recall"] == pytest.approx(tp / (tp + fn))
    assert sum(row["tp"] for row in report.bins) == tp and sum(row["fn"] for row in report.bins) == fn
    assert len(report.bins) == 6  # 3 s in bins of 500 ms
    by_label = {row["label"]: row for row in report.labels}
    assert by_label[2]["target"] and by_label[2]["recall"] == pytest.approx(tp / (tp + fn))
    assert not by_label[0]["target"] and by_label[0]["found"] > 0
    data = report.to_dict()
    json.dumps(data)
    assert data["tp"] == tp and data["f1"] is not None
    assert "TP" in report.text() and "precision" in report.text()


def test_default_targets_time_range_maps_and_offset(tmp_path):
    events = _reference(tmp_path / "ref.h5")
    found = events["l"] > 0
    # predictions written with time stamps from 0 (zero_time): found automatically
    shifted = dict(events)
    shifted["t"] = events["t"] - events["t"][0]
    _write_csv(tmp_path / "pred.csv", shifted, found)
    report = opennve.evaluate_events(tmp_path / "pred.csv", tmp_path / "ref.h5", maps=True, chunk_events=4096)
    assert report.time_offset_us == int(events["t"][0])
    assert report.counts.fp == 0 and report.counts.fn == 0 and report.counts.tp == int(found.sum())
    assert report.maps["tp"].shape == (32, 64) and report.maps["tp"][:, 16:61].sum() == 0
    # a part of the reference only
    start, end = 6.0, 7.0
    report = opennve.evaluate_events(tmp_path / "pred.csv", tmp_path / "ref.h5", start_s=start, end_s=end, labels=[2],
                                     chunk_events=2048)
    inside = (events["t"] >= start * 1e6) & (events["t"] <= end * 1e6)
    assert report.reference_events == int(inside.sum())
    assert report.counts.tp == int((inside & (events["l"] == 2)).sum())
    assert report.counts.fp == int((inside & (events["l"] == 1)).sum())  # label 1 is no target here
    assert report.unmatched > 0 and report.warnings


def test_label_column_of_predictions_and_polarity(tmp_path):
    events = _reference(tmp_path / "ref.h5", count=3000)
    lines = ["x,y,t"]  # no polarity, no label: every row counts as found
    target = events["l"] == 2
    for t, x, y in zip(events["t"][target], events["x"][target], events["y"][target]):
        lines.append(f"{x},{y},{t}")
    (tmp_path / "nop.csv").write_text("\n".join(lines) + "\n")
    report = opennve.evaluate_events(tmp_path / "nop.csv", tmp_path / "ref.h5", labels=[2])
    assert report.counts.tp == int(target.sum()) and report.counts.fn == 0
    # label 0 rows (only_labeled = false) do not count as found
    _write_csv(tmp_path / "all.csv", events, np.ones(len(events["t"]), bool), label=0)
    report = opennve.evaluate_events(tmp_path / "all.csv", tmp_path / "ref.h5", labels=[2])
    assert report.counts.tp == 0 and report.counts.fp == 0


def test_errors_and_cli(tmp_path, capsys):
    events = _reference(tmp_path / "ref.h5", count=2000)
    _write_csv(tmp_path / "pred.csv", events, events["l"] == 2)
    with h5py.File(tmp_path / "plain.h5", "w") as file:
        group = file.create_group("events")
        for name in ("t", "x", "y", "p"):
            group.create_dataset(name, data=events[name])
    with pytest.raises(ValueError, match="no label column"):
        opennve.evaluate_events(tmp_path / "pred.csv", tmp_path / "plain.h5")
    (tmp_path / "bad.csv").write_text("a,b\n1,2\n")
    with pytest.raises(ValueError, match="header"):
        opennve.evaluate_events(tmp_path / "bad.csv", tmp_path / "ref.h5")
    assert main(["evaluate", str(tmp_path / "pred.csv"), str(tmp_path / "ref.h5"), "--labels", "2",
                 "--output", str(tmp_path / "report.json")]) == 0
    out = capsys.readouterr().out
    assert "recall" in out and "100.00 %" in out
    saved = json.loads((tmp_path / "report.json").read_text())
    assert saved["fn"] == 0 and saved["fp"] == 0
    assert main(["evaluate", str(tmp_path / "pred.csv"), str(tmp_path / "plain.h5")]) == 2
