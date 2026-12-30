"""The tile filter: features, training, saving, the workflow step, the command line."""

import json

import numpy as np
import pytest

import opennve
from opennve.workflows import tile_filter as tf

from test_agents import _has_tflite
from test_workflow_benchmark import _workflows
from test_workflows import raw_file  # noqa: F401  (fixture)

needs_tflite = pytest.mark.skipif(not _has_tflite(), reason="needs LiteRT or TensorFlow for the .tflite model")


def _synthetic(count, seed=0, insect_share=0.15):
    """Tiles of 80 x 80 with scattered noise; some with a compact blob (an insect)."""
    rng = np.random.default_rng(seed)
    labels = rng.random(count) < insect_share
    block = np.zeros((count, 80, 80, 2), np.float32)
    for index in range(count):
        noise = rng.integers(5, 120)
        block[index, rng.integers(0, 80, noise), rng.integers(0, 80, noise), rng.integers(0, 2, noise)] = 1
        if labels[index]:
            radius = rng.integers(3, 7)
            cy, cx = rng.integers(radius, 80 - radius, 2)
            yy, xx = np.mgrid[-radius : radius + 1, -radius : radius + 1]
            points = np.argwhere(yy**2 + xx**2 <= radius**2) + [cy - radius, cx - radius]
            points = points[rng.random(len(points)) < rng.uniform(0.3, 0.9)]
            block[index, points[:, 0], points[:, 1], rng.integers(0, 2, len(points))] = 1
    return block, block.reshape(count, -1).sum(axis=1), labels


def test_pooling_matches_sums():
    rng = np.random.default_rng(1)
    for size, pool in ((80, 4), (48, 2), (16, 1)):
        block = (rng.random((5, size, size, 2)) < 0.05).astype(np.float32)
        side = min(tf.CELLS, size // pool)
        expected = block[:, : side * pool, : side * pool].reshape(5, side, pool, side, pool, 2).sum(axis=(2, 4, 5))
        np.testing.assert_allclose(tf._pool_channels(block, pool, side), expected, atol=1e-3)


def test_features_tell_blobs_from_noise():
    block, events, labels = _synthetic(400, seed=2, insect_share=0.5)
    features = tf.features_from_block(block, events)
    assert features.shape == (400, len(tf.FEATURES)) and np.isfinite(features).all()
    for name in ("max_cell", "top4_share", "clustered"):  # a compact blob concentrates the events
        column = features[:, tf.FEATURES.index(name)]
        assert column[labels].mean() > column[~labels].mean() * 1.3, name


def test_filter_keeps_detections_and_drops_noise(tmp_path):
    block, events, labels = _synthetic(3000)
    data = {"features": tf.features_from_block(block, events), "selected": labels.astype(np.int8),
            "labeled": np.full(3000, -1), "events": events,
            "blocks": np.arange(3000) // 10, "agent": "unet", "frame": "t80", "configured": 1, "workflow": "w"}
    report = tf.train_tile_filter(None, data=data, recall=0.99, output=tmp_path / "filter.json")
    validation = report["validation"]
    assert validation["recall"] >= 0.98  # at least about the target on held-out blocks
    assert validation["kept"] < 0.35  # most of the noise is dropped ...
    assert validation["kept_by_min_events"] > 0.6  # ... which a plain event threshold cannot do
    loaded = opennve.TileFilter.load(report["filter"])
    np.testing.assert_allclose(loaded.scores(data["features"][:50]), report["model"].scores(data["features"][:50]), rtol=1e-5)
    assert "Model work with the filter" in opennve.tile_filter_report(report)
    with pytest.raises(ValueError, match="too little"):
        tf.train_tile_filter(None, data={**data, "selected": np.zeros(3000, np.int8)})


def test_apply_removes_tiles_from_a_frame(tmp_path):
    from opennve.frames.frame import Tile

    model = opennve.TileFilter.load(_event_filter(tmp_path / "f.json", 10))
    block = np.zeros((4, 16, 16, 2), np.float32)
    for index, count in enumerate((3, 20, 5, 40)):
        block[index].reshape(-1)[:count] = 1
    tiles = [Tile(id=i + 1, row=1, col=i + 1, x=16 * i, y=0, width=16, height=16, event_count=int(block[i].sum()),
                  data=block[i]) for i in range(4)]

    class Frame:
        pass

    frame = Frame()
    frame.tiles = list(tiles)
    dropped = model.apply(frame)
    assert [tile.id for tile in frame.tiles] == [2, 4] and [tile.id for tile in dropped] == [1, 3]
    assert frame.tiles[0].data.base is frame.tiles[1].data.base  # one block for the agent
    assert model.apply(frame, threshold=0.0) == [] and len(frame.tiles) == 2


def test_load_rejects_other_files(tmp_path):
    path = tmp_path / "x.json"
    path.write_text(json.dumps({"kind": "something else"}))
    with pytest.raises(ValueError, match="tile filter"):
        opennve.TileFilter.load(path)


def _event_filter(path, min_events):
    """A hand-made filter: keeps tiles with at least min_events events (only log_events counts)."""
    width = len(tf.FEATURES)
    w1 = np.zeros((width, 1), np.float32)
    w1[tf.FEATURES.index("log_events"), 0] = 1.0
    model = opennve.TileFilter(mean=np.zeros(width, np.float32), scale=np.ones(width, np.float32), w1=w1,
                               b1=np.array([-np.log1p(min_events) + 0.01], np.float32), w2=np.array([50.0], np.float32),
                               b2=0.0, threshold=0.5)
    return model.save(path)


@needs_tflite
def test_step_removes_tiles_before_the_agent(raw_file, tmp_path):  # noqa: F811
    path = _workflows(tmp_path, raw_file)
    config = json.loads(path.read_text())
    steps = config["workflows"][0]["steps"]
    steps.insert(3, {"type": "tile_filter", "filter": str(_event_filter(tmp_path / "f.json", 60))})
    config["workflows"][0]["steps"] = steps[:5] + [{"type": "collect"}]
    path.write_text(json.dumps(config))
    workflow = opennve.load_workflow(path, "insects")
    workflow.run()
    predictions = [prediction for item in workflow.results for results in item.results
                   for prediction in results["unet"].predictions]
    step = next(instance for stage in workflow._stages for instance in stage.instances
                if isinstance(instance, tf.TileFilterStep))
    assert 0 < step.kept < step.seen and len(predictions) == step.kept
    assert all(prediction.tile.event_count >= 60 for prediction in predictions)


@needs_tflite
def test_command_line(raw_file, tmp_path, capsys):  # noqa: F811
    from opennve.cli import main

    output = tmp_path / "models" / "tile_filter.json"
    assert main(["tile-filter", "train", str(_workflows(tmp_path, raw_file)), "--output", str(output)]) == 0
    out = capsys.readouterr().out
    assert output.exists() and "Model work with the filter" in out
    assert "selected almost every tile" in out  # the test model selects every tile
    assert '"filter": "../models/tile_filter.json"' in out  # relative to the workflows file


def _labeled_recording(path, seed, seconds=4, width=128, height=64):
    """Noise everywhere (label 1) and small dense insect blobs (label 2) that move slowly."""
    pytest.importorskip("h5py")
    rng = np.random.default_rng(seed)
    noise = 30_000 * seconds
    t = rng.integers(0, seconds * 1_000_000, noise)
    parts = [(rng.integers(0, width, noise), rng.integers(0, height, noise), t, np.ones(noise, np.int32))]
    for _ in range(6 * seconds):
        start = rng.integers(0, (seconds - 1) * 1_000_000)
        count = int(rng.integers(300, 1500))
        cx, cy = rng.uniform(4, width - 4), rng.uniform(4, height - 4)
        times = start + np.sort(rng.integers(0, 400_000, count))
        x = np.clip(np.round(cx + rng.normal(0, 1.5, count) + (times - start) * 2e-5), 0, width - 1)
        y = np.clip(np.round(cy + rng.normal(0, 1.5, count)), 0, height - 1)
        parts.append((x, y, times, np.full(count, 2, np.int32)))
    x, y, t, labels = (np.concatenate(values) for values in zip(*parts))
    order = np.argsort(t, kind="stable")
    events = np.zeros(len(t), dtype=[("x", "<u2"), ("y", "<u2"), ("p", "u1"), ("t", "<i8"), ("l", "<i4")])
    events["x"], events["y"], events["t"], events["l"] = x[order], y[order], t[order], labels[order]
    events["p"] = rng.integers(0, 2, len(t))
    opennve.write_hdf5(path, events, width=width, height=height)
    return path


def test_label_counts_per_tile():
    from opennve.frames.frame import Tile

    tiles = [Tile(id=i + 1, row=i // 4 + 1, col=i % 4 + 1, x=(i % 4) * 16, y=(i // 4) * 16, width=16, height=16,
                  event_count=1, data=np.zeros((16, 16, 2), np.float32)) for i in range(8)]
    del tiles[2]  # a tile without events is not in the list
    events = np.zeros(4, dtype=[("t", "<i8"), ("x", "<u2"), ("y", "<u2"), ("on", "?"), ("l", "<i4")])
    events["x"], events["y"], events["l"] = [1, 17, 40, 63], [1, 1, 20, 31], [2, 1, 2, 2]

    class Window:
        polarity_events = events

    assert tf._label_counts(Window, tiles, [2]).tolist() == [1, 0, 0, 0, 0, 1, 1]  # x 40 y 20 -> row 2 col 3
    assert tf._label_counts(Window, tiles, [1, 2]).tolist() == [1, 1, 0, 0, 0, 1, 1]


def test_expand_recordings(tmp_path):
    for name in ("a/1.h5", "a/b/2.h5", "a/b/3.raw", "a/notes.txt"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(b"x")
    assert [path.name for path in tf.expand_recordings([tmp_path / "a"])] == ["1.h5", "2.h5", "3.raw"]
    assert [path.name for path in tf.expand_recordings([str(tmp_path / "a" / "**" / "*.h5")])] == ["1.h5", "2.h5"]
    chosen = tf.expand_recordings([tmp_path / "a"], files=2)
    assert len(chosen) == 2 and chosen == tf.expand_recordings([tmp_path / "a"], files=2)
    with pytest.raises(ValueError, match="not found"):
        tf.expand_recordings([tmp_path / "missing.h5"])


@needs_tflite
def test_train_from_labels_with_validation_recording(tmp_path):
    train = tmp_path / "train"
    train.mkdir()
    for seed in range(3):
        _labeled_recording(train / f"r{seed}.h5", seed)
    validation = _labeled_recording(tmp_path / "medium.h5", 10)
    path = _workflows(tmp_path, validation)
    lines = []
    report = tf.train_tile_filter(path, "insects", recordings=[str(train / "*.h5")], target="labels", sample=40,
                                  validation_recordings=[validation], output=tmp_path / "models" / "f.json",
                                  say=lines.append)
    assert any("labels, no model" in line for line in lines) and any("r2.h5 (3 / 3)" in line for line in lines)
    assert report["target"] == "labels" and report["train"]["tiles"] > 0
    assert report["train"]["tiles"] <= 3 * 40 * 3 * 32  # 3 files x 40 sampled blocks x 3 windows x 32 tiles
    assert 0 < report["train"]["selected"] < report["train"]["tiles"]  # some tiles have insects
    assert report["validation_recordings"] == [str(validation.resolve())]
    assert report["validation_basis"] == "labels"  # the threshold follows the labels of the validation recording
    assert report["validation"] == report["validation_labels"] and report["validation"]["recall"] >= 0.995
    assert report["validation_agent"]["selected"] > 0
    text = opennve.tile_filter_report(report)
    assert "not used in training (medium.h5)" in text and "with target labels" in text
    with pytest.raises(ValueError, match="no labels"):
        tf.train_tile_filter(None, data={**report_data_without_labels()}, target="labels")

    # training data coded differently (1 = insect) from the validation recording (2 = insect)
    recoded = tmp_path / "recoded"
    recoded.mkdir()
    import h5py
    for seed in range(2):
        source = _labeled_recording(recoded / f"s{seed}.h5", seed)
        with h5py.File(source, "r+") as file:
            name = next(key for key in ("events", "data") if key in file) if any(k in file for k in ("events", "data")) else None
            if name is not None and getattr(file[name], "dtype", None) is not None and file[name].dtype.names:
                data = file[name][...]
                data["l"] = np.where(data["l"] == 2, 1, 0)
                file[name][...] = data
            else:
                group = file[name] if name else file
                labels = group["l"][...]
                group["l"][...] = np.where(labels == 2, 1, 0)
    report = tf.train_tile_filter(path, "insects", recordings=[recoded], target="labels", targets=[1], sample=40,
                                  validation_recordings=[validation], validation_targets=[2])
    assert report["targets"] == [1] and report["validation_targets"] == [2]
    assert report["validation_basis"] == "labels" and report["validation"]["recall"] >= 0.995
    assert "target labels there 2" in opennve.tile_filter_report(report)


def report_data_without_labels():
    return {"features": np.zeros((100, len(tf.FEATURES))), "selected": np.ones(100, np.int8),
            "labeled": np.full(100, -1), "events": np.ones(100), "blocks": np.arange(100)}


def test_sample_spreads_blocks(tmp_path):
    recording = _labeled_recording(tmp_path / "r.h5", 3, seconds=4)
    (tmp_path / "w.json").write_text(json.dumps({"workflows": [{"name": "s", "steps": [
        {"type": "hdf5", "path": "r.h5", "block_ms": 40, "sample": 4}, {"type": "collect"}]}]}))
    workflow = opennve.load_workflow(tmp_path / "w.json", "s")
    workflow.run()
    starts = [item.block.start_t for item in workflow.results]
    assert len(starts) == 4 and all(b - a > 500_000 for a, b in zip(starts, starts[1:]))
    assert all(item.block.end_t - item.block.start_t == 40_000 for item in workflow.results)
    assert all(len(item.block.polarity_events) > 500 for item in workflow.results)  # full blocks, not cut
