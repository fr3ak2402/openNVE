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
    data = {"features": tf.features_from_block(block, events), "labels": labels, "events": events,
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
        tf.train_tile_filter(None, data={**data, "labels": np.zeros(3000, bool)})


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
