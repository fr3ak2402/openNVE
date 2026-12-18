"""The batched segmentation decoder and the single stacking of tiles give the same results as the
straightforward implementations."""

import itertools
import types

import numpy as np
import pytest

import opennve
from opennve.agents import tasks
from opennve.agents.config import _prediction_from_dict
from opennve.frames import Tile


def _task(rng, count=12, size=16, classes=3, logits=True, layout="nhwc", **prediction):
    config = _prediction_from_dict({"task": "segmentation", **prediction})
    agent = types.SimpleNamespace(name="a", layout=layout, config=types.SimpleNamespace(prediction=config),
                                  _class_softmax=lambda values: values)
    values = rng.normal(0, 1, (count, size, size, classes)).astype(np.float32)
    values[..., 0] += 2.5
    values[..., classes - 1][rng.random((count, size, size)) < 0.05] += 6
    values[3] = 0  # ties everywhere: the lowest class
    if not logits:
        values = np.exp(values) / np.exp(values).sum(axis=3, keepdims=True)
    output = values.transpose(0, 3, 1, 2).copy() if layout == "nchw" else values
    images = rng.integers(0, 3, (count, size, size, 2)).astype(np.float32)
    tiles = [Tile(id=index + 1, row=1, col=index + 1, x=index * size, y=5, width=size, height=size, event_count=None,
                  data=images[index]) for index in range(count)]
    return tasks.TaskInput(agent=agent, frame=None, tiles=tiles, images=list(images), pad_to=(size, size),
                           outputs=[output], count=count, logits=logits, stacked=images)


def _same(new, reference):
    assert new.keys() == reference.keys()
    for index in reference:
        a, b = new[index], reference[index]
        assert (a.class_id, a.label, a.selected) == (b.class_id, b.label, b.selected), index
        assert (a.score is None) == (b.score is None) and (a.score is None or a.score == pytest.approx(b.score, rel=1e-5))
        np.testing.assert_array_equal(a.pixels[["x", "y", "class_id"]], b.pixels[["x", "y", "class_id"]])
        np.testing.assert_allclose(a.pixels["score"], b.pixels["score"], rtol=1e-6)
        np.testing.assert_allclose(a.pixel_scores, b.pixel_scores, rtol=1e-6)
        np.testing.assert_array_equal(a.class_counts, b.class_counts)
        np.testing.assert_array_equal(a.activity_counts, b.activity_counts)
        np.testing.assert_array_equal(a.class_map, b.class_map)
        np.testing.assert_allclose(a.output, b.output, rtol=1e-6)


@pytest.mark.parametrize("classes", [2, 20])
def test_batched_segmentation_classes(classes):
    """Few classes (counted one by one) and many (bincount)."""
    rng = np.random.default_rng(classes)
    for logits in (True, False):
        task = _task(rng, classes=classes, logits=logits, threshold=0.3, mask_inactive=True)
        every = list(range(task.count))
        _same(tasks._segmentation_batch(task, every), tasks._segmentation_batch_reference(task, every))


@pytest.mark.parametrize("logits, layout, threshold, mask_inactive, targets, labels", list(itertools.product(
    [True, False], ["nhwc", "nchw"], [None, 0.7], [False, True], [None, [2], [1, 2]], [None, ["bg", "a", "insect"]])))
def test_batched_segmentation_equals_reference(logits, layout, threshold, mask_inactive, targets, labels):
    rng = np.random.default_rng(hash((logits, layout, threshold, mask_inactive, str(targets), str(labels))) % 2**32)
    settings = {"threshold": threshold, "mask_inactive": mask_inactive, "target_classes": targets, "labels": labels}
    task = _task(rng, logits=logits, layout=layout, **{key: value for key, value in settings.items() if value is not None})
    every = list(range(task.count))
    _same(tasks._segmentation_batch(task, every), tasks._segmentation_batch_reference(task, every))
    some = [0, 3, 5, 9]  # a part of the inputs (the others decoded one by one)
    _same(tasks._segmentation_batch(task, some), tasks._segmentation_batch_reference(task, some))


def test_agent_stacks_tiles_once(tmp_path):
    """Agent.predict with tiles of one size: the same batch as converting them one by one."""
    from opennve.agents.agent import Agent, _stack_same_size
    from opennve.agents.config import AgentConfig

    rng = np.random.default_rng(1)
    images = [rng.random((8, 8, 2)).astype(np.float32) for _ in range(5)]
    assert _stack_same_size(images).shape == (5, 8, 8, 2)
    assert _stack_same_size(images[:4] + [images[4][:6]]) is None and _stack_same_size([]) is None
    # the tiles of a frame are rows of one block: used without copying
    block = np.stack(images)
    rows = [block[index] for index in range(5)]
    assert _stack_same_size(rows) is block
    assert _stack_same_size(rows[::-1]) is not block and _stack_same_size(rows[:4]) is not block
    np.testing.assert_array_equal(_stack_same_size(rows[::-1]), block[::-1])
    for channels, scale, layout in itertools.product(["both", "on", "off", "sum", "max"], [1.0, 0.5], ["nhwc", "nchw"]):
        config = AgentConfig.from_dict({"name": "a", "model": "none.tflite", "preprocess": {
            "channels": channels, "scale": scale, "layout": layout}})
        agent = Agent(config)
        agent._model_size = lambda: (None, None, None)
        one_by_one = agent.prepare(images, (8, 8))
        np.testing.assert_array_equal(agent.prepare(images, (8, 8), np.stack(images)), one_by_one)
