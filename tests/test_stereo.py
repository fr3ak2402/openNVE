"""Tests for the workflow step stereo (two cameras compared)."""

import json

import numpy as np
import pytest

import opennve
from opennve.agents.results import AgentResult, Prediction
from opennve.workflows import Workflow, WorkflowConfig
from opennve.workflows.item import WorkItem
from opennve.workflows.steps import Step, StepContext, StereoStep, find_objects, match_objects, register_step

PIXELS = np.dtype([("x", "<u2"), ("y", "<u2"), ("class_id", "u1"), ("score", "<f4")])
EVENTS = np.dtype([("t", "<u8"), ("x", "<u2"), ("y", "<u2"), ("on", "?")])
W, H = 320, 240


def _blob(x, y, radius=4):
    ys, xs = np.mgrid[y - radius:y + radius + 1, x - radius:x + radius + 1]
    pixels = np.zeros(xs.size, PIXELS)
    pixels["x"], pixels["y"], pixels["class_id"], pixels["score"] = xs.ravel(), ys.ravel(), 1, 0.9
    return pixels


def _result(blobs):
    predictions = [Prediction(tile=None, output=np.zeros(1), outputs=[], selected=True, pixels=_blob(*b)) for b in blobs]
    return AgentResult(agent="insects", frame=None, predictions=predictions, outputs=[])


def _item(index, camera, t, blobs_per_window):
    events = np.zeros(10, EVENTS)
    events["t"] = t + np.arange(10)
    block = opennve.EventWindow(camera=camera, start_t=t, end_t=t + 1_000_000, width=W, height=H, polarity_events=events)
    item = WorkItem(index=index, camera=camera, block=block)
    item.windows = [block] * len(blobs_per_window)
    item.results = [{"insects": _result(blobs)} for blobs in blobs_per_window]
    return item


def _step(**params):
    return StereoStep(StepContext(), agent="insects", **params)


def _run(step, items):
    out = []
    for item in items:
        result = step.process(item)
        out.extend(result if isinstance(result, list) else [result])
    out.extend(step.flush())
    return out


def test_objects_and_matching():
    objects = find_objects(_result([(50, 60), (54, 62), (200, 100)]), W, H)
    assert len(objects) == 2  # two neighbouring blobs are one object
    assert objects[0]["pixels"] == 162 and abs(objects[0]["x"] - 52) < 1
    left = [{"x": 100.0, "y": 50.0, "pixels": 80}, {"x": 200.0, "y": 150.0, "pixels": 80}]
    right = [{"x": 180.0, "y": 151.0, "pixels": 70}, {"x": 90.0, "y": 49.0, "pixels": 80}, {"x": 120.0, "y": 50.0, "pixels": 80}]
    assert match_objects(left, right, max_dy=3) == [(0, 1), (1, 0)]  # disparity >= 0: not (0, 2)
    assert match_objects(left, right, max_dy=3, max_disparity=15) == [(0, 1)]


def test_pairs_blocks_of_the_same_time_and_confirms():
    step = _step(confirm=True)
    items = [
        _item(0, "left", 0, [[(50, 50)], []]),
        _item(1, "right", 0, [[(40, 50)], [(100, 100)]]),  # window 1: only right: not confirmed
        _item(2, "left", 1_000_000, [[(60, 60)]]),
        _item(3, "left", 2_000_000, [[]]),
        _item(4, "right", 2_000_000, [[]]),  # right has no block 1 s: left block 2 is alone
    ]
    out = _run(step, items)
    assert sorted(i.index for i in out) == [0, 1, 2, 3, 4]
    by_index = {i.index: i for i in out}
    assert by_index[0].data["stereo"]["partner"] == "right" and by_index[1].data["stereo"]["side"] == "right"
    assert [w["both"] for w in by_index[1].data["stereo"]["windows"]] == [True, False]
    assert len(by_index[1].results[1]["insects"].selected) == 0  # deselected
    assert len(by_index[1].results[0]["insects"].selected) == 1
    assert by_index[2].data["stereo"]["partner"] is None and not by_index[2].results[0]["insects"].selected
    assert step.statistics_details() == {"pairs": 2, "alone": 1, "confirmed": 1, "unconfirmed": 2}
    # without confirm nothing is deselected
    step = _step()
    out = _run(step, [_item(0, "left", 0, [[(50, 50)]]), _item(1, "right", 0, [[]])])
    assert all(i.results[0]["insects"].selected for i in out if i.camera == "left")


def test_geometry_and_distance():
    step = _step(cameras=["left", "right"], max_dy=4, focal_px=500, baseline_mm=100, confirm=True)
    left = _item(0, "left", 0, [[(150, 80), (60, 200)]])
    right = _item(1, "right", 0, [[(125, 81), (250, 10)]])  # first pair: disparity 25; 60/200 has no partner
    _run(step, [right, left])
    match = left.data["stereo"]["windows"][0]["matches"]
    assert len(match) == 1 and match[0]["disparity"] == pytest.approx(25, abs=0.5)
    assert match[0]["distance_mm"] == pytest.approx(500 * 100 / 25, rel=0.03)
    assert len(left.results[0]["insects"].selected) == 1 and len(right.results[0]["insects"].selected) == 1
    assert right.data["stereo"]["windows"][0]["matches"] == match


def test_parameters():
    for params, message in [({"cameras": ["a"]}, "two different"), ({"focal_px": 500}, "together"),
                            ({"focal_px": 500, "baseline_mm": 80}, "max_dy"), ({"max_disparity": 1, "min_disparity": 5}, "smaller")]:
        with pytest.raises(ValueError, match=message):
            _step(**params)
    with pytest.raises(ValueError, match="agent"):
        StereoStep(StepContext())


@register_step("_two_cameras")
class _TwoCameras(Step):
    """Test source: blocks of two cameras in turn, the right one sometimes later."""

    kind = "source"
    PARAMETERS = {"blocks": 6}

    def items(self, stop):
        index = 0
        for block in range(self.params["blocks"]):
            for camera, x in (("left", 100), ("right", 80)):
                item = _item(index, camera, block * 1_000_000, [[(x + block, 50)]])
                item.results = []
                yield item
                index += 1


def test_in_a_workflow(tmp_path):
    def agent(item):
        x = 100 if item.camera == "left" else 80
        item.results = [{"insects": _result([] if item.start_t == 2_000_000 and item.camera == "right" else [(x, 50)])}]
        return item

    config = WorkflowConfig.from_dict({
        "name": "stereo",
        "ordered": True,
        "steps": [
            {"type": "_two_cameras", "blocks": 6},
            {"type": "stereo", "agent": "insects", "confirm": True, "max_dy": 3},
            {"type": "require", "agent": "insects"},
            {"type": "write", "format": "jsonl", "path": str(tmp_path / "{workflow}.jsonl")},
            {"type": "collect"},
        ],
    })
    workflow = Workflow(config).add_step(agent, position=1)
    workflow.run()
    kept = workflow.results
    # block 2 s: right saw nothing, so left is not confirmed either: both dropped by require
    assert [(i.camera, i.start_t // 1_000_000) for i in kept] == [(c, b) for b in (0, 1, 3, 4, 5) for c in ("left", "right")]
    lines = [json.loads(line) for line in (tmp_path / "stereo.jsonl").read_text().splitlines()]
    assert lines[0]["stereo"]["windows"][0]["matches"][0]["disparity"] == 20.0
    stats = {s["name"]: s for s in workflow.statistics()["steps"]}
    assert stats["stereo"]["pairs"] == 6 and stats["stereo"]["unconfirmed"] == 1
