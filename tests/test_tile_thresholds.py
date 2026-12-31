"""opennve tile-thresholds: what higher tile thresholds (min_events) save and lose."""

import json

import pytest

import opennve
from opennve.workflows.thresholds import compute_thresholds

from test_agents import _has_tflite
from test_workflow_benchmark import _workflows
from test_workflows import raw_file  # noqa: F401  (fixture)


def test_compute_thresholds():
    # (block, window, events, selected, pixels)
    rows = [
        (0, 0, 2, False, 0), (0, 0, 9, True, 30), (0, 1, 3, False, 0),  # block 0: a detection with 9 events
        (1, 0, 4, True, 5), (1, 0, 50, False, 0),                       # block 1: a small detection with 4 events
        (2, 0, 1, False, 0), (2, 1, 2, False, 0),                       # block 2: nothing
    ]
    windows = [(0, 0), (0, 1), (1, 0), (2, 0), (2, 1)]
    report = compute_thresholds(rows, windows, configured=1, require={"min_windows": 1, "min_pixels": None},
                                thresholds=[3, 5, 10])
    by = {item["min_events"]: item for item in report["thresholds"]}
    assert list(by) == [1, 3, 5, 10]  # the configured threshold always first
    assert report["blocks_kept"] == 2 and report["selected_tiles"] == 2 and report["target_pixels"] == 35
    assert by[1]["tiles"] == 7 and by[1]["selected_lost"] == 0 and by[1]["blocks_lost"] == 0
    assert by[3]["tiles"] == 4 and by[3]["saved"] == round(3 / 7, 4) and by[3]["blocks_lost"] == 0
    assert by[3]["windows_without_tiles"] == 2  # both windows of block 2
    assert by[5]["selected_lost"] == 1 and by[5]["blocks_lost"] == 1 and by[5]["pixels_lost_share"] == round(5 / 35, 4)
    assert by[10]["selected_lost"] == 2 and by[10]["blocks_lost"] == 2
    assert report["suggestions"] == {"nothing_lost": 3, "no_block_lost": 3, "at_most_1_percent": 3}
    # min_pixels of the require step: the small detection does not keep its block anyway
    report = compute_thresholds(rows, windows, 1, {"min_windows": 1, "min_pixels": 10}, [5])
    assert report["blocks_kept"] == 1
    assert {item["min_events"]: item for item in report["thresholds"]}[5]["blocks_lost"] == 0
    assert report["suggestions"]["no_block_lost"] == 5
    # thresholds below the configured one are left out (the model never saw those tiles)
    report = compute_thresholds(rows, windows, 3, None, [1, 2, 4])
    assert [item["min_events"] for item in report["thresholds"]] == [3, 4]
    text = opennve.tile_thresholds_report(report)
    assert "min_events" in text and "Highest threshold" in text


@pytest.mark.skipif(not _has_tflite(), reason="needs LiteRT or TensorFlow for the .tflite model")
def test_analyze_tile_thresholds(raw_file, tmp_path):  # noqa: F811
    lines = []
    report = opennve.analyze_tile_thresholds(_workflows(tmp_path, raw_file), "insects", thresholds=[2, 5, 20],
                                             output=tmp_path / "output", say=lines.append)
    assert report["agent"] == "unet" and report["frame"] == "t16" and report["configured"] == 1
    assert report["tiles"] > 0 and report["windows"] > 0
    counts = [item["tiles"] for item in report["thresholds"]]
    assert counts == sorted(counts, reverse=True) and counts[0] == report["tiles"]
    assert report["thresholds"][0]["saved"] == 0
    saved = json.loads((tmp_path / "output").glob("tile_thresholds_*/report.json").__next__().read_text())
    assert saved["tiles"] == report["tiles"]
    assert any("tiles in" in line for line in lines)


def test_command_line(raw_file, tmp_path, capsys):  # noqa: F811
    if not _has_tflite():
        pytest.skip("needs LiteRT or TensorFlow for the .tflite model")
    from opennve.cli import main

    assert main(["tile-thresholds", str(_workflows(tmp_path, raw_file)), "--thresholds", "3,8",
                 "--output", str(tmp_path / "output")]) == 0
    out = capsys.readouterr().out
    assert "min_events" in out and "Saved:" in out
