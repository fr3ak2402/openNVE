"""Rain detection with a trained model: periods and targets from sections or labels, training,
the workflow step rain with a model, opennve rain-train and opennve rain --model."""

import json

import numpy as np
import pytest

import opennve
from opennve.events.rain_model import RainModel, collect_periods, feature_vector, read_sections, train_rain_model
from test_rain import HEIGHT, WIDTH, _insects, _noise, _rain, _slanted

# sections (seconds, rain in mm/h): dry, light, dry, heavy, dry, slanted, dry
SECTIONS = [(2, 0.0), (2, 1.0), (2, 0.0), (2, 8.0), (2, 0.0), (2, 4.0), (2, 0.0)]


def _recording(path, seed, sections=SECTIONS, table=True):
    """A recording with event labels (1: rain streaks) and a table of sections."""
    pytest.importorskip("h5py")
    import h5py

    rng = np.random.default_rng(seed)
    parts, start = [], 0
    rows = []
    for index, (seconds, mm_h) in enumerate(sections):
        duration = seconds * 1_000_000
        for offset in range(0, duration, 500_000):
            begin = start + offset
            noise = len(_noise(np.random.default_rng(0), begin, 500_000)[0])  # _rain puts the noise first
            if mm_h > 0:
                maker = _slanted if index == 5 else _rain
                t, x, y = maker(rng, begin, 500_000, drops=int(60 * mm_h))
                labels = np.r_[np.zeros(noise, np.int32), np.ones(len(t) - noise, np.int32)]
            else:
                t, x, y = _insects(rng, begin, 500_000)
                labels = np.zeros(len(t), np.int32)
            parts.append((t, x, y, labels))
        rows.append((start, start + duration, mm_h, 0.0))
        start += duration
    t, x, y, labels = (np.concatenate(values) for values in zip(*parts))
    order = np.argsort(t, kind="stable")
    events = np.zeros(len(t), dtype=[("x", "<u2"), ("y", "<u2"), ("p", "u1"), ("t", "<i8"), ("l", "<i4")])
    events["x"], events["y"], events["p"], events["t"], events["l"] = x[order], y[order], 1, t[order], labels[order]
    opennve.write_hdf5(path, events, width=WIDTH, height=HEIGHT)
    if table:
        with h5py.File(path, "a") as file:
            file["abschnitte"] = np.array(rows, dtype=[("t_start_us", "<i8"), ("t_ende_us", "<i8"),
                                                       ("regen_mm_h", "<f4"), ("wind_m_s", "<f4")])
    return path


@pytest.fixture(scope="module")
def recordings(tmp_path_factory):
    folder = tmp_path_factory.mktemp("rain")
    return _recording(folder / "train.h5", 1), _recording(folder / "check.h5", 2)


def test_sections_and_targets(recordings):
    train, _ = recordings
    sections = read_sections(train)
    assert sections.shape == (7, 3) and sections[3, 2] == 8.0
    rows = collect_periods([train], period_ms=1000, step_ms=500)
    # 27 periods of 1 s every 0.5 s; the 6 across a border between sections are left out
    assert len(rows) == 21
    assert [row["target"] for row in rows[:4]] == [False, False, False, True]
    assert {row["rain_mm_h"] for row in rows if row["target"]} == {1.0, 4.0, 8.0}
    # without the table: the event labels decide (share of rain events)
    labeled = collect_periods([train], period_ms=1000, step_ms=1000, min_share=0.05)
    assert [row["target"] for row in labeled] == [False, False, True, True, False, False, True, True, False, False,
                                                  True, True, False, False]
    with pytest.raises(ValueError, match="multiple"):
        collect_periods([train], period_ms=1000, step_ms=300)
    # spread: periods at evenly spread places of the whole recording
    spread = collect_periods([train], period_ms=1000, step_ms=250, max_periods=6, spread=True, whole=False)
    assert len(spread) == 6 and spread[0]["start_s"] < 2 and spread[-1]["start_s"] >= 11
    assert all(b["start_s"] - a["start_s"] > 1.5 for a, b in zip(spread, spread[1:]))
    # a short recording gives at most one period every step_ms, not max_periods copies
    assert len(collect_periods([train], period_ms=1000, step_ms=1000, max_periods=500, spread=True, whole=False)) == 12
    with pytest.raises(ValueError, match="spread needs"):
        collect_periods([train], spread=True)


def test_train_and_check(recordings):
    train, check = recordings
    model, report = train_rain_model([train], validation=[check], step_ms=250, epochs=200)
    scores = report["validation"]["model"]
    assert scores["periods"] > 30 and scores["f1"] > 0.9 and scores["accuracy"] > 0.9
    assert {entry["rain_mm_h"] for entry in report["validation"]["model_by_intensity"]} == {0.0, 1.0, 4.0, 8.0}
    assert "thresholds (no model)" in opennve.rain_report(report)
    assert model.info["validation"]["f1"] == scores["f1"]
    # save, load, judge
    path = model.save(train.parent / "rain.json")
    loaded = RainModel.load(path)
    rows = collect_periods([check], period_ms=1000, step_ms=1000)
    assert [loaded.rainy(row["features"]) for row in rows] == [model.rainy(row["features"]) for row in rows]
    assert feature_vector(rows[0]["features"]).shape == (9,)
    # without validation recordings: the last 20 % of the training recording
    _, report = train_rain_model([train], step_ms=500, epochs=50)
    assert report["validation"]["model"]["periods"] > 0 and not report["validation_recordings"]
    # rainy and dry recordings as a whole
    _, report = train_rain_model(rain=[check], dry=[train], step_ms=1000, epochs=20)
    assert report["train"]["rainy"] > 0
    with pytest.raises(ValueError, match="rainy and dry"):
        train_rain_model(rain=[check], step_ms=1000, epochs=5)
    with pytest.raises(ValueError, match="not an openNVE rain model"):
        RainModel.from_dict({"kind": "something"})


def test_rain_step_with_model(recordings, tmp_path, capsys):
    train, check = recordings
    model, _ = train_rain_model([train], step_ms=250, epochs=200)
    model_path = model.save(tmp_path / "models" / "rain.json")
    steps = [{"type": "hdf5", "path": str(check), "block_ms": 500},
             {"type": "rain", "model": str(model_path), "on_windows": 1, "off_windows": 1},
             {"type": "collect"}]
    workflow = opennve.Workflow.from_steps("rain", steps)
    workflow.run()
    step = workflow.statistics()["steps"][1]
    assert step["rain_periods"] == 3 and 8 <= step["rain_blocks"] <= 14, step
    assert all("probability" in item.data["rain"] for item in workflow.results if item.data["rain"].get("events"))
    assert "rain started" in capsys.readouterr().out
    # drop false: all blocks go on, marked
    steps[1] = {**steps[1], "drop": False}
    workflow = opennve.Workflow.from_steps("rain", steps)
    workflow.run()
    marked = [item.data["rain"]["raining"] for item in workflow.results]
    assert len(marked) == 28 and sum(marked) == step["rain_blocks"]
    with pytest.raises(ValueError, match="model_threshold needs a model"):
        opennve.Workflow.from_steps("w", [steps[0], {"type": "rain", "model_threshold": 0.7}])
    with pytest.raises(ValueError, match="rain model"):
        opennve.Workflow.from_steps("w", [steps[0], {"type": "rain", "model": str(train)}])


def test_rain_commands(recordings, tmp_path, capsys):
    from opennve.cli import main

    train, check = recordings
    output = tmp_path / "rain.json"
    assert main(["rain-train", str(train), "--validation", str(check), "--step-ms", "500", "--epochs", "100",
                 "--output", str(output), "--no-tflite"]) == 0
    text = capsys.readouterr().out
    assert "rain model" in text and "per rain intensity" in text and output.exists()
    assert main(["rain", str(check), "--model", str(output), "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["model"]["model"]["periods"] == 14 and result["model"]["model"]["f1"] > 0.8
    assert main(["rain-train"]) == 2
    assert main(["rain-train", str(tmp_path / "missing.h5")]) == 2


def test_tflite(recordings, tmp_path, capsys):
    pytest.importorskip("tensorflow")
    from opennve.cli import main
    from opennve.events.rain_model import TfliteRainModel, load_rain_model

    train, check = recordings
    model, _ = train_rain_model([train], step_ms=250, epochs=200)
    json_path = model.save(tmp_path / "models" / "rain.json")
    tflite = model.to_tflite(tmp_path / "models" / "rain.tflite")
    loaded = load_rain_model(tflite)
    assert isinstance(loaded, TfliteRainModel) and loaded.period_ms == model.period_ms
    rows = collect_periods([check], period_ms=1000, step_ms=500)
    vectors = np.stack([feature_vector(row["features"]) for row in rows])
    assert np.allclose(loaded.probabilities(vectors), model.probabilities(vectors), atol=1e-5)
    assert loaded.probability(rows[0]["features"]) == pytest.approx(model.probability(rows[0]["features"]), abs=1e-5)
    # the step rain with the .tflite: the same decisions as with the .json
    def run(path):
        workflow = opennve.Workflow.from_steps("rain", [
            {"type": "hdf5", "path": str(check), "block_ms": 500},
            {"type": "rain", "model": str(path), "on_windows": 1, "off_windows": 1, "drop": False},
            {"type": "collect"}])
        workflow.run()
        return [item.data["rain"]["raining"] for item in workflow.results]
    assert run(tflite) == run(json_path)
    # opennve rain-export, and rain-train writes the .tflite next to the .json
    assert main(["rain-export", str(json_path), "--output", str(tmp_path / "exported.tflite")]) == 0
    assert (tmp_path / "exported.tflite").exists() and "9 rain features" in capsys.readouterr().out
    assert main(["rain-train", str(train), "--step-ms", "1000", "--epochs", "20",
                 "--output", str(tmp_path / "trained.json")]) == 0
    assert (tmp_path / "trained.tflite").exists()
    assert main(["rain", str(check), "--model", str(tflite), "--json"]) == 0
    with pytest.raises(ValueError, match="not found"):
        load_rain_model(tmp_path / "missing.tflite")


LONG = [(5, 0.0), (5, 2.0), (5, 0.0), (5, 8.0), (5, 0.0), (5, 4.0)]


def test_cnn(tmp_path, capsys):
    pytest.importorskip("tensorflow")
    from opennve.cli import main
    from opennve.events.rain_cnn import CnnRainModel, cnn_input

    train, check = _recording(tmp_path / "long.h5", 3, LONG), _recording(tmp_path / "long_check.h5", 4, LONG)
    image = {"width": 80, "height": 60, "slices": 4, "slice_ms": 10.0}
    rows = collect_periods([check], period_ms=1000, step_ms=1000, image=image)
    assert rows[0]["image"].shape == (60, 80, 5) and rows[0]["image"].dtype == np.float16
    assert 0 <= float(rows[0]["image"].max()) <= 1
    model, report = train_rain_model([train], validation=[check], step_ms=250, network="cnn", image=image,
                                     epochs=15, filters=8)
    assert report["network"] == "cnn" and "CNN on images of 80 x 60" in opennve.rain_report(report)
    assert report["validation"]["model"]["accuracy"] > 0.8, report["validation"]["model"]
    saved = model.save(tmp_path / "models" / "rain_cnn.json")
    for name in ("rain_cnn.keras", "rain_cnn.tflite", "rain_cnn_int8.tflite"):
        assert (tmp_path / "models" / name).exists()
    # the .json and both .tflite load as the rain cnn and agree with the keras model
    keras_p = model.row_probabilities(rows)
    for path in (saved, tmp_path / "models" / "rain_cnn.tflite"):
        loaded = opennve.load_rain_model(path)
        assert isinstance(loaded, CnnRainModel) and loaded.period_ms == 1000
        assert np.allclose(loaded.row_probabilities(rows), keras_p, atol=1e-3)
    int8 = opennve.load_rain_model(tmp_path / "models" / "rain_cnn_int8.tflite")
    assert np.mean((int8.row_probabilities(rows) >= 0.5) == (keras_p >= 0.5)) >= 0.9
    from opennve.events.window import EventWindow
    window = EventWindow("c", 0, 1_000_000, WIDTH, HEIGHT, np.zeros(0, dtype=[("t", "<i8"), ("x", "<u2"), ("y", "<u2"), ("on", "?")]))
    assert cnn_input(window, **image).sum() == 0
    with pytest.raises(ValueError, match="needs the events"):
        int8.probability_of({})
    # the step rain with the rain cnn
    workflow = opennve.Workflow.from_steps("rain", [
        {"type": "hdf5", "path": str(check), "block_ms": 500},
        {"type": "rain", "model": str(saved), "on_windows": 1, "off_windows": 1, "drop": False},
        {"type": "collect"}])
    workflow.run()
    marked = [item.data["rain"]["raining"] for item in workflow.results]
    assert 20 <= sum(marked) <= 40 and "probability" in workflow.results[-1].data["rain"]
    # the command
    assert main(["rain-train", str(train), "--network", "cnn", "--image", "80x60", "--slices", "4", "--epochs", "2",
                 "--filters", "8", "--step-ms", "1000", "--output", str(tmp_path / "cli.json")]) == 0
    assert "int8" in capsys.readouterr().out and (tmp_path / "cli_int8.tflite").exists()
    # opennve rain --model with the rain cnn
    assert main(["rain", "--rain", str(check), "--dry", str(train), "--model", str(saved), "--max-blocks", "5",
                 "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["model"]["model"]["periods"] == 10
    assert main(["rain-train", str(train), "--network", "cnn", "--image", "big"]) == 2
