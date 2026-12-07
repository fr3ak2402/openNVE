"""Rain detection: features of simulated rain and dry scenes, hysteresis, the workflow step rain and
opennve rain (thresholds from recordings with and without rain)."""

import json

import numpy as np
import pytest

import opennve
from opennve.events.rain import FEATURES, RainConfig, RainDetector, is_rainy, rain_features, suggest_thresholds
from opennve.events.window import EventWindow

WIDTH, HEIGHT = 320, 240
DTYPE = np.dtype([("t", "<i8"), ("x", "<u2"), ("y", "<u2"), ("on", "?")])


def _noise(rng, start, duration, hz=0.2):
    n = int(WIDTH * HEIGHT * hz * duration / 1e6)
    return rng.integers(start, start + duration, n), rng.integers(0, WIDTH, n), rng.integers(0, HEIGHT, n)


def _rain(rng, start, duration, drops=900):
    """Drops: vertical streaks of 20 - 60 pixels, falling 1.5 - 6 pixels per ms."""
    t, x, y = _noise(rng, start, duration)
    length = rng.integers(20, 60, drops)
    steps = np.concatenate([np.arange(n) for n in length])
    owner = np.repeat(np.arange(drops), length)
    x0, y0 = rng.integers(0, WIDTH, drops), rng.integers(-HEIGHT // 2, HEIGHT, drops)
    t0, speed = rng.integers(start, start + duration, drops), rng.uniform(1.5, 6.0, drops)
    sy = y0[owner] + steps
    st = t0[owner] + (steps / speed[owner] * 1000).astype(np.int64)
    keep = (sy >= 0) & (sy < HEIGHT) & (st < start + duration)
    return np.concatenate([t, st[keep]]), np.concatenate([x, x0[owner][keep]]), np.concatenate([y, sy[keep]])


def _slanted(rng, start, duration, drops=900, tilt=0.6):
    """Rain in the wind: streaks with dx / dy = tilt."""
    t0, x0, y0 = _noise(rng, start, duration)
    length = rng.integers(20, 60, drops)
    steps = np.concatenate([np.arange(n) for n in length])
    owner = np.repeat(np.arange(drops), length)
    sx0, sy0 = rng.uniform(-WIDTH * 0.3, WIDTH, drops), rng.integers(-HEIGHT // 2, HEIGHT, drops)
    st0, speed = rng.integers(start, start + duration, drops), rng.uniform(1.5, 6.0, drops)
    sy = sy0[owner] + steps
    sx = (sx0[owner] + steps * tilt).astype(int)
    st = st0[owner] + (steps / speed[owner] * 1000).astype(np.int64)
    inside = (sy >= 0) & (sy < HEIGHT) & (sx >= 0) & (sx < WIDTH) & (st < start + duration)
    return np.concatenate([t0, st[inside]]), np.concatenate([x0, sx[inside]]), np.concatenate([y0, sy[inside]])


def _grass(rng, start, duration, stalks=40):
    """Vertical stalks in the lower half, swaying sideways: aligned, but no common motion along them."""
    t, x, y = _noise(rng, start, duration)
    base = rng.uniform(0, WIDTH, stalks)
    times = np.arange(start, start + duration, 1000)
    rows = np.arange(HEIGHT // 2, HEIGHT, 2)
    tt, stalk, row = np.meshgrid(times, np.arange(stalks), rows, indexing="ij")
    tt, stalk, row = tt.ravel(), stalk.ravel(), row.ravel()
    keep = rng.random(len(tt)) < 0.3
    tt, stalk, row = tt[keep], stalk[keep], row[keep]
    sway = 4 * np.sin(tt / 8e4) * (row - HEIGHT / 2) / (HEIGHT / 2)
    sx = np.clip(base[stalk] + sway, 0, WIDTH - 1).astype(int)
    return np.concatenate([t, tt]), np.concatenate([x, sx]), np.concatenate([y, row])


def _insects(rng, start, duration, count=5):
    """Small blobs flying slowly in all directions."""
    t, x, y = _noise(rng, start, duration)
    times = np.arange(start, start + duration, 500)
    parts_t, parts_x, parts_y = [t], [x], [y]
    for _ in range(count):
        cx, cy = rng.uniform(40, WIDTH - 40), rng.uniform(40, HEIGHT - 40)
        vx, vy = rng.uniform(-0.05, 0.05, 2)
        tt = np.repeat(times, 10)
        parts_t.append(tt)
        parts_x.append(np.clip(cx + vx * (tt - start) / 1000 + rng.normal(0, 2, len(tt)), 0, WIDTH - 1).astype(int))
        parts_y.append(np.clip(cy + vy * (tt - start) / 1000 + rng.normal(0, 2, len(tt)), 0, HEIGHT - 1).astype(int))
    return np.concatenate(parts_t), np.concatenate(parts_x), np.concatenate(parts_y)


def _events(parts):
    t, x, y = (np.concatenate(values) for values in zip(*parts))
    order = np.argsort(t, kind="stable")
    events = np.zeros(len(t), DTYPE)
    events["t"], events["x"], events["y"], events["on"] = t[order], x[order], y[order], True
    return events


def _window(events, start, duration):
    return EventWindow("cam", start, start + duration, WIDTH, HEIGHT, events)


def _features(maker, seed=0, duration=1_000_000):
    rng = np.random.default_rng(seed)
    return rain_features(_window(_events([maker(rng, 0, duration)]), 0, duration))


def test_features_separate_rain_from_insects():
    rain = _features(_rain)
    dry = _features(_insects)
    assert rain["alignment"] > 0.3 and rain["motion"] > 0.5 and rain["similarity"] > 0.4 and abs(rain["angle"]) < 10
    assert rain["verticality"] > 0.3 and rain["fall"] > 0.5 and rain["coverage"] > 0.6
    assert dry["alignment"] < 0.2 and abs(dry["motion"]) < 0.3 and dry["similarity"] < 0.2
    config = RainConfig()
    assert is_rainy(rain, config) and not is_rainy(dry, config)
    empty = rain_features(_window(np.zeros(0, DTYPE), 0, 500_000))
    assert empty["events"] == 0 and not is_rainy(empty, config)
    off = {f"min_{name}": None for name in FEATURES}
    assert not is_rainy(rain, RainConfig(**off, max_angle=None))  # no threshold: never rain


def test_slanted_rain_and_grass():
    """Rain in the wind: aligned streaks at an angle, moving along it; grass: aligned but swaying sideways."""
    slanted = _features(_slanted)
    assert 20 < slanted["angle"] < 40 and slanted["alignment"] > 0.3 and slanted["motion"] > 0.5
    assert slanted["fall"] < slanted["motion"]  # straight down fits worse than along the streaks
    leftward = _features(lambda rng, start, duration: _slanted(rng, start, duration, tilt=-0.7), seed=1)
    assert -45 < leftward["angle"] < -25 and is_rainy(leftward, RainConfig())
    assert is_rainy(slanted, RainConfig()) and not is_rainy(slanted, RainConfig(max_angle=15))
    grass = _features(_grass)
    assert grass["alignment"] > 0.3 and abs(grass["motion"]) < 0.3 and not is_rainy(grass, RainConfig())


def test_hysteresis():
    detector = RainDetector(RainConfig(on_windows=2, off_windows=3))
    wet = {"rate": 500, "coverage": 0.9, "alignment": 0.6, "angle": 2.0, "streaks": 120, "similarity": 0.7,
           "motion": 0.9, "verticality": 0.5, "fall": 0.9}
    dry = {**wet, "coverage": 0.2, "alignment": 0.0, "similarity": 0.0, "motion": 0.0}
    states = [detector.update("a", features) for features in [wet, dry, wet, wet, dry, dry, wet, dry, dry, dry]]
    assert states == [False, False, False, True, True, True, True, True, True, False]
    assert not detector.raining("b")
    with pytest.raises(ValueError, match="on_windows"):
        RainConfig.from_dict({"on_windows": 0})


def test_suggest_thresholds():
    rain = [{"rate": 500, "coverage": 0.9, "verticality": 0.4 + i / 100, "fall": 0.8} for i in range(20)]
    dry = [{"rate": 500, "coverage": 0.3, "verticality": i / 100, "fall": 0.0} for i in range(20)]
    suggested = suggest_thresholds(rain, dry)
    assert suggested["verticality"]["separates"] and 0.19 < suggested["verticality"]["threshold"] < 0.4
    assert suggested["verticality"]["rain_above"] == 1.0 and suggested["verticality"]["dry_below"] == 1.0
    assert not suggested["rate"]["separates"]


@pytest.fixture
def weather(tmp_path):
    """12 blocks of 500 ms: 4 dry, 4 with rain, 4 dry."""
    pytest.importorskip("h5py")
    rng = np.random.default_rng(1)
    block = 500_000
    parts = []
    for index in range(12):
        maker = _rain if 4 <= index < 8 else _insects
        parts.append(maker(rng, index * block, block))
    events = _events(parts)
    out = np.zeros(len(events), dtype=[("x", "<u2"), ("y", "<u2"), ("p", "u1"), ("t", "<i8")])
    out["x"], out["y"], out["p"], out["t"] = events["x"], events["y"], 1, events["t"]
    path = tmp_path / "weather.h5"
    opennve.write_hdf5(path, out, width=WIDTH, height=HEIGHT)
    return path


def test_rain_step_drops_rainy_blocks(weather, capsys):
    workflow = opennve.Workflow.from_steps("rainy", [
        {"type": "hdf5", "path": str(weather), "block_ms": 500},
        {"type": "rain", "on_windows": 2, "off_windows": 3, "period_ms": 500},
        {"type": "collect"},
    ])
    workflow.run()
    kept = [item.index for item in workflow.results]
    # rain from the second rainy block (5) until the third dry block after it (10)
    assert kept == [0, 1, 2, 3, 4, 10, 11]
    assert all("rain" in item.data and not item.data["rain"]["raining"] for item in workflow.results)
    step = workflow.statistics()["steps"][1]
    assert step["dropped"] == 5 and step["rain_blocks"] == 5 and step["rain_periods"] == 1
    assert "(rain, 1 period)" in workflow.statistics_report()
    output = capsys.readouterr().out
    assert "rain started at 3.0 s" in output and "rain stopped at 5.5 s" in output


def test_rain_step_with_short_blocks(weather, capsys):
    """Blocks of 40 ms: the step judges periods of a second (25 blocks), not every block."""
    workflow = opennve.Workflow.from_steps("rainy", [
        {"type": "hdf5", "path": str(weather), "block_ms": 40},
        {"type": "rain", "on_windows": 1, "off_windows": 1},
        {"type": "collect"},
    ])
    workflow.run()
    step = workflow.statistics()["steps"][1]
    # rain in 2.0 - 4.0 s: the period 2 - 3 s switches rain on, the dry period 4 - 5 s switches it off
    assert step["rain_periods"] == 1 and 45 <= step["rain_blocks"] <= 55, step
    kept = [item.start_t / 1e6 for item in workflow.results]
    assert not [t for t in kept if 2.96 <= t < 4.96] and 2.92 in kept and 4.96 in kept
    output = capsys.readouterr().out
    assert "rain started at 3.0 s" in output and "rain stopped at 5.0 s" in output


def test_monitor_collects_periods():
    from opennve.events.rain import RainMonitor

    rng = np.random.default_rng(2)
    events = _events([_insects(rng, 0, 1_000_000), _rain(rng, 1_000_000, 1_000_000)])
    monitor = RainMonitor(RainConfig(on_windows=1, off_windows=1))
    states = []
    for start in range(0, 2_000_000, 40_000):
        part = events[(events["t"] >= start) & (events["t"] < start + 40_000)]
        states.append(monitor.add("cam", _window(part, start, 40_000)))
    assert monitor.periods == 2 and not any(states[:-1]) and states[-1]
    assert monitor.changed[0] and monitor.changed[1] == 1_000_000


def test_rain_step_parameters():
    with pytest.raises(ValueError, match="scope"):
        opennve.Workflow.from_steps("w", [{"type": "raw", "path": "x.raw"}, {"type": "rain", "scope": "left"}])
    with pytest.raises(ValueError, match="unknown"):
        opennve.Workflow.from_steps("w", [{"type": "raw", "path": "x.raw"}, {"type": "rain", "threshold": 1}])


def test_rain_command(weather, tmp_path, capsys):
    from opennve.cli import main

    csv = tmp_path / "rain.csv"
    assert main(["rain", str(weather), "--block-ms", "500", "--csv", str(csv), "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    summary = result["summary"]["recordings"]
    assert summary["blocks"] == 12 and summary["rainy"] == 4 and summary["raining"] == 5
    assert len(csv.read_text().splitlines()) == 13
    assert main(["rain", "--rain", str(weather), "--dry", str(weather), "--max-blocks", "2", "--block-ms", "500"]) == 0
    assert "suggested thresholds" in capsys.readouterr().out
