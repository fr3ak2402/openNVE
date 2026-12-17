"""benchmark_workflow: the same workflow once per device setting, compared with the CPU."""

import json
import sys
import pathlib

import pytest

import opennve
from opennve.workflows.benchmark import FOLDERS, SETTINGS, available_settings

from test_agents import _has_tflite
from test_workflows import raw_file  # noqa: F401  (fixture)

DATA = pathlib.Path(__file__).parent / "data"


def _workflows(tmp_path, recording):
    path = tmp_path / "config" / "workflows.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"workflows": [{
        "name": "insects",
        "frames": [{"name": "t16", "mode": "binary", "tiles": {"size": 16, "min_events": 1}}],
        "agents": [{"name": "unet", "model": str(DATA / "agent_unet.tflite"), "frame": "t16", "batch_size": 8,
                    "prediction": {"task": "segmentation", "target_classes": [1]}}],
        "steps": [
            {"type": "raw", "path": str(recording), "block_ms": 100},
            {"type": "windows", "duration_ms": 40},
            {"type": "frames", "frame": "t16"},
            {"type": "agent", "agent": "unet"},
            {"type": "label_events", "agent": "unet", "only_labeled": False},
            {"type": "write", "format": "csv", "path": "out/{workflow}_{date}_{time}.csv"},
        ],
    }]}))
    return path


needs_tflite = pytest.mark.skipif(not _has_tflite(), reason="needs LiteRT or TensorFlow for the .tflite model")


@needs_tflite
def test_benchmark_workflow(raw_file, tmp_path):  # noqa: F811
    lines = []
    report = opennve.benchmark_workflow(_workflows(tmp_path, raw_file), "insects", settings=["gpu+cpu", "cpu"],
                                        output=tmp_path / "output", say=lines.append, usage=True)
    text = "\n".join(lines)
    # cpu first (the reference), then the others
    assert report["settings"] == ["cpu", "gpu+cpu"]
    assert [item["setting"] for item in report["workflows"]] == ["cpu", "gpu+cpu"]
    cpu, both = report["workflows"]
    assert cpu["tiles"] > 0 and cpu["inputs_per_device"] == {"cpu": cpu["tiles"]}
    assert both["tiles"] == cpu["tiles"]
    # shared between two devices; without a GPU (CI) the GPU part ran on the CPU, and the report says so
    assert len(both["inputs_per_device"]) == 2 or (both["fell_back"] and set(both["inputs_per_device"]) == {"cpu"})
    # the outputs of each setting in their own folder; the same events on both
    folder = pathlib.Path(report["folder"])
    assert pathlib.Path(cpu["csv"]).parent == folder / "cpu" and pathlib.Path(both["csv"]).parent == folder / "cpu_gpu"
    assert cpu["same_events"] == 1.0 and cpu["speedup"] == 1.0 and both["same_events"] > 0.95
    assert report["comparison"]["reference"] == "cpu" and report["comparison"]["events"] == cpu["events"] > 0
    assert report["comparison"]["fastest"] in ("cpu", "gpu+cpu")
    # frames and the model alone
    assert report["frames"]["tiles"] > 0 and report["frames"]["ms_per_tile"] > 0
    assert [item["requested"] for item in report["model"]] == ["cpu", "gpu"]
    # the text while it runs, and the saved report
    for part in ("logical CPUs", "Settings: cpu, gpu+cpu", "Frames (64 x 32, t16)", "Model alone", "=== cpu ===",
                 "=== gpu+cpu ===", "Results (", "tiles per device", "Fastest:", "Saved:"):
        assert part in text, part
    saved = json.loads(pathlib.Path(report["path"]).read_text())
    assert saved["comparison"] == report["comparison"]
    assert "Fastest:" in opennve.benchmark_workflow_report(report)
    # CPU, GPU and RAM usage per setting and for the model alone
    for item in report["workflows"] + report["model"]:
        usage = item["usage"]
        assert usage["cpu_process"]["mean"] > 0 and usage["ram_process_mb"]["mean"] > 10 and usage["samples"] >= 1
        assert "gpu" in usage and "gpu_source" in usage
    assert report["model"][0]["usage"]["seconds"] >= 1.9  # repeated for enough samples
    assert "Usage: CPU" in text and "CPU   GPU      RAM" in text.replace("  ", "  ")


@needs_tflite
def test_profile(raw_file, tmp_path):  # noqa: F811
    lines = []
    report = opennve.benchmark_workflow(_workflows(tmp_path, raw_file), "insects", settings=["cpu"], model=False,
                                        output=tmp_path / "output", say=lines.append, profile=True)
    profile = report["workflows"][0]["profile"]
    # every step of the workflow is a group (also one too short to be sampled), with its busy share
    assert {"raw", "windows", "frames", "agent", "write"} <= set(profile["groups"])
    assert list(profile["groups"])[:2] == ["raw", "windows"]
    agent = profile["groups"]["agent"]
    assert agent["samples"] > 0 and 0 <= agent["busy"] <= 1
    assert any("predict" in row["function"] or "process" in row["function"] for row in agent["total"])
    folder = pathlib.Path(report["folder"])
    assert (folder / "cpu" / "profile.txt").exists()
    text = pathlib.Path(report["report"]).read_text()
    for part in ("openNVE benchmark-workflow", "=== cpu:", "ms per item", "Profile:", "== agent", "self (the function"):
        assert part in text, part
    assert "Report as text:" in "\n".join(lines)


@needs_tflite
def test_batch_sizes(raw_file, tmp_path):  # noqa: F811
    lines = []
    workflows = _workflows(tmp_path, raw_file)
    report = opennve.benchmark_workflow(workflows, "insects", settings=["cpu"], model=False,
                                        blocks=2, output=tmp_path / "output", say=lines.append, batch_sizes=[4, 16, 4])
    assert report["batch_sizes"] == [4, 16]
    assert [result["setting"] for result in report["workflows"]] == ["cpu b4", "cpu b16"]
    assert [result["batch_size"] for result in report["workflows"]] == [4, 16]
    assert all(result["base_setting"] == "cpu" for result in report["workflows"])
    folder = pathlib.Path(report["folder"])
    assert (folder / "cpu_b4").is_dir() and (folder / "cpu_b16").is_dir()
    # the same results with every batch size
    assert report["workflows"][1]["same_events"] in (None, 1.0)
    text = opennve.benchmark_workflow_report(report)
    assert "batch sizes 4, 16" in text and "cpu b16" in text
    with pytest.raises(ValueError):
        opennve.benchmark_workflow(workflows, "insects", settings=["cpu"], model=False,
                                   output=tmp_path / "output", batch_sizes=[0])


@needs_tflite
def test_model_alone_per_batch_size(raw_file, tmp_path):  # noqa: F811
    """The model alone runs with every batch size of the runs: the ceiling of each."""
    report = opennve.benchmark_workflow(_workflows(tmp_path, raw_file), "insects", settings=["cpu"], blocks=2,
                                        output=tmp_path / "output", batch_sizes=[4, 16])
    assert [(entry["requested"], entry["batch_size"]) for entry in report["model"]] == [("cpu", 4), ("cpu", 16)]
    assert all(entry["inputs"] % entry["batch_size"] == 0 for entry in report["model"])  # no padding
    assert "per batch size" in opennve.benchmark_workflow_report(report)


@needs_tflite
def test_accelerator_threads(raw_file, tmp_path):  # noqa: F811
    """The cpu setting runs once; the threads reach the agent step (here: CPU only, so the
    plan does not change, but the runs are named and kept apart)."""
    workflows = _workflows(tmp_path, raw_file)
    report = opennve.benchmark_workflow(workflows, "insects", settings=["cpu"], model=False, blocks=2,
                                        output=tmp_path / "output", accelerator_threads=[2, 3])
    assert report["accelerator_threads"] == [2, 3]
    assert [result["setting"] for result in report["workflows"]] == ["cpu"]
    assert opennve.workflows.benchmark.setting_label("gpu", 64, 3) == "gpu b64 t3"
    with pytest.raises(ValueError):
        opennve.benchmark_workflow(workflows, "insects", settings=["cpu"], model=False,
                                   output=tmp_path / "output", accelerator_threads=[0])


def test_accelerator_threads_in_workflow_config():
    from opennve.workflows.benchmark import _workflow_config
    from opennve.workflows.engine import WorkflowConfig

    config = WorkflowConfig.from_dict({"name": "w", "steps": [
        {"type": "recording", "path": "x.h5"}, {"type": "agent", "agent": {"name": "a", "model": "m.tflite"}}]})
    changed = _workflow_config(config, [], "gpu", None, "fp16", None, None, pathlib.Path("out"), 32, 3)
    agent_step = changed.steps[1]
    assert agent_step["accelerator_threads"] == 3 and agent_step["agent"]["batch_size"] == 32
    assert "accelerator_threads" not in config.steps[1]  # the original stays as it is


def test_batch_size_option():
    import argparse

    from opennve.cli import _batch_sizes, main

    assert _batch_sizes("8, 32") == [8, 32]
    for text in ("8,x", "0", ""):
        with pytest.raises(argparse.ArgumentTypeError):
            _batch_sizes(text)
    with pytest.raises(SystemExit):
        main(["benchmark-workflow", "w.json", "--batch-size", "8,x"])


def test_sampling_profiler():
    import queue
    import threading

    from opennve.profiler import SamplingProfiler

    items = queue.Queue()

    def work():  # at least 0.3 s, so that every thread is sampled also on a fast computer
        import time

        total, end = 0, time.perf_counter() + 0.3
        while time.perf_counter() < end:
            for value in range(10_000):
                total += value * value
        items.put(total)

    def wait():
        items.get()

    threads = [threading.Thread(target=work, name="w:frames:0"), threading.Thread(target=wait, name="w:write:0"),
               threading.Thread(target=wait, name="other")]
    with SamplingProfiler(interval_ms=2) as profiler:
        for thread in threads:
            thread.start()
        items_extra = threading.Thread(target=lambda: items.put(0))
        threads[0].join()
        items_extra.start()
        for thread in threads[1:] + [items_extra]:
            thread.join()
    result = profiler.result()
    assert set(result["groups"]) == {"frames", "write"}  # "other" is no workflow thread
    frames, write = result["groups"]["frames"], result["groups"]["write"]
    assert frames["busy"] > 0.8 and frames["self"][0]["function"] == "work"
    assert write["busy"] < 0.3  # waited for the queue
    assert all("threading.py" not in row["file"] for row in frames["total"])
    text = profiler.report(order=["frames", "write"])
    assert text.index("== frames") < text.index("== write") and "busy" in text


@needs_tflite
def test_quick_run_and_errors(raw_file, tmp_path):  # noqa: F811
    path = _workflows(tmp_path, raw_file)
    report = opennve.benchmark_workflow(path, settings=["cpu"], blocks=2, model=False, output=tmp_path / "o")
    assert report["workflows"][0]["steps"][0]["items"] == 2 and "model" not in report
    with pytest.raises(ValueError, match="unknown settings"):
        opennve.benchmark_workflow(path, settings=["tpu"], output=tmp_path / "o")
    with pytest.raises(ValueError, match="recording not found"):
        opennve.benchmark_workflow(path, settings=["cpu"], recording=tmp_path / "missing.h5", output=tmp_path / "o")


def test_available_settings():
    info = {"litert": {"compiled_model": True, "gpu": "Metal", "npu": []}, "npus": []}
    assert available_settings(info) == ["cpu", "gpu", "gpu+cpu"]
    info = {"litert": {"compiled_model": True, "gpu": None, "npu": [{"name": "x", "sdk_installed": True}]}, "npus": [{"name": "x"}]}
    assert available_settings(info) == ["cpu", "npu", "npu+cpu"]
    info = {"litert": {"compiled_model": True, "gpu": "Metal", "npu": [{"name": "x", "sdk_installed": True}]},
            "npus": [{"name": "x"}]}
    assert available_settings(info) == ["cpu", "gpu", "gpu+cpu", "npu", "npu+cpu", "gpu+npu"]
    assert set(SETTINGS) == {"cpu", "gpu", "gpu+cpu", "npu", "npu+cpu", "gpu+npu"} == set(FOLDERS)


def test_usage_monitor():
    import time

    import numpy as np

    with opennve.UsageMonitor(interval_s=0.05) as monitor:
        end = time.perf_counter() + 0.5
        while time.perf_counter() < end:
            np.sort(np.random.rand(20000))
    usage = monitor.summary()
    assert usage["samples"] >= 2 and 0 < usage["cpu_process"]["mean"] <= 100 and usage["cores_process"]["max"] > 0.3
    assert 0 < usage["ram_system"]["mean"] < 100 and usage["ram_total_mb"] > 0 and usage["cores"] >= 1
    print("usage:", usage)  # shows the GPU source of the CI machine
    text = opennve.usage_text(usage)
    assert text.startswith("CPU ") and "RAM" in text and opennve.usage_text(None) == "-"


def test_usage_monitor_without_psutil(monkeypatch):
    """An environment without psutil still gets the CPU and the memory of openNVE."""
    import opennve.monitor as monitor_module

    monkeypatch.setattr(monitor_module, "psutil", None)
    with opennve.UsageMonitor(interval_s=0.05) as monitor:
        data = [bytearray(2**20) for _ in range(20)]
        end = __import__("time").perf_counter() + 0.3
        while __import__("time").perf_counter() < end:
            sum(range(10000))
    usage = monitor.summary()
    assert usage["psutil"] is False and usage["cpu_process"]["mean"] > 0
    if sys.platform != "win32":  # Windows has neither /proc nor resource: only with psutil
        assert usage["ram_process_mb"]["mean"] > 20 and len(data) == 20


@pytest.mark.skipif(sys.platform != "darwin", reason="IOKit: macOS only")
def test_apple_gpu_from_iokit_and_ioreg():
    """The GPU load straight from IOKit agrees with ioreg (where the Mac has an accelerator)."""
    from opennve.monitor import _GpuReader

    ioreg = _GpuReader._apple()
    iokit = _GpuReader._apple_iokit()
    from_ioreg = ioreg()[0] if ioreg else None
    if from_ioreg is None:
        assert iokit is None or iokit()[0] is None
        return
    assert iokit is not None
    use, memory = iokit()
    assert use is not None and 0 <= use <= 100
    assert _GpuReader().source == "apple"


@needs_tflite
def test_benchmark_without_usage(raw_file, tmp_path):  # noqa: F811
    """The usage is optional: off by default."""
    report = opennve.benchmark_workflow(_workflows(tmp_path, raw_file), "insects", settings=["cpu"], blocks=2,
                                        model=False, output=tmp_path / "output")
    assert report["workflows"][0]["usage"] is None
    assert "Fastest:" in opennve.benchmark_workflow_report(report)
