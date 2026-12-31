"""The GPU check in a child process: a crash, a hang or an error of the child marks the GPU as not
usable, the result is cached, and openNVE then neither tries the GPU nor offers it."""

import json
import signal
import subprocess
import sys
import types

import pytest

from opennve.agents import _gpu_probe


@pytest.fixture
def probe(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.delenv("OPENNVE_GPU_PROBE", raising=False)
    _gpu_probe.gpu_probe.cache_clear()
    yield
    _gpu_probe.gpu_probe.cache_clear()


def _child(monkeypatch, returncode=0, stdout="", stderr="", raises=None):
    calls = []

    def spawn(command, environment):
        calls.append(command)
        if raises:
            raise raises
        assert environment["OPENNVE_GPU_PROBE"] == "0" and command[0] == sys.executable
        return types.SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)

    monkeypatch.setattr(_gpu_probe, "_spawn", spawn)
    return calls


def test_crash_is_not_usable_and_cached(probe, monkeypatch, tmp_path):
    calls = _child(monkeypatch, returncode=-signal.SIGILL)
    result = _gpu_probe.gpu_probe()
    assert not result["usable"] and "crashed" in result["reason"] and not result["cached"]
    assert "Illegal instruction" in result["reason"] or "SIGILL" in result["reason"]
    _gpu_probe.gpu_probe.cache_clear()
    again = _gpu_probe.gpu_probe()
    assert again["cached"] and again["reason"] == result["reason"] and len(calls) == 1
    assert json.loads((tmp_path / "opennve" / "gpu_probe.json").read_text())


@pytest.mark.parametrize("child, expected", [
    ({"returncode": 0, "stdout": "OK\n"}, None),
    ({"returncode": 3, "stdout": "UNAVAILABLE GPU: no adapter\n"}, "GPU: no adapter"),
    ({"returncode": 1, "stderr": "Traceback\nImportError: no module"}, "exit code 1: ImportError: no module"),
    ({"raises": subprocess.TimeoutExpired("python", 120)}, "did not finish"),
])
def test_results(probe, monkeypatch, child, expected):
    _child(monkeypatch, **child)
    result = _gpu_probe.gpu_probe()
    assert result["usable"] is (expected is None)
    assert expected is None or expected in result["reason"]


def test_skipped(probe, monkeypatch):
    calls = _child(monkeypatch, returncode=-signal.SIGILL)
    monkeypatch.setenv("OPENNVE_GPU_PROBE", "0")
    assert _gpu_probe.gpu_probe()["usable"] and not calls


def test_benchmark_leaves_out_an_unusable_gpu():
    from opennve.workflows.benchmark import _gpu_text, available_settings

    litert = {"version": "2.5.0", "compiled_model": True, "gpu": "WebGPU", "npu": [], "gpu_usable": False,
              "gpu_reason": "the GPU test process crashed (Illegal instruction)"}
    assert available_settings({"litert": litert, "npus": []}) == ["cpu"]
    assert "not usable (the GPU test process crashed" in _gpu_text(litert)
    assert available_settings({"litert": {**litert, "gpu_usable": True}, "npus": []}) == ["cpu", "gpu", "gpu+cpu"]


def test_agent_does_not_touch_an_unusable_gpu(probe, monkeypatch):
    pytest.importorskip("ai_edge_litert")
    from opennve.agents import _litert

    if not _litert.compiled_model_available():
        pytest.skip("needs the LiteRT CompiledModel API")
    unusable = lambda: {"usable": False, "reason": "crashed (Illegal instruction)"}  # noqa: E731
    unusable.cache_clear = lambda: None
    monkeypatch.setattr(_gpu_probe, "gpu_probe", unusable)
    path = _gpu_probe.MODEL
    import tempfile, os

    with tempfile.TemporaryDirectory() as folder:
        file = os.path.join(folder, "m.tflite")
        open(file, "wb").write(path)
        with pytest.raises(_litert.AcceleratorUnavailable, match="not usable"):
            _litert.CompiledModelBackend(file, "gpu", 1, verify=False, remainder=False)
        _litert.CompiledModelBackend(file, "cpu", 1, verify=False, remainder=False).close()  # the CPU still works


def test_int8_models_are_recognized():
    pytest.importorskip("ai_edge_litert")
    from opennve.agents._litert import integer_model

    import pathlib

    data = pathlib.Path(__file__).parent / "data"
    assert integer_model((data / "agent_tiles_int8.tflite").read_bytes())
    assert not integer_model((data / "agent_tiles.tflite").read_bytes())


def test_int8_model_is_not_given_to_core_ai(monkeypatch, tmp_path):
    pytest.importorskip("ai_edge_litert")
    import pathlib

    from opennve.agents import _coreai, _litert

    if not _litert.compiled_model_available():
        pytest.skip("needs the LiteRT CompiledModel API")
    monkeypatch.setattr(_coreai, "is_apple_silicon", lambda: True)
    monkeypatch.setattr(_coreai, "status", lambda: {"available": True, "reason": None})
    model = pathlib.Path(__file__).parent / "data" / "agent_tiles_int8.tflite"
    with pytest.raises(_litert.AcceleratorUnavailable, match="int8 model: the Apple Neural Engine"):
        _litert.CompiledModelBackend(model, "npu", 1, verify=False, remainder=False)
