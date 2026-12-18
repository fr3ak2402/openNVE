"""Apple Neural Engine (Core AI): availability, compiling with cache, the check of compiled models."""

import importlib.util
import pathlib
import sys

import pytest

from opennve.agents import _coreai, _litert

DATA = pathlib.Path(__file__).parent / "data"


def _mac(monkeypatch, version="27.3", machine="arm64", sdk=True, litert="2.5.0"):
    # only _coreai's view of the system: replacing sys.platform itself would make LiteRT load the
    # wrong libraries when a test imports it first (on Windows the test run then hung)
    monkeypatch.setattr(_coreai, "_system", lambda: ("darwin", machine, version))
    monkeypatch.setattr(_coreai, "_sdk_dispatch_dir", lambda: pathlib.Path("/sdk/vendors/apple_coreai/dispatch") if sdk else None)
    monkeypatch.setattr(_litert, "litert_version", lambda: tuple(int(part) for part in litert.split(".")))


def test_status(monkeypatch):
    _mac(monkeypatch)
    assert _coreai.status() == {"available": True, "reason": None, "sdk_installed": True, "macos": 27}
    _mac(monkeypatch, version="26.4")
    state = _coreai.status()
    assert not state["available"] and "macOS 27" in state["reason"]
    _mac(monkeypatch, sdk=False)
    assert "opennve[npu-apple]" in _coreai.status()["reason"]
    _mac(monkeypatch, litert="2.4.1")
    assert "LiteRT 2.5" in _coreai.status()["reason"]
    _mac(monkeypatch, machine="x86_64")
    assert "Apple silicon" in _coreai.status()["reason"]


def test_listed_as_npu(monkeypatch):
    _mac(monkeypatch, version="26.4")
    npus = [npu for npu in _litert.litert_accelerators()["npu"] if npu["name"] == _coreai.NAME]
    if importlib.util.find_spec("ai_edge_litert") is None:
        pytest.skip("needs LiteRT")
    assert npus and not npus[0]["sdk_installed"] and "macOS 27" in npus[0]["reason"]


def test_backend_explains_why_not(monkeypatch):
    if not _litert.compiled_model_available():
        pytest.skip("needs the LiteRT CompiledModel API")
    _mac(monkeypatch, sdk=False)
    with pytest.raises(_litert.AcceleratorUnavailable, match="opennve\\[npu-apple\\]"):
        _litert.CompiledModelBackend(DATA / "agent_unet.tflite", "npu", 8)


def test_check_compiled_rejects_plain_models():
    pytest.importorskip("ai_edge_litert")
    with pytest.raises(_coreai.CoreAiError, match="compiled no part"):
        _coreai.check_compiled((DATA / "agent_unet.tflite").read_bytes())


def test_compile_uses_the_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    calls = []

    def compile_model(data, precision):
        calls.append(precision)
        return b"compiled " + data

    monkeypatch.setattr(_coreai, "_compile", compile_model)
    first = _coreai.compile_for_neural_engine(b"model", "fp16", allow_cpu=True)
    again = _coreai.compile_for_neural_engine(b"model", "fp16", allow_cpu=True)
    assert first == again == b"compiled model" and calls == ["fp16"]
    _coreai.compile_for_neural_engine(b"model", "fp32", allow_cpu=True)  # another precision: compiled again
    assert calls == ["fp16", "fp32"] and len(list((tmp_path / "opennve" / "coreai").glob("*.tflite"))) == 2


def _compiler():
    if sys.version_info < (3, 14) or importlib.util.find_spec("coreai") is None:
        return False
    return importlib.util.find_spec("ai_edge_litert.aot.vendors.apple_coreai") is not None


@pytest.mark.skipif(not _compiler(), reason="needs Python 3.14, LiteRT 2.5 and coreai-core (opennve[npu-apple])")
@pytest.mark.parametrize("model", ["agent_unet.tflite", "agent_tiles.tflite"])
def test_compile_for_neural_engine(model, monkeypatch, tmp_path):
    """The real Core AI compiler (on macOS arm64 or Linux x86_64): everything runs in Core AI."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    data = _litert.static_model((DATA / model).read_bytes(), 8)
    for precision in ("fp16", "fp32"):
        compiled = _coreai.compile_for_neural_engine(data, precision)
        _coreai.check_compiled(compiled)  # one DISPATCH_OP (and CASTs to float32)
        assert compiled != data


def test_backend_loads_core_ai_models_with_the_cpu_for_the_casts(monkeypatch):
    """The compiled model ends in CASTs to float32, which run on the CPU: NPU alone is "not accelerated"."""
    if not _litert.compiled_model_available():
        pytest.skip("needs the LiteRT CompiledModel API")
    from ai_edge_litert import compiled_model
    from ai_edge_litert.hardware_accelerator import HardwareAccelerator

    _mac(monkeypatch)
    monkeypatch.setattr(_coreai, "compile_for_neural_engine", lambda data, precision, allow_cpu=False: data)
    monkeypatch.setattr(_coreai, "runtime_options", lambda: "core ai options")
    seen = {}

    def from_buffer(data, options=None, **kwargs):
        seen["accelerators"] = options.hardware_accelerators
        seen["apple"] = options._apple_coreai_options
        raise RuntimeError("ERROR: [compiled_model.cc:12] Failed to create the model └ something Core AI said")

    monkeypatch.setattr(compiled_model.CompiledModel, "from_buffer", staticmethod(from_buffer))
    with pytest.raises(_litert.AcceleratorUnavailable, match="LiteRT: Failed to create the model something Core AI said"):
        _litert.CompiledModelBackend(DATA / "agent_unet.tflite", "npu", 8)
    assert seen["accelerators"] & HardwareAccelerator.NPU and seen["accelerators"] & HardwareAccelerator.CPU
    assert seen["apple"] == "core ai options"
