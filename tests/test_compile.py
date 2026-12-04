"""opennve compile: the graph description of float models, and compiling with simulated Hailo and
Vitis AI compilers (packages written for the test, run with the Python of the test)."""

import json
import os
import pathlib
import stat
import sys

import numpy as np
import pytest
from test_agents import _has_tensorflow, _has_tflite
from test_quantize import _events

import opennve
from opennve.agents import compile as compile_module

needs_tensorflow = pytest.mark.skipif(not (_has_tensorflow() and _has_tflite()),
                                      reason="TensorFlow and LiteRT are needed")

FRAMES = {"frames": [{"name": "t16", "mode": "count", "tiles": {"size": 16, "min_events": 1}}]}

FAKE_HAILO = '''
import contextlib, numpy as np
__version__ = "{version}"
class InferenceContext:
    SDK_QUANTIZED = "quantized"
class ClientRunner:
    def __init__(self, hw_arch):
        self.hw_arch = hw_arch
    def translate_tf_model(self, path, name):
        from ai_edge_litert.interpreter import Interpreter
        self.interpreter = Interpreter(model_path=path)
        self.interpreter.allocate_tensors()
    def load_model_script(self, script):
        assert "calibset_size" in script
    def optimize(self, data):
        assert data.ndim == 4 and data.dtype == np.float32
    @contextlib.contextmanager
    def infer_context(self, context):
        yield context
    def infer(self, context, data):
        it = self.interpreter
        outputs = []
        for sample in data:
            it.set_tensor(it.get_input_details()[0]["index"], sample[None])
            it.invoke()
            outputs.append(it.get_tensor(it.get_output_details()[0]["index"])[0])
        return np.round(np.asarray(outputs) * 64) / 64  # "quantized"
    def compile(self):
        return b"HEF:" + self.hw_arch.encode()
'''

FAKE_VITIS = '''
import tensorflow as tf
class VitisQuantizer:
    def __init__(self, model):
        self.model = model
    def quantize_model(self, calib_dataset, calib_batch_size=32):
        assert len(calib_dataset)
        return self.model
'''

FAKE_VAI_C = """#!{python}
import argparse, os
parser = argparse.ArgumentParser()
for flag in ("-m", "-a", "-o", "-n"):
    parser.add_argument(flag)
args = parser.parse_args()
assert os.path.exists(args.m) and os.path.exists(args.a)
os.makedirs(args.o, exist_ok=True)
open(os.path.join(args.o, args.n + ".xmodel"), "wb").write(b"XMODEL")
print("Compile mode: dpu")
"""


@pytest.fixture
def fake_compilers(tmp_path, monkeypatch):
    """hailo_sdk_client, tensorflow_model_optimization (vitis_quantize) and vai_c_tensorflow2 for
    the Python of the test; Linux x86_64 is pretended."""
    root = tmp_path / "fake"
    (root / "hailo_sdk_client").mkdir(parents=True)
    (root / "hailo_sdk_client" / "__init__.py").write_text(FAKE_HAILO.replace("{version}", "3.31.0"))
    package = root / "tensorflow_model_optimization" / "quantization" / "keras"
    package.mkdir(parents=True)
    for folder in (root / "tensorflow_model_optimization", root / "tensorflow_model_optimization" / "quantization",
                   package):
        (folder / "__init__.py").write_text("")
    (package / "vitis_quantize.py").write_text(FAKE_VITIS)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    vai_c = bin_dir / "vai_c_tensorflow2"
    vai_c.write_text(FAKE_VAI_C.replace("{python}", sys.executable))
    vai_c.chmod(vai_c.stat().st_mode | stat.S_IEXEC)
    arch = tmp_path / "arch.json"
    arch.write_text('{"target": "DPUCZDX8G_ISA1_B4096"}')
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(root), os.environ.get("PYTHONPATH", "")]))
    monkeypatch.setenv("PATH", os.pathsep.join([str(bin_dir), os.environ.get("PATH", "")]))
    monkeypatch.setattr(compile_module, "native_platform", lambda: (True, ""))
    return root, arch


@pytest.fixture
def agent_setup(tmp_path):
    import keras

    keras.utils.set_random_seed(0)
    network = opennve.Network.build("UNet", opennve.NetworkParameters(3, 16, 16, 2), layer_depth=2, filters_orig=4,
                                    kernel_size=3, final_activation="softmax")
    network.save(tmp_path / "unet.keras")
    opennve.write_hdf5(tmp_path / "train.h5", _events(), width=64, height=48)
    (tmp_path / "frames.json").write_text(json.dumps(FRAMES))
    (tmp_path / "agents.json").write_text(json.dumps({"agents": [
        {"name": "unet", "model": "unet.keras", "frame": "t16", "input": "tiles",
         "prediction": {"task": "segmentation", "activation": "softmax", "target_classes": [2]}}]}))
    config = opennve.load_agent_config(tmp_path / "agents.json", "unet")
    frame_config = opennve.load_frame_config(tmp_path / "frames.json", "t16")
    return tmp_path, config, frame_config


def test_targets_and_platform(monkeypatch):
    assert {"hailo8l", "hailo8", "hailo10h", "hailo15h", "kria"} <= set(compile_module.TARGETS)
    monkeypatch.setattr(compile_module.sys, "platform", "darwin")
    monkeypatch.setattr(compile_module.platform, "machine", lambda: "arm64")
    native, reason = compile_module.native_platform()
    assert not native and "Linux x86_64" in reason and "macOS" in reason
    status = opennve.compiler_status()
    assert status["native"] is False and "hailo" not in status
    with pytest.raises(RuntimeError, match="Linux x86_64"):
        opennve.compile_agent(None, ["x.h5"], None, "hailo8l")


def test_missing_compiler(monkeypatch):
    monkeypatch.delenv("OPENNVE_HAILO_PYTHON", raising=False)
    found = compile_module.find_compiler("hailo", sys.executable)
    assert found["python"] is None and "OPENNVE_HAILO_PYTHON" in found["error"]


@needs_tensorflow
def test_graph_rebuilds_the_float_model(agent_setup, tmp_path):
    import keras

    sys.path.insert(0, str(compile_module.COMPILERS))
    try:
        from _graph import build_model
    finally:
        sys.path.pop(0)
    _, config, _ = agent_setup
    data = compile_module._float_tflite(config, (16, 16, 2), tmp_path)
    inputs = np.random.default_rng(0).random((4, 16, 16, 2)).astype(np.float32)
    reference = opennve.Agent(config.copy(device="cpu", batch_size=None)).predict_batch(inputs)[0]
    graph, weights, notes = compile_module.graph_from_tflite(data)
    assert not notes and graph["input"]["shape"] == [16, 16, 2]
    assert {"conv2d", "conv2d_transpose", "max_pool", "concat", "leaky_relu", "softmax"} <= {
        node["type"] for node in graph["layers"]}
    np.testing.assert_allclose(build_model(graph, weights, keras).predict(inputs, verbose=0), reference, atol=1e-5)
    graph, weights, notes = compile_module.graph_from_tflite(data, strip_activation=True)
    assert graph["left_out"] == "softmax" and "softmax" in notes[0]
    logits = build_model(graph, weights, keras).predict(inputs, verbose=0)
    np.testing.assert_allclose(compile_module._activate(logits, "softmax"), reference, atol=1e-5)


@needs_tensorflow
def test_compile_hailo(fake_compilers, agent_setup):
    folder, config, frame_config = agent_setup
    messages = []
    report = opennve.compile_agent(config, [folder / "train.h5"], frame_config, "hailo8l", samples=40, validation=10,
                                   compiler_python=sys.executable, progress=messages.append)
    output = pathlib.Path(report["output"])
    assert output.name == "unet_hailo8l.hef" and output.read_bytes() == b"HEF:hailo8l"
    assert report["compiler_version"] == "3.31.0" and report["calibration"] == 40 and report["validation"] == 10
    assert report["agreement"] > 0.9
    assert any("optimizing" in message for message in messages)
    assert "Hailo-8L" in opennve.compile_report(report)
    with pytest.raises(RuntimeError, match="5.x"):  # Hailo-10H needs the Dataflow Compiler 5
        opennve.compile_agent(config, [folder / "train.h5"], frame_config, "hailo10h", samples=8, validation=0,
                              compiler_python=sys.executable)


@needs_tensorflow
@pytest.mark.skipif(sys.platform == "win32", reason="the simulated vai_c_tensorflow2 is a script with a shebang")
def test_compile_kria(fake_compilers, agent_setup):
    _, arch = fake_compilers
    folder, config, frame_config = agent_setup
    report = opennve.compile_agent(config, [folder / "train.h5"], frame_config, "kria", samples=40, validation=10,
                                   compiler_python=sys.executable, arch=arch, keep=folder / "work")
    assert pathlib.Path(report["output"]).read_bytes() == b"XMODEL"
    assert report["left_out"] == "softmax" and report["agreement"] > 0.99
    assert report["rebuild_difference"] < 1e-4
    notes = " ".join(report["notes"])
    assert "softmax is left out" in notes and "LeakyReLU with the slope 0.3" in notes
    assert (folder / "work" / "graph.json").exists() and (folder / "work" / "float.tflite").exists()


@needs_tensorflow
def test_compile_command(fake_compilers, agent_setup, capsys):
    from opennve.cli import main

    folder, _, _ = agent_setup
    code = main(["compile", str(folder / "agents.json"), "--target", "hailo8", "--data", str(folder / "train.h5"),
                 "--frames", str(folder / "frames.json"), "--samples", "16", "--validation", "4",
                 "--compiler-python", sys.executable])
    assert code == 0
    assert "\"model\": \"unet_hailo8.hef\"" in capsys.readouterr().out
