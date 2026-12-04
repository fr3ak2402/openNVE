"""Compiled models for accelerators: Hailo (.hef) and the DPU of AMD Kria boards (.xmodel).

Like opennve quantize, the calibration data are the inputs the agent really gets (time windows of
the recordings, the agent's frame configuration and preprocessing). openNVE writes the agent's
float model with a fixed input size and hands it to the vendor's compiler, which quantizes
(8 bit) and compiles it:

    Hailo-8L, Hailo-8          Hailo Dataflow Compiler 3.x (hailo_sdk_client)
    Hailo-10H, Hailo-15H/M/L   Hailo Dataflow Compiler 5.x
    Kria KV260 / KR260 / K26   Vitis AI 3.5 (TensorFlow 2 quantizer and vai_c_tensorflow2),
                               DPUCZDX8G B4096 (arch.json of the KV260)

The compilers exist only for Linux x86_64 and need their own Python (Hailo: 3.8 - 3.12, Vitis AI:
the conda env vitis-ai-tensorflow2 with Python 3.8), so they run as a separate process with that
Python (compiler_python, or the environment variables OPENNVE_HAILO_PYTHON / OPENNVE_VITIS_PYTHON).

    report = opennve.compile_agent(config, ["data/train.h5"], frame_config, "hailo8l")
    print(opennve.compile_report(report))

On the command line: opennve compile agents.json --agent prototyp --target hailo8l --data data/*.h5
--frames frames.json (opennve compile --status shows the compilers that were found).

Hailo gets the float .tflite. Vitis AI 3.5 quantizes only tf.keras 2 functional models, so openNVE
describes the float network as a graph of standard layers (graph_from_tflite: convolutions with the
batch normalization folded in, pooling, concatenation, activations) and the compiler's Python
rebuilds it with its tf.keras (compilers/_graph.py). The final softmax / sigmoid is left out for
the DPU (it runs on the CPU and would split the model); the agent's "prediction" applies it.

Other inputs are run on the quantized emulator of the compiler (Hailo) or the quantized network
(Vitis AI) and compared with the agent's float model, as with opennve quantize.
"""

from __future__ import annotations

import dataclasses
import json
import os
import pathlib
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import typing

import numpy as np

from .agent import Agent
from .config import AgentConfig
from .quantize import DEFAULT_SAMPLES, DEFAULT_STRIDE, DEFAULT_VALIDATION, DEFAULT_WINDOW_MS, collect_prepared, compare_outputs

PathLike = typing.Union[str, os.PathLike]

COMPILERS = pathlib.Path(__file__).parent / "compilers"
VITIS_ARCH = "/opt/vitis_ai/compiler/arch/DPUCZDX8G/KV260/arch.json"
VITIS_PYTHONS = ("/opt/vitis_ai/conda/envs/vitis-ai-tensorflow2/bin/python",)
DPU_LEAKY_RELU = 0.1  # the DPU computes LeakyReLU with 26 / 256; other slopes run on the CPU


@dataclasses.dataclass(frozen=True)
class Target:
    name: str
    kind: str  # "hailo" or "vitis"
    label: str
    suffix: str
    hw_arch: str = ""  # Hailo
    compiler_major: int = 0  # Hailo Dataflow Compiler major version
    boards: str = ""


TARGETS: dict[str, Target] = {target.name: target for target in (
    Target("hailo8l", "hailo", "Hailo-8L", ".hef", "hailo8l", 3, "Raspberry Pi AI Kit, AI HAT+ 13 TOPS"),
    Target("hailo8", "hailo", "Hailo-8", ".hef", "hailo8", 3, "Raspberry Pi AI HAT+ 26 TOPS, M.2 / PCIe"),
    Target("hailo10h", "hailo", "Hailo-10H", ".hef", "hailo10h", 5, "Raspberry Pi AI HAT+ 2, M.2"),
    Target("hailo15h", "hailo", "Hailo-15H", ".hef", "hailo15h", 5, "Hailo-15 vision processors"),
    Target("hailo15m", "hailo", "Hailo-15M", ".hef", "hailo15m", 5, "Hailo-15 vision processors"),
    Target("hailo15l", "hailo", "Hailo-15L", ".hef", "hailo15l", 5, "Hailo-15 vision processors"),
    Target("kria", "vitis", "Kria DPU (DPUCZDX8G B4096)", ".xmodel", boards="KV260, KR260, K26 / K24 SOM"),
)}

ENVIRONMENT = {"hailo": "OPENNVE_HAILO_PYTHON", "vitis": "OPENNVE_VITIS_PYTHON"}
PROBES = {
    "hailo": "import hailo_sdk_client; print(getattr(hailo_sdk_client, '__version__', '?'))",
    "vitis": "from tensorflow_model_optimization.quantization.keras import vitis_quantize; import tensorflow as tf; "
             "print(tf.__version__)",
}
NAMES = {"hailo": "Hailo Dataflow Compiler", "vitis": "Vitis AI (TensorFlow 2)"}


def list_targets() -> list[dict[str, typing.Any]]:
    return [dataclasses.asdict(target) for target in TARGETS.values()]


def native_platform() -> tuple[bool, str]:
    """(True, "") on Linux x86_64, where the compilers exist; else (False, reason)."""
    machine = platform.machine().lower()
    if sys.platform.startswith("linux") and machine in ("x86_64", "amd64"):
        return True, ""
    system = {"darwin": "macOS", "win32": "Windows"}.get(sys.platform, sys.platform)
    return False, (f"the Hailo and Vitis AI compilers exist only for Linux x86_64 (this is {system} {machine}): "
                   "compile on a Linux PC")


def _probe(python: str, kind: str) -> tuple[str | None, str | None]:
    """(version, None) if the compiler imports in that Python, else (None, error)."""
    try:
        process = subprocess.run([python, "-c", PROBES[kind]], capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as error:
        return None, str(error)
    if process.returncode == 0:
        return process.stdout.strip().splitlines()[-1] if process.stdout.strip() else "?", None
    lines = [line for line in (process.stderr or process.stdout).strip().splitlines() if line.strip()]
    return None, lines[-1] if lines else f"exit code {process.returncode}"


def find_compiler(kind: str, python: PathLike | None = None) -> dict[str, typing.Any]:
    """The Python with the compiler of kind ("hailo" or "vitis"): python if given, else the
    environment variable OPENNVE_HAILO_PYTHON / OPENNVE_VITIS_PYTHON, else (Vitis AI) the conda env
    of the Vitis AI installation, else python3 on PATH. Returns {"kind", "name", "python",
    "version", "error", "tried"}."""
    candidates: list[str] = []
    if python:
        candidates.append(os.fspath(python))
    else:
        if os.environ.get(ENVIRONMENT[kind]):
            candidates.append(os.environ[ENVIRONMENT[kind]])
        if kind == "vitis":
            candidates.extend(path for path in VITIS_PYTHONS if os.path.exists(path))
        for name in ("python3", "python"):
            found = shutil.which(name)
            if found and found not in candidates:
                candidates.append(found)
    status: dict[str, typing.Any] = {"kind": kind, "name": NAMES[kind], "python": None, "version": None,
                                     "error": None, "tried": candidates}
    errors = []
    for candidate in candidates:
        version, error = _probe(candidate, kind)
        if version:
            status.update(python=candidate, version=version)
            return status
        errors.append(f"{candidate}: {error}")
    hint = (f"install it in a Python of its own and give that Python with --compiler-python or "
            f"{ENVIRONMENT[kind]}")
    status["error"] = f"{NAMES[kind]} not found ({'; '.join(errors) or 'no Python'}); {hint}"
    return status


def compiler_status(hailo_python: PathLike | None = None, vitis_python: PathLike | None = None) -> dict[str, typing.Any]:
    """Platform and compilers for opennve compile --status and NeuroFlow."""
    native, reason = native_platform()
    status: dict[str, typing.Any] = {"native": native, "reason": reason, "targets": list_targets()}
    if native:
        status["hailo"] = find_compiler("hailo", hailo_python)
        status["vitis"] = find_compiler("vitis", vitis_python)
    return status


# ------------------------------------------------------------------ float model and graph


def _float_tflite(config: AgentConfig, shape: tuple[int, ...], workdir: pathlib.Path) -> bytes:
    """The agent's float model as .tflite with the input 1 x shape (fixed size: the compilers
    need it)."""
    from ._litert import static_model
    from .quantize import _tensorflow

    tf = _tensorflow()
    path = config.model_path
    signature = [tf.TensorSpec([1, *shape], tf.float32)]
    suffix = path.suffix.lower()
    if path.is_dir():
        converter = tf.lite.TFLiteConverter.from_saved_model(os.fspath(path))
    elif suffix in (".keras", ".h5", ".hdf5"):
        from .backends import _load_keras_model

        model = _load_keras_model(os.fspath(path), config.safe_mode)
        saved = workdir / "saved_model"
        model.export(os.fspath(saved), format="tf_saved_model", verbose=False, input_signature=signature)
        converter = tf.lite.TFLiteConverter.from_saved_model(os.fspath(saved))
    elif suffix == ".tflite":
        data = path.read_bytes()
        if _is_quantized(data):
            raise ValueError(f"agent {config.name}: {path.name} is already quantized; compile the float model "
                             "(.keras / .h5 / SavedModel or a float .tflite)")
        return static_model(data, 1, valid_transpose_conv=False)
    else:
        raise ValueError(f"agent {config.name}: {path.name} can not be compiled here; use the Keras model (.keras / "
                         ".h5), a SavedModel or a float .tflite (PyTorch: export it to ONNX and use the vendor's tools)")
    return static_model(converter.convert(), 1, valid_transpose_conv=False)


def _is_quantized(data: bytes) -> bool:
    from ai_edge_litert import schema_py_generated as schema

    model = schema.Model.GetRootAsModel(data, 0)
    subgraph = model.Subgraphs(0)
    quantized = (schema.TensorType.INT8, schema.TensorType.UINT8, schema.TensorType.INT16)
    return any(subgraph.Tensors(i).Type() in quantized for i in range(subgraph.TensorsLength()))


_FUSED = {0: None, 1: "relu", 3: "relu6"}
_PADDING = {0: "same", 1: "valid"}


def graph_from_tflite(data: bytes, strip_activation: bool = False) -> tuple[dict, dict[str, np.ndarray], list[str]]:
    """Describes a float .tflite (one input, fixed shape) as a graph of standard Keras layers for
    compilers/_graph.py: (graph, weights, notes). Convolutions (also depthwise and transposed),
    pooling, concatenation, addition, per-channel scale / offset, padding, activations; resizes to
    the same size are left out. strip_activation: leave out a softmax / sigmoid at the end (noted).
    ValueError for other operations."""
    from ai_edge_litert import schema_py_generated as schema

    ops = schema.BuiltinOperator
    model = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(data, 0))
    subgraph = model.subgraphs[0]
    codes = [max(int(code.builtinCode), int(code.deprecatedBuiltinCode)) for code in model.operatorCodes]
    names = {value: key for key, value in vars(ops).items() if not key.startswith("_")}
    tensors = subgraph.tensors

    def shape(index):
        return [int(size) for size in tensors[index].shape]

    def constant(index):
        if index < 0:
            return None
        buffer = model.buffers[tensors[index].buffer]
        if buffer.data is None or not len(buffer.data):
            return None
        if tensors[index].type != schema.TensorType.FLOAT32:
            raise ValueError(f"tensor {tensors[index].name!r} is not float32: compile the float model")
        return np.frombuffer(bytes(np.asarray(buffer.data, np.uint8)), np.float32).reshape(shape(index)).copy()

    if len(subgraph.inputs) != 1:
        raise ValueError("the model must have exactly one input")
    weights: dict[str, np.ndarray] = {}
    layers: list[dict] = []
    notes: list[str] = []
    alias: dict[int, int] = {}  # tensors that are the same as another one (left out operations)

    def source(index):
        while index in alias:
            index = alias[index]
        return f"t{index}"

    def add(node, operator, values=()):
        node["name"] = f"l{len(layers)}_{node['type']}"
        node["output"] = f"t{operator.outputs[0]}"
        if values:
            node["weights"] = []
            for position, value in enumerate(values):
                key = f"{node['name']}_{position}"
                weights[key] = np.asarray(value, np.float32)
                node["weights"].append(key)
        layers.append(node)

    def fused(options):
        code = int(getattr(options, "fusedActivationFunction", 0) or 0)
        if code not in _FUSED:
            raise ValueError(f"fused activation {code} is not supported")
        return _FUSED[code]

    input_index = int(subgraph.inputs[0])
    input_shape = shape(input_index)
    if len(input_shape) != 4:
        raise ValueError(f"the input must be batch x height x width x channels, not {input_shape}")
    for operator in subgraph.operators:
        code = codes[operator.opcodeIndex]
        options = operator.builtinOptions
        inputs = [int(index) for index in operator.inputs]
        if code in (ops.CONV_2D, ops.DEPTHWISE_CONV_2D):
            kernel = constant(inputs[1])
            bias = constant(inputs[2]) if len(inputs) > 2 else None
            node = {"type": "conv2d" if code == ops.CONV_2D else "depthwise_conv2d", "inputs": [source(inputs[0])],
                    "strides": [int(options.strideH), int(options.strideW)], "padding": _PADDING[int(options.padding)],
                    "dilation": [int(options.dilationHFactor or 1), int(options.dilationWFactor or 1)],
                    "use_bias": bias is not None, "activation": fused(options)}
            if code == ops.CONV_2D:  # (out, kh, kw, in) -> (kh, kw, in, out)
                node.update(filters=int(kernel.shape[0]), kernel=[int(kernel.shape[1]), int(kernel.shape[2])])
                kernel = kernel.transpose(1, 2, 3, 0)
            else:  # (1, kh, kw, in * multiplier) -> (kh, kw, in, multiplier)
                channels = shape(inputs[0])[3]
                multiplier = int(options.depthMultiplier or kernel.shape[3] // channels)
                node.update(kernel=[int(kernel.shape[1]), int(kernel.shape[2])], depth_multiplier=multiplier)
                kernel = kernel.reshape(kernel.shape[1], kernel.shape[2], channels, multiplier)
            add(node, operator, [kernel] + ([bias] if bias is not None else []))
        elif code == ops.TRANSPOSE_CONV:
            kernel = constant(inputs[1])  # (out, kh, kw, in) -> (kh, kw, out, in)
            bias = constant(inputs[3]) if len(inputs) > 3 else None
            strides = [int(options.strideH), int(options.strideW)]
            padding = _PADDING[int(options.padding)]
            size_in, size_out = shape(inputs[2])[1:3], shape(operator.outputs[0])[1:3]
            if padding == "same":
                expected = [size * stride for size, stride in zip(size_in, strides)]
            else:
                expected = [(size - 1) * stride + k for size, stride, k in zip(size_in, strides, kernel.shape[1:3])]
            if expected != size_out:
                raise ValueError(f"transposed convolution {size_in} -> {size_out} (padding {padding}) has no Keras "
                                 "equivalent")
            node = {"type": "conv2d_transpose", "inputs": [source(inputs[2])], "filters": int(kernel.shape[0]),
                    "kernel": [int(kernel.shape[1]), int(kernel.shape[2])], "strides": strides, "padding": padding,
                    "use_bias": bias is not None, "activation": fused(options) if options is not None else None}
            add(node, operator, [kernel.transpose(1, 2, 0, 3)] + ([bias] if bias is not None else []))
        elif code in (ops.MAX_POOL_2D, ops.AVERAGE_POOL_2D):
            node = {"type": "max_pool" if code == ops.MAX_POOL_2D else "avg_pool", "inputs": [source(inputs[0])],
                    "pool": [int(options.filterHeight), int(options.filterWidth)],
                    "strides": [int(options.strideH), int(options.strideW)], "padding": _PADDING[int(options.padding)],
                    "activation": fused(options)}
            add(node, operator)
        elif code == ops.CONCATENATION:
            axis = int(options.axis)
            add({"type": "concat", "inputs": [source(index) for index in inputs],
                 "axis": axis if axis < 0 else axis - 4, "activation": fused(options)}, operator)
        elif code in (ops.ADD, ops.SUB, ops.MUL):
            values = [constant(index) for index in inputs]
            if values[0] is None and values[1] is None and code == ops.ADD:
                add({"type": "add", "inputs": [source(index) for index in inputs], "activation": fused(options)},
                    operator)
                continue
            if values[0] is not None or values[1] is None:
                raise ValueError(f"{names[code]} of two tensors is not supported")
            channels = shape(operator.outputs[0])[3]
            value = np.broadcast_to(values[1].reshape(-1), (channels,)) if values[1].size in (1, channels) else None
            if value is None:
                raise ValueError(f"{names[code]} with a constant of shape {list(values[1].shape)} is not supported")
            scale = value if code == ops.MUL else np.ones(channels, np.float32)
            offset = np.zeros(channels, np.float32) if code == ops.MUL else (value if code == ops.ADD else -value)
            add({"type": "affine", "inputs": [source(inputs[0])], "activation": fused(options)}, operator,
                [scale.reshape(1, 1, channels, 1), offset])
        elif code == ops.LEAKY_RELU:
            add({"type": "leaky_relu", "inputs": [source(inputs[0])], "alpha": float(options.alpha)}, operator)
        elif code in (ops.RELU, ops.RELU6, ops.LOGISTIC, ops.TANH, ops.SOFTMAX):
            kind = {ops.RELU: "relu", ops.RELU6: "relu6", ops.LOGISTIC: "sigmoid", ops.TANH: "tanh",
                    ops.SOFTMAX: "softmax"}[code]
            if kind == "softmax" and options is not None and abs(float(options.beta) - 1.0) > 1e-6:
                raise ValueError("softmax with beta != 1 is not supported")
            add({"type": kind, "inputs": [source(inputs[0])]}, operator)
        elif code in (ops.RESIZE_BILINEAR, ops.RESIZE_NEAREST_NEIGHBOR):
            size_in, size_out = shape(inputs[0])[1:3], shape(operator.outputs[0])[1:3]
            if size_in == size_out:
                alias[int(operator.outputs[0])] = inputs[0]
                continue
            if all(out % size == 0 for out, size in zip(size_out, size_in)) and code == ops.RESIZE_NEAREST_NEIGHBOR:
                add({"type": "upsample", "inputs": [source(inputs[0])],
                     "size": [out // size for out, size in zip(size_out, size_in)]}, operator)
                continue
            raise ValueError(f"{names[code]} {size_in} -> {size_out} is not supported")
        elif code in (ops.PAD, ops.PADV2):
            paddings = constant(inputs[1]) if inputs[1] >= 0 else None
            if paddings is None:
                buffer = model.buffers[tensors[inputs[1]].buffer]
                paddings = np.frombuffer(bytes(np.asarray(buffer.data, np.uint8)), np.int32).reshape(4, 2) \
                    if buffer.data is not None and len(buffer.data) else None
            if paddings is None or paddings[0].any() or paddings[3].any():
                raise ValueError("padding of the batch or channel dimension is not supported")
            add({"type": "pad", "inputs": [source(inputs[0])], "padding": paddings[1:3].astype(int).tolist()}, operator)
        elif code in (ops.RESHAPE, ops.SQUEEZE) and shape(inputs[0]) == shape(operator.outputs[0]):
            alias[int(operator.outputs[0])] = inputs[0]
        else:
            raise ValueError(f"operation {names.get(code, code)} is not supported for this compiler")
    outputs = [source(int(index)) for index in subgraph.outputs]
    left_out = None
    if strip_activation and len(outputs) == 1 and layers and layers[-1]["output"] == outputs[0] \
            and layers[-1]["type"] in ("softmax", "sigmoid"):
        removed = layers.pop()
        outputs = removed["inputs"]
        left_out = removed["type"]
        notes.append(f"the final {removed['type']} is left out (it would run on the CPU): the agent's \"prediction\" "
                     f"applies it (\"activation\": \"{removed['type']}\")")
    graph = {"name": "model", "input": {"name": f"t{input_index}", "shape": input_shape[1:]}, "layers": layers,
             "outputs": outputs, "left_out": left_out}
    return graph, weights, notes


def _activate(values: np.ndarray, kind: str | None) -> np.ndarray:
    if kind == "softmax":
        shifted = np.exp(values - values.max(axis=-1, keepdims=True))
        return shifted / shifted.sum(axis=-1, keepdims=True)
    if kind == "sigmoid":
        return 1.0 / (1.0 + np.exp(-values))
    return values


# ------------------------------------------------------------------ compiling


def _run(python: str, script: str, job: dict, workdir: pathlib.Path, say) -> dict:
    job_path = workdir / "job.json"
    job_path.write_text(json.dumps(job))
    environment = dict(os.environ, PYTHONUNBUFFERED="1", TF_CPP_MIN_LOG_LEVEL=os.environ.get("TF_CPP_MIN_LOG_LEVEL", "2"))
    process = subprocess.Popen([python, os.fspath(COMPILERS / script), os.fspath(job_path)], stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, env=environment, cwd=os.fspath(workdir))
    tail: list[str] = []
    assert process.stdout is not None
    for line in process.stdout:
        line = line.rstrip()
        if not line:
            continue
        say(line)
        tail = (tail + [line])[-15:]
    code = process.wait()
    if code != 0 or not os.path.exists(job["result"]):
        errors = [line for line in tail if line.startswith("error:")]
        raise RuntimeError(errors[-1][7:] if errors else f"the compiler stopped (exit code {code}):\n" + "\n".join(tail))
    return json.loads(pathlib.Path(job["result"]).read_text())


def compile_agent(
    config: AgentConfig,
    recordings: typing.Sequence[PathLike],
    frame_config,
    target: str,
    output: PathLike | None = None,
    *,
    compiler_python: PathLike | None = None,
    samples: int = DEFAULT_SAMPLES,
    validation: int = DEFAULT_VALIDATION,
    window_ms: float = DEFAULT_WINDOW_MS,
    stride: int = DEFAULT_STRIDE,
    max_windows: int | None = None,
    seed: int = 0,
    sampling: str = "auto",
    width: int | None = None,
    height: int | None = None,
    optimization_level: int | None = None,
    compression_level: int | None = None,
    arch: PathLike | None = None,
    keep: PathLike | None = None,
    progress: typing.Callable[[str], None] | None = None,
) -> dict[str, typing.Any]:
    """Compiles the agent's float model for target (see TARGETS: hailo8l, hailo8, hailo10h,
    hailo15h / m / l, kria) and writes it (default: <model>_<target>.hef / .xmodel next to the
    model). recordings / frame_config: as for quantize_agent; samples inputs calibrate the
    quantization, validation other inputs compare the quantized model with the float one.

    compiler_python: the Python with the compiler (default: see find_compiler). Hailo:
    optimization_level (0..4) and compression_level (0..5) of the Dataflow Compiler (default: its
    own). Kria: arch, the arch.json of the DPU (default: the KV260's, DPUCZDX8G B4096). keep: folder
    for the intermediate files (float .tflite, graph, calibration inputs, quantized model).

    Returns a report: target, output, compiler and version, inputs, calibration / validation
    counts, agreement and classes (as quantize_agent), notes, seconds; Kria also dpu_subgraphs (the
    plugin vitis runs models with exactly one)."""
    say = progress or (lambda message: None)
    started = time.perf_counter()
    if target not in TARGETS:
        raise ValueError(f"unknown target {target!r}: {', '.join(TARGETS)}")
    spec = TARGETS[target]
    native, reason = native_platform()
    if not native:
        raise RuntimeError(reason)
    if not recordings:
        raise ValueError("compiling needs recordings with typical data (the training data) for the calibration")
    compiler = find_compiler(spec.kind, compiler_python)
    if compiler["error"]:
        raise RuntimeError(compiler["error"])
    if spec.kind == "hailo":
        try:
            major = int(str(compiler["version"]).split(".")[0])
        except ValueError:
            major = None
        if major is not None and major != spec.compiler_major:
            raise RuntimeError(f"{spec.label} needs the Hailo Dataflow Compiler {spec.compiler_major}.x, "
                               f"{compiler['python']} has {compiler['version']}")
    arch_path = os.fspath(arch) if arch else VITIS_ARCH
    source = config.model_path
    output_path = pathlib.Path(output) if output else source.with_name(f"{source.stem}_{target}{spec.suffix}")
    if output_path.suffix.lower() != spec.suffix:
        raise ValueError(f"the compiled model for {spec.label} is a {spec.suffix} file")
    say(f"{spec.label}: {NAMES[spec.kind]} {compiler['version']} ({compiler['python']})")

    float_agent = Agent(config.copy(device="cpu", fallback=True, delegate=None, batch_size=None))
    if float_agent.layout == "nchw":
        raise ValueError(f"agent {config.name}: channels-first models (PyTorch) can not be compiled here")
    target_classes = list(config.prediction.target_classes or ())
    say(f"reading inputs from {len(recordings)} recording(s)")
    inputs, stats = collect_prepared(float_agent, recordings, frame_config, samples + validation, window_ms=window_ms,
                                     stride=stride, seed=seed, max_windows=max_windows, progress=say,
                                     sampling=sampling, width=width, height=height)
    if not len(inputs):
        raise ValueError("the recordings gave no inputs (no events in the windows, or tiles below min_events)")
    say(f"{len(inputs)} inputs from {stats['windows']} windows ({stats['candidates']} candidates)")
    if len(inputs) > validation:
        calibration, held_back = inputs[: len(inputs) - validation], inputs[len(inputs) - validation:]
    else:
        calibration, held_back = inputs, inputs[:0]
    shape = tuple(int(size) for size in calibration.shape[1:])

    notes: list[str] = []
    stripped = None
    temp = tempfile.TemporaryDirectory() if keep is None else None
    workdir = pathlib.Path(temp.name if temp else keep).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    try:
        say(f"writing the float model with the input {' x '.join(map(str, shape))}")
        data = _float_tflite(config, shape, workdir)
        (workdir / "float.tflite").write_bytes(data)
        np.save(workdir / "calibration.npy", calibration.astype(np.float32))
        if len(held_back):
            np.save(workdir / "validation.npy", held_back.astype(np.float32))
        output_path.parent.mkdir(parents=True, exist_ok=True)
        job: dict[str, typing.Any] = {
            "name": "".join(char if char.isalnum() else "_" for char in source.stem) or "model",
            "calibration": os.fspath(workdir / "calibration.npy"),
            "validation": os.fspath(workdir / "validation.npy") if len(held_back) else None,
            "output": os.fspath(output_path.resolve()),
            "result": os.fspath(workdir / "result.json"),
        }
        if spec.kind == "hailo":
            job.update(model=os.fspath(workdir / "float.tflite"), hw_arch=spec.hw_arch,
                       optimization_level=optimization_level, compression_level=compression_level,
                       har=os.fspath(workdir / f"{job['name']}.har") if keep else None)
            result = _run(compiler["python"], "_hailo_compile.py", job, workdir, say)
        else:
            graph, weights, graph_notes = graph_from_tflite(data, strip_activation=True)
            notes.extend(graph_notes)
            stripped = graph.get("left_out")
            slopes = sorted({node["alpha"] for node in graph["layers"] if node["type"] == "leaky_relu"
                             and abs(node["alpha"] - DPU_LEAKY_RELU) > 1e-6})
            if slopes:
                notes.append(f"LeakyReLU with the slope {', '.join(f'{s:g}' for s in slopes)}: the DPU runs LeakyReLU "
                             f"only with {DPU_LEAKY_RELU:g}, so these layers run on the CPU and split the model "
                             "(train the network with LeakyReLU 0.1 for the DPU)")
            (workdir / "graph.json").write_text(json.dumps(graph, indent=1))
            np.savez(workdir / "weights.npz", **weights)
            job.update(graph=os.fspath(workdir / "graph.json"), weights=os.fspath(workdir / "weights.npz"),
                       arch=arch_path, workdir=os.fspath(workdir / "vitis"))
            result = _run(compiler["python"], "_vitis_compile.py", job, workdir, say)
        notes.extend(result.get("notes") or [])

        report: dict[str, typing.Any] = {
            "agent": config.name,
            "model": os.fspath(source),
            "target": target,
            "target_label": spec.label,
            "output": os.fspath(output_path),
            "compiler": result.get("compiler") or NAMES[spec.kind],
            "compiler_version": result.get("version") or compiler["version"],
            "compiler_python": compiler["python"],
            "arch": arch_path if spec.kind == "vitis" else None,
            "model_bytes": _size(source),
            "output_bytes": output_path.stat().st_size if output_path.exists() else None,
            "input_shape": list(shape),
            "recordings": stats["files"],
            "windows": stats["windows"],
            "candidates": stats["candidates"],
            "calibration": len(calibration),
            "validation": len(held_back),
            "agreement": None,
            "max_abs_difference": None,
            "classes": {},
            "dpu_subgraphs": result.get("dpu_subgraphs"),
            "cpu_subgraphs": result.get("cpu_subgraphs"),
            "left_out": stripped,
            "notes": notes,
        }
        if report["dpu_subgraphs"] is not None and report["dpu_subgraphs"] != 1:
            notes.append(f"the model has {report['dpu_subgraphs']} DPU subgraphs: openNVE-vitis runs models with "
                         "exactly one (layers the DPU does not support split the model)")
        if len(held_back) and result.get("outputs"):
            say(f"comparing the quantized model with the original on {len(held_back)} other inputs")
            reference = float_agent.predict_batch(held_back.astype(np.float32))
            with np.load(result["outputs"]) as archive:
                quantized = [_activate(archive[key], stripped) for key in archive.files]
            report.update(compare_outputs(reference, quantized, float_agent.layout, target_classes))
            if result.get("float_outputs"):
                with np.load(result["float_outputs"]) as archive:
                    rebuilt = _activate(archive[archive.files[0]], stripped)
                difference = float(np.abs(rebuilt - np.asarray(reference[0], np.float32)).max())
                report["rebuild_difference"] = difference
                if difference > 1e-3 * max(1.0, float(np.abs(reference[0]).max())):
                    notes.append(f"the network rebuilt for Vitis AI differs from the original (up to {difference:.3g})")
    finally:
        float_agent.close()
        if temp is not None:
            temp.cleanup()
    report["seconds"] = round(time.perf_counter() - started, 1)
    return report


def _size(path: pathlib.Path) -> int:
    if path.is_dir():
        return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())
    return path.stat().st_size


def compile_report(report: dict[str, typing.Any]) -> str:
    """Text for the command line."""
    lines = [
        f"agent {report['agent']}: {report['target_label']} model {report['output']}",
        f"  compiler:     {report['compiler']} {report['compiler_version'] or ''}".rstrip(),
        f"  input:        {' x '.join(map(str, report['input_shape']))}",
        f"  inputs:       {report['calibration']} calibration, {report['validation']} comparison "
        f"({report['windows']} windows of {report['recordings']} recording(s))",
    ]
    if report.get("output_bytes"):
        lines.append(f"  size:         {report['model_bytes'] / 1e6:.2f} MB -> {report['output_bytes'] / 1e6:.2f} MB")
    if report.get("dpu_subgraphs") is not None:
        lines.append(f"  subgraphs:    {report['dpu_subgraphs']} DPU, {report.get('cpu_subgraphs') or 0} CPU")
    if report.get("agreement") is not None:
        lines.append(f"  agreement:    {report['agreement'] * 100:.2f} % of the classes equal to the float model")
    for target, values in (report.get("classes") or {}).items():
        iou = "–" if values["iou"] is None else f"{values['iou'] * 100:.1f} %"
        recall = "–" if values["recall"] is None else f"{values['recall'] * 100:.1f} %"
        lines.append(f"  class {target}:      IoU {iou}, found {recall} of {values['pixels']} pixels")
    for note in report.get("notes") or []:
        lines.append(f"  note: {note}")
    lines.append(f"  time:         {report['seconds']:.1f} s")
    return "\n".join(lines)
