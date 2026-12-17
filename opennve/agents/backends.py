"""Model runtimes: TensorFlow Lite (LiteRT), TensorFlow / Keras, PyTorch, Python model objects
(more come with plugins, see opennve.plugins)."""

from __future__ import annotations

import dataclasses
import os
import pathlib
import typing

import numpy as np

from .config import AgentConfig, PathLike
from .registry import _BACKENDS, register_backend



@dataclasses.dataclass
class ModelInput:
    """Input of a model: shape (None = any size) and dtype."""

    shape: tuple[typing.Optional[int], ...]
    dtype: np.dtype
    name: str = ""


class Backend:
    """Runs a model on a batch: predict(batch) -> list of output arrays (first dimension = batch).

    device: where the model runs ("cpu", "gpu", "npu", "gpu+cpu" / "npu+cpu" if some operations
    run on the CPU, "delegate"); layout: "nhwc" or "nchw" (PyTorch), used for the agent's layout
    "auto"; device_note: why another device than the requested one is used.
    """

    input: ModelInput
    device: str = "cpu"
    layout: str = "nhwc"  # input layout the model expects if the agent's layout is "auto"
    device_note: typing.Optional[str] = None
    chunks_itself = False  # True: predict takes batches of any size (in chunks of the compiled size)

    def predict(self, batch: np.ndarray) -> list[np.ndarray]:  # pragma: no cover - interface
        raise NotImplementedError

    def close(self):
        pass


def remainder_size(batch_size: int) -> typing.Optional[int]:
    """Batch size of the second model for the last, incomplete chunk of a batch (None: no second
    model): a quarter of the batch size, from batch size 16 on."""
    return max(4, batch_size // 4) if batch_size >= 16 else None


def plan_chunks(count: int, size: int, small: typing.Optional[int] = None) -> list[tuple[int, int, bool]]:
    """How a batch of count inputs runs on a model for size inputs per call (and an optional
    second model for small inputs): [(start, inputs, small)]. Full chunks of size; the rest on the
    small model if that needs fewer padded inputs than one chunk of size, else one padded chunk."""
    chunks = [(start, size, False) for start in range(0, count - count % size, size)]
    rest = count % size
    if rest:
        start = count - rest
        if small and -(-rest // small) * small < size:
            chunks += [(position, min(small, count - position), True) for position in range(start, count, small)]
        else:
            chunks.append((start, rest, False))
    return chunks


def run_in_chunks(batch: np.ndarray, size: int, run, small: typing.Optional[int] = None, run_small=None,
                  pads: typing.Optional[dict] = None) -> list[np.ndarray]:
    """Runs batch on fixed-size models in chunks (plan_chunks): run(chunk of size) and
    run_small(chunk of small) return the outputs; incomplete chunks are padded with zeros (one
    buffer per size, kept in pads). The outputs are written into one array each, without
    concatenating."""
    count = len(batch)
    outputs: typing.Optional[list[np.ndarray]] = None
    pads = {} if pads is None else pads
    for start, inputs, use_small in plan_chunks(count, size, small if run_small is not None else None):
        length = small if use_small else size
        chunk = batch[start : start + inputs]
        if inputs < length:
            pad = pads.get((length, chunk.dtype.str, chunk.shape[1:]))
            if pad is None:
                pad = pads[(length, chunk.dtype.str, chunk.shape[1:])] = np.zeros((length,) + chunk.shape[1:], chunk.dtype)
            pad[:inputs] = chunk
            pad[inputs:] = 0
            chunk = pad
        results = (run_small if use_small else run)(chunk)
        if outputs is None:
            outputs = [np.empty((count,) + result.shape[1:], result.dtype) for result in results]
        for output, result in zip(outputs, results):
            output[start : start + inputs] = result[:inputs]
    return outputs or []


def _tflite_interpreter_class():
    errors = []
    try:
        from ai_edge_litert.interpreter import Interpreter

        return Interpreter
    except ImportError as error:
        errors.append(str(error))
    try:
        from tflite_runtime.interpreter import Interpreter  # type: ignore

        return Interpreter
    except ImportError as error:
        errors.append(str(error))
    try:
        import tensorflow as tf  # type: ignore

        return tf.lite.Interpreter
    except ImportError as error:
        errors.append(str(error))
    raise ImportError(
        "TensorFlow Lite models need LiteRT: pip install ai-edge-litert "
        "(installed with openNVE where wheels exist), or TensorFlow: pip install \"opennve[tensorflow]\""
    )


def _load_delegate(delegate):
    """Loads a TensorFlow Lite delegate library ({"library": ..., "options": {...}} or a path)."""
    library = delegate["library"] if isinstance(delegate, dict) else delegate
    options = {str(key): str(value) for key, value in (delegate.get("options") or {}).items()} if isinstance(delegate, dict) else {}
    try:
        from ai_edge_litert.interpreter import load_delegate
    except ImportError:
        try:
            from tflite_runtime.interpreter import load_delegate  # type: ignore
        except ImportError:
            load_delegate = _import_tensorflow().lite.experimental.load_delegate
    try:
        return load_delegate(library, options)
    except (ValueError, OSError, RuntimeError) as error:
        raise RuntimeError(f"cannot load the TensorFlow Lite delegate {library!r}: {error}") from error


class TFLiteBackend(Backend):
    """TensorFlow Lite model (.tflite), run with LiteRT, tflite_runtime or tf.lite.

    Quantized models (int8 / uint8 inputs and outputs) are quantized and dequantized automatically.
    Models with a fixed batch size are called several times, models with a dynamic batch
    dimension are resized to the batch.

    static_batch: models with a dynamic batch dimension (from Keras) are made static for this
    batch size in memory (opennve.agents.static_model) and called in chunks of it. XNNPACK then
    runs all operations itself, also the up-sampling of a U-Net (Conv2DTranspose), which it
    otherwise leaves to the slower reference kernels: about 25 % faster. None keeps the dynamic
    model (resized to every batch).
    """

    def __init__(self, path: PathLike, threads: typing.Union[int, str, None] = None, delegate=None,
                 static_batch: typing.Optional[int] = None):
        from ..system import is_auto, standalone_interpreter_threads

        Interpreter = _tflite_interpreter_class()
        self.threads = standalone_interpreter_threads() if is_auto(threads) else int(threads)
        kwargs = {"model_path": os.fspath(path), "num_threads": self.threads}
        if delegate is not None:
            kwargs["experimental_delegates"] = [_load_delegate(delegate)]
            self.device = "delegate"
        self.interpreter = Interpreter(**kwargs)
        self.interpreter.allocate_tensors()
        details = self.interpreter.get_input_details()
        if len(details) != 1:
            raise ValueError(f"{path}: only models with one input are supported, this one has {len(details)}")
        self._input = details[0]
        signature = self._input.get("shape_signature", self._input["shape"])
        self._dynamic_batch = len(signature) > 0 and int(signature[0]) == -1
        self.input = ModelInput(
            shape=tuple(None if int(size) == -1 else int(size) for size in signature),
            dtype=np.dtype(self._input["dtype"]),
            name=self._input.get("name", ""),
        )
        self._batch = int(self._input["shape"][0]) if len(self._input["shape"]) else 1
        self.static = False
        if static_batch and self._dynamic_batch and delegate is None:
            self._make_static(path, Interpreter, int(static_batch))

    def _make_static(self, path, Interpreter, batch_size: int):
        try:
            from ._litert import static_model

            with open(os.fspath(path), "rb") as file:
                data = static_model(file.read(), batch_size, valid_transpose_conv=False)
            interpreter = Interpreter(model_content=data, num_threads=self.threads)
            interpreter.allocate_tensors()
        except Exception:  # no LiteRT schema (tflite_runtime, tf.lite) or an unusual model: stay dynamic
            return
        self.interpreter = interpreter
        self._input = interpreter.get_input_details()[0]
        self._dynamic_batch = False
        self._batch = batch_size
        self.batch_size = batch_size
        self.static = True
        self.chunks_itself = True
        self._pads: dict = {}
        self._small = None  # (batch size, interpreter) for the last, incomplete chunk of a batch
        small = remainder_size(batch_size)
        if small:
            try:
                with open(os.fspath(path), "rb") as file:
                    data = static_model(file.read(), small, valid_transpose_conv=False)
                interpreter = Interpreter(model_content=data, num_threads=self.threads)
                interpreter.allocate_tensors()
                self._small = (small, interpreter)
            except Exception:
                self._small = None

    def _resize(self, batch_size: int):
        if self._batch != batch_size:
            shape = list(self._input["shape"])
            shape[0] = batch_size
            self.interpreter.resize_tensor_input(self._input["index"], shape)
            self.interpreter.allocate_tensors()
            self._input = self.interpreter.get_input_details()[0]
            self._batch = batch_size

    def _run(self, batch: np.ndarray, interpreter=None) -> list[np.ndarray]:
        interpreter = interpreter or self.interpreter
        dtype = np.dtype(self._input["dtype"])
        scale, zero_point = self._input.get("quantization", (0.0, 0))
        if np.issubdtype(dtype, np.integer) and scale:
            info = np.iinfo(dtype)
            batch = np.clip(np.round(batch / scale + zero_point), info.min, info.max)
        interpreter.set_tensor(interpreter.get_input_details()[0]["index"] if interpreter is not self.interpreter
                               else self._input["index"], np.ascontiguousarray(batch, dtype=dtype))
        interpreter.invoke()
        outputs = []
        for detail in sorted(interpreter.get_output_details(), key=lambda item: item["index"]):
            output = interpreter.get_tensor(detail["index"])
            scale, zero_point = detail.get("quantization", (0.0, 0))
            if np.issubdtype(output.dtype, np.integer) and scale:
                output = (output.astype(np.float32) - zero_point) * scale
            outputs.append(np.array(output))
        return outputs

    def predict(self, batch: np.ndarray) -> list[np.ndarray]:
        count = len(batch)
        if count == 0:
            return []
        if self._dynamic_batch:
            self._resize(count)
            return self._run(batch)
        # fixed batch size (often 1): run in chunks, the last one padded or on the small model
        small = getattr(self, "_small", None)
        if not hasattr(self, "_pads"):
            self._pads = {}
        return run_in_chunks(batch, self._batch, self._run, small[0] if small else None,
                             (lambda chunk: self._run(chunk, small[1])) if small else None, self._pads)

    def close(self):
        self.interpreter = None
        self._small = None


def _import_tensorflow():
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    try:
        import tensorflow as tf  # type: ignore
    except ImportError as error:
        raise ImportError(
            "TensorFlow models need TensorFlow: pip install \"opennve[tensorflow]\" "
            "(installs tf-nightly, see the openNVE documentation), "
            "or convert the model to TensorFlow Lite (.tflite) and use LiteRT"
        ) from error
    return tf


def _load_keras_model(path: str, safe_mode: bool = True):
    """Loads a Keras model with the registered custom objects (UNet layers, register_custom_objects)."""
    _import_tensorflow()
    from ..networks import load_keras_model

    return load_keras_model(path, safe_mode=safe_mode)


class TensorFlowBackend(Backend):
    """TensorFlow model: Keras files (.keras, .h5) run with model.predict (or model(x) with
    call="call"), SavedModel directories run with their serving signature."""

    def __init__(
        self, path: PathLike, call: str = "predict", signature: str = "serving_default", safe_mode: bool = True,
        device: typing.Optional[str] = None, fallback: bool = True,
    ):
        path = pathlib.Path(path)
        self.call = call
        self._device_name = None
        if device is not None:
            tf = _import_tensorflow()
            gpus = tf.config.list_physical_devices("GPU")
            wanted = "gpu" if device == "auto" and gpus else ("cpu" if device == "auto" else device)
            if wanted == "npu":
                reason = "TensorFlow models cannot run on an NPU (convert the model to .tflite)"
                if not fallback:
                    raise RuntimeError(reason)
                wanted, self.device_note = "cpu", reason
            if wanted == "gpu" and not gpus:
                reason = "TensorFlow finds no GPU (CUDA on Linux, tensorflow-metal on macOS)"
                if not fallback:
                    raise RuntimeError(reason)
                wanted, self.device_note = "cpu", reason
            self.device = wanted
            self._device_name = "/GPU:0" if wanted == "gpu" else "/CPU:0"
        else:
            tf = None
            self.device = "gpu" if _tensorflow_has_gpu() else "cpu"
        self.model = None
        self._function = None
        if path.is_dir():
            tf = _import_tensorflow()
            loaded = tf.saved_model.load(os.fspath(path))
            if signature not in loaded.signatures:
                names = ", ".join(loaded.signatures) or "none"
                raise ValueError(f"{path}: no signature {signature!r} (available: {names})")
            self._loaded = loaded  # keeps the variables alive
            self._function = loaded.signatures[signature]
            args, kwargs = self._function.structured_input_signature
            specs = list(kwargs.items())
            if len(specs) != 1:
                raise ValueError(f"{path}: only signatures with one input are supported")
            self._input_name, spec = specs[0]
            self._output_names = sorted(self._function.structured_outputs)
            self.input = ModelInput(
                shape=tuple(spec.shape.as_list()), dtype=np.dtype(spec.dtype.as_numpy_dtype), name=self._input_name
            )
            self._tf = tf
        else:
            self.model = _load_keras_model(os.fspath(path), safe_mode)
            inputs = self.model.inputs
            if len(inputs) != 1:
                raise ValueError(f"{path}: only models with one input are supported")
            dtype = getattr(inputs[0], "dtype", "float32")
            dtype = getattr(dtype, "as_numpy_dtype", dtype)
            self.input = ModelInput(shape=tuple(inputs[0].shape), dtype=np.dtype(dtype), name=getattr(inputs[0], "name", ""))

    def predict(self, batch: np.ndarray) -> list[np.ndarray]:
        if self._device_name is None:
            return self._predict(batch)
        with _import_tensorflow().device(self._device_name):
            return self._predict(batch)

    def _predict(self, batch: np.ndarray) -> list[np.ndarray]:
        if len(batch) == 0:
            return []
        batch = np.ascontiguousarray(batch, dtype=self.input.dtype)
        if self._function is not None:
            outputs = self._function(**{self._input_name: self._tf.constant(batch)})
            return [np.asarray(outputs[name]) for name in self._output_names]
        if self.call == "call":
            outputs = self.model(batch, training=False)
        else:
            outputs = self.model.predict(batch, verbose=0, batch_size=len(batch))
        if isinstance(outputs, dict):
            return [np.asarray(outputs[name]) for name in sorted(outputs)]
        if isinstance(outputs, (list, tuple)):
            return [np.asarray(output) for output in outputs]
        return [np.asarray(outputs)]

    def close(self):
        self.model = None
        self._function = None


class ModelBackend(Backend):
    """Any Python object with predict(batch), for instance a Keras model created in code."""

    def __init__(self, model: typing.Any, input_shape: typing.Optional[tuple] = None, dtype: typing.Any = np.float32):
        if not hasattr(model, "predict") and not callable(model):
            raise TypeError("the model must have a predict(batch) method or be callable")
        self.model = model
        if input_shape is None:
            input_shape = getattr(model, "input_shape", None)
            if isinstance(input_shape, list):
                input_shape = input_shape[0] if len(input_shape) == 1 else None
        self.input = ModelInput(shape=tuple(input_shape) if input_shape else (None, None, None, None), dtype=np.dtype(dtype))

    def predict(self, batch: np.ndarray) -> list[np.ndarray]:
        if len(batch) == 0:
            return []
        batch = np.ascontiguousarray(batch, dtype=self.input.dtype)
        if hasattr(self.model, "predict"):
            try:
                outputs = self.model.predict(batch, verbose=0)
            except TypeError:
                outputs = self.model.predict(batch)
        else:
            outputs = self.model(batch)
        if isinstance(outputs, dict):
            return [np.asarray(outputs[name]) for name in sorted(outputs)]
        if isinstance(outputs, (list, tuple)):
            return [np.asarray(output) for output in outputs]
        return [np.asarray(outputs)]


def _tensorflow_has_gpu() -> bool:
    try:
        return bool(_import_tensorflow().config.list_physical_devices("GPU"))
    except Exception:
        return False


def _accelerator_present(kind: str) -> bool:
    """Is there a GPU / NPU that LiteRT can use? (for "device": "auto")"""
    import platform
    import sys

    from ..system import accelerators
    from ._litert import litert_accelerators

    if kind == "npu":  # an NPU and the runtime of its vendor (Apple: Core AI, see _coreai)
        return any(device["type"] == "npu" for device in accelerators()) and any(
            npu["sdk_installed"] for npu in litert_accelerators()["npu"]
        )
    if sys.platform == "darwin" and platform.machine() == "arm64":
        return True  # Metal
    return any(device["type"] == "gpu" for device in accelerators())


# inputs per call of CPU agents with a dynamic batch dimension (static model, see TFLiteBackend)
CPU_STATIC_BATCH = 8


def create_tflite_backend(config: AgentConfig) -> Backend:
    """TensorFlow Lite backend for the device of the configuration (see AgentConfig.device)."""
    import sys

    from ..system import is_auto, standalone_interpreter_threads
    from ._litert import AcceleratorUnavailable, CompiledModelBackend

    path = config.model_path
    if config.delegate is not None:
        return TFLiteBackend(path, config.threads, config.delegate)
    device = config.device or "cpu"
    if isinstance(device, list):  # the first device of the list that works
        candidates = device[: device.index("cpu")] if "cpu" in device else list(device)
        device = "list"
        if not candidates:
            return TFLiteBackend(path, config.threads, static_batch=config.batch_size or CPU_STATIC_BATCH)
    elif device == "cpu":
        return TFLiteBackend(path, config.threads, static_batch=config.batch_size or CPU_STATIC_BATCH)
    elif device == "auto":  # only devices the operating system reports
        candidates = [kind for kind in ("npu", "gpu") if _accelerator_present(kind)]
    else:
        candidates = [device]
    threads = standalone_interpreter_threads() if is_auto(config.threads) else int(config.threads)
    reasons = []
    for kind in candidates:
        # GPU and the Apple Neural Engine: 8 inputs per call; other NPUs (compiled per call size): 1
        apple_npu = kind == "npu" and sys.platform == "darwin"
        batch_size = config.batch_size or (8 if kind == "gpu" or apple_npu else 1)
        # first everything on the accelerator; a GPU may also share the model with the CPU (not
        # with "auto"). An NPU is only used for the whole model: with the CPU in the set, LiteRT
        # cannot tell whether the NPU runs anything at all.
        attempts = [False, True] if kind == "gpu" and device != "auto" else [False]
        for cpu_fallback in attempts:
            try:
                return CompiledModelBackend(path, kind, batch_size, threads, config.gpu_precision, cpu_fallback)
            except AcceleratorUnavailable as error:
                reasons.append(str(error))
            except ImportError as error:
                reasons.append(str(error))
                break
    if device == "auto" and not candidates:
        reasons.append("no GPU or NPU found")
    if not config.fallback and device != "auto" and not (isinstance(config.device, list) and "cpu" in config.device):
        raise RuntimeError(f"agent {config.name}: " + "; ".join(dict.fromkeys(reasons)))
    backend = TFLiteBackend(path, config.threads, static_batch=config.batch_size or CPU_STATIC_BATCH)
    backend.device_note = "; ".join(dict.fromkeys(reasons)) or None
    return backend


register_backend("tflite", create_tflite_backend, [".tflite"], threads="planned")
register_backend(
    "tensorflow",
    lambda config: TensorFlowBackend(config.model_path, config.call, config.signature, config.safe_mode,
                                     config.device[0] if isinstance(config.device, list) else config.device,
                                     config.fallback),
    [".keras", ".h5", ".hdf5"],
)


def _create_torch_backend(config: AgentConfig) -> Backend:
    from ._torch import create_torch_backend

    return create_torch_backend(config)


register_backend("pytorch", _create_torch_backend, [".pt", ".pth", ".pt2"], threads="planned")


def create_backend(config: AgentConfig) -> Backend:
    """Loads the model of an agent configuration with its backend."""
    path = config.model_path
    if not path.exists():
        raise FileNotFoundError(f"agent {config.name}: model not found: {path}")
    return _BACKENDS[config.resolved_backend](config)
