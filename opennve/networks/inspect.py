"""Look inside a network: its layers, how they are connected, and their weights and biases.

    view = opennve.inspect_network("models/unet.keras")
    summary = view.summary()              # layers, connections, shapes, parameters, weight statistics
    kernel = view.values("conv2d", 0)     # the values of a weight (numpy array)
    print(opennve.network_report(summary))

Formats: Keras models (.keras, .h5 with the model, SavedModel folders), TensorFlow Lite models
(.tflite: the operators of the graph, int8 weights with their quantization, as float values) and
weight files without a structure (.weights.h5, .h5 from save_weights: the layers in order, no
connections). Command line: opennve network <model>.
"""

from __future__ import annotations

import dataclasses
import pathlib
import re
import typing

import numpy as np

# kind of a layer or operator, for colours and grouping
_CATEGORIES = [
    ("input", r"^(input_?layer|input)$"),
    ("conv", r"conv|transpose_conv|depthwise"),
    ("dense", r"^(dense|fully_connected|einsum_dense|matmul|batch_matmul)"),
    ("norm", r"normalization|^l2_normalization"),
    ("pool", r"pool"),
    ("merge", r"^(concatenat|add|subtract|multiply|average|maximum|minimum|dot|mul|sub|div)"),
    ("resize", r"up_?sampling|resiz|crop|zero_padding|^pad|strided_slice|slice|reshape|flatten|permute|transpose|squeeze|expand_dims|repeat|tile"),
    ("activation", r"activation|relu|softmax|sigmoid|logistic|tanh|elu|gelu|swish|hard_|prelu|leaky"),
    ("quantize", r"quantiz"),
    ("dropout", r"dropout|noise"),
]

# configuration keys that tell what a layer does (the rest: initializers, regularizers, ...)
_KEYS = ("filters", "kernel_size", "strides", "padding", "dilation_rate", "activation", "use_bias", "units", "pool_size",
         "axis", "rate", "size", "interpolation", "target_shape", "cropping", "epsilon", "momentum", "center", "scale",
         "groups", "depth_multiplier", "output_padding", "data_format", "alpha", "negative_slope", "max_value",
         "threshold", "dims", "n", "function", "keepdims", "trainable")


def category(kind: str) -> str:
    """input, conv, dense, norm, pool, merge, resize, activation, quantize, dropout or other."""
    name = _snake(kind)
    for label, pattern in _CATEGORIES:
        if re.search(pattern, name):
            return label
    return "other"


def _snake(name: str) -> str:
    name = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", str(name))
    return name.lower()


def _stats(values: np.ndarray, bins: int = 40) -> dict[str, typing.Any]:
    flat = np.asarray(values, dtype=np.float64).ravel()
    flat = flat[np.isfinite(flat)]
    if not flat.size:
        return {"min": None, "max": None, "mean": None, "std": None, "abs_max": None, "zeros": None, "histogram": None}
    counts, edges = np.histogram(flat, bins=bins)
    return {
        "min": float(flat.min()), "max": float(flat.max()), "mean": float(flat.mean()), "std": float(flat.std()),
        "abs_max": float(np.abs(flat).max()), "zeros": float(np.mean(flat == 0)),
        "histogram": {"edges": [float(e) for e in edges], "counts": [int(c) for c in counts]},
    }


def _plain(value):
    """A configuration value as JSON (initializers and functions as their names)."""
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, dict):
        if "class_name" in value and "config" in value:
            return value["class_name"]
        return {str(key): _plain(item) for key, item in value.items()}
    return str(value)


@dataclasses.dataclass
class NetworkView:
    """A network opened by inspect_network: summary() and values()."""

    path: str
    format: str  # keras, tflite, weights
    name: str
    layers: list[dict]
    inputs: list[dict]
    outputs: list[dict]
    graph: bool  # whether the connections are known
    _arrays: dict = dataclasses.field(default_factory=dict, repr=False)
    notes: list[str] = dataclasses.field(default_factory=list)

    def summary(self, bins: int = 40) -> dict[str, typing.Any]:
        """Everything except the weight values: {"path", "format", "name", "graph", "inputs",
        "outputs", "params", "weights_bytes", "layers": [{"id", "name", "type", "category",
        "inputs" (ids), "output_shape", "params", "config", "weights": [{"index", "name", "shape",
        "dtype", "size", "stats", "quantization"}]}], "notes"}."""
        layers = []
        total = 0
        size = 0
        for layer in self.layers:
            weights = []
            for index, weight in enumerate(layer["weights"]):
                values = self._arrays[(layer["id"], index)]
                weights.append({**{k: v for k, v in weight.items() if k != "raw"}, "index": index,
                                "stats": _stats(values, bins)})
                total += int(np.prod(weight["shape"])) if weight["shape"] else 1
                size += int(weight.get("bytes") or 0)
            layers.append({**layer, "weights": weights})
        return {"path": self.path, "format": self.format, "name": self.name, "graph": self.graph, "inputs": self.inputs,
                "outputs": self.outputs, "params": total, "weights_bytes": size, "layers": layers, "notes": self.notes}

    def values(self, layer: str, weight: typing.Union[int, str] = 0) -> np.ndarray:
        """The values of a weight of a layer (by index or name), as float32 (int8 weights of a
        TensorFlow Lite model: dequantized)."""
        entry = next((item for item in self.layers if item["id"] == layer or item["name"] == layer), None)
        if entry is None:
            raise KeyError(f"no layer {layer!r}")
        if isinstance(weight, str):
            names = [w["name"] for w in entry["weights"]]
            if weight not in names:
                raise KeyError(f"layer {layer!r} has no weight {weight!r} ({', '.join(names) or 'none'})")
            weight = names.index(weight)
        if not 0 <= weight < len(entry["weights"]):
            raise KeyError(f"layer {layer!r} has {len(entry['weights'])} weights")
        return self._arrays[(entry["id"], weight)]


def inspect_network(path, safe_mode: bool = True) -> NetworkView:
    """Opens a model or weight file for inspection (see the module)."""
    path = pathlib.Path(path)
    if not path.exists():
        raise FileNotFoundError(f"model not found: {path}")
    name = path.name.lower()
    if name.endswith(".tflite"):
        return _tflite(path)
    if name.endswith(".weights.h5"):
        return _weights_only(path, safe_mode)
    if name.endswith((".keras", ".h5", ".hdf5")) or path.is_dir():
        try:
            from .network import load_keras_model

            model = load_keras_model(path, safe_mode=safe_mode)
        except Exception as error:
            if name.endswith((".h5", ".hdf5")):  # only weights (save_weights)
                view = _weights_only(path, safe_mode)
                view.notes.append(f"no model structure in the file ({type(error).__name__}): the layers in order")
                return view
            raise
        return keras_view(model, str(path))
    raise ValueError(f"{path.name}: not a model (.keras, .h5, .tflite, .weights.h5 or a SavedModel folder)")


# ------------------------------------------------------------------ Keras


def _history_names(value) -> list[str]:
    """Layer names in the inbound nodes of a layer configuration (Keras 3 and Keras 2)."""
    names: list[str] = []
    if isinstance(value, dict):
        history = (value.get("config") or {}).get("keras_history") if value.get("class_name") == "__keras_tensor__" else None
        if history:
            names.append(history[0])
        else:
            for item in value.values():
                names += _history_names(item)
    elif isinstance(value, (list, tuple)):
        if len(value) >= 3 and isinstance(value[0], str) and isinstance(value[1], int):  # Keras 2: [name, node, tensor, {}]
            names.append(value[0])
        else:
            for item in value:
                names += _history_names(item)
    return names


def _shape(value):
    try:
        if isinstance(value, (list, tuple)) and value and not isinstance(value[0], (int, type(None))):
            return [_shape(item) for item in value]
        return [None if dim is None else int(dim) for dim in value]
    except TypeError:
        return None


def _output_shape(layer):
    for getter in (lambda: layer.output.shape, lambda: layer.output_shape, lambda: [t.shape for t in layer.output]):
        try:
            return _shape(tuple(getter()) if not isinstance(getter(), list) else getter())
        except Exception:
            continue
    return None


def _children(layer) -> list:
    try:
        return list(layer._flatten_layers(include_self=False, recursive=False))
    except Exception:
        return list(getattr(layer, "layers", []) or [])


def _is_functional(layer) -> bool:
    return type(layer).__name__ in ("Functional", "Sequential") or (hasattr(layer, "_nodes_by_depth") and hasattr(layer, "_operations"))


def _leaves(layer, group: str = "") -> list[tuple]:
    """(layer, group) of the layers without sublayers, depth first in creation order."""
    result = []
    for child in _children(layer):
        if _children(child):
            result += _leaves(child, f"{group}/{child.name}" if group else child.name)
        else:
            result.append((child, group))
    return result


def _weights_of(layer, key: str, arrays: dict) -> list[dict]:
    weights = []
    for index, variable in enumerate(layer.weights):
        values = np.asarray(variable.numpy() if hasattr(variable, "numpy") else variable)
        weight_name = str(getattr(variable, "path", None) or getattr(variable, "name", f"weight_{index}"))
        arrays[(key, index)] = values.astype(np.float32, copy=False) if values.dtype.kind == "f" else values
        weights.append({"name": weight_name.split("/")[-1].split(":")[0], "path": weight_name, "shape": list(values.shape),
                        "dtype": str(values.dtype), "size": int(values.size), "bytes": int(values.nbytes),
                        "trainable": bool(getattr(variable, "trainable", True)), "quantization": None})
    return weights


def _layer_config(layer) -> dict:
    try:
        config = layer.get_config()
    except Exception:
        return {}
    return {key: _plain(config[key]) for key in _KEYS if key in config and config[key] is not None}


def traced_view(model, path: str = "") -> NetworkView:
    """A NetworkView of a model whose layers are connected in Python code (subclassed layers such
    as openNVE's UNet): runs it once on zeros and records which layer (and which concat, add,
    resize operation) gets which tensors."""
    import keras

    shapes = [tuple(1 if dim is None else int(dim) for dim in tensor.shape) for tensor in model.inputs]
    leaves = _leaves(model)
    events: list[dict] = []
    keep: list = []  # the tensors stay alive, so that their ids are not reused
    produced: dict[int, int] = {}
    inputs = [keras.ops.zeros(shape) for shape in shapes]
    for index, tensor in enumerate(inputs):
        produced[id(tensor)] = -1 - index
    keep += inputs

    def flatten(value):
        if isinstance(value, (list, tuple)):
            return [item for part in value for item in flatten(part)]
        if isinstance(value, dict):
            return [item for part in value.values() for item in flatten(part)]
        return [value] if hasattr(value, "shape") and hasattr(value, "dtype") else []

    def record(kind, name, group, layer, arguments, output):
        sources = []
        for tensor in flatten(arguments):
            source = produced.get(id(tensor))
            if source is None:  # made by code outside the layers (slicing, ...): the latest result
                source = len(events) - 1 if events else -1
            sources.append(source)
        index = len(events)
        for tensor in flatten(output):
            produced[id(tensor)] = index
        keep.extend(flatten(arguments) + flatten(output))
        events.append({"kind": kind, "name": name, "group": group, "layer": layer, "sources": list(dict.fromkeys(sources)),
                       "shape": _shape(tuple(flatten(output)[0].shape)) if flatten(output) else None})
        return output

    originals = []
    for layer, group in leaves:
        original = layer.call

        def wrapped(*args, __original=original, __layer=layer, __group=group, **kwargs):
            return record("layer", __layer.name, __group, __layer, args[:1] if args else list(kwargs.values())[:1],
                          __original(*args, **kwargs))

        originals.append((layer, "call" in layer.__dict__, original))
        layer.call = wrapped

    patches = []
    modules = []
    try:
        import tensorflow as tf

        modules += [(tf, "concat", "Concatenate", "merge"), (tf, "add", "Add", "merge"), (tf.math, "add", "Add", "merge"),
                    (tf, "multiply", "Multiply", "merge"), (tf.image, "resize", "Resize", "resize")]
    except ImportError:
        pass
    modules += [(keras.ops, "concatenate", "Concatenate", "merge"), (keras.ops, "add", "Add", "merge"),
                (keras.ops, "multiply", "Multiply", "merge")]
    counters: dict[str, int] = {}
    for module, attribute, kind, _category in modules:
        original = getattr(module, attribute, None)
        if original is None:
            continue

        def op(*args, __original=original, __kind=kind, **kwargs):
            if getattr(op_state, "inside", False):
                return __original(*args, **kwargs)
            op_state.inside = True
            try:
                output = __original(*args, **kwargs)
            finally:
                op_state.inside = False
            counters[__kind] = counters.get(__kind, 0) + 1
            first = args[0] if args else None
            return record("op", f"{__kind.lower()}_{counters[__kind]}", "", __kind, first if __kind != "Resize" else first, output)

        patches.append((module, attribute, original))
        setattr(module, attribute, op)

    import threading

    op_state = threading.local()
    try:
        model(inputs if len(inputs) > 1 else inputs[0], training=False)
    finally:
        for module, attribute, original in patches:
            setattr(module, attribute, original)
        for layer, own, original in originals:
            if own:
                layer.call = original
            else:
                del layer.call

    arrays: dict = {}
    layers = []
    names: dict[int, str] = {}
    for index, tensor in enumerate(model.inputs):
        name = getattr(getattr(tensor, "_keras_history", None), "operation", None)
        name = getattr(name, "name", None) or f"input_{index}"
        names[-1 - index] = name
        layers.append({"id": name, "name": name, "type": "InputLayer", "category": "input", "inputs": [], "group": "",
                       "output_shape": [None, *[int(d) for d in shapes[index][1:]]], "params": 0, "config": {}, "weights": []})
    seen: dict[str, int] = {}
    for index, event in enumerate(events):
        name = event["name"]
        seen[name] = seen.get(name, 0) + 1
        key = name if seen[name] == 1 else f"{name}#{seen[name]}"
        names[index] = key
        shape = event["shape"]
        if shape:
            shape = [None, *shape[1:]]
        if event["kind"] == "layer":
            layer = event["layer"]
            kind = type(layer).__name__
            weights = _weights_of(layer, key, arrays) if seen[name] == 1 else []
            layers.append({"id": key, "name": name, "type": kind, "category": category(kind), "group": event["group"],
                           "inputs": [names[source] for source in event["sources"] if source in names], "output_shape": shape,
                           "params": sum(w["size"] for w in weights), "config": _layer_config(layer), "weights": weights})
        else:
            layers.append({"id": key, "name": name, "type": event["layer"], "category": category(event["layer"]), "group": "",
                           "inputs": [names[source] for source in event["sources"] if source in names], "output_shape": shape,
                           "params": 0, "config": {}, "weights": []})
    outputs = [{"name": layers[-1]["id"], "shape": layers[-1]["output_shape"], "dtype": "float32"}] if layers else []
    described = [{"name": names[-1 - i], "shape": [None, *[int(d) for d in shape[1:]]], "dtype": "float32"} for i, shape in enumerate(shapes)]
    notes = ["the connections were traced by running the network once (its layers are connected in Python code)"]
    replaced = tuple(getattr(model, "opennve_replaced_lambdas", ()))
    if replaced:
        notes.append(f"Lambda layers replaced by portable layers: {', '.join(replaced)}")
    return NetworkView(path, "keras", model.name, layers, described, outputs, True, arrays, notes)


def keras_view(model, path: str = "") -> NetworkView:
    """A NetworkView of a loaded Keras model; layers connected in Python code (subclassed) are traced."""
    nested = [layer for layer in model.layers if _children(layer) and not _is_functional(layer)]
    if nested and getattr(model, "inputs", None):
        try:
            return traced_view(model, path)
        except Exception as error:  # the layers as they are
            view = keras_view_flat(model, path)
            view.notes.append(f"the inner layers could not be traced ({type(error).__name__}: {error})")
            return view
    return keras_view_flat(model, path)


def keras_view_flat(model, path: str = "") -> NetworkView:
    """A NetworkView of a loaded Keras model (its top-level layers and their saved connections)."""
    try:
        config = model.get_config() or {}
    except Exception:
        config = {}
    inbound = {}
    for item in config.get("layers", []) if isinstance(config, dict) else []:
        name = (item.get("config") or {}).get("name") or item.get("name")
        inbound[name] = list(dict.fromkeys(_history_names(item.get("inbound_nodes", []))))
    sequential = type(model).__name__ == "Sequential"
    layers, arrays = [], {}
    previous = None
    names = [layer.name for layer in model.layers]
    for layer in model.layers:
        kind = type(layer).__name__
        try:
            layer_config = layer.get_config()
        except Exception:
            layer_config = {}
        weights = []
        for index, variable in enumerate(layer.weights):
            values = np.asarray(variable.numpy() if hasattr(variable, "numpy") else variable)
            weight_name = str(getattr(variable, "path", None) or getattr(variable, "name", f"weight_{index}"))
            short = weight_name.split("/")[-1].split(":")[0]
            arrays[(layer.name, index)] = values.astype(np.float32, copy=False) if values.dtype.kind == "f" else values
            weights.append({"name": short, "path": weight_name, "shape": list(values.shape), "dtype": str(values.dtype),
                            "size": int(values.size), "bytes": int(values.nbytes), "trainable": bool(getattr(variable, "trainable", True)),
                            "quantization": None})
        sources = inbound.get(layer.name)
        if sources is None:
            sources = [previous] if sequential and previous else []
        sources = [name for name in sources if name in names]
        try:
            params = int(layer.count_params())
        except Exception:
            params = sum(int(np.prod(w["shape"])) for w in weights)
        layers.append({
            "id": layer.name, "name": layer.name, "type": kind, "category": category(kind), "inputs": sources, "group": "",
            "output_shape": _output_shape(layer), "params": params,
            "config": {key: _plain(layer_config[key]) for key in _KEYS if key in layer_config and layer_config[key] is not None},
            "weights": weights,
        })
        previous = layer.name
    if sequential and layers and layers[0]["category"] != "input":
        shape = _shape(getattr(model, "input_shape", None) or [])
        layers.insert(0, {"id": "input", "name": "input", "type": "InputLayer", "category": "input", "inputs": [], "group": "",
                          "output_shape": shape, "params": 0, "config": {}, "weights": []})
        layers[1]["inputs"] = ["input"]

    def tensors(items):
        result = []
        for tensor in items or []:
            history = getattr(tensor, "_keras_history", None)
            result.append({"name": getattr(history, "operation", None).name if history is not None and hasattr(history, "operation")
                           else str(getattr(tensor, "name", "")), "shape": _shape(tuple(tensor.shape)), "dtype": str(getattr(tensor, "dtype", ""))})
        return result

    try:
        inputs, outputs = tensors(model.inputs), tensors(model.outputs)
    except Exception:
        inputs, outputs = [], []
    notes = []
    replaced = tuple(getattr(model, "opennve_replaced_lambdas", ()))
    if replaced:
        notes.append(f"Lambda layers replaced by portable layers: {', '.join(replaced)}")
    return NetworkView(path, "keras", model.name, layers, inputs, outputs, bool(inbound) or sequential, arrays, notes)


# ------------------------------------------------------------------ weights without a structure


def _weights_only(path: pathlib.Path, safe_mode: bool) -> NetworkView:
    from .transfer import read_weights

    source = read_weights(path, safe_mode=safe_mode)
    layers, arrays = [], {}
    for group in source.groups:
        kind = group.kind or "unknown"
        weights = []
        for index, values in enumerate(group.arrays):
            values = np.asarray(values)
            arrays[(group.name, index)] = values
            weights.append({"name": _weight_name(kind, index, len(group.arrays)), "path": f"{group.name}/{index}",
                            "shape": list(values.shape), "dtype": str(values.dtype), "size": int(values.size),
                            "bytes": int(values.nbytes), "trainable": None, "quantization": None})
        layers.append({"id": group.name, "name": group.name, "type": kind, "category": category(kind), "inputs": [], "group": "",
                       "output_shape": None, "params": sum(w["size"] for w in weights), "config": {}, "weights": weights})
    return NetworkView(str(path), "weights", path.name, layers, [], [], False, arrays,
                       ["a weight file has no structure: the layers with weights, without connections"])


def _weight_name(kind: str, index: int, count: int) -> str:
    """kernel / bias, gamma / beta / moving_mean / moving_variance by position."""
    kind = _snake(kind)
    if "normalization" in kind and count == 4:
        return ("gamma", "beta", "moving_mean", "moving_variance")[index]
    if count <= 2 and ("conv" in kind or "dense" in kind):
        return ("kernel", "bias")[index]
    return f"weight_{index}"


# ------------------------------------------------------------------ TensorFlow Lite


# names of the operator inputs by position
_TFLITE_WEIGHTS = {
    "CONV_2D": ("input", "filter", "bias"), "DEPTHWISE_CONV_2D": ("input", "filter", "bias"),
    "FULLY_CONNECTED": ("input", "weights", "bias"), "TRANSPOSE_CONV": ("output_shape", "filter", "input", "bias"),
    "CONV_3D": ("input", "filter", "bias"),
}


def _tflite(path: pathlib.Path) -> NetworkView:
    from ..agents.backends import _tflite_interpreter_class

    interpreter_class = _tflite_interpreter_class()
    try:  # without the XNNPACK delegate, which joins operators into one
        resolver = getattr(__import__(interpreter_class.__module__, fromlist=["OpResolverType"]), "OpResolverType")
        interpreter = interpreter_class(model_path=str(path),
                                        experimental_op_resolver_type=resolver.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    except (AttributeError, TypeError, ValueError):
        interpreter = interpreter_class(model_path=str(path))
    interpreter.allocate_tensors()
    tensors = {item["index"]: item for item in interpreter.get_tensor_details()}
    ops = interpreter._get_ops_details()
    model_inputs = [item["index"] for item in interpreter.get_input_details()]
    model_outputs = [item["index"] for item in interpreter.get_output_details()]
    producer = {}
    for op in ops:
        for tensor in op["outputs"]:
            producer[int(tensor)] = op["index"]
    layers, arrays = [], {}
    for index in model_inputs:
        tensor = tensors[index]
        layers.append({"id": f"input_{index}", "name": tensor["name"] or f"input_{index}", "type": "Input", "category": "input", "group": "",
                       "inputs": [], "output_shape": [int(d) for d in tensor["shape"]], "params": 0,
                       "config": {"dtype": str(np.dtype(tensor["dtype"]))}, "weights": []})
    for op in ops:
        op_id = f"{op['op_name'].lower()}_{op['index']}"
        sources, weights = [], []
        constant = [int(t) for t in op["inputs"] if int(t) >= 0 and int(t) not in producer and int(t) not in model_inputs]
        roles = _TFLITE_WEIGHTS.get(op["op_name"], ())
        for position, tensor_index in enumerate(int(t) for t in op["inputs"]):
            if tensor_index < 0:
                continue
            if tensor_index in producer:
                ops_by_index = producer[tensor_index]
                source = next(o for o in ops if o["index"] == ops_by_index)
                sources.append(f"{source['op_name'].lower()}_{source['index']}")
            elif tensor_index in model_inputs:
                sources.append(f"input_{tensor_index}")
            elif tensor_index in constant:
                tensor = tensors[tensor_index]
                try:
                    raw = np.asarray(interpreter.get_tensor(tensor_index))
                except Exception:
                    continue
                quantization = tensor.get("quantization_parameters") or {}
                scales = np.asarray(quantization.get("scales", []), dtype=np.float64)
                zero_points = np.asarray(quantization.get("zero_points", []), dtype=np.float64)
                values = raw
                info = None
                if scales.size and raw.dtype.kind in "iu":
                    axis = int(quantization.get("quantized_dimension", 0))
                    shape = [1] * raw.ndim
                    if scales.size > 1 and raw.ndim:
                        shape[axis] = scales.size
                    values = ((raw.astype(np.float64) - zero_points.reshape(shape)) * scales.reshape(shape)).astype(np.float32)
                    info = {"dtype": str(raw.dtype), "scales": [float(s) for s in scales[:16]], "zero_points": [int(z) for z in zero_points[:16]],
                            "axis": axis if scales.size > 1 else None, "count": int(scales.size)}
                name = roles[position] if position < len(roles) else (tensor["name"].split("/")[-1] or f"weight_{len(weights)}")
                arrays[(op_id, len(weights))] = values if values.dtype.kind == "f" else values.astype(np.float32)
                weights.append({"name": name, "path": tensor["name"], "shape": [int(d) for d in raw.shape],
                                "dtype": str(raw.dtype), "size": int(raw.size), "bytes": int(raw.nbytes), "trainable": None,
                                "quantization": info})
        output = tensors[int(op["outputs"][0])] if len(op["outputs"]) else None
        label = (output["name"] if output is not None and output["name"] else op_id).split(";")[0]
        layers.append({
            "id": op_id, "name": label, "type": op["op_name"], "group": "/".join(label.split("/")[:-1]),
            "category": category(op["op_name"]), "inputs": list(dict.fromkeys(sources)),
            "output_shape": [int(d) for d in output["shape"]] if output is not None else None,
            "params": sum(w["size"] for w in weights),
            "config": {"output": output["name"], "dtype": str(np.dtype(output["dtype"]))} if output is not None else {},
            "weights": weights,
        })

    def described(indexes):
        return [{"name": tensors[i]["name"], "shape": [int(d) for d in tensors[i]["shape"]], "dtype": str(np.dtype(tensors[i]["dtype"]))}
                for i in indexes]

    return NetworkView(str(path), "tflite", path.stem, layers, described(model_inputs), described(model_outputs), True, arrays)


# ------------------------------------------------------------------ text


def network_report(summary: dict[str, typing.Any], layer: typing.Optional[str] = None) -> str:
    """The layers as a table (or one layer with its weights) for the command line."""
    if layer is not None:
        entry = next((item for item in summary["layers"] if layer in (item["id"], item["name"])), None)
        if entry is None:
            raise KeyError(f"no layer {layer!r}")
        lines = [f"{entry['name']} ({entry['type']}), output {entry['output_shape']}, {entry['params']:,} parameters"]
        if entry["inputs"]:
            lines.append(f"  inputs      {', '.join(entry['inputs'])}")
        for key, value in entry["config"].items():
            lines.append(f"  {key:<11} {value}")
        for weight in entry["weights"]:
            stats = weight["stats"]
            lines.append(f"  {weight['name']:<11} {'x'.join(str(d) for d in weight['shape']) or 'scalar'} {weight['dtype']}: "
                         f"min {stats['min']:.4g}, max {stats['max']:.4g}, mean {stats['mean']:.4g}, std {stats['std']:.4g}"
                         + (f", int8 scale {weight['quantization']['scales'][0]:.3g}" if weight.get("quantization") else ""))
        return "\n".join(lines)
    lines = [f"{summary['name']} ({summary['format']}): {len(summary['layers'])} layers, {summary['params']:,} parameters, "
             f"{summary['weights_bytes'] / 1e6:.2f} MB of weights"]
    for item in summary["inputs"]:
        lines.append(f"  input   {item['name']} {item['shape']} {item['dtype']}")
    for item in summary["outputs"]:
        lines.append(f"  output  {item['name']} {item['shape']} {item['dtype']}")
    width = min(40, max([5] + [len(item["name"]) for item in summary["layers"]]))
    lines.append("")
    lines.append(f"{'layer':<{width}}  {'type':<22} {'output':<20} {'params':>10}  inputs")
    for item in summary["layers"]:
        shape = "x".join("?" if d is None else str(d) for d in item["output_shape"]) if item["output_shape"] and all(
            not isinstance(d, list) for d in item["output_shape"]) else str(item["output_shape"] or "-")
        lines.append(f"{item['name'][:width]:<{width}}  {item['type'][:22]:<22} {shape[:20]:<20} {item['params']:>10,}  "
                     f"{', '.join(item['inputs'])}")
    lines.extend(summary["notes"])
    return "\n".join(lines)
