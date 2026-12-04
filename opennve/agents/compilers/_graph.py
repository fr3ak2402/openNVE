"""Builds a Keras functional model from a graph description (graph.json + weights.npz).

openNVE writes the description from the float TensorFlow Lite model of an agent
(opennve.agents.compile.graph_from_tflite); this module rebuilds it with the Keras of another
environment, for instance the TensorFlow 2.12 of Vitis AI 3.5, whose quantizer needs a tf.keras
functional model and can not load models saved with Keras 3. It only uses layers that exist in
tf.keras 2 and Keras 3 under the same names, and runs with Python 3.8 or newer. It does not import
openNVE.

    layers = tf.keras.layers                      # or keras.layers
    model = build_model(json.load(open("graph.json")), dict(np.load("weights.npz")), tf.keras)
"""

from __future__ import annotations

def _activation_layer(layers, kind, name):
    if kind == "relu":
        return layers.ReLU(name=name)
    if kind == "relu6":
        return layers.ReLU(max_value=6.0, name=name)
    if kind == "sigmoid":
        return layers.Activation("sigmoid", name=name)
    if kind == "tanh":
        return layers.Activation("tanh", name=name)
    if kind == "softmax":
        return layers.Softmax(axis=-1, name=name)
    raise ValueError("unknown activation " + str(kind))


def _layer(layers, node):
    kind = node["type"]
    name = node["name"]
    activation = node.get("activation")
    fused = "relu" if activation == "relu" else None  # relu6 and others: a separate layer
    if kind == "conv2d":
        return layers.Conv2D(node["filters"], tuple(node["kernel"]), strides=tuple(node["strides"]),
                             padding=node["padding"], dilation_rate=tuple(node.get("dilation", (1, 1))),
                             use_bias=node["use_bias"], activation=fused, name=name)
    if kind == "depthwise_conv2d":
        return layers.DepthwiseConv2D(tuple(node["kernel"]), strides=tuple(node["strides"]), padding=node["padding"],
                                      depth_multiplier=node.get("depth_multiplier", 1),
                                      dilation_rate=tuple(node.get("dilation", (1, 1))), use_bias=node["use_bias"],
                                      activation=fused, name=name)
    if kind == "conv2d_transpose":
        return layers.Conv2DTranspose(node["filters"], tuple(node["kernel"]), strides=tuple(node["strides"]),
                                      padding=node["padding"], use_bias=node["use_bias"], activation=fused, name=name)
    if kind == "affine":  # per channel: x * scale + bias, as a 1 x 1 depthwise convolution
        return layers.DepthwiseConv2D((1, 1), use_bias=True, activation=fused, name=name)
    if kind == "max_pool":
        return layers.MaxPooling2D(tuple(node["pool"]), strides=tuple(node["strides"]), padding=node["padding"],
                                   name=name)
    if kind == "avg_pool":
        return layers.AveragePooling2D(tuple(node["pool"]), strides=tuple(node["strides"]), padding=node["padding"],
                                       name=name)
    if kind == "concat":
        return layers.Concatenate(axis=node["axis"], name=name)
    if kind == "add":
        return layers.Add(name=name)
    if kind == "leaky_relu":
        return layers.LeakyReLU(node["alpha"], name=name)  # positional: alpha (tf.keras 2), negative_slope (Keras 3)
    if kind == "pad":
        return layers.ZeroPadding2D(tuple(tuple(pair) for pair in node["padding"]), name=name)
    if kind == "upsample":
        return layers.UpSampling2D(tuple(node["size"]), interpolation=node.get("interpolation", "nearest"), name=name)
    if kind in ("relu", "relu6", "sigmoid", "tanh", "softmax"):
        return _activation_layer(layers, kind, name)
    raise ValueError("unknown layer type " + str(kind))


def build_model(graph, weights, keras_module):
    """The functional model of the description. graph: the parsed graph.json; weights: name ->
    numpy array (weights.npz); keras_module: tf.keras or keras."""
    layers = keras_module.layers
    tensors = {}
    spec = graph["input"]
    inputs = keras_module.Input(shape=tuple(spec["shape"]), batch_size=None, name=spec.get("layer", "input"))
    tensors[spec["name"]] = inputs
    for node in graph["layers"]:
        layer = _layer(layers, node)
        sources = [tensors[name] for name in node["inputs"]]
        output = layer(sources if node["type"] in ("concat", "add") else sources[0])
        if node.get("weights"):
            layer.set_weights([weights[key] for key in node["weights"]])
        activation = node.get("activation")
        if activation and activation != "relu":
            output = _activation_layer(layers, activation, node["name"] + "_" + activation)(output)
        tensors[node["output"]] = output
    outputs = [tensors[name] for name in graph["outputs"]]
    return keras_module.Model(inputs, outputs[0] if len(outputs) == 1 else outputs, name=graph.get("name", "model"))
