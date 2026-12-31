"""Small_UNet: a small U-Net for slow CPUs (Raspberry Pi) and edge accelerators.

The same idea as the opennve UNet (encoder, bottleneck, decoder with skip connections, one output
channel per class), but small: 16 filters at the first level instead of 32, 3 levels instead of
4 and 3 x 3 convolutions instead of 4 x 4 (defaults; with 16 / 3 / 3 x 3 about 20 times less
computation than the UNet with 32 / 4 / 4 x 4). Only standard Keras layers (Conv2D,
BatchNormalization, ReLU, MaxPooling2D, Conv2DTranspose, Concatenate): the model loads without
custom objects, converts well to int8 and suits Hailo and the Kria DPU.

    network = opennve.Network.build("Small_UNet", {"number_of_classes": 3}, filters=16, depth=3)

Train it with opennve train (opennve.train_network): from the labels of recordings and / or the
outputs of a larger network (distillation).
"""

from __future__ import annotations

import typing

NAME = "Small_UNet"
DEFAULTS = {"filters": 16, "depth": 3, "kernel_size": 3, "batch_norm": True, "final_activation": "sigmoid",
            "max_filters": 256, "stem_stride": 1, "stem_head": "bilinear"}


def build_small_unet(parameters, filters: int = 16, depth: int = 3, kernel_size: int = 3, batch_norm: bool = True,
                     final_activation: typing.Optional[str] = "sigmoid", max_filters: int = 256, stem_stride: int = 1,
                     stem_head: str = "bilinear", **unknown):
    """parameters: NetworkParameters (classes, tile size, channels). filters: filters of the first
    level, doubled per level (at most max_filters). depth: levels (the tile size must be divisible
    by 2 ** depth). final_activation: of the output convolution ("sigmoid", "softmax", "linear"
    or None). stem_stride: 2 (or 4) makes the network work at half (a quarter) of the tile
    resolution: a strided convolution first, then the U-Net on the smaller image. About 4 times
    less computation with 2, and less memory traffic, which counts most for small networks on a
    CPU. stem_head: how the output gets back to the tile size: "bilinear" (the output
    convolution on the small image, then bilinear upsampling: the fastest, the masks are a bit
    smoother) or "refine" (a transposed convolution back to the tile size, then the output
    convolution with kernel_size on it together with the input, so that the mask follows the
    events pixel by pixel; slower). On a CPU (int8, one thread) "bilinear" with filters 16 takes
    about 0.4 times the time of filters 8 without stem_stride."""
    import keras
    from keras import layers

    if unknown:
        raise ValueError(f"unknown Small_UNet option(s): {', '.join(sorted(unknown))} "
                         f"(options: {', '.join(DEFAULTS)})")
    for name, value in (("filters", filters), ("depth", depth), ("kernel_size", kernel_size), ("max_filters", max_filters)):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"Small_UNet: {name} must be a positive integer")
    if stem_stride not in (1, 2, 4) or isinstance(stem_stride, bool):
        raise ValueError("Small_UNet: stem_stride must be 1, 2 or 4")
    if stem_head not in ("bilinear", "refine"):
        raise ValueError("Small_UNet: stem_head must be bilinear or refine")
    step = stem_stride * 2 ** depth
    if parameters.tile_height % step or parameters.tile_width % step:
        raise ValueError(f"Small_UNet: the tile size {parameters.tile_height} x {parameters.tile_width} must be "
                         f"divisible by stem_stride * 2 ** depth = {step} (fewer levels or another tile size)")
    activation = None if final_activation in (None, "none", "linear") else final_activation

    def block(x, width, name):
        for index in (1, 2):
            x = layers.Conv2D(width, kernel_size, padding="same", use_bias=not batch_norm,
                              kernel_initializer="he_normal", name=f"{name}_conv{index}")(x)
            if batch_norm:
                x = layers.BatchNormalization(name=f"{name}_bn{index}")(x)
            x = layers.ReLU(name=f"{name}_relu{index}")(x)
        return x

    inputs = keras.Input(parameters.input_shape, name="tiles")
    x = inputs
    if stem_stride > 1:
        x = layers.Conv2D(filters, kernel_size, strides=stem_stride, padding="same", use_bias=not batch_norm,
                          kernel_initializer="he_normal", name="stem_conv")(x)
        if batch_norm:
            x = layers.BatchNormalization(name="stem_bn")(x)
        x = layers.ReLU(name="stem_relu")(x)
    skips = []
    for level in range(depth):
        x = block(x, min(filters * 2 ** level, max_filters), f"enc{level}")
        skips.append(x)
        x = layers.MaxPooling2D(2, name=f"enc{level}_pool")(x)
    x = block(x, min(filters * 2 ** depth, max_filters), "bottleneck")
    for level in reversed(range(depth)):
        width = min(filters * 2 ** level, max_filters)
        x = layers.Conv2DTranspose(width, 2, strides=2, padding="same", name=f"dec{level}_up")(x)
        x = layers.Concatenate(name=f"dec{level}_skip")([x, skips[level]])
        x = block(x, width, f"dec{level}")
    if stem_stride > 1 and stem_head == "bilinear":
        x = layers.Conv2D(parameters.number_of_classes, 1, name="output_small")(x)
        x = layers.UpSampling2D(stem_stride, interpolation="bilinear", name="output_up")(x)
        outputs = x if activation is None else layers.Activation(activation, name="output")(x)
        return keras.Model(inputs, outputs, name="small_unet")
    head_kernel = 1
    if stem_stride > 1:
        x = layers.Conv2DTranspose(filters, stem_stride, strides=stem_stride, padding="same", name="stem_up")(x)
        x = layers.Concatenate(name="stem_skip")([x, inputs])
        head_kernel = kernel_size
    outputs = layers.Conv2D(parameters.number_of_classes, head_kernel, padding="same", activation=activation,
                            name="output")(x)
    return keras.Model(inputs, outputs, name="small_unet")


def tflite_multiply_adds(data: bytes) -> int:
    """Multiply-adds of one input through a TensorFlow Lite model (convolutions, transposed and
    depthwise convolutions, fully connected layers): a measure of the computation, to compare
    networks. The tensor sizes come from LiteRT after allocating (also for models with dynamic
    sizes); needs LiteRT."""
    import numpy as np
    from ai_edge_litert.interpreter import Interpreter

    interpreter = Interpreter(model_content=data)
    detail = interpreter.get_input_details()[0]
    shape = [int(size) if size > 0 else 1 for size in detail["shape_signature"]]
    shape[0] = 1
    interpreter.resize_tensor_input(detail["index"], shape)
    interpreter.allocate_tensors()
    interpreter.set_tensor(detail["index"], np.zeros(shape, detail["dtype"]))
    interpreter.invoke()  # dynamic sizes are known after one run
    shapes = {item["index"]: [int(size) for size in item["shape"]] for item in interpreter.get_tensor_details()}
    total = 0
    for op in interpreter._get_ops_details():
        name, inputs, outputs = op["op_name"], list(op["inputs"]), list(op["outputs"])
        try:
            if name == "CONV_2D":
                out_c, kh, kw, in_c = shapes[inputs[1]]
                _, height, width, _ = shapes[outputs[0]]
                total += height * width * out_c * kh * kw * in_c
            elif name == "DEPTHWISE_CONV_2D":
                _, kh, kw, channels = shapes[inputs[1]]
                _, height, width, _ = shapes[outputs[0]]
                total += height * width * kh * kw * channels
            elif name == "TRANSPOSE_CONV":
                out_c, kh, kw, in_c = shapes[inputs[1]]
                _, height, width, _ = shapes[inputs[2]]
                total += height * width * kh * kw * in_c * out_c
            elif name == "FULLY_CONNECTED":
                out_c, in_c = shapes[inputs[1]][:2]
                total += out_c * in_c
        except (KeyError, ValueError, IndexError):
            continue
    return total
