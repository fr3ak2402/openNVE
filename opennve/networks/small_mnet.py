"""Small_MNet: a small U-Net with MobileNet-style (depthwise separable) convolutions.

The layout of the Small_UNet (encoder, bottleneck, decoder with skip connections, one output channel
per class), but every 3 x 3 convolution after the first one is split as in MobileNet: a 3 x 3
depthwise convolution (one filter per channel) and a 1 x 1 pointwise convolution that mixes the
channels, each with batch normalization and ReLU6. That needs several times fewer multiply-adds
than a full convolution of the same width, so the network can keep more filters for the same
computation. Upsampling bilinear with a 1 x 1 convolution (default) or with a 2 x 2 transposed
convolution. Only standard Keras layers (DepthwiseConv2D, Conv2D, BatchNormalization, ReLU,
MaxPooling2D, Conv2DTranspose / UpSampling2D, Concatenate): loads without custom objects, int8
friendly (ReLU6), and supported by XNNPACK, Hailo and the Kria DPU.

    network = opennve.Network.build("Small_MNet", {"number_of_classes": 3}, filters=16, depth=3)

Train it with opennve train --network Small_MNet.
"""

from __future__ import annotations

import typing

NAME = "Small_MNet"
DEFAULTS = {"filters": 16, "depth": 3, "kernel_size": 3, "batch_norm": True, "final_activation": "sigmoid",
            "max_filters": 256, "upsample": "bilinear", "blocks": 2}


def build_small_mnet(parameters, filters: int = 16, depth: int = 3, kernel_size: int = 3, batch_norm: bool = True,
                     final_activation: typing.Optional[str] = "sigmoid", max_filters: int = 256,
                     upsample: str = "bilinear", blocks: int = 2, **unknown):
    """parameters: NetworkParameters (classes, tile size, channels). filters: channels of the first
    level, doubled per level (at most max_filters). depth: levels (the tile size must be divisible
    by 2 ** depth). blocks: separable convolutions per level (2 as in a U-Net, 1 for an even
    smaller network). upsample: "bilinear" (default: bilinear upsampling and a 1 x 1
    convolution; on a CPU about 1.6 times faster than the transposed convolution) or "transpose"
    (2 x 2 transposed convolution). final_activation: of the output
    convolution ("sigmoid", "softmax", "linear" or None)."""
    import keras
    from keras import layers

    if unknown:
        raise ValueError(f"unknown Small_MNet option(s): {', '.join(sorted(unknown))} "
                         f"(options: {', '.join(DEFAULTS)})")
    for name, value in (("filters", filters), ("depth", depth), ("kernel_size", kernel_size),
                        ("max_filters", max_filters), ("blocks", blocks)):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"Small_MNet: {name} must be a positive integer")
    if upsample not in ("transpose", "bilinear"):
        raise ValueError('Small_MNet: upsample is "transpose" or "bilinear"')
    step = 2 ** depth
    if parameters.tile_height % step or parameters.tile_width % step:
        raise ValueError(f"Small_MNet: the tile size {parameters.tile_height} x {parameters.tile_width} must be "
                         f"divisible by 2 ** depth = {step} (fewer levels or another tile size)")
    activation = None if final_activation in (None, "none", "linear") else final_activation

    def normalize(x, name):
        if batch_norm:
            x = layers.BatchNormalization(name=f"{name}_bn")(x)
        return layers.ReLU(max_value=6.0, name=f"{name}_relu")(x)

    def separable(x, width, name):
        x = layers.DepthwiseConv2D(kernel_size, padding="same", use_bias=not batch_norm,
                                   depthwise_initializer="he_normal", name=f"{name}_dw")(x)
        x = normalize(x, f"{name}_dw")
        x = layers.Conv2D(width, 1, use_bias=not batch_norm, kernel_initializer="he_normal", name=f"{name}_pw")(x)
        return normalize(x, f"{name}_pw")

    def level(x, width, name):
        for index in range(1, blocks + 1):
            x = separable(x, width, f"{name}_{index}")
        return x

    inputs = keras.Input(parameters.input_shape, name="tiles")
    # the input has only a few channels (2 polarities): a full convolution first
    x = layers.Conv2D(min(filters, max_filters), kernel_size, padding="same", use_bias=not batch_norm,
                      kernel_initializer="he_normal", name="stem")(inputs)
    x = normalize(x, "stem")
    skips = []
    for index in range(depth):
        x = level(x, min(filters * 2 ** index, max_filters), f"enc{index}")
        skips.append(x)
        x = layers.MaxPooling2D(2, name=f"enc{index}_pool")(x)
    x = level(x, min(filters * 2 ** depth, max_filters), "bottleneck")
    for index in reversed(range(depth)):
        width = min(filters * 2 ** index, max_filters)
        if upsample == "transpose":
            x = layers.Conv2DTranspose(width, 2, strides=2, padding="same", name=f"dec{index}_up")(x)
        else:
            x = layers.UpSampling2D(2, interpolation="bilinear", name=f"dec{index}_up")(x)
            x = layers.Conv2D(width, 1, use_bias=not batch_norm, kernel_initializer="he_normal",
                              name=f"dec{index}_up_pw")(x)
            x = normalize(x, f"dec{index}_up_pw")
        x = layers.Concatenate(name=f"dec{index}_skip")([x, skips[index]])
        x = level(x, width, f"dec{index}")
    outputs = layers.Conv2D(parameters.number_of_classes, 1, activation=activation, name="output")(x)
    return keras.Model(inputs, outputs, name="small_mnet")
