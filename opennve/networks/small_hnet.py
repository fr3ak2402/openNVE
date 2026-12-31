"""Small_HNet: a hybrid of Small_UNet and Small_MNet for slow CPUs.

On a CPU a small network costs mostly per pixel, and depthwise convolutions use a CPU poorly at
full resolution. The Small_HNet therefore uses each kind of convolution where it fits:

- the first level (full tile resolution, where the mask has to follow single events) has full
  3 x 3 convolutions as in the Small_UNet, top_blocks per side (default 1);
- the deeper levels (half the resolution and less) have MobileNet-style separable convolutions
  as in the Small_MNet (3 x 3 depthwise and 1 x 1 pointwise, blocks per level), so they can be
  wide and deep (depth 4 by default) for much context at little cost: context is what tells an
  insect from noise;
- upsampling bilinear with a 1 x 1 convolution, ReLU6 everywhere (int8 friendly).

With the defaults (16 / 32, depth 4: 73 M multiply-adds per 80 x 80 tile) about as fast as a
Small_UNet with 8 filters (1.33 against 1.42 ms per tile) and faster than a Small_MNet with 16
filters (1.69 ms; int8, one thread, x86), with twice the filters at full resolution, four levels
and 268 000 weights. Only standard Keras layers: loads without custom
objects and suits XNNPACK, Hailo and the Kria DPU.

    network = opennve.Network.build("Small_HNet", {"number_of_classes": 3}, filters=16, deep_filters=32)

Train it with opennve train --network Small_HNet.
"""

from __future__ import annotations

import typing

NAME = "Small_HNet"
DEFAULTS = {"filters": 16, "deep_filters": 32, "depth": 4, "top_blocks": 1, "blocks": 2, "kernel_size": 3,
            "batch_norm": True, "final_activation": "sigmoid", "max_filters": 256}


def build_small_hnet(parameters, filters: int = 16, deep_filters: int = 32, depth: int = 4, top_blocks: int = 1,
                     blocks: int = 2, kernel_size: int = 3, batch_norm: bool = True,
                     final_activation: typing.Optional[str] = "sigmoid", max_filters: int = 256, **unknown):
    """parameters: NetworkParameters (classes, tile size, channels). filters: channels of the first
    level (full convolutions). deep_filters: channels of the second level, doubled per level
    deeper (at most max_filters). depth: levels below the first (the tile size must be divisible
    by 2 ** depth). top_blocks: full convolutions on each side of the first level. blocks:
    separable convolutions per deeper level. final_activation: of the output convolution
    ("sigmoid", "softmax", "linear" or None)."""
    import keras
    from keras import layers

    if unknown:
        raise ValueError(f"unknown Small_HNet option(s): {', '.join(sorted(unknown))} "
                         f"(options: {', '.join(DEFAULTS)})")
    for name, value in (("filters", filters), ("deep_filters", deep_filters), ("depth", depth),
                        ("top_blocks", top_blocks), ("blocks", blocks), ("kernel_size", kernel_size),
                        ("max_filters", max_filters)):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"Small_HNet: {name} must be a positive integer")
    step = 2 ** depth
    if parameters.tile_height % step or parameters.tile_width % step:
        raise ValueError(f"Small_HNet: the tile size {parameters.tile_height} x {parameters.tile_width} must be "
                         f"divisible by 2 ** depth = {step} (fewer levels or another tile size)")
    activation = None if final_activation in (None, "none", "linear") else final_activation
    widths = [min(filters, max_filters)] + [min(deep_filters * 2 ** (level - 1), max_filters)
                                             for level in range(1, depth + 1)]

    def normalize(x, name):
        if batch_norm:
            x = layers.BatchNormalization(name=f"{name}_bn")(x)
        return layers.ReLU(max_value=6.0, name=f"{name}_relu")(x)

    def full(x, width, name):
        for index in range(1, top_blocks + 1):
            x = layers.Conv2D(width, kernel_size, padding="same", use_bias=not batch_norm,
                              kernel_initializer="he_normal", name=f"{name}_conv{index}")(x)
            x = normalize(x, f"{name}_conv{index}")
        return x

    def separable(x, width, name):
        for index in range(1, blocks + 1):
            x = layers.DepthwiseConv2D(kernel_size, padding="same", use_bias=not batch_norm,
                                       depthwise_initializer="he_normal", name=f"{name}_{index}_dw")(x)
            x = normalize(x, f"{name}_{index}_dw")
            x = layers.Conv2D(width, 1, use_bias=not batch_norm, kernel_initializer="he_normal",
                              name=f"{name}_{index}_pw")(x)
            x = normalize(x, f"{name}_{index}_pw")
        return x

    inputs = keras.Input(parameters.input_shape, name="tiles")
    x = full(inputs, widths[0], "enc0")
    skips = [x]
    x = layers.MaxPooling2D(2, name="enc0_pool")(x)
    for level in range(1, depth):
        x = separable(x, widths[level], f"enc{level}")
        skips.append(x)
        x = layers.MaxPooling2D(2, name=f"enc{level}_pool")(x)
    x = separable(x, widths[depth], "bottleneck")
    for level in reversed(range(depth)):
        width = widths[level]
        x = layers.UpSampling2D(2, interpolation="bilinear", name=f"dec{level}_up")(x)
        x = layers.Conv2D(width, 1, use_bias=not batch_norm, kernel_initializer="he_normal",
                          name=f"dec{level}_up_pw")(x)
        x = normalize(x, f"dec{level}_up_pw")
        x = layers.Concatenate(name=f"dec{level}_skip")([x, skips[level]])
        x = full(x, width, "dec0") if level == 0 else separable(x, width, f"dec{level}")
    outputs = layers.Conv2D(parameters.number_of_classes, 1, activation=activation, name="output")(x)
    return keras.Model(inputs, outputs, name="small_hnet")
