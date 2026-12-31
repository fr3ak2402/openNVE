# Neural networks

The `opennve.networks` module builds, loads, saves and converts the neural networks that [agents](agents.md) run. It contains:

- a **registry of architectures** (built in: `UNet`), extendable with your own architectures,
- `Network`: a Keras model with building, loading (including custom layers), saving, weights, `predict` and TensorFlow Lite export with quantization,
- `NeuralEngine`: a collection of named networks, for instance to transfer weights from one network to another,
- `representative_dataset`: sample tiles from frames, RAW files or cameras for int8 quantization.

Networks need TensorFlow (Keras 3). For Python 3.14 this is currently `pip install tf-nightly`, see [Agents – Installation](agents.md#installation). TensorFlow is imported only when a network is built or loaded, `import opennve` works without it.

## Quick start

```python
import opennve

parameters = opennve.NetworkParameters(number_of_classes=3, tile_height=80, tile_width=80, channels=2)

# build, train (with Keras), save
network = opennve.Network.build("UNet", parameters, name="unet")
network.summary(expand_nested=True)
network.model.compile(...)          # network.model is the Keras model
network.model.fit(...)
network.save("models/unet.keras")

# load and use
network = opennve.Network.load("models/unet.keras")
outputs = network.predict(frame)    # tiles of a frame, padded to 80 x 80 -> (tiles, 80, 80, 3)

# TensorFlow Lite for the agents (LiteRT)
tiles80 = opennve.load_frame_config("frames.json", "tiles80")
with opennve.open_raw("recording.raw") as raw:
    dataset = opennve.representative_dataset((raw, tiles80), input_shape=parameters.input_shape)
network.to_tflite("models/unet_int8.tflite", "int8", representative_dataset=dataset)
```

## `NetworkParameters`

| Field | Default | Description |
|---|---|---|
| `number_of_classes` | – | Output channels (classes), for instance 3: background, noise, insect |
| `tile_height`, `tile_width` | `80` | Input size, usually the tile size of the [frame configuration](frames.md) |
| `channels` | `2` | Input channels: 2 for both polarities (frame tensors are height × width × 2) |

`NetworkParameters.from_dict(...)` also accepts the upper-case names `NUMBER_OF_CLASSES`, `TILE_HEIGHT`, `TILE_WIDTH`, `CHANNELS`. `parameters.input_shape` is `(tile_height, tile_width, channels)`.

## Architectures

`opennve.list_networks()` lists the registered architectures. Built in:

### `UNet`

A U-Net for semantic segmentation (one class per pixel): `layer_depth` encoder blocks (two convolutions with batch normalization and LeakyReLU, max pooling; the number of filters doubles per level, at most 512), a bottleneck, `layer_depth` decoder blocks (convolution and transposed convolution, with dropout in the first `layer_depth - 2` blocks) with skip connections, two output convolutions and a 1 × 1 convolution with one channel per class.

```python
network = opennve.Network.build(
    "UNet", parameters,
    layer_depth=4, filters_orig=16, kernel_size=3, batch_norm=True, final_activation="linear",  # defaults
)
```

`final_activation="linear"` returns logits (for losses such as `SparseCategoricalCrossentropy(from_logits=True)`); the agent then applies the softmax (`"activation": "softmax"`, see [segmentation](agents.md#segmentation)).

The layers `UNet`, `UNetConvBlock` and `UNetDeconvBlock` are in `opennve.networks.unet`. They are Keras serializable; models saved with these classes from your own project (registered as `Custom>UNet`, ...) load with openNVE without further changes.

### `Small_UNet`

A small U-Net for slow CPUs (Raspberry Pi) and edge accelerators: per level two 3 × 3 convolutions with batch normalization and ReLU, max pooling, a bottleneck, and decoder levels with a 2 × 2 transposed convolution and skip connections, then a 1 × 1 convolution with one channel per class. Only standard Keras layers: the model loads without custom objects, converts well to int8 and suits Hailo and the Kria DPU. The tile size must be divisible by `2 ** depth` (80 × 80 with 3 levels: yes).

```python
network = opennve.Network.build(
    "Small_UNet", parameters,
    filters=16, depth=3, kernel_size=3, batch_norm=True, final_activation="sigmoid", max_filters=256,
    stem_stride=1, stem_head="bilinear",  # defaults
)
```

`stem_stride=2` (or 4) makes the network work at half (a quarter) of the tile resolution: a strided convolution first, then the U-Net on the 40 × 40 image (the tile size must then be divisible by `stem_stride * 2 ** depth`). `stem_head` brings the output back to the tile size: `"bilinear"` (the output convolution on the small image, then bilinear upsampling; the fastest, the masks are a bit smoother) or `"refine"` (a transposed convolution back to 80 × 80, then the output convolution with `kernel_size` on it together with the input, so that the mask follows the events pixel by pixel).

On a CPU, a small network costs mostly per pixel (memory traffic, one call per layer), not per multiply-add: int8 kernels on ARM and x86 work on channels in groups of 8 or 16, so 6 filters cost about as much as 8. Fewer pixels help more than fewer filters. int8, one thread, x86 (measure on the target computer):

| Network | Multiply-adds | Time per tile |
|---|---|---|
| `Small_UNet` 8 filters | 57 M | 1.46 ms |
| `Small_UNet` 6 filters | 32 M | 1.45 ms |
| `Small_UNet` 8, `stem_stride=2`, `"refine"` | 17 M | 0.80 ms |
| `Small_UNet` 8, `stem_stride=2`, `"bilinear"` | 15 M | 0.46 ms |
| `Small_UNet` 16, `stem_stride=2`, `"bilinear"` | 60 M | 0.60 ms |

How much less it computes depends on the network it replaces (multiply-adds per 80 × 80 tile):

| Network | Multiply-adds |
|---|---|
| `UNet` 32 filters / 4 levels / 4 × 4 | 1528 M |
| `UNet` 16 / 4 / 3 × 3 (the defaults of `Network.build("UNet")`) | 216 M |
| `Small_UNet` 16 / 3 / 3 × 3 (defaults) | 226 M |
| `Small_UNet` 12 / 3 / 3 × 3 | 127 M |
| `Small_UNet` 8 / 3 / 3 × 3 | 57 M |

`opennve train` prints both numbers for your agent. Train it with [`opennve train`](#training-a-smaller-network-opennve-train).

### `Small_MNet`

The layout of the `Small_UNet` with MobileNet-style convolutions: after a first full 3 × 3 convolution (the input has only 2 channels), every 3 × 3 convolution is split into a 3 × 3 depthwise convolution (one filter per channel) and a 1 × 1 pointwise convolution that mixes the channels, each with batch normalization and ReLU6 (int8 friendly). The decoder upsamples bilinearly with a 1 × 1 convolution (`upsample="bilinear"`, default) or with a 2 × 2 transposed convolution (`"transpose"`). For the same computation it keeps about twice the filters of a `Small_UNet`.

```python
network = opennve.Network.build(
    "Small_MNet", parameters,
    filters=16, depth=3, kernel_size=3, blocks=2, upsample="bilinear", batch_norm=True,
    final_activation="sigmoid", max_filters=256,  # defaults
)
```

| Network (80 × 80 tiles) | Multiply-adds | Weights | One CPU thread, float32, x86 (relative) |
|---|---|---|---|
| `Small_UNet` 8 filters | 57 M | 122 000 | 1.0 |
| `Small_MNet` 16 filters | 45 M | 72 000 | 0.65 |
| `Small_MNet` 12 filters | 27 M | 43 000 | 0.52 |
| `Small_MNet` 8 filters | 14 M | 21 000 | 0.34 |

Depthwise convolutions use a CPU less well per multiply-add than full ones, so the time falls less than the multiply-adds; measure on the target computer (int8 on ARM can behave differently). `blocks=1` (one separable convolution per level) makes it smaller still. Train it with `opennve train --network Small_MNet`.

### `Small_HNet`

A hybrid of `Small_UNet` and `Small_MNet`: full 3 × 3 convolutions at the first level (full tile resolution, where the mask has to follow single events; `top_blocks` per side), MobileNet-style separable convolutions in the deeper levels, which are cheap at low resolution and can therefore be wide and deep (context tells an insect from noise), bilinear upsampling with a 1 × 1 convolution, ReLU6. The tile size must be divisible by `2 ** depth` (80 × 80 with 4 levels: yes).

```python
network = opennve.Network.build(
    "Small_HNet", parameters,
    filters=16, deep_filters=32, depth=4, top_blocks=1, blocks=2, kernel_size=3, batch_norm=True,
    final_activation="sigmoid", max_filters=256,  # defaults
)
```

`filters`: channels of the first level; `deep_filters`: of the second, doubled per level (at most `max_filters`). int8, one thread, x86:

| Network | Multiply-adds | Weights | Time per tile |
|---|---|---|---|
| `Small_UNet` 8 filters | 57 M | 122 000 | 1.42 ms |
| `Small_MNet` 16 filters | 45 M | 72 000 | 1.69 ms |
| `Small_HNet` defaults | 73 M | 268 000 | 1.33 ms |

Train it with `opennve train --network Small_HNet`.

### Adding an architecture

```python
import keras
import opennve

@opennve.register_network("TinyNet")
def build_tiny_net(parameters: opennve.NetworkParameters, filters: int = 8):
    inputs = keras.Input(parameters.input_shape)
    x = keras.layers.Conv2D(filters, 3, padding="same", activation="relu")(inputs)
    outputs = keras.layers.Conv2D(parameters.number_of_classes, 1)(x)
    return keras.Model(inputs, outputs)

network = opennve.Network.build("TinyNet", parameters, filters=16)
```

Architectures from other code (for instance the HSNR U-Net) are registered the same way:

```python
from resources.hsnr.unet import unet as hsnr_unet

@opennve.register_network("HSNR_UNet")
def build_hsnr_unet(parameters, **options):
    inputs = keras.Input(parameters.input_shape)
    outputs = hsnr_unet(inputs, kernel_size=3, batch_norm=True, out_channels=parameters.number_of_classes,
                        layer_depth=4, filters_orig=16, final_activation="linear")
    return keras.Model(inputs, outputs)
```

### Custom layers

Keras needs the classes of custom layers to load a saved model. Register them once; `Network.load` and the agents pass them to `keras.models.load_model` automatically:

```python
opennve.register_custom_objects({"MyLayer": MyLayer}, package="Custom")
```

`package` is the package the class was registered with in `@keras.saving.register_keras_serializable(package=...)` (`"Custom"` by default).

### Lambda layers

Keras stores the function of a `Lambda` layer as Python bytecode. Bytecode loads only with the
Python version that saved the file, and only with `safe_mode=False`. A `.keras` file with Lambda
layers saved with Python 3.14 therefore does not load with 3.13 or 3.15, for instance on a
Raspberry Pi or a Kria board. openNVE loads Lambda layers whose name matches a registered
replacement as a regular layer instead, with any Python version and in safe mode. Built in:
`resize_to_same<n>` of the HSNR U-Net (resizes the first input to the height and width of the
second). Other Lambda layers:

```python
import keras, opennve

@keras.saving.register_keras_serializable(package="mine")
class AddOne(keras.layers.Layer):
    def call(self, x):
        return x + 1

opennve.register_lambda(r"add_one\d*", AddOne)   # Lambda layers named add_one, add_one2, ...
```

Lambda layers without a replacement still need `safe_mode=False` (`Network.load(path,
safe_mode=False)`, or `"safe_mode": false` in the agent configuration) and the same Python version.

## `Network`

| Method / attribute | Description |
|---|---|
| `Network.build(architecture, parameters, name=None, **options)` | New network of a registered architecture |
| `Network.load(path, name=None, safe_mode=True, custom_objects=None, compile=False)` | Loads a `.keras` / `.h5` model |
| `Network(model, name=None)` | Wraps an existing Keras model |
| `model` | The Keras model (for `compile`, `fit`, ...) |
| `save(path)` | Saves the model (`.keras`) |
| `load_weights(path)` / `save_weights(path)` | Weights only (`.weights.h5`) |
| `summary(expand_nested=False)` | Keras summary |
| `predict(data, batch_size=None)` | `model.predict` on a batch, a list of tiles or a frame (tiles are padded to the input size) |
| `input_shape`, `output_shape` | Shapes including the batch dimension |
| `get_weights()` / `set_weights(weights)` | Weight arrays |
| `compare_weights(other)` | `WeightComparison` (see below) |
| `transfer_weights_from(source, method="hsnr_unet", **options)` | Copies weights from another network (`method="auto"`: any network with the same layers) |
| `to_tflite(path, quantization="none", representative_dataset=None)` | TensorFlow Lite export |
| `agent(name=None, **settings)` | [Agent](agents.md) that runs this network directly |

## TensorFlow Lite export and quantization

```python
network.to_tflite("unet.tflite")                                    # float32
network.to_tflite("unet_float16.tflite", "float16")
network.to_tflite("unet_int8.tflite", "int8", representative_dataset=dataset)
```

| `quantization` | Result |
|---|---|
| `none` | float32 model without optimization |
| `dynamic` | Dynamic range quantization: int8 weights, float32 inputs and outputs |
| `float32` | Default optimization with float32 types. TensorFlow treats this like `dynamic` (int8 weights) |
| `float16` | float16 weights (half the size, nearly the same results) |
| `float8_e4m3fn`, `float8_e5m2` | float8 weights (experimental TensorFlow types) |
| `int8` | Full integer model: int8 weights, activations, inputs and outputs. Needs a representative dataset. Fastest on CPUs and the Raspberry Pi |

The agents quantize the inputs and dequantize the outputs of int8 models automatically.

### Representative dataset

int8 quantization needs example inputs to measure the value ranges. `opennve.representative_dataset` takes them from real data:

```python
dataset = opennve.representative_dataset((raw, tiles80), input_shape=(80, 80, 2), max_samples=200, min_events=1)
dataset = opennve.representative_dataset(list_of_frames, input_shape=(80, 80, 2))
dataset = opennve.representative_dataset(tiles)              # tiles or arrays
```

- `(source, frame_config)`: frames of a camera or RAW file built with that frame configuration,
- frames: their tiles (or the whole frame if it has no tiles); only tiles with at least `min_events` events,
- tiles or arrays (height × width × channels).

Smaller tiles are padded to `input_shape`. The samples are collected once; the returned function yields them as the converter expects.

## int8 models for the agents: `opennve quantize`

`opennve quantize` makes an int8 `.tflite` of an agent's Keras model from recordings with typical
data, usually the training data (HDF5 event files, `.raw`). It uses the agent's own frame
configuration and preprocessing, so the int8 model sees the same inputs as later in the
workflow. It always reports how close the int8 model is to the original on inputs it did not see.

```sh
# post-training quantization: round the finished network (seconds to minutes)
opennve quantize config/agents.json --agent prototyp --data "data/train/*.h5" --frames config/frames.json

# quantization aware training: train the U-Net further with the int8 rounding (as accurate as the float network)
opennve quantize config/agents.json --agent prototyp --data "data/train/*.h5" --frames config/frames.json \
    --qat --samples 50000 --epochs 10 --output models/unet_int8.tflite
```

```text
training      epoch: loss (difference of the logits, relative), same class as the float network (in the training, with simulated int8)
    0: -, 91.741 %, class 2 IoU 12.6 %
    1: 0.00231, 99.952 %, class 2 IoU 79.0 %
    ...
int8 .tflite  (LiteRT, as openNVE runs it) compared with the original on other inputs:
agreement     99.95 % of the pixels / inputs have the same class as with the original model
class 2       IoU 80.7 %, found 92.0 % of 4285 pixels of the original
```

**Post-training quantization** (without `--qat`) measures the value ranges on `--samples` inputs
(default 500) and rounds the float network to int8. This is enough for robust networks. For the
U-Net it is not: its errors add up from layer to layer (on the test data only about 60 % of the
insect pixels stay the same), and `opennve quantize` warns about this.

**Quantization aware training** (`--qat`) works with the opennve `UNet` and with functional
U-Nets that use the layer names `enc_conv0-1` ... `dec_output`, such as the HSNR U-Net
(`unet_float32.keras` of embedded-unet). The latter are copied into the opennve `UNet`
automatically, after checking that both give the same outputs. QAT trains the network further with
the int8 rounding in the forward pass (`opennve.networks.qat`):

- The batch normalization is folded into the convolutions, as the TensorFlow Lite export does it.
- The weights are rounded per output channel.
- Every activation is rounded to 256 steps in the range measured on the training inputs.
- The output convolution stays float32. It decides the class from small differences between
  large values, and costs almost nothing.

The teacher is the current float network (distillation). The int8 network learns to give the same
classes as the float network on the recordings, so no labels are needed and the result is measured
against the network you use today:

- The loss compares the logits (the values before the softmax / sigmoid), relative to their
  spread: 0.01 means the int8 network's logits are off by a tenth of their usual size. The
  probabilities would be a poor target when the float network is unsure (probabilities close
  together): their cross entropy can not fall below the float network's own uncertainty, so it
  barely moves, while the classes still depend on small differences of the logits.
- Before the training two lines check the starting point: `without the 8 bit rounding` must give
  100 % (else the model contains something the int8 copy lacks), and `float network: highest
  probability` shows how sure the float network is. A low value (for three classes, below about
  60 %) means its classes depend on small differences, which 8 bit rounding easily changes;
  check then that the agent's inputs are prepared as in the training of the network.
- Half of the training inputs are tiles in which the float network finds one of the agent's
  `target_classes` (`--target-share`, default 0.5 with HDF5 recordings; 0: all at random). Rare
  classes such as insects are otherwise in very few of the inputs, and the network has few
  examples to learn them from. Of one time window at most 16 such tiles are taken, so they come
  from many different windows. The comparison inputs stay at random: they show how the int8 network
  does on typical data. If the float network hardly finds the classes, the search stops after 500
  windows without one and reports how many it found.
- Pixels of the agent's `target_classes` count `--target-weight` times (default 10). They are
  rare and matter most. Pixels the float network *or* the int8 network gives a target class count,
  so a falsely marked pixel costs as much as a missed one. For very rare classes (insects at about
  0.1 % of the pixels) a weight of 100 works better.
- After every epoch the classes are compared on `--validation` other inputs (default 1000). The
  best epoch is kept, judged by the IoU of the target classes.
- The ranges of the activations are fixed from the calibration (up to 2048 inputs). This trains
  more steadily with sparse event data. Before the training four choices are compared on the
  validation inputs: minimum / maximum, or the percentiles 99.999 / 99.99 / 99.9 (they cut off
  rare outliers, which makes the steps finer for the usual values; but insects can be such
  outliers). The one that keeps the target classes best is used.

| Option | Default | Meaning |
|---|---|---|
| `--samples` | 500 (QAT 20000) | inputs for the calibration / the training, chosen at random from all recordings |
| `--validation` | 200 (QAT 1000) | other inputs for the comparison |
| `--sampling` | `auto` | `random` (default for HDF5): time windows at random places, read directly; fast also for very large files (hundreds of GB), at most 16 tiles per window. `sequential` (default for `.raw`): every `--stride`-th window of the whole files |
| `--stride` | 5 | sequential: use every n-th time window (`--window-ms`, default 40) |
| `--width`, `--height` | from the file | sensor size if the HDF5 file does not store it (else estimated from 64 samples) |
| `--max-windows` | all | read at most this many windows (quick trial runs) |
| `--epochs`, `--batch-size`, `--learning-rate` | 5, 32, 1e-4 | QAT: passes, inputs per step, start of the cosine-decaying learning rate |
| `--target-weight` | 10 | QAT: weight of the target-class pixels |
| `--int8-io` | off | int8 inputs / outputs too (default float32; openNVE converts either way) |
| `--output` | `<model>_int8.tflite` | the int8 model |

More inputs and epochs bring the int8 network closer to the float network. Aim for an agreement
of 99.9 % or more and a target-class IoU close to 100 %. The time per input is about that of the
float network on the CPU, times three per epoch; a GPU (TensorFlow with CUDA) is much faster. The
int8 model runs like every `.tflite` (`"model": "models/unet_int8.tflite"`), and
`opennve benchmark` compares it with the float model. In Python:
`opennve.quantize_agent(config, recordings, frame_config, output, qat=True, epochs=10)`.

## Training a smaller network: `opennve train`

Trains a new network (default `Small_UNet`) for an agent, so that it can replace the agent's model: the same tiles, preprocessing, classes and target class. The training tiles come from time windows at random places of HDF5 recordings (a 300 GB file needs only the windows that are used); per tile the pixels with events of the target labels (`--labels`) are noted. What the network learns (`--target`):

- **`both`** (default with `--teacher`): where the labels mark the object, the pixel is the agent's target class (for instance 2 = insect); where they do not, it is not, whatever the teacher says. The other classes (for instance noise, which the labels of a foreground set do not have) come from the teacher, the larger network (the original `.keras` of the agent).
- **`labels`**: target class where labeled, class 0 elsewhere.
- **`teacher`**: the teacher's outputs only (distillation; no labels needed).

```bash
opennve train config/agents.json --agent prototyp_float16 --frames config/frames.json \
  --data "/Volumes/Dock/DVS Data/StereoInsect_FG-Seg/left/synthetic_data.h5" --labels 1 \
  --teacher models/unet_trained.keras --output models/small_unet
```

Against false alarms in busy scenes:

- 30 % of the tiles contain target labels (`--target-share`); of the others, half are the **busiest tiles without an object** of their window (`--hard-negatives 0.5`: most events, such as noise, plants in the wind), the rest random. Random empty tiles alone are mostly easy and teach little about false alarms.
- Target pixels count once in the loss (`--target-weight 1`): a higher weight makes the network mark the target class whenever in doubt, and then needs a threshold that suits only some recordings.
- A loss per tile (`--tile-weight 1`): the highest target probability of a tile against whether the tile contains the object, so that single false pixels in an empty tile cost as much as a missed object.

10 % of the tiles are held out: after every epoch the network is checked there, against the labels (IoU of the target class, labeled tiles found, tiles without labels marked, all tiles marked) and against the teacher; the best epoch is kept. The teacher's own scores on the same tiles are shown for comparison. Defaults: 60 000 tiles, 10 epochs, batch 64, learning rate 1e-3 (cosine decay). The network options go with `--set` (`--set filters=8 --set depth=3`), another architecture with `--network`.

The result: `<output>.keras`, `<output>.tflite` (float32), `<output>_float16.tflite` (half the size; on a CPU computed in float32 as well) and `<output>_int8.tflite` (int8 weights and activations, float inputs and outputs; usually the fastest on ARM CPUs). The report also gives the multiply-adds per tile of the new network and of the agent's model. Put one of the files as `"model"` of the agent (or of a copy of it) and compare on the target computer with `opennve benchmark` / `benchmark-workflow`; check the detections with `opennve evaluate` on a labeled recording. Needs TensorFlow (`pip install "opennve[tensorflow]"`); a Mac with Apple silicon trains a Small_UNet on 60 000 tiles in minutes.

## Models for Hailo and Kria: `opennve compile`

`opennve compile` makes a compiled model for an accelerator from the agent's float model (`.keras`
/ `.h5`, SavedModel or a float `.tflite`) and recordings, like `opennve quantize`: the vendor's
compiler quantizes the network to 8 bit with inputs of your recordings (the agent's frame
configuration and preprocessing) and compiles it for the chip.

| `--target` | Chip, boards | Compiler | Model |
|---|---|---|---|
| `hailo8l` | Hailo-8L: Raspberry Pi AI Kit, AI HAT+ 13 TOPS | Hailo Dataflow Compiler 3.x | `.hef` |
| `hailo8` | Hailo-8: AI HAT+ 26 TOPS, M.2 / PCIe | Hailo Dataflow Compiler 3.x | `.hef` |
| `hailo10h` | Hailo-10H: AI HAT+ 2, M.2 | Hailo Dataflow Compiler 5.x | `.hef` |
| `hailo15h`, `hailo15m`, `hailo15l` | Hailo-15 vision processors | Hailo Dataflow Compiler 5.x | `.hef` |
| `kria` | DPU of AMD Kria boards (DPUCZDX8G B4096): KV260, KR260, K26 / K24 | Vitis AI 3.5 (TensorFlow 2) | `.xmodel` |

```sh
opennve compile --status                     # targets and the compilers that were found
opennve compile config/agents.json --agent prototyp --target hailo8l --data "data/train/*.h5" --frames config/frames.json
opennve compile config/agents.json --agent prototyp --target kria --data "data/train/*.h5" --frames config/frames.json
```

The report (numbers for illustration):

```text
agent prototyp: Hailo-8L model models/unet_hailo8l.hef
  compiler:     Hailo Dataflow Compiler 3.31.0
  input:        80 x 80 x 2
  inputs:       500 calibration, 200 comparison (1043 windows of 3 recording(s))
  agreement:    99.71 % of the classes equal to the float model
  class 2:      IoU 96.3 %, found 97.8 % of 1520 pixels
```

**Linux x86_64 only.** The compilers exist only for Linux on x86_64 (not for macOS, Windows or
ARM): compile on a Linux PC and copy the model to the board. They need a Python of their own, which
is not the Python of openNVE (the Dataflow Compiler 3.x runs with Python 3.8 – 3.10, 5.x up to
3.12; Vitis AI 3.5 with the Python 3.8 of its conda environment). openNVE starts them as a separate
process with that Python:

- **Hailo:** install the Dataflow Compiler (free account at the
  [Hailo Developer Zone](https://hailo.ai/developer-zone/), wheel `hailo_dataflow_compiler-*.whl`)
  into a virtual environment, for instance `~/hailo-dfc`, and give its Python:
  `--compiler-python ~/hailo-dfc/bin/python` or `export OPENNVE_HAILO_PYTHON=~/hailo-dfc/bin/python`.
  The version decides the chips: 3.x for Hailo-8 / 8L, 5.x for Hailo-10H / 15.
- **Kria:** Vitis AI 3.5 with TensorFlow 2 (`vitis-ai-tensorflow2` conda environment; on a Linux
  PC with the [Vitis AI](https://xilinx.github.io/Vitis-AI/3.5/html/) installation). openNVE finds
  `/opt/vitis_ai/conda/envs/vitis-ai-tensorflow2/bin/python` itself, otherwise give it with
  `--compiler-python` or `OPENNVE_VITIS_PYTHON`. `vai_c_tensorflow2` must be next to that Python
  or on the PATH. `--arch` selects another DPU (default: the `arch.json` of the KV260,
  DPUCZDX8G B4096, also for the KR260 and the K26 / K24 SOMs).

Without a compiler openNVE finds Pythons on the PATH and says what is missing.

**What happens.** openNVE writes the float model as `.tflite` with the fixed input size of the
agent (tile or frame), and the calibration and comparison inputs as `.npy`. The Hailo compiler
gets the `.tflite` (parse, optimize with the calibration inputs, compile). Vitis AI 3.5 quantizes
only tf.keras 2 functional models and cannot load Keras 3 models, so openNVE describes the network
as a graph of standard layers (`graph.json`, `weights.npz`: convolutions with the batch
normalization folded in, transposed convolutions, pooling, concatenation, activations) and the
Python of Vitis AI rebuilds it with its tf.keras, quantizes it and compiles it with
`vai_c_tensorflow2`. The comparison inputs run on the quantized emulator (Hailo) or the quantized
network (Vitis AI) and are compared with the agent's float model, as for `opennve quantize`.

**For the DPU.** The final softmax or sigmoid is left out of the `.xmodel` (it would run on the
CPU and split the model): set it in the agent's `"prediction"` (`"activation": "softmax"`). The DPU
runs LeakyReLU only with the slope 0.1; other slopes (the openNVE U-Net uses 0.3) run on the CPU and
split the model, and openNVE-vitis runs models with exactly one DPU subgraph. The report says so
and counts the subgraphs (with `xir` of Vitis AI); for the DPU train the network with LeakyReLU 0.1.

| Option | Default | Meaning |
|---|---|---|
| `--target` | – | chip (table above) |
| `--compiler-python` | see above | Python with the compiler |
| `--samples`, `--validation` | 500, 200 | calibration inputs, comparison inputs |
| `--optimization-level` | the compiler's | Hailo: 0..4 (above 1 the compiler wants a GPU) |
| `--compression-level` | the compiler's | Hailo: 0..5 (4 bit weights) |
| `--arch` | KV260 | Kria: `arch.json` of the DPU |
| `--keep` | – | folder for the intermediate files (float `.tflite`, graph, inputs, quantized model, Hailo `.har`) |
| `--output` | `<model>_<target>.hef` / `.xmodel` | the compiled model |
| `--sampling`, `--stride`, `--window-ms`, `--max-windows`, `--width`, `--height`, `--seed` | as `opennve quantize` | choice of the inputs |

The compiled model runs with the plugin [hailo](accelerators.md#hailo) or
[vitis](accelerators.md#amd-kria-dpu) on the board: `"model": "models/unet_hailo8l.hef"`. In
Python: `opennve.compile_agent(config, recordings, frame_config, "hailo8l", compiler_python=...)`
and `opennve.compile_report(report)`; `opennve.compiler_status()` shows the compilers.

## Looking inside a network: `opennve network`

`opennve network` shows the layers of a model, how they are connected, and their weights and
biases. [NeuroFlow](https://github.com/fr3ak2402/NeuroFlow) shows the same as a graph (page
*Networks*).

```sh
opennve network models/unet.keras                        # all layers: type, output shape, parameters, inputs
opennve network models/unet.keras --layer conv2d_1       # one layer: configuration and weight statistics
opennve network models/unet.keras --layer conv2d_1 --values bias
opennve network models/unet_int8.tflite --json           # everything as JSON
```

```text
conv2d_1 (Conv2D), output [None, 80, 80, 16], 2,320 parameters
  inputs      leaky_re_lu
  filters     16
  kernel_size [3, 3]
  padding     same
  kernel      3x3x16x16 float32: min -25.32, max 23.61, mean -0.003342, std 1.4
  bias        16 float32: min -0.1364, max 0.02304, mean -0.00951, std 0.04095
```

| Format | What is shown |
|---|---|
| `.keras`, `.h5` (model), SavedModel | the layers with their configuration and weights. Layers connected in Python code (subclassed models such as `UNet`) are traced: the network runs once on zeros and records which layer, `concat`, `add` or `resize` gets which tensors, so the skip connections appear too |
| `.tflite` | the operators (`CONV_2D`, `CONCATENATION`, `QUANTIZE`, …) and their constant tensors; int8 weights with their scale and zero point, as float values |
| `.weights.h5`, `.h5` from `save_weights` | the layers with weights in order; a weight file has no connections |

In Python:

```python
view = opennve.inspect_network("models/unet.keras")
summary = view.summary()          # layers, inputs (connections), output shapes, parameters, weight statistics and histograms
kernel = view.values("conv2d_1", "kernel")   # numpy array
print(opennve.network_report(summary))
```

## `NeuralEngine`

A collection of named networks:

```python
engine = opennve.NeuralEngine(model_directory="models")

engine.add_network("unet", "UNet", parameters=parameters)          # build
engine.add_network("hsnr", path="models/hsnr_unet.keras")          # load
engine.add(keras_model, name="other")                              # existing model

comparison = engine.transfer_weights("unet", "hsnr")               # hsnr -> unet
comparison.print()

engine.save("unet", "models/unet.keras")
engine.quantize("unet", "int8", representative_dataset=dataset)    # models/unet_int8.tflite
engine.summary("unet")
network = engine["unet"]                                           # by name or index (engine[0])
```

| Method | Description |
|---|---|
| `add_network(name, architecture=None, parameters=None, path=None, safe_mode=True, **options)` | Builds (architecture and parameters) or loads (path) a network |
| `add(network_or_model, name=None)` | Adds an existing `Network` or Keras model |
| `get(name_or_index)`, `engine[...]`, `names`, `networks`, `remove(...)` | Access |
| `save`, `load_weights`, `save_weights`, `summary` | As on `Network` |
| `quantize(name, quantization, path=None, representative_dataset=None)` | TensorFlow Lite export; default path `<model_directory>/<name>_<quantization>.tflite` (`<name>.tflite` for `none`) |
| `transfer_weights(destination, source, method="hsnr_unet", **options)` | Copies weights, returns a `WeightComparison` |
| `compare_weights(a, b)` | `WeightComparison` |

### Transferring weights

`opennve.transfer_weights(source, destination)` (command: [`opennve transfer`](cli.md#opennve-transfer-source))
copies trained weights into any network with the same layers and checks the result. This is the
way to use weights that come without the code that built them, or a network rebuilt with other
classes (a functional HSNR U-Net as the opennve `UNet`, and back):

```python
report = opennve.transfer_weights("unet_tiled.weights.h5", "UNet", reference="ORGIN_NET.keras",
                                  output="models/unet.keras")
print(report.text())
```

```text
source        unet_tiled.weights.h5
destination   UNet (80 x 80 x 2 -> 3 classes, layer_depth=4, filters_orig=16, kernel_size=3, batch_norm=True, final_activation=linear)
transferred   39 layers (114 weight arrays), paired in order per layer type
lambda layers resize_to_same0, resize_to_same1, resize_to_same2, resize_to_same3 loaded as portable layers
reference     ORGIN_NET.keras: same outputs (largest difference 0, outputs up to 836, 100.000 % same class)
saved         models/unet.keras
```

- **Sources:** a Keras model or `Network`, a `.keras` file, a Keras 3 `.weights.h5` file, or a
  Keras 2 `.h5` file (model or weights).
- **Destinations:** a Keras model or `Network`, a `.keras` file (its structure; its weights are
  replaced), or the name of a registered network. For `"UNet"` the options are read from the
  weights: depth, filters, kernel size, classes, input channels and batch normalization. The
  final activation and the input size come from the reference; otherwise give `input_size=(h, w)`
  and `options={...}`.
- **Pairing:** by name if the source has the names of the destination layers (models, Keras 2
  files); otherwise in order within each layer type (the 3rd `Conv2D` of the source goes into the
  3rd `Conv2D` of the destination, and so on). Every pair must have the same weight shapes, and
  every layer type the same number of layers; else the transfer stops with the difference
  (`match="name"` / `"order"` forces one way). Keras 3 `.weights.h5` files of subclassed models
  (nested by attribute names) only load into a model of the same classes.
- **Checks:** the result is compared with the reference (the source if it is a model, else
  `reference=`) on random sparse inputs like event frames. Weights that still have their initial
  values (every batch normalization at 1 / 0 / 0 / 1, every bias 0) are reported: they were
  saved before the trained weights were loaded. `report.ok` is false then, or if the outputs differ.

`TransferReport`: `ok`, `text()`, `to_dict()`, `layers`, `arrays`, `match`, `max_difference`,
`same_class`, `warnings`, `replaced_lambdas`, `output`, `model` (the destination Keras model).
`opennve.networks.read_weights(source)` reads the weights of any source as `WeightGroup`s
(`name`, `kind`, `arrays`).

`method="hsnr_unet"` copies the weights of a functional U-Net with the layer names `enc_conv{i}-1`, `enc_bn{i}-1`, `enc_conv{i}-2`, `enc_bn{i}-2`, `enc_convbtleneck-1/2`, `enc_bnbtleneck-1/2`, `dec_conv{i}-1`, `dec_bn{i}-1`, `dec_conv{i}-2` (transposed convolution), `dec_bn{i}-2`, `dec_out1`, `dec_out2`, `dec_output` (for instance the HSNR U-Net) into a network built with `UNet`. Options: `layer_depth=4`, `batch_norm=True`.

Other mappings:

```python
# layer by layer: {destination layer path: source layer name}
opennve.networks.transfer_weights_by_name(source_model, destination_model, {
    "u_net.encoder_blocks.0.conv1": "enc_conv0-1",
    "u_net.bottleneck.conv2": "enc_convbtleneck-2",
})

# or as a method for transfer_weights
@opennve.register_weight_transfer("my_mapping")
def my_mapping(source_model, destination_model, **options):
    ...
```

`WeightComparison`: `equal`, `max_difference`, `count_a`, `count_b`, `differences` (one `WeightDifference` per array: `index`, `shape_a`, `shape_b`, `max_difference`), `report()`, `print()`. The arrays are compared in the order of `model.get_weights()`, which can differ between architectures even if the weights were transferred correctly; comparing the outputs (`network.predict`) is the reliable check.

## Migration from the previous neural engine

| Previous code | openNVE |
|---|---|
| `NetworkParameters(NUMBER_OF_CLASSES, TILE_HEIGHT, TILE_WIDTH, CHANNELS)` | `opennve.NetworkParameters(number_of_classes, tile_height, tile_width, channels)` (or `from_dict` with the upper-case names) |
| `NetworkBuilder(parameters).build_network("UNet")` | `opennve.Network.build("UNet", parameters).model` |
| `NetworkBuilder(...).build_network("HSNR_UNet")` | Register the builder once (`register_network("HSNR_UNet")`, see above) |
| `NeuralNetwork(model, parameters=...)` / `NeuralNetwork(model, model_path=...)` | `Network.build(...)` / `Network.load(path)` |
| `predict_model(tiles)`, `get_model()`, `get_weights()` | `predict(tiles)`, `model`, `get_weights()` |
| `NeuralEngine.add_network(name, model, parameters)` / `(name, model, model_path=...)` | `engine.add_network(name, model, parameters=...)` / `(name, path=...)` |
| `NeuralEngine.get_network_list()` | `engine.networks` (or `engine.names`) |
| `network_options(index, path, save_model=True)` and the other flags | `engine.save(index, path)`, `load_weights`, `save_weights`, `summary` |
| `quantization_model(index, "int8", dataset)` (fixed output folder) | `engine.quantize(index, "int8", path=None, representative_dataset=dataset)` |
| `transfer_weights(destination, source, layer_depth, batch_norm)` | `engine.transfer_weights(destination, source, layer_depth=..., batch_norm=...)` |
| `compare_weights(old, new)` (prints) | `opennve.compare_weights(a, b).print()` |
| `Agent(model_path).predict(tile_dicts)` with class 2 pixels | Agent with `"task": "segmentation"`, see [Agents – Segmentation](agents.md#segmentation) |
