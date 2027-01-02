# Command line

After installation, the `opennve` command is available (or `python -m opennve`).

## `opennve list`

Shows the connected cameras.

```sh
opennve list
opennve list --config cameras.json   # with the names from the configuration
opennve list --json                  # as JSON
```

```text
SE1-S4     05110634   USB 3.0 SuperSpeed (5.0 Gb/s)    ok (left)
SE1-S4     05110636   USB 3.0 SuperSpeed (5.0 Gb/s)    ok (right)
```

If an error is shown instead of `ok`, the camera cannot be used, see [Troubleshooting](troubleshooting.md).

## `opennve template <model>`

Prints a complete configuration with all default values.

```sh
opennve template SE1-S4
opennve template SE1-S4 --serial 05110634 --name left > left.json
```

## `opennve frame-template`

Prints a frame configuration file (`{"frames": [...]}`) with one configuration, see [Frames and tiles](frames.md).

```sh
opennve frame-template --name tiles80 --width 1280 --height 720 --tiles 80 > frames.json
opennve frame-template --name recent --decay exponential
opennve frame-template --name binary --mode binary
```

Without `--width` / `--height` the sensor size is used, without `--tiles` the frame is not split.

## `opennve recording <file>`

Shows the information and statistics of a recording: `.raw` files and [HDF5 files](hdf5-files.md) (format, size, dataset, events, ON / OFF, time span, event rate, labels). `opennve raw` is the same command. Options: `--json`, `--width` / `--height`, `--format` (`.raw` without header), `--dataset` (HDF5).

```sh
opennve recording recording.h5
opennve recording recording.raw --json
```

## `opennve version`

Shows the version, the build number and the versions of the dependencies and of the optional extras (`--json` as JSON). `opennve --version` prints only the first line.

```text
openNVE 2.0.0 (build 351.2026)
  build date            2026-11-20T13:43:21+00:00
  neuromorphic_drivers  0.19.2
  Python                3.14.1
  platform              win32 AMD64
  numpy                 2.5.5
  OpenCV                5.1.0.95
  h5py                  3.14.0
  LiteRT                2.4.0
  flatbuffers           25.12.19
  optional (extras):
  TensorFlow            - (extra tensorflow)
  pandas                - (extra pandas)
  PyTables              - (extra pandas)
  hdf5plugin            - (extra hdf5)
  NPU Intel SDK         - (extra npu-intel)
  NPU Qualcomm SDK      - (extra npu-qualcomm)
```

The build number is `<day of year>.<year>` of the day the wheel was built (UTC), for instance `324.2026` for 20 November 2026.

## `opennve system`

Shows the computer: operating system, processor, CPU cores (and how many openNVE uses for automatic threads), RAM, GPUs and NPUs (`--json` as JSON).

```text
Ubuntu 24.04.1 LTS (x86_64), Python 3.14.1
  kernel                Linux 6.8.0-49-generic
  model                 LENOVO 21K5
  processor             AMD Ryzen 7 7840U w/ Radeon 780M Graphics
  logical CPUs          16
  physical cores        8
  usable by openNVE     16 (process)
  RAM                   30.6 GB (21.2 GB available)
  GPU                   AMD GPU (amdgpu) (512.0 MB, amdgpu)
  NPU                   AMD NPU (Ryzen AI) (amdxdna)
```

- `usable by openNVE` takes the process affinity and container CPU limits into account; the environment variable `OPENNVE_CPUS` overrides it.
- RAM: installed and available memory, plus the memory limit of a container.
- GPUs and NPUs are found through the operating system, without extra packages: on Linux `nvidia-smi`, `/sys/class/drm` (also Raspberry Pi, Mali, Jetson) and NPUs in `/sys/class/accel` (Intel AI Boost, AMD Ryzen AI), Hailo (Raspberry Pi AI Kit / HAT), Coral Edge TPU and Rockchip NPU; on macOS the GPU of the Mac and the Apple Neural Engine; on Windows the graphics adapters and the "compute accelerators" of the device manager (Intel AI Boost, AMD Ryzen AI, Qualcomm Hexagon).
- *model* is the computer: on a Mac the name of “About This Mac” with Apple's identifier, for instance `Mac Studio (2025) (Mac16,9)`; on a Raspberry Pi or a Kria board the board name.
- The last lines show what the installed LiteRT can use (the GPU via WebGPU / Metal and the NPU runtimes), PyTorch (CUDA, Apple MPS, Intel XPU) and HailoRT (Hailo devices for `.hef` models), see [GPU and NPU](accelerators.md).

## `opennve benchmark <agents.json>`

Runs an agent on the CPU, the GPU and the NPU with the same inputs and compares speed and results (see [GPU and NPU](accelerators.md)).

```sh
opennve benchmark config/agents.json --agent prototyp --recording data/rec.h5 --frames config/frames.json
opennve benchmark config/agents.json --devices cpu,gpu --inputs 256      # random inputs of the model's size
opennve benchmark config/agents.json --devices cpu,gpu,cpu+gpu           # also both at the same time
```

| Option | Description |
|---|---|
| `--agent` | Agent name (default: the first) |
| `--devices` | Devices to compare (default `cpu,gpu,npu`); `cpu+gpu` runs both at the same time, as a workflow with a device list |
| `--recording`, `--frames`, `--frame` | Take the inputs from a recording (tiles of its frames) |
| `--windows`, `--window-ms` | Number and length of the time windows read (default 20 × 40 ms) |
| `--inputs` | Number of inputs (default: all tiles of the windows, or 64 random inputs) |
| `--usage` | Also measure the CPU, GPU and RAM usage of each device (columns CPU, GPU, RAM) |
| `--usage-seconds` | With `--usage`: run each device at least this long for the measurement (default 2) |
| `--json` | Output as JSON |

## `opennve benchmark-workflow <workflows.json>`

Runs a workflow once per device setting of its agents (`cpu`, `gpu`, `gpu+cpu`, `npu`, `npu+cpu`) and
compares time, tiles per second and the written events; before that it measures the frames and the
model alone. See [whole workflows](accelerators.md#whole-workflows-opennve-benchmark-workflow).

```sh
opennve benchmark-workflow config/workflows.json --workflow insects --settings cpu,gpu,gpu+cpu --recording data/x.h5
opennve benchmark-workflow config/workflows.json --quick --skip-model   # a quick check: 10 blocks, no model measurement
opennve benchmark-workflow config/workflows.json --settings cpu,gpu --profile   # where each step spends its time
opennve benchmark-workflow config/workflows.json --settings gpu --batch-size 8,32,64,128   # the best batch size
opennve benchmark-workflow config/workflows.json --settings gpu --batch-size 64 --accelerator-threads 2,3,4
```

Every run writes `benchmark_<date>_<time>/report.txt`: the whole report as text (system, frames,
model, the time per step of each setting and, with `--profile`, the profiles). Send this file when
asking for help with the speed.

| Option | Meaning |
|---|---|
| `--workflow` | Workflow name (default: the default workflow) |
| `--settings` | Settings, comma separated (default: all this computer can run); `cpu` runs first as the reference |
| `--recording` | Recording instead of the path of the first step |
| `--precision` | GPU precision: `fp16` (default) or `fp32` (the results of the CPU) |
| `--cpus` | CPU cores to use (default: all) |
| `--quick` | Only the first 10 blocks of the source |
| `--skip-model` | Skip the frame and model measurements |
| `--usage` | Also measure the CPU, GPU and RAM usage of each setting (one sample per second) |
| `--profile` | Also measure where each step spends its time: the call stacks of all workflow threads are sampled every 5 ms; per step the busy share (against waiting for items) and the functions that ran (*self*) and that were on the stack (*total*). Time in C code (the model, numpy, OpenCV) counts for the Python function that called it. Per setting in `profile.txt`, all in `report.txt` |
| `--batch-size` | Inputs per model call to try, comma separated, for instance `8,32,64,128`: each setting runs once per batch size (`gpu b32`, ...; `batch_size` of the agents, default: as configured). On a GPU, larger batches mean fewer calls per frame; the best value depends on the model and the GPU |
| `--accelerator-threads` | Agent threads per GPU / NPU to try, comma separated, for instance `2,3,4`: each setting with an accelerator runs once per value (`gpu t3`, ...; `accelerator_threads` of the agent step, default automatic: 2 to 4 with LiteRT 2.5, see [GPU and NPU](accelerators.md)); the `cpu` setting runs once. More threads prepare the next windows while the accelerator computes |
| `--output` | Folder for `benchmark_<date>_<time>/` (default `output`) |
| `--json` | Print the report as JSON |

## `opennve tile-thresholds <workflows.json>`

How a higher tile threshold would change a workflow. A tile goes to the model only if it has at
least `min_events` events (frame configuration, `"tiles": {"size": 80, "min_events": 1}`); a
higher threshold sends fewer tiles to the model, but detections in the dropped tiles are lost.
The command runs the workflow once up to its agent, notes every tile's event count and what the
agent found in it, and computes for each threshold:

```bash
opennve tile-thresholds config/workflows.json --workflow insects --recording data/val_r_mixed_medium.h5
opennve tile-thresholds config/workflows.json --thresholds 2,5,10,20 --blocks 200
```

Output (the numbers are only an illustration):

```
min_events     tiles model work   saved  selected lost  pixels lost  blocks lost  empty windows
         1    156140     100.0%    0.0%      0   0.00%        0.00%            0              0
        10     98113      62.8%   37.2%      3   0.04%        0.01%            0            112
        ...
Highest threshold with no block lost: min_events 10 (model work 62.8 %)
```

- **model work**: tiles that go to the model, compared with the configured threshold; the agent
  step takes about as much less time.
- **selected lost**: tiles in which the agent found something (selected predictions), below the
  threshold; **pixels lost**: their target pixels.
- **blocks lost**: blocks the workflow's `require` step kept and would drop (with its
  `min_windows` and `min_pixels`).
- **empty windows**: windows without any tile left: no model call at all.
- Suggestions: the highest threshold that loses nothing, that loses no block, and that loses no
  block and at most 1 % of the selected tiles.

The numbers compare with what the model found, not with the truth: check a threshold with a
labeled recording (`opennve evaluate`). Thresholds below the configured one cannot be computed
(the model never saw those tiles); run with `"min_events": 1` to see all. `--output` (default
`output`) gets `tile_thresholds_<date>_<time>/` with `report.json` and `report.txt`;
`opennve.analyze_tile_thresholds()` returns the report.

## `opennve tile-filter train <workflows.json>`

Trains the [`tile_filter` step](workflows.md#processing): a small network in front of the agent
that drops the tiles in which the agent finds nothing. Per tile it notes nine numbers from the
events and learns which tiles to keep, either

- **from the agent** (`--target agent`, default): the tiles the agent selects. The workflow runs
  up to and with its agent, so the model runs on every training tile.
- **from the labels** (`--target labels`): the tiles with at least `--min-label-events` (default
  1) events labeled with one of `--labels` (default `2` = insect; 0 = void and 1 = noise are not
  targets). The workflow runs only up to the tiles, **without the model**: much quicker on large
  training data, and the filter learns the truth instead of the agent's mistakes. The recordings
  need the label column `l`.

The threshold is chosen so that at least `--recall` (default 0.995) of the targets are kept:

- with `--validation-recording` on recordings that were **not** used in training (for instance
  the validation recordings of the U-Net). The workflow runs there with its agent; with
  `--target labels` and labels in those recordings the threshold follows the labels, otherwise
  the tiles the agent selects. The report shows both: the labeled tiles kept and the share of the
  agent's selections kept (the rest are mostly its false alarms). If the validation recordings
  code their labels differently from the training data (for instance `1` = insect in a
  foreground segmentation set, `2` = insect with `1` = noise in the validation recording), give
  theirs with `--validation-labels`: `--labels 1 --validation-labels 2`.
- without it on the last 20 % of the blocks of each training recording.

```bash
# large labeled training data: 200 random files, 100 blocks from each, checked on a validation recording
opennve tile-filter train config/workflows.json --target labels --recording "data/train/**/*.h5" \
  --files 200 --sample 100 --validation-recording data/val_r_mixed_medium.h5

# from what the agent finds, on two recordings
opennve tile-filter train config/workflows.json --workflow insects --recording data/a.h5 data/b.h5
```

```
Learned from the labels: a tile is a target with at least 1 event(s) labeled 2.
Checked on recordings not used in training (val_r_mixed_medium.h5), with the agent.
  train          960000 tiles,  41210 with target labels: the filter keeps  22.1 % of the tiles and  99.55 % of these (185 dropped)
  valid. lab.    156140 tiles,   6120 with target labels: the filter keeps  21.4 % of the tiles and  99.51 % of these (30 dropped)
  valid. agent   156140 tiles,   7344 selected by the agent: the filter keeps  21.4 % of the tiles and  93.10 % of these (507 dropped)
Model work with the filter: 21.4 % of the tiles (validation recordings); min_events 17 would keep 88.0 % for the same recall.
Use it in the workflow, before the agent step: {"type": "tile_filter", "filter": "../models/tile_filter.json"}
```

(the numbers are only an illustration). A small, well spread sample is enough: the filter has
about 180 parameters, so many files with few blocks each (`--files`, `--sample`) teach it more
than many blocks of a few files. `--recording` takes files, folders (all `.h5` / `.hdf5` / `.raw`
below them) and glob patterns in quotes (`**` for any subfolder); `--files N` picks N of them at
random (the same ones every time); `--sample N` reads N blocks per file, spread over its whole
length (HDF5 files jump there directly; `--blocks N` instead reads the first N). Check the
workflow with the filter on a labeled recording (`opennve evaluate`) and compare the time
(`opennve benchmark-workflow`). Other options: `--workflow`, `--output` (default
`models/tile_filter.json` in the current folder; the printed step has the path relative to the
workflows file), `--cpus`, `--json`. `opennve.train_tile_filter()` returns the report.

## `opennve train <agents.json>`

Trains a new, smaller network (default `Small_UNet`) for an agent from labeled HDF5 recordings and / or its larger network (the teacher), and writes it as `.keras`, `.tflite`, `_float16.tflite` and `_int8.tflite`. See [Training a smaller network](networks.md#training-a-smaller-network-opennve-train).

```sh
opennve train config/agents.json --agent prototyp_float16 --frames config/frames.json --data "data/train/*.h5" --labels 1 --teacher models/unet_trained.keras --output models/small_unet
```

## `opennve quantize <agents.json>`

int8 TensorFlow Lite model of an agent's Keras model, calibrated (or with `--qat` trained) with
recordings, usually the training data; reports how close it is to the original. See
[int8 models for the agents](networks.md#int8-models-for-the-agents-opennve-quantize).

```sh
opennve quantize config/agents.json --agent prototyp --data "data/train/*.h5" --frames config/frames.json --qat --epochs 10
```

## `opennve compile <agents.json>`

Compiled model of an agent for Hailo (`.hef`: `--target hailo8l`, `hailo8`, `hailo10h`,
`hailo15h` / `m` / `l`) or the DPU of AMD Kria boards (`.xmodel`: `--target kria`), calibrated
with recordings; runs the vendor's compiler with its own Python (Linux x86_64 only) and reports
how close the quantized model is to the float one. `--status` shows the compilers that were found.
See [Models for Hailo and Kria](networks.md#models-for-hailo-and-kria-opennve-compile).

```sh
opennve compile --status
opennve compile config/agents.json --agent prototyp --target hailo8l --data "data/train/*.h5" --frames config/frames.json --compiler-python ~/hailo-dfc/bin/python
```

## `opennve rain [<recording> ...] [--rain ...] [--dry ...]`

Rain features of recordings per block (rate, coverage, alignment, angle, streaks, similarity,
motion, verticality, fall), as the workflow step
[rain](workflows.md#processing) measures them, and how many blocks the thresholds find rainy (with
and without hysteresis). With recordings with (`--rain`) and without rain (`--dry`): suggested
thresholds that separate them, and the step to copy. `--min-<feature>` (for instance
`--min-motion 0.5`) and `--max-angle` try other thresholds, `--off min_rate` switches one off,
`--csv` writes the features of every block.

```sh
opennve rain --rain "data/rain/*.h5" --dry "data/dry/*.h5" --block-ms 1000
opennve rain data/2026-12-05.h5 --min-motion 0.5 --csv rain.csv
```

`--model models/rain.json` judges the periods with a trained rain model (see `opennve rain-train`)
and, on recordings with a table of sections or event labels (or `--rain` / `--dry`), compares it
with the thresholds: precision, recall, F1, accuracy and the share judged rainy per rain intensity.

## `opennve rain-train [<recording> ...] [--validation ...] [--output models/rain.json]`

Trains a **rain model** for the workflow step [rain](workflows.md#processing): instead of
thresholds set by hand, a small neural network (numpy, no TensorFlow, a few microseconds per
period) learns from labeled recordings which periods are rainy, from the same features the step
measures. What is rain in the training data, per period (`--period-ms`, default 1000):

- recordings with a **table of sections** (HDF5 dataset `abschnitte` or `sections` with
  `t_start_us` / `start_us`, `t_ende_us` / `end_us`, `regen_mm_h` / `rain_mm_h`): a period inside
  a section with at least `--min-mm-h` of rain (default 0.01) is rainy, inside a dry section dry,
  across two sections it is left out;
- otherwise **event labels**: rainy if at least `--min-share` (0.05) of its events have a rain
  label (`--labels`, default 1);
- `--rain` / `--dry`: recordings that are rainy or dry throughout.

A new period starts every `--step-ms` (250: overlapping, four times the training data).
`--max-periods` takes at most that many per recording, the first ones; with `--spread` evenly
spread over each whole recording instead (HDF5 jumps to them), for instance a few hundred seconds
from an hour of recordings without rain as `--dry`. The model
is checked on `--validation` recordings (not used in training) or on the last 20 % of each
training recording, against the thresholds of the step without a model, and per rain intensity
(which light rain it still finds, and that dry sections stay at 0 %).

```sh
opennve rain-train data/rain_part1.h5 --validation data/rain_part2.h5 --output models/rain.json
```

```
openNVE rain model: periods of 1000 ms, a new one every 250 ms, MLP with 16 hidden units
                         precision   recall      F1  accuracy
  rain model                100.0%   100.0%  100.0%    100.0%
  thresholds (no model)     100.0%    73.3%   84.6%     88.6%
  judged rainy per rain intensity (dry sections: 0 mm/h, should be 0 %):
      mm/h  periods    model  thresholds
         0       20     0.0%        0.0%
         1        5   100.0%       20.0%
```

(simulated rain of the tests). Then in the workflow: `{"type": "rain", "model": "../models/rain.json"}`.
With TensorFlow installed it also writes the model as **TensorFlow Lite** next to it
(`models/rain.tflite`: 9 rain features in, the probability of rain out, the normalization built
in; `--no-tflite` leaves it out). `opennve.train_rain_model()` returns the model and the report.

**`--network cnn`:** a small convolutional network on **images of the events** instead of the
nine features, for rain that the features miss (rain in storm and wind against leaves moving in the
wind, for instance). Per period an image of the sensor at `--image` (320x180) with the count of
all events and `--slices` (8) short time slices of `--slice-ms` (10 ms), in which a drop is a short
streak and a leaf a blob; 5 strided convolutions (`--filters` 16), global pooling, one output.
About 40 M multiply-adds per period, trained with TensorFlow (`--epochs` 20, mirrored images,
the classes balanced, the best epoch on the validation periods). It writes `rain_cnn.json`
(give this to the step), `.keras`, `.tflite` and `_int8.tflite` (for a Raspberry Pi: the step takes
the `.tflite` files too, with the `.json` next to them). The images take memory: about 1 MB per
period at 320x180 (`--step-ms 500` or `--max-periods` for many recordings).

```sh
opennve rain-train "data/rain/*.h5" --validation "data/rain_check/*.h5" --network cnn --output models/rain_cnn.json
```

## `opennve rain-export <model.json> [--output model.tflite]`

Writes a rain model as TensorFlow Lite, for instance one trained without TensorFlow. The step
`rain` takes the `.tflite` as well (threshold and period from the `.json` of the same name);
`opennve.load_rain_model(path)` loads either.

## `opennve network <model>`

Shows the layers of a model (`.keras`, `.h5`, `.tflite`, SavedModel) or weight file (`.weights.h5`),
their connections, weights and biases; see [looking inside a network](networks.md#looking-inside-a-network-opennve-network).

| Option | Meaning |
|---|---|
| `--layer NAME` | One layer: configuration, inputs and statistics of its weights |
| `--values WEIGHT` | With `--layer`: print the values of a weight (name such as `kernel` or number) |
| `--unsafe` | Load Lambda layers without replacement |
| `--json` | Everything as JSON (with histograms of the weights) |

## `opennve evaluate <predictions> <reference>`

Compares the events a workflow found with a labeled HDF5 recording, event by event; see
[evaluating a workflow](workflows.md#evaluating-a-workflow-opennve-evaluate).

| Option | Meaning |
|---|---|
| `--labels 2` | Target labels of the reference, for instance `2` or `1,2` (default: every label other than 0) |
| `--predicted-labels 2` | Labels of the predictions that count as found (default: every label other than 0; without a label column every row) |
| `--bin-ms 1000` | Time bins of the report |
| `--start S`, `--end S` | Only this part of the reference (seconds), for instance the part the workflow processed |
| `--time-offset auto` | µs added to the predicted time stamps; `auto` also tries the time base that starts at 0 |
| `--any-polarity` | Match events without their polarity |
| `--sort` | Sort the reference by time (reads it at once) |
| `--output report.json` | Also save the report |
| `--json` | Output the report as JSON |

## `opennve transfer <source>`

Copies trained weights into another network with the same layers and checks them. Sources:
`.weights.h5`, `.h5`, `.keras`. Destination (`--to`): a `.keras` file or a network name (`UNet`:
options read from the weights). The result is compared with the source (if it is a model) or
`--reference`; exit status 1 if the outputs differ or the weights look untrained. See
[transferring weights](networks.md#transferring-weights).

```sh
opennve transfer unet_tiled.weights.h5 --to UNet --reference ORGIN_NET.keras --output models/unet.keras
opennve transfer ORGIN_NET.keras --to UNet --output models/unet.keras
opennve transfer unet_tiled.weights.h5 --to UNet --input 80x80 --set final_activation=softmax --output models/unet.keras
```

Options: `--match auto|name|order`, `--input HxW`, `--set key=value` (options of a network given by
name), `--unsafe` (load Lambda layers without a replacement), `--json`.

## `opennve workflow run|list|threads <file>`

Runs or lists the [workflows](workflows.md) of a workflow configuration file, or shows the threads of every step on this machine.

```sh
opennve workflow threads workflows.json --name main_mh    # threads for the CPU cores of this machine
opennve workflow threads workflows.json --cpus 4          # ... for a machine with 4 cores
opennve workflow list workflows.json
opennve workflow run workflows.json                       # default workflow; 'stop' + Enter or Ctrl+C stops
opennve workflow run workflows.json --name insects_raw --duration 60 --debug
```

| Option | Description |
|---|---|
| `--name` | Workflow name (default: the workflow with `"default": true`, or the only one) |
| `--duration` | Stop after this many seconds |
| `--debug` | Print the steps and the statistics |
| `--no-input` | Do not read `stop` from the console (for scripts and services) |
| `--cpus` | Size the automatic threads for this many CPU cores (instead of the detected ones) |

## `opennve check <file> [<file> ...]`

Validates camera, frame, agent and workflow configuration files without opening a camera. `--load` also loads the agent models and prints their input shape (needs LiteRT or TensorFlow, see [Agents](agents.md)).

```sh
opennve check cameras.json frames.json
opennve check agents.json --load
```

```text
cameras.json
  camera left: SE1-S4 05110634
  camera right: SE1-S4 05110636
  configuration is valid
frames.json
  frame full: 1280 x 720, time_surface (linear), no tiles
  frame tiles80: 1280 x 720, time_surface (linear), tiles 80 px
  configuration is valid
```

Errors name the camera and the field, for instance `cameras.json: camera 1: settings.clock must be one of internal, internal_with_output_enabled, external`. The exit code is then `1`.

## `opennve driver`

Shows or installs the USB driver of the connected cameras (WinUSB on Windows).

```sh
opennve driver                              # state of all cameras
opennve driver --install                    # install WinUSB where no driver is installed
opennve driver --install --model SE1-S4     # only SE1-S4 cameras
opennve driver --install --force            # also replace another (vendor) driver
```

```text
SENSING SE1-S4-USB (04B4:00C4) driver: WinUSB | ready
```

The exit code is `1` if a camera is not ready.

## `opennve plugin [list|info|install|remove] [<name>]`

Lists the installed and installable plugins, shows a plugin, installs or removes it, see
[Plugins](plugins.md):

```sh
opennve plugin list                              # installed and installable plugins (--json)
opennve plugin info hailo
opennve plugin install hailo                     # Hailo: PCIe, driver + HailoRT (apt), opennve_hailo; asks before changes
opennve plugin install hailo -- --yes --reboot   # options for the plugin's installer after --
opennve plugin install hailo --ref v0.1.0        # a branch or tag of the plugin (--source DIR: a local copy)
opennve plugin remove hailo
opennve plugin install vitis                     # AMD Kria DPU: XRT, DPU design, opennve_vitis; asks before changes
```

Installed plugins can add commands, for instance `opennve hailo` (plugin hailo): module on PCIe,
driver, HailoRT and devices; `opennve vitis [--model M.xmodel]` (plugin vitis): XRT, DPU design,
DPU cores and the structure of a model.

## `opennve raw <file>`

Shows the header and statistics of a RAW file: format, sensor size, serial number, number of events, time span and event rate.

```sh
opennve raw recording.raw
opennve raw recording.raw --json
opennve raw camera_data.bin --format EVT3 --width 1280 --height 720   # file without header
```

## `opennve models`

Lists the supported models.

## Commands of the embedded driver

| Command | Description |
|---|---|
| `ndls` | Connected devices (table from `neuromorphic_drivers`) |
| `neuromorphic-drivers-install-windows-driver` | Installs the WinUSB driver on Windows (`--list`, `--device VID:PID`, `--force`) |
| `neuromorphic-drivers-install-udev-rules` | Installs udev rules on Linux |
