# GPU and NPU

Agents with TensorFlow Lite models (`.tflite`) can run on the GPU or an NPU instead of the CPU.
openNVE uses the CompiledModel API of [LiteRT](https://ai.google.dev/edge/litert) 2.5 (installed
with openNVE):

| Device | Windows | Linux | macOS |
|---|---|---|---|
| `gpu` | WebGPU (Direct3D 12): NVIDIA, AMD, Intel | WebGPU (Vulkan): NVIDIA, AMD, Intel, Raspberry Pi 5 (V3D), Mali | Metal (Apple silicon) |
| `npu` | Intel Core Ultra (AI Boost, extra `npu-intel`) | x64: Intel Core Ultra (extra `npu-intel`); ARM64: Qualcomm (Hexagon, extra `npu-qualcomm`) | Apple Neural Engine (Core AI, macOS 27, extra `npu-apple`, see [below](#apple-neural-engine)) |
| `delegate` | TensorFlow Lite delegate libraries, for instance the Coral Edge TPU (`libedgetpu`) | | |

Hailo accelerators (Hailo-8, Hailo-8L, Hailo-10H, Hailo-15; Raspberry Pi AI Kit, AI HAT+,
AI HAT+ 2) run compiled Hailo models (`.hef`) with HailoRT, see [Hailo](#hailo). The DPU of
AMD Kria boards (KV260, KR260) runs compiled Vitis AI models (`.xmodel`), see
[AMD Kria DPU](#amd-kria-dpu).

`opennve system` shows the GPUs and NPUs of the computer and what the installed LiteRT supports
(example):

```text
  GPU                   NVIDIA GeForce RTX 4070 (12.0 GB, nvidia)
  NPU                   Intel NPU (AI Boost) (intel_vpu)
  LiteRT 2.4.0          GPU via WebGPU, NPU Intel OpenVINO (needs pip install opennve[npu-intel])
```

## Configuration

In `agents.json`:

```json
{
    "name": "prototyp",
    "model": "../models/UNet_float16.tflite",
    "device": "gpu",
    "batch_size": 16
}
```

| Setting | Default | Description |
|---|---|---|
| `device` | `null` (CPU) | `cpu`, `gpu`, `npu` or `auto` (the NPU, else the GPU, else the CPU — only devices the operating system reports are tried), or a list such as `["gpu", "cpu"]` (several devices at the same time, see below) |
| `fallback` | `true` | If the device is not available or cannot run the model: `true` runs it on the CPU (with a message), `false` stops with an error |
| `batch_size` | GPU 8, NPU 1 | Inputs per call. The model is compiled for this batch size; larger batches use the GPU better. From 16 on, the model is also compiled for a quarter of it, for the rest of a frame (261 tiles with 32: 8 x 32 + 1 x 8 instead of 9 x 32, of which 27 only padding). Find the best value with `opennve benchmark-workflow --batch-size 8,32,64,128` |
| `gpu_precision` | `"fp16"` | `fp16` (faster) or `fp32` (the same results as the CPU) |
| `delegate` | `null` | TensorFlow Lite delegate: `"libedgetpu.so.1"` or `{"library": "...", "options": {"device": "usb"}}` |
| `threads` | `"auto"` | CPU threads for operations that run on the CPU |

When a workflow starts, it reports where each agent runs:

```text
[agent] agent prototyp runs on GPU (batch 8)
[agent] agent prototyp runs on CPU (NPU: not available, or it does not support all operations of UNet_float16.tflite)
```

In Python: `agent.device` (`"cpu"`, `"gpu"`, `"npu"`, `"gpu+cpu"`, `"delegate"`) and
`agent.device_description()`.

## GPU and CPU together

With a list, a workflow uses several devices at the same time:

```json
"device": ["gpu", "cpu"]
```

The agent step then gets 2 threads per accelerator and one thread per remaining CPU core (one core
per accelerator stays free to prepare its inputs). Every thread takes the next time window as soon
as it is free, so a fast GPU gets more windows than a slow one — the step is at least as fast as the
better device alone. For example on 8 cores:

```text
  agent            x9 (auto), interpreter threads prototyp 1, prototyp: gpu x2 + cpu x7
```

At the end the statistics show how many inputs (tiles) each device ran, here from a machine with
2 cores and a software GPU (which is why it is slow):

```text
  agent            x3  26 items, 25955.7 ms per item (gpu 6485 inputs, cpu 4320 inputs)
```

- `["npu", "gpu", "cpu"]` uses all three; `["gpu", "npu"]` only the accelerators.
- With a fixed number of threads (`"threads": 4` in the step) the first threads go to the
  accelerators (2 each), at least one to the CPU.
- If an accelerator is not available, its threads run on the CPU (with a message).
- Use `"gpu_precision": "fp32"` if the results must not depend on which device ran a window.
- A single agent outside a workflow uses the first device of the list that works.

## Is it faster? `opennve benchmark`

Whether the GPU or NPU is faster depends on the model and the hardware: small models (like a
U-Net on 80 × 80 tiles) have little work per call, and every call to the GPU costs time. Measure
on your computer, with your recording:

```sh
opennve benchmark config/agents.json --agent prototyp --recording data/val_r_mixed_hard.h5 --frames config/frames.json
```

The output, here from a machine without a real GPU (the "GPU" is a software Vulkan renderer on
the CPU, so it is slow) and without an NPU:

```text
device   runs on    batch  ms/input  inputs/s  agreement     load
cpu      cpu            -      4.41       227   100.00 %     10ms
gpu      gpu            8     59.35        17    99.99 %    812ms
npu      cpu            -      4.88       205   100.00 %     41ms
720 inputs; agreement: equal classes compared with cpu
npu: NPU: not available, or it does not support all operations of UNet_float16.tflite
```

*agreement* is the share of pixels (segmentation) or inputs (classification) with the same class
as on the CPU. `--devices gpu,cpu` changes the order, `--json` gives the numbers as JSON. In Python:
`opennve.benchmark_agent(config, devices=("cpu", "gpu", "cpu+gpu"), frames=frames)`.

### Usage of CPU, GPU and RAM

With `--usage`, both benchmarks also show how busy the computer was: the columns **CPU**, **GPU**
and **RAM** (means over the measurement; the JSON report has mean and maximum of each). It is off
by default, so that the times are measured without it. Here two CPU cores
without a GPU:

```text
device   runs on    batch  ms/input  inputs/s  agreement     load    CPU   GPU      RAM
cpu      cpu            8      0.01     84602   100.00 %      4ms    84%     -   560 MB
gpu      gpu            8      0.09     11043    99.94 %    203ms    64%     -   664 MB
```

| Column | Meaning |
|---|---|
| CPU | load of all cores by openNVE (100 % = every core busy); the JSON also has `cores_process` (busy cores, 2.5 = two and a half) and `cpu_system` (the whole computer, other programs included) |
| GPU | load of the whole GPU in percent, and `gpu_memory_mb`: Apple silicon (from `ioreg`, no administrator rights needed), NVIDIA (`nvidia-smi` or NVML), AMD on Linux; `-` where the system does not tell it (Intel GPUs, Windows without NVIDIA) |
| RAM | memory of openNVE (resident set); the JSON also has `ram_system` (memory in use of the whole computer, percent and MB) |

CPU and RAM of the whole computer come from `psutil`, a dependency of openNVE. In an environment
that was not updated after installing openNVE (for instance a checkout started with `PYTHONPATH`),
`pip install psutil` adds them; without it the RAM column shows the memory of openNVE from
`/proc` (Linux) or its peak (macOS).

To have enough samples, the model alone runs at least 2 seconds per device (`--usage-seconds`); the
workflow benchmark measures the whole run of each setting and prints a line *Usage: CPU 52 %
(1.0 cores), system 52 % · GPU 35 % · RAM 664 MB, system 10 %* after it. A GPU at 100 % with
the CPU half idle says: more CPU agents (`gpu+cpu`) may help; a busy CPU with an idle GPU: the
frames or the other steps are the limit, not the model. In Python: `opennve.UsageMonitor()`
around any code.

The measurement costs almost nothing: one sample per second during a workflow, the GPU of a Mac
read straight from IOKit (microseconds). Times of two runs differ by a few percent anyway
(temperature, other programs).

### Devices at the same time: `cpu+gpu`

`--devices cpu,gpu,cpu+gpu` also measures both devices together, as a workflow with
`"device": ["gpu", "cpu"]` runs them: one worker per device takes the next part of the inputs
when it is free, so the faster device does more. The notes show how the inputs were shared:

```text
device   runs on    batch  ms/input  inputs/s  agreement     load
cpu      cpu            8      0.01     73469   100.00 %      4ms
gpu      gpu            8      0.16      6399    99.95 %    130ms
cpu+gpu  cpu+gpu        8      0.09     10935    99.96 %    239ms
400 inputs; agreement: equal classes compared with cpu
cpu+gpu: at the same time, 31 % on cpu, 69 % on gpu
cpu+gpu: together: LiteRT holds Python's interpreter lock while the GPU / NPU computes, so the other devices wait meanwhile (as in a workflow with a device list)
```

The combination is only faster if it beats the best single device. LiteRT's CompiledModel 2.4
kept Python's interpreter lock while the GPU or NPU computed, so a CPU worker waited in the
meantime (the example above ran with 2.4; in it the "GPU" also used the same two CPU cores).
LiteRT 2.5, which openNVE requires, releases the lock: the other threads of a workflow (frames,
decoding the results, CPU workers) keep working while the GPU computes. TensorFlow and PyTorch
models release the lock too.

The CPU column is one agent with all its threads; in a workflow, `"threads": "auto"` runs one
agent per core in parallel, so compare the GPU with *ms/input of the CPU ÷ cores* as well.

### Whole workflows: `opennve benchmark-workflow`

The model alone does not tell which setting is fastest for a workflow: the frames, the other
steps and the threads count too. `opennve benchmark-workflow` runs the workflow once per device
setting of its agents and compares time and results:

| Setting | Agents |
|---|---|
| `cpu` | all CPU cores (one model per core) |
| `gpu` | the GPU (2 threads) |
| `gpu+cpu` | the GPU and the remaining CPU cores at the same time (`"device": ["gpu", "cpu"]`) |
| `npu`, `npu+cpu` | the NPU, alone or with the CPU |

```sh
opennve benchmark-workflow config/workflows.json --workflow insects --settings cpu,gpu,gpu+cpu \
    --recording data/val_r_mixed_medium.h5
```

It prints the computer, measures the frames and the model alone, runs the workflow per setting
(thread plan and statistics of each run) and ends with the comparison. A Mac with an M4 Max (16 cores,
40-core GPU), U-Net on 80 × 80 tiles of a 1280 × 720 recording:

```text
Results (455558 events with cpu):
setting       time   tiles/s   speed  same events  tiles per device
cpu          39.3s      3973   1.00x      100.00%  cpu 156140
gpu          28.0s      5574   1.40x       99.92%  gpu 156140
gpu+cpu      23.7s      6580   1.66x       99.96%  gpu 73348, cpu 82792

Fastest: gpu+cpu (1.66x compared with cpu)
```

Here the GPU and 15 CPU threads together beat the GPU alone, although the GPU is seven times
faster per input (model alone: 0.09 ms against 0.66 ms): the CPU agents did more than half of the
tiles. Measure on your own computer, the result depends on the model, the cores and the GPU.

- **Same events:** share of equal rows of the CSV files of the `write` steps, compared with the
  first setting (`cpu`). The GPU computes in float16 by default; `--precision fp32` gives the
  results of the CPU.
- **CPU, GPU, RAM** (with `--usage`): mean usage while the workflow of the setting ran (see
  [above](#usage-of-cpu-gpu-and-ram)).
- **Tiles per device:** inputs of the agents per device; *(device not available: ran on the CPU)*
  if a GPU or NPU was missing.
- **Outputs:** `output/benchmark_<date>_<time>/` with a folder per setting (`cpu`, `gpu`, `cpu_gpu`,
  `npu`, `cpu_npu`) for the files of the `write` steps, and `benchmark.json` with everything.
- `--settings`: default all this computer can run (`cpu`, and `gpu`, `gpu+cpu` if LiteRT has a GPU,
  `npu`, `npu+cpu` if an NPU and its runtime are there). `--recording` replaces the path of the
  first step, `--cpus` limits the CPU cores, `--quick` runs only the first 10 blocks,
  `--skip-model` skips the frame and model measurements, `--json` prints the report as JSON.

In Python: `report = opennve.benchmark_workflow("config/workflows.json", "insects", settings=["cpu", "gpu+cpu"])`,
`print(opennve.benchmark_workflow_report(report))`.

## How it works

- **Static shapes:** accelerators need fixed tensor sizes. Models from Keras have a dynamic batch
  dimension, and `Conv2DTranspose` computes its output size at run time. openNVE rewrites the
  model in memory when it loads it (the file is not changed): fixed batch size, computed shapes
  replaced by constants (`opennve.agents.static_model`).
- **Transposed convolutions** with `"same"` padding are replaced by `"valid"` padding and a crop
  (the same result): the LiteRT GPU computes some sizes wrongly (5 × 5 → 10 × 10 with a 3 × 3 kernel,
  as in a U-Net on 80 × 80 tiles).
- **Check:** after loading on a GPU / NPU, openNVE runs a test input on the accelerator and on the
  CPU. If the results differ clearly, the accelerator is not used (`fallback`) and the reason is
  reported.
- **GPU:** all operations must run on the GPU; if some are not supported, the GPU runs what it can
  and the CPU the rest (`device` `"gpu+cpu"`).
- **NPU:** used only if it runs the whole model. NPUs are usually fastest with int8 models
  (see [Neural networks](networks.md), `to_tflite(..., "int8")`).
- **Threads:** an agent step with GPU / NPU agents uses several threads with `"threads": "auto"`
  (one model each), so preparing and decoding the tiles overlaps with the inference: with LiteRT
  2.5 one per 4 cores, 2 to 4 (16 cores: 4; on a Mac Studio M4 Max 19.9 s against 27.7 s with
  2), with LiteRT 2.4 and other accelerator backends 2. Another number per accelerator:
  `"accelerator_threads": 3` on the agent step (`{"type": "agent", "agent": "insects",
  "accelerator_threads": 3}`), also for several devices. Which value is fastest depends on the model
  and the GPU: `opennve benchmark-workflow ... --accelerator-threads 2,3,4`.

## NPU runtimes

The NPU needs the runtime of its vendor, installed as an extra:

```sh
# Intel Core Ultra (AI Boost): the OpenVINO SDK comes from the OpenVINO nightly index
pip install "opennve[npu-intel]" --extra-index-url https://storage.openvinotoolkit.org/simple/wheels/nightly
# Qualcomm (Hexagon NPU, Linux ARM64)
pip install "opennve[npu-qualcomm]"
# Apple Neural Engine (macOS 27 on Apple silicon), see Apple Neural Engine above
pip install "opennve[npu-apple]"
```

and the NPU driver of the operating system (Windows: device manager → *Neural processors*;
Linux: Intel `intel_vpu` / `/dev/accel`).

## Apple Neural Engine

Every Mac with Apple silicon has a Neural Engine. Since macOS 27, LiteRT 2.5 runs models on it
through Apple's **Core AI**:

```bash
pip install "opennve[npu-apple]"     # LiteRT's Core AI runtime and Apple's coreai-core
opennve system                        # NPU Apple Neural Engine (Core AI)
```

```json
{"name": "insects", "model": "../models/unet.tflite", "frame": "tiles80", "device": "npu", "batch_size": 64}
```

- **Compiled ahead of time, automatically.** Core AI runs only models compiled for it; LiteRT
  has no compiler for it at load time, and a plain `.tflite` would silently run on the CPU. So
  openNVE compiles the model (made static for its batch size) with LiteRT's Core AI compiler
  when the agent loads, in float16 (the Neural Engine computes in float16, int8 is not needed;
  `"gpu_precision": "fp32"` keeps float32, then Core AI prefers the GPU), and keeps the result in
  `~/.cache/opennve/coreai`, so the next load takes a moment only. Core AI specializes the
  compiled model for the chip on its first load and keeps that in the same folder.
- **Everything on the Neural Engine, or nothing.** With `"device": "npu"` every operator must
  compile for Core AI (only the conversion of the float16 outputs to float32 runs on the CPU,
  because the Neural Engine cannot write float32); otherwise the agent falls back as usual and
  the log names the operators. `"device": ["npu", "cpu"]` accepts models that run partly on the
  CPU.
- **Results.** As on the GPU, openNVE compares the results of a test input with the CPU once.
- **GPU and Neural Engine together:** `"device": ["gpu", "npu"]` lets both take windows; the
  workflow benchmark tries it as the setting `gpu+npu`:
  `opennve benchmark-workflow workflows.json --settings gpu,npu,gpu+npu --batch-size 32,64`.
- **Installing fails with `CERTIFICATE_VERIFY_FAILED`:** the package downloads LiteRT's Core AI
  library while it installs, and Python from python.org has no root certificates on macOS. Run
  `"/Applications/Python 3.14/Install Certificates.command"` once, or install with certifi's
  certificates: `pip install certifi` and then
  `SSL_CERT_FILE="$(python -m certifi)" pip install --no-cache-dir "opennve[npu-apple]"`.
- Needs macOS 27 or newer; on macOS 26 and older `opennve system` says so and agents with
  `"device": "npu"` fall back.

## Hailo

Hailo accelerators run agents with compiled Hailo models (`.hef`). openNVE runs them with
HailoRT, Hailo's runtime; LiteRT and PyTorch cannot use Hailo chips. Hailo has two software
generations, and only one of them can be installed on a computer:

| Chip | Boards | HailoRT | Raspberry Pi OS package | `.hef` compiled with |
|---|---|---|---|---|
| Hailo-8L (13 TOPS) | Raspberry Pi AI Kit, AI HAT+ 13 TOPS, M.2 modules | 4.x | `hailo-all` | Dataflow Compiler 3.x, target `hailo8l` |
| Hailo-8 (26 TOPS) | Raspberry Pi AI HAT+ 26 TOPS, M.2 / PCIe cards | 4.x | `hailo-all` | Dataflow Compiler 3.x, target `hailo8` (or `hailo8l`) |
| Hailo-10H (40 TOPS int4) | Raspberry Pi AI HAT+ 2, M.2 modules | 5.x | `hailo-h10-all` | Dataflow Compiler 5.x, target `hailo10h` |
| Hailo-15H / 15M / 15L | Hailo-15 vision processors (camera SoC with its own Linux) | 5.x, on the Hailo-15 | – | Dataflow Compiler 5.x, target `hailo15h` / ... |

A `.hef` runs only on the chip it was compiled for (a `hailo8l` model also runs on the Hailo-8;
Hailo-15H models run on the Hailo-10H). openNVE uses the same code for all of them.

```json
{"name": "prototyp", "model": "../models/unet_hailo8l.hef", "frame": "tiles80",
 "prediction": {"task": "segmentation", "activation": "softmax", "target_classes": [2]}}
```

`"backend": "auto"` picks the `hailo` backend for `.hef` files; `"device"` can be left out (or
`"npu"`): a `.hef` runs only on the Hailo accelerator. `batch_size` (default 8) is the Hailo batch.

**The model.** A `.hef` is compiled from a `.tflite` or ONNX model with the Hailo Dataflow
Compiler (Hailo AI Software Suite, Linux x86 only, free account at the Hailo Developer Zone; the
version must match the chip, see the table). The compiler quantizes the model (8 bit, single
layers 16 bit; the Hailo-10H also 4 bit) with calibration data. `opennve compile --target
hailo8l` does all of it on a Linux PC with the Dataflow Compiler: calibration tiles of your
recordings, compiling, and a comparison of the quantized model with the float model, see
[Models for Hailo and Kria](networks.md#models-for-hailo-and-kria-opennve-compile). Compare the
results on the board too (`opennve benchmark`, or the CSV of a workflow) – quantization can change
results. HailoRT converts the float32 inputs and outputs of openNVE to
the quantized values and back, so the `preprocess` and `prediction` settings stay the same as for
the `.tflite` model. Inputs and outputs are channels last (`nhwc`).

**Installation.** Hailo is a [plugin](plugins.md): openNVE runs `.hef` models with
[openNVE-hailo](https://github.com/fr3ak2402/openNVE-hailo) (package `opennve_hailo`): HailoRT in
Rust with a Python module, like the camera drivers in neuromorphic-drivers. It uses the
asynchronous HailoRT API, which works on all Hailo chips, and is compiled against the HailoRT
installed on the computer; one build works for every Python from 3.11. On the Raspberry Pi one
command sets up everything that is missing:

```sh
source ~/opennve/.venv/bin/activate            # the environment openNVE is installed in
opennve plugin install hailo                   # asks before changing the system (-- --yes: does not ask)
sudo reboot                                    # if it says so
opennve hailo                                  # state: module, driver, HailoRT, devices (command of the plugin)
```

It finds the module (Hailo-8 / 8L or Hailo-10H), enables PCIe Gen 3 in
`/boot/firmware/config.txt` (Raspberry Pi 5), installs driver, firmware and HailoRT
(`sudo apt install dkms hailo-all`, Hailo-10H: `hailo-h10-all`) and the ready-made `opennve_hailo`
package for the installed HailoRT version (releases of openNVE-hailo: HailoRT 4.23 / 4.24 and
5.1 to 5.5, aarch64 / x86_64, every Python from 3.11; no Rust needed). Only for another HailoRT
version it installs Rust and builds the package (see [Plugins](plugins.md)).

```text
  NPU                   Hailo AI accelerator (hailo_pci)
  HailoRT 4.23.0        1 Hailo device (Hailo-8L) (.hef models)
```

Run `opennve plugin install hailo` again after a HailoRT update: each `opennve_hailo` package is made
for one HailoRT version. Other Linux computers (x86_64, ARM64) with a Hailo M.2 / PCIe module: install
HailoRT from the Hailo Developer Zone first; Windows (HailoRT Windows installer) is not tested.

**Hailo-15.** The Hailo-15 is a camera processor with its own ARM cores and Linux; HailoRT runs
on the Hailo-15 itself. openNVE would have to run there as well (with Python 3.14, which the
Hailo-15 Linux images do not include) – not tested.

**Workflows.** Hailo agents get 2 workflow threads (like GPU agents); all Hailo agents and threads
of a program share the device, HailoRT switches between them. `opennve benchmark agents.json
--devices npu` measures the model on the Hailo.

## AMD Kria DPU

AMD Kria boards (KV260 Vision AI Starter Kit, KR260, KD240; K26 / K24 SOMs) have no fixed NPU:
the FPGA is loaded with a design that contains a DPU (Deep Learning Processor Unit,
DPUCZDX8G), an accelerator for quantized (8 bit) convolutional networks. openNVE runs agents with
compiled Vitis AI models (`.xmodel`) on it with the Vitis AI Runtime (VART).

```json
{"name": "prototyp", "model": "../models/unet_kv260.xmodel", "frame": "tiles80",
 "prediction": {"task": "segmentation", "activation": "softmax", "target_classes": [2]}}
```

`"backend": "auto"` picks the `vitis` backend for `.xmodel` files; `"device"` can be left out (or
`"npu"`): an `.xmodel` runs only on the DPU.

**The model.** An `.xmodel` is quantized and compiled on a PC (x86_64) with Vitis AI 3.5
(`vai_q_tensorflow2` / `vai_q_pytorch` with calibration tiles of your recordings, then
`vai_c_tensorflow2` / `vai_c_xir` with the `arch.json` of the board's DPU, for the KV260
`DPUCZDX8G/KV260/arch.json`). `opennve compile --target kria` does it for Keras models with the
Vitis AI TensorFlow 2 environment, see
[Models for Hailo and Kria](networks.md#models-for-hailo-and-kria-opennve-compile). It runs only on the DPU configuration it was compiled for (the
fingerprint must match, otherwise loading it gives a clear error). The network must compile into
one DPU subgraph; leave out a final softmax / sigmoid (openNVE applies the activation of
`"prediction"`). The inputs and outputs are converted from float32 to the 8 bit values of the DPU
and back, so `preprocess` and `prediction` stay as for the `.tflite` model; channels last (`nhwc`).

**Installation.** The DPU is a [plugin](plugins.md):
[openNVE-vitis](https://github.com/fr3ak2402/openNVE-vitis) (package `opennve_vitis`), the
Vitis AI Runtime in Rust with a Python module, like the camera drivers. The package brings its own
Vitis AI Runtime (built from AMD's source), so it does not depend on the Ubuntu version or the
Python of AMD's packages. On the board (Ubuntu 22.04, 24.04 or newer):

```sh
source ~/opennve/.venv/bin/activate
opennve plugin install vitis                   # asks before changing the system (-- --yes: does not ask)
opennve vitis                                  # XRT, zocl driver, DPU design, DPU cores (command of the plugin)
opennve vitis --model unet_kv260.xmodel        # also: subgraphs, inputs, outputs, DPU of the model
```

It installs XRT with the zocl driver from AMD's package sources for Kria, the DPU design (KV260:
`kv260-benchmark-b4096`, DPUCZDX8G B4096; other boards: your own design with
`-- --firmware=DIR`), loads it at boot, writes `/etc/vart.conf` and installs the ready-made
`opennve_vitis` package (aarch64, every Python from 3.11).

```text
  NPU                   AMD DPU (Kria / Zynq UltraScale+, zocl) (zocl)
  Vitis AI 5.0.0        1 DPU core (DPUCZDX8G:DPUCZDX8G_1) (.xmodel models, plugin vitis 0.1.0)
```

**Workflows.** DPU agents get 2 workflow threads (like GPU agents), each with its own DPU runner;
the DPU cores of the design are shared. `opennve benchmark agents.json --devices npu` measures
the model on the DPU.

## Limits

- **A GPU that cannot work:** on some boards LiteRT offers a GPU (its WebGPU library is installed)
  that ends the program when it is tried instead of raising an error, for instance on an AMD Kria
  KV260 (Cortex-A53, Mali-400 without Vulkan: "Illegal instruction"). Before the first GPU agent
  openNVE therefore runs a tiny model on the GPU **in a child process**, once per computer (the
  result is kept in `~/.cache/opennve/gpu_probe.json`, per LiteRT version, Python, kernel and GPU
  devices). If the child crashes, hangs or fails, the GPU counts as not usable: `opennve system`
  says "GPU via WebGPU not usable (…)", `benchmark-workflow` leaves out the GPU settings, and
  `"device": "gpu"` falls back to the CPU like any unusable accelerator. Delete the file to check
  again (after a driver update, for instance); `OPENNVE_GPU_PROBE=0` skips the check. Display
  controllers with a DRM driver of their own (`zynqmp-display` of the Kria boards, i.MX, Rockchip,
  Allwinner, TI and others) are not listed as GPUs.
- **TensorFlow in the same program:** the LiteRT GPU accelerator crashes in a program that has
  loaded TensorFlow. If TensorFlow is loaded (Keras agents, training), GPU agents fall back to the
  CPU. Use `.tflite` models only, or separate programs.
- **Keras / SavedModel agents** (`backend` `tensorflow`) use the GPU through TensorFlow (CUDA on
  Linux, `tensorflow-metal` on macOS) with `"device": "gpu"`; TensorFlow has no NPU support.
- **PyTorch agents** (`backend` `pytorch`) use the GPU through PyTorch with `"device": "gpu"`:
  CUDA (NVIDIA; AMD with the ROCm build), Apple MPS or Intel XPU, whichever the installed PyTorch
  supports (`opennve system` shows it). `"gpu_precision": "fp16"` runs with `torch.autocast`.
  PyTorch has no NPU support. See [Agents](agents.md#pytorch-models).
- **Hailo**: only compiled `.hef` models; `opennve compile` makes them on Linux x86_64 with the
  Hailo Dataflow Compiler (see [Hailo](#hailo)). Not tested on Hailo hardware yet; Hailo-15 only with openNVE
  running on the Hailo-15.
- **AMD Kria DPU**: only compiled `.xmodel` models with one DPU subgraph and one input;
  `opennve compile` makes them on Linux x86_64 with Vitis AI 3.5 (see [AMD Kria DPU](#amd-kria-dpu)). Not tested on a Kria
  board yet.
- The **Apple Neural Engine** needs Core ML models.
- **int8 models on the Apple Neural Engine:** Core AI does not reject them, Apple's runtime ends
  the program ("Failed to create an iosurface for ANE region output"). openNVE therefore does not
  give int8 models to the Neural Engine (`"device": "npu"` falls back like any unusable
  accelerator); use the float model there, the Neural Engine computes in float16 anyway.
- `fp16` on the GPU can change the class of single pixels close to a decision boundary;
  `"gpu_precision": "fp32"` gives the results of the CPU.
