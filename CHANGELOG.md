# Changelog

All notable changes to openNVE. Versions follow [semantic versioning](https://semver.org/).

## [2.0.0] - unreleased

A major version: openNVE now needs LiteRT 2.5 (`ai-edge-litert>=2.5`), and GPU / NPU agents get
more threads and larger batches by default, so workflows run differently than with 1.x without a
change to their configuration (much faster on a GPU: a Mac Studio M4 Max went from 56 s to 20 s
for the same recording). New: the Apple Neural Engine, rain detection, profiling of the workflow
steps, the tile threshold analysis.

### Tile thresholds

- `opennve tile-thresholds workflows.json` (`opennve.analyze_tile_thresholds()`): how a higher
  tile threshold (`"min_events"`) would save model work and what it would lose. Runs the workflow
  once up to its agent, notes every tile's event count and what the agent found, and computes for
  each threshold the tiles left (the model's work), the selected tiles and target pixels lost, the
  blocks the `require` step would drop and the windows left without tiles, with suggestions (the
  highest threshold that loses nothing, no block, or at most 1 % of the detections).

### Small_UNet and opennve train

- New architecture **`Small_UNet`** (`Network.build("Small_UNet", ...)`): a small U-Net of standard
  Keras layers (16 filters, 3 levels, 3 × 3 convolutions by default; with 8 filters 57 M
  multiply-adds per 80 × 80 tile, against 1528 M of a UNet with 32 / 4 / 4 × 4).
- **`opennve train`** (`opennve.train_network()`): trains a new network for an agent from
  labeled HDF5 recordings (tiles of random windows, also of files of hundreds of GB) and / or a
  larger teacher network: the labels decide the target class, the teacher the other classes
  (`--target both`), or labels / teacher alone. Checks every epoch on held-out tiles against the
  labels and the teacher, keeps the best, and writes `.keras`, `.tflite`, `_float16.tflite` and
  `_int8.tflite`; the report compares the multiply-adds with the agent's model.
- New architecture **`Small_MNet`**: the layout of the Small_UNet with MobileNet-style depthwise
  separable convolutions (ReLU6, bilinear upsampling by default); with 12 filters 27 M multiply-adds
  per 80 × 80 tile, about twice the filters of a Small_UNet for the same computation
  (`opennve train --network Small_MNet`).
- **Rain detection with a trained model:** `opennve rain-train` trains a small neural network
  (numpy) on the features of the step `rain` from recordings with a table of rain sections
  (`abschnitte` / `sections`), rain labels per event, or recordings with and without rain; report
  with precision, recall and the share found per rain intensity, against the thresholds. The step
  `rain` takes it with `"model"` (and `model_threshold`), and `"drop": false` marks rainy blocks
  instead of dropping them. `opennve rain --model` checks a model on recordings. The model as
  TensorFlow Lite: `opennve rain-train` writes `rain.tflite` next to `rain.json` (with
  TensorFlow), `opennve rain-export` converts one; the step takes either.
  `opennve rain-train --network cnn`: a small convolutional network on images of the events
  (count and short time slices per period) for rain the features miss (storm, wind against moving
  leaves); `.keras`, `.tflite`, `_int8.tflite` and `.json`, used by the step like the small model.
  `--spread` takes the periods of `--max-periods` from the whole of long recordings.
  `opennve.train_rain_model()`, `RainModel`, `CnnRainModel`, `load_rain_model()`.
- New architecture **`Small_HNet`**: full convolutions at full resolution as in the Small_UNet,
  separable convolutions in the deeper levels as in the Small_MNet (16 / 32 filters, 4 levels by
  default); about as fast as a Small_UNet with 8 filters on a CPU (`opennve train --network Small_HNet`).
- `Small_UNet` options `stem_stride` (2 or 4: a strided convolution first, the U-Net on the smaller
  image) and `stem_head` (`"bilinear"` upsampling of the output, or `"refine"`: a transposed
  convolution and the output convolution together with the input). Small networks on a CPU cost
  mostly per pixel: 16 filters with `stem_stride=2` take about 0.4 times the time of 8 filters
  without (`opennve train --set stem_stride=2`).
- `tflite_multiply_adds()` (`opennve.networks.small_unet`): the computation of a `.tflite` model.
- Against false alarms: `--hard-negatives` (default 0.5: half of the tiles without an object are
  the busiest of their window), `--tile-weight` (default 1: a loss per tile on its highest target
  probability), `--target-weight` default 1 and `--target-share` default 0.3; the report shows
  the share of marked tiles.

### GPUs that cannot work

- Before the first GPU agent openNVE runs a tiny model on the GPU in a child process, once per
  computer (cached in `~/.cache/opennve/gpu_probe.json`): a GPU whose test crashes, hangs or fails
  (AMD Kria KV260: "Illegal instruction" in LiteRT's WebGPU path) counts as not usable, so
  `"device": "gpu"` falls back to the CPU instead of ending the program, `benchmark-workflow`
  leaves out the GPU settings and `opennve system` says why. `OPENNVE_GPU_PROBE=0` skips it.
- Display controllers (`zynqmp-display` and others) are no longer listed as GPUs.
- int8 models are not given to the Apple Neural Engine: Core AI accepted them and Apple's runtime
  then ended the program ("Failed to create an iosurface for ANE region output").

### Tile filter

- New workflow step `tile_filter`: a small learned filter in front of the agent drops tiles in
  which the agent would find nothing. Nine numbers per tile from its events (count, active and
  dense cells, concentration, clustering, spread, ON share) and a tiny network (9 → 16 → 1, numpy);
  about 0.5 ms per frame of 100 tiles. Unlike a higher `min_events`, it keeps small insects with
  few events and drops tiles of scattered noise.
- `opennve tile-filter train workflows.json` (`opennve.train_tile_filter()`) trains it from what
  the agent selects (`--target agent`) or from the labels of the recordings (`--target labels`,
  default label 2; no model needed, quick on large training data), and chooses the threshold for a
  recall target (default 99.5 %) on recordings not used in training (`--validation-recording`,
  with the agent; the report shows the labeled tiles and the agent's selections kept) or on
  held-out blocks; the report compares with `min_events`. `--validation-labels` gives the target
  labels of validation recordings that are coded differently from the training data. `--recording` takes files, folders and
  glob patterns, `--files N` a random choice, `--sample N` blocks spread over each file.
- `TileFilter.apply(frame)` removes the rejected tiles from a frame (used by the step and by
  NeuroFlow's live view).
- Recording sources: `"sample": N` reads only N blocks per file, evenly spread over its length
  (HDF5 files jump there directly).

### Apple Neural Engine

- Agents with `"device": "npu"` run on the Neural Engine of a Mac with Apple silicon and macOS
  27, through LiteRT 2.5 and Apple's Core AI (`pip install "opennve[npu-apple]"`). Core AI runs
  only models compiled for it, so openNVE compiles every model when the agent loads (float16,
  `opennve.agents._coreai`), keeps it in `~/.cache/opennve/coreai`, accepts it only if every
  operator runs in Core AI (except the conversion of the outputs to float32) and compares the
  results with the CPU once. `opennve system` and the benchmarks show the Neural Engine and why it
  is not available (macOS older than 27, runtime not installed); GPU and Neural Engine agents get
  8 inputs per call by default.
- Benchmark setting `gpu+npu`: the GPU and the Neural Engine take windows at the same time.

### Dependencies

- LiteRT 2.5 or newer (`ai-edge-litert>=2.5`): its GPU / NPU path releases Python's interpreter
  lock while it computes, so the other threads of a workflow (frames, decoding, further agent
  threads) keep working meanwhile; 2.4 held it, and on a Mac Studio M4 Max a GPU workflow
  reached only half of what the model alone could do. `opennve.agents._litert.releases_interpreter_lock()`
  tells which applies; the benchmark note about the lock appears only with 2.4.
- More GPU / NPU threads by default with LiteRT 2.5: one agent thread per 4 cores, 2 to 4 (16
  cores: 4), because the threads now prepare and decode windows while the GPU computes. On a Mac
  Studio M4 Max (U-Net, 80 x 80 tiles, batch size 64) a workflow took 19.9 s with 4 threads
  against 27.7 s with 2, 89 % of what the model alone does on the GPU. LiteRT 2.4 and other
  accelerator backends (Hailo, ...) keep 2; `"accelerator_threads"` on the agent step overrides it.
- Tested with the latest versions of all dependencies (numpy 2.5, OpenCV 5.1, h5py 3.16,
  flatbuffers 26, pandas 3.1, PyTables 3.11, hdf5plugin 7.1, psutil 7.2, pytest 9.2).

### Rain detection

- Workflow step `rain`: recognizes rain in the events without a trained model
  (`opennve.events.rain`): many similar streaks everywhere with one common direction (gradients,
  structure tensor; vertical or slanted in the wind) that move together along it (alignment,
  angle, streaks, similarity, motion; also rate, coverage, verticality, fall) and drops rainy
  blocks, so nothing after it runs while it rains; the blocks are collected into periods of a
  second (`period_ms`), so short blocks (40 ms) work too; thresholds per feature, hysteresis over periods,
  one state for all cameras or per camera (`RainMonitor`); the log says when rain starts and stops, the statistics
  count the dropped blocks.
- `opennve rain`: the rain features of recordings per block, and thresholds suggested from
  recordings with and without rain (`--rain`, `--dry`).

### Profiling

- `opennve benchmark-workflow --profile` (`benchmark_workflow(profile=True)`): where each step
  spends its time. A sampling profiler (`opennve.profiler.SamplingProfiler`, every 5 ms, all
  workflow threads; cProfile can profile only one thread at a time) gives per step the busy share
  and the functions that ran (self) and that were on the stack (total).
- Every benchmark-workflow run writes `report.txt`: the whole report as text, with the time per
  step of each setting and the profiles, to send when asking for help with the speed.
- `opennve benchmark-workflow --batch-size 8,32,64,128` (`benchmark_workflow(batch_sizes=[...])`):
  each setting runs once per batch size of the agents (`gpu b32`, ...), to find the best one.
- Agent step `"accelerator_threads": n`: threads per GPU / NPU (default 2), also for several
  devices. `opennve benchmark-workflow --accelerator-threads 2,3,4` tries several values
  (`gpu t3`, ...).
- With `--batch-size`, "Model alone" measures the model with every batch size of the runs (a
  multiple of the batch size as inputs, without padding): the ceiling of each run.

### Faster segmentation agents

- The pre- and post-processing of segmentation agents works on the whole batch at once: the tiles
  of a frame are stacked once and converted together, and the class map, counts, class and score
  of every tile come from operations over the batch (one comparison per class instead of
  `argmax` / `any` over the short class axis, no numpy calls per tile). About 2.6x faster in a
  test with 104 tiles of 80 x 80 pixels and 3 classes (18.0 to 6.9 ms per frame without the
  network), with the same results (`tests/test_agent_speed.py` compares them with the previous
  implementation).
- Less padding: models compiled for a batch size of 16 or more (GPU, NPU, CPU with a static
  batch) are also compiled for a quarter of it, which runs the rest of a frame. With batch size
  128 and 261 tiles, 288 (2 x 128 + 1 x 32) instead of 384 inputs are computed.
- Fewer copies: the tiles of a frame are one array already, used as the batch without stacking
  them again; the outputs of the chunks are written into one array instead of concatenated, and
  backends that split a batch themselves get it whole.

### Models for Hailo and Kria: `opennve compile`

- `opennve compile agents.json --target hailo8l|hailo8|hailo10h|hailo15h|hailo15m|hailo15l|kria` /
  `opennve.compile_agent()`: compiled models for Hailo (`.hef`) and the DPU of AMD Kria boards
  (`.xmodel`, DPUCZDX8G B4096), calibrated with inputs of your recordings like `opennve quantize`;
  the vendor's compiler (Hailo Dataflow Compiler 3.x / 5.x, Vitis AI 3.5) runs with its own Python
  (`--compiler-python`, `OPENNVE_HAILO_PYTHON`, `OPENNVE_VITIS_PYTHON`), on Linux x86_64. Other
  inputs compare the quantized model with the float one (classes, IoU of the target classes).
- For Vitis AI, which cannot load Keras 3 models, the network is described as a graph of standard
  layers and rebuilt with its tf.keras; the final softmax / sigmoid is left out for the DPU, and the
  report warns about layers that would split the model (LeakyReLU slopes other than 0.1) and counts
  the DPU subgraphs. `opennve compile --status` shows the compilers that were found.

### Evaluation against labeled recordings

- `opennve evaluate found.csv labeled.h5` / `opennve.evaluate_events()`: compares the events a
  workflow wrote (CSV or HDF5) with a labeled HDF5 recording, event by event: true and false
  positives, false negatives, true negatives, precision, recall, F1, IoU, accuracy, false positive
  rate, per time bin and per label; time range, target labels, automatic time base, JSON report.

### Usage of CPU, GPU and RAM in the benchmarks

- `opennve benchmark --usage` and `opennve benchmark-workflow --usage` show the mean CPU, GPU and
  RAM usage per device / setting (optional, off by default) (columns CPU, GPU, RAM; mean and maximum in the JSON report, also of the whole
  computer). GPU load from Apple silicon (`ioreg`), NVIDIA (`nvidia-smi` / NVML) and AMD on Linux.
  `opennve.UsageMonitor` measures any code. New dependency: `psutil`.
- With `--usage` the model alone runs at least 2 seconds per device for enough samples (`--usage-seconds`).

### Two cameras in a workflow: step stereo

- Optional step `stereo` for two cameras (with the sync cable): pairs their blocks of the same
  time and compares the agent's detections; `confirm` keeps only what both cameras saw; with
  `max_dy` (side by side, rectified) pairs of objects with disparity and, with `focal_px` and
  `baseline_mm`, distance. Result in `item.data["stereo"]`, the JSON lines and the log.
- Steps may return a list of items from `process()` (items kept back and passed on later) and
  pass on the rest in `flush()`.

### Benchmark of whole workflows

- `opennve benchmark-workflow workflows.json --settings cpu,gpu,gpu+cpu` /
  `opennve.benchmark_workflow()`: runs a workflow once per device setting of its agents (`cpu`,
  `gpu`, `gpu+cpu`, `npu`, `npu+cpu`) and compares time, tiles per second, tiles per device and the
  written events (share of equal CSV rows, compared with `cpu`); before that the computer, the
  frame generation and the model alone. Options for the recording, the GPU precision, the CPU
  cores and a quick run; the outputs and `benchmark.json` go to `output/benchmark_<date>_<time>/`.
- The `write` step reports the files it wrote in the workflow statistics (`files`).

### Looking inside a network

- `opennve network <model>` / `opennve.inspect_network()`: the layers of a model, their
  connections, output shapes, configuration, weights and biases (statistics, histograms, values).
  Keras models (subclassed ones such as `UNet` are traced, so the skip connections appear),
  TensorFlow Lite models (operators, int8 weights with scale and zero point) and weight files.

### System: Mac model names

- `system_info()["model"]` on a Mac is the name of “About This Mac” (`Mac Studio (2025)`,
  `MacBook Pro (14-inch, 2024)`; from the device tree of Apple silicon, else `system_profiler`
  without the year) instead of the identifier; `model_identifier` keeps it (`Mac16,9`).
  `opennve system` shows both.

## [1.2.0] - unreleased

### Benchmark: devices at the same time

- `opennve benchmark --devices cpu,gpu,cpu+gpu` / `benchmark_agent(devices=["cpu+gpu"])`: a
  combination runs the devices at the same time, as a workflow with `"device": ["gpu", "cpu"]`;
  one worker per device takes the next part of the inputs, `shares` gives the part per device.
- Found with it: LiteRT's GPU / NPU path (CompiledModel 2.4) keeps Python's interpreter lock while
  it computes, so other threads wait; the benchmark notes it, `docs/workflows.md` corrects the
  statement that LiteRT always releases the lock.

### PyTorch models

- New backend `pytorch` (extra `opennve[pytorch]`): agents run PyTorch models from `.pt2`
  (torch.export, recommended), `.pt` / `.pth` (TorchScript, or complete models saved with
  `torch.save(model)` with `"safe_mode": false`) and `nn.Module` objects
  (`Agent.from_model(module)`); `"backend": "auto"` picks it by the file name
- Devices: CPU, GPU via CUDA / ROCm, Apple MPS or Intel XPU (`"device": "gpu"` / `"auto"`,
  `gpu_precision` fp16 with autocast), fallback to the CPU; channels-last memory format (about
  30 % faster convolutions on the CPU)
- Workflows plan the threads of PyTorch agents like those of TensorFlow Lite agents (several
  agent threads, CPU threads split between them, mixed devices)
- `"preprocess": {"layout": "auto"}` is the new default: `nchw` for PyTorch models, `nhwc`
  otherwise (unchanged for existing configurations)
- `opennve system` and `opennve version` show PyTorch and its GPU; `opennve.agents.torch_info()`

### Plugins

- Plugins: separate packages that add backends, commands and system information, found through
  the entry point group `opennve.plugins` (`opennve.plugins.Plugin`); a catalog of installable
  plugins (`opennve/plugins/catalog.py`)
- `opennve plugin list | info | install | remove`; `opennve version` lists the installed plugins,
  `opennve system` shows their information; broken plugins are reported and skipped
- `register_backend(..., threads="planned" | "self", accelerator=...)`, `backend_options(name)`:
  workflows plan the threads of plugin backends like the built-in ones
- A model file of a plugin that is not installed (for instance `.hef`) says which plugin to install

### Hailo (plugin hailo: Raspberry Pi AI Kit, AI HAT+, AI HAT+ 2)

- Backend `hailo` (from the plugin): agents run compiled Hailo models (`.hef`) on Hailo-8, Hailo-8L (HailoRT
  4.x), Hailo-10H and Hailo-15 (HailoRT 5.x); `"backend": "auto"` picks it for `.hef` files; a
  `.hef` compiled for another chip gives a clear error. HailoRT converts the float32 inputs and
  outputs, so `preprocess` / `prediction` stay as for the `.tflite` model. All Hailo agents and
  workflow threads share one device (HailoRT scheduler); workflows give Hailo agents 2 threads
- The Hailo runtime is a separate project, [openNVE-hailo](https://github.com/fr3ak2402/openNVE-hailo)
  (package `opennve_hailo`): HailoRT in Rust with a Python module, built against the installed
  HailoRT 4.x or 5.x, for every Python from 3.11
- `opennve plugin install hailo` sets up the Raspberry Pi in one step (openNVE-hailo `install.sh`):
  PCIe Gen 3, driver, firmware and HailoRT (`hailo-all` / `hailo-h10-all`) and the ready-made
  `opennve_hailo` package for the installed HailoRT version (no Rust or git needed);
  `opennve hailo` (command of the plugin) shows module, driver, HailoRT and devices
- `opennve system` shows HailoRT and its devices with their chip (Hailo-8L, Hailo-10H, ...)

### AMD Kria DPU (plugin vitis: KV260, KR260, K26 / K24)

- Plugin `vitis` in the catalog: agents run compiled Vitis AI models (`.xmodel`) on the DPU
  (DPUCZDX8G) of AMD Kria boards; `"backend": "auto"` picks it for `.xmodel` files. The runtime
  is a separate project, [openNVE-vitis](https://github.com/fr3ak2402/openNVE-vitis) (package
  `opennve_vitis`): the Vitis AI Runtime in Rust with a Python module, with its own Vitis AI
  Runtime inside (independent of the Ubuntu version and AMD's Python packages)
- `opennve plugin install vitis` sets up the board: XRT and the zocl driver, the DPU design
  (KV260: `kv260-benchmark-b4096`), `/etc/vart.conf`, and the ready-made package; `opennve vitis`
  (command of the plugin) shows XRT, the DPU design and the DPU cores
- `opennve system` shows a loaded DPU design (zocl driver) as NPU and suggests the plugin on a Kria
  board without it

### int8 models (opennve quantize)

- `opennve quantize agents.json --data ... --frames ...` makes an int8 TensorFlow Lite model of an
  agent's Keras model from recordings (the training data). It uses the agent's frame
  configuration and preprocessing, takes inputs at random from all files, and compares the int8
  model with the original on other inputs: share of equal classes, IoU / recall of the target
  classes. It warns if they differ clearly
- `--qat`: quantization aware training of the opennve U-Net (`opennve.networks.qat`). The network
  is trained further with the int8 rounding (batch normalization folded, weights per channel,
  activation ranges from the calibration, float32 output convolution) to give the same classes as
  the float network (distillation of the logits, no labels needed; target-class pixels of either network weighted; half of the training tiles with target classes, `--target-share`; checks first that the copy
  without rounding gives the float network's classes and how sure the float network is). Target-class pixels are weighted and the
  best epoch is kept; the activation ranges (minimum / maximum or a percentile) are chosen by
  how well they keep the target classes. Post-training int8 of the U-Net loses many of the insect pixels; QAT keeps
  them. Functional U-Nets with the HSNR layer names (`enc_conv0-1` ... `dec_output`) are copied
  into the opennve U-Net automatically
- Inputs from HDF5 files are taken from time windows at random places, read directly
  (`Hdf5Reader.window_at`): a 300 GB training file needs seconds to minutes, not a pass over all
  events. Without width / height in the file the size is estimated from samples
  (`open_hdf5(..., estimate_size=True)`, or `--width` / `--height`). Progress every 10 s
- Python: `opennve.quantize_agent(...)`, `opennve.quantize_report(report)`

### Weight transfer (opennve transfer)

- `opennve transfer` / `opennve.transfer_weights(source, destination)`: copies trained weights
  into any network with the same layers. Sources: models, `.keras`, Keras 3 `.weights.h5`, Keras 2
  `.h5`. Destinations: models, `.keras` files or a network name (`UNet`: depth, filters, kernel
  size, classes and channels read from the weights). Layers are paired by name or in order per
  layer type with shape checks. The result is compared with the source or a reference model, and
  weights that still have their initial values (saved before the trained weights were loaded)
  are reported. `Network.transfer_weights_from(source, method="auto")`
- Lambda layers: `.keras` files load with any Python version and in safe mode when their Lambda
  layers have a registered replacement (`opennve.register_lambda(pattern, layer)`; built in:
  `resize_to_same<n>` of the HSNR U-Net). Before, such files loaded only with the Python version
  that saved them

### Recordings: time range and seeking

- `time_range()`: first and last event time of a recording, in the time base of `read()`.
- `seek(t_us)`: continue reading at a time, forwards or backwards, also after the end.
- HDF5 files answer both at once (binary search over the time stamps). .raw files decode the file once for `time_range()` and from the start up to the position for `seek()`.

### Fixes

- Softmax of channels-first (`"layout": "nchw"`) segmentation outputs is taken along the class
  axis (it was taken along the width for tiles at the edges and for `result.outputs`);
  `opennve benchmark` compares the classes of such outputs along the class axis as well

## [1.1.0] - 2026-11-20

Faster processing: vectorized segmentation decoding with lazy softmax, threads sized
automatically to the CPU cores of the machine, and agents on the GPU or an NPU. Configurations of
1.0.0 work unchanged.

### Performance

- Segmentation decoding vectorized over the whole batch (one NumPy pass instead of one per tile):
  the decode takes ~0.2 ms instead of ~0.55 ms per tile, results unchanged
- Softmax for segmentation applied lazily: the class maps come from the logits (same argmax), the
  probabilities are computed only for the selected pixels; `Prediction.output` and
  `AgentResult.outputs` are still the probabilities, computed on first access
- CPU inference about 25 % faster: models with a dynamic batch size are made static in memory
  (chunks of `batch_size`, default 8), so XNNPACK runs the whole model including the up-sampling
  of a U-Net (Conv2DTranspose); results unchanged
- Faster softmax (in place, float32)
- Frames about 4.5 × faster (1.4 instead of 6.2 ms for a 1280 × 720 time surface with 80 × 80
  tiles): the time surface is computed for the events only, not for every pixel, and the selected
  tiles are cut out with one copy; results unchanged
- New guide [docs/performance.md](docs/performance.md): int8 models (~2.4 × faster than float16),
  fewer tiles, threads

### Automatic threads

- `"threads": "auto"` for workflow steps, now the default of `frames`, `tiles` and `agent`: the
  threads are sized to the CPU cores of the machine (agent: one thread per core with one
  TensorFlow Lite interpreter thread each; frames / tiles: 1–2 threads); several agent steps share
  the cores
- Agent `"threads": "auto"` (also `null`, the default): a single agent uses all cores up to 4; in
  workflows the interpreter threads follow the agent step threads (cores / step threads)
- `opennve.cpu_count()` (affinity, container CPU limits, environment variable `OPENNVE_CPUS`) and
  `opennve.system_info()`; command `opennve system`

### GPU and NPU

- Agents with TensorFlow Lite models run on the GPU or an NPU: `"device": "gpu"`, `"npu"` or
  `"auto"` in `agents.json`, with the LiteRT 2.4 CompiledModel API (GPU: WebGPU on Windows /
  Linux, Metal on macOS; NPU: Intel Core Ultra, Qualcomm Snapdragon). Falls back to the CPU with
  a message if the device is missing (`"fallback": false` raises an error)
- Models are rewritten in memory for accelerators (static shapes; "same" transposed convolutions
  as "valid" + crop, which the LiteRT GPU otherwise computes wrongly for U-Nets on 80 x 80 tiles);
  a test input checks the results against the CPU when the model is loaded
- `gpu_precision` (`fp16` / `fp32`), `delegate` (TensorFlow Lite delegates, for instance the Coral
  Edge TPU); Keras / SavedModel agents use `tf.device` for `"device": "gpu"`
- Several devices at the same time: `"device": ["gpu", "cpu"]` gives the agent step 2 threads per
  accelerator and one CPU thread per remaining core; each thread takes the next window when it is
  free. The statistics show the inputs per device
- `opennve benchmark` / `opennve.benchmark_agent()`: speed and agreement of CPU, GPU and NPU
- `opennve system` shows the GPU / NPU support of the installed LiteRT; agent steps with GPU / NPU
  agents use 2 threads with `"threads": "auto"`; workflows report where each agent runs
- Extras `npu-intel`, `npu-qualcomm`; dependency `ai-edge-litert>=2.4`
- Dependencies completed: `flatbuffers` (used directly for GPU / NPU models), extras `hdf5`
  (hdf5plugin for compressed HDF5 files), `dev` (pytest, build, packaging); `all` includes
  hdf5plugin
- New guide [docs/accelerators.md](docs/accelerators.md)

### System information

- `opennve system` / `system_info()` show the operating system (name, version, build, kernel;
  `opennve.os_info()`), the computer model, RAM (total, available, container
  limit) and the GPUs and NPUs (Intel AI Boost, AMD Ryzen AI, Apple Neural Engine, Hailo, Coral,
  Rockchip, Qualcomm Hexagon, ...), found through the operating system without extra packages
- `opennve.memory_info()`, `opennve.accelerators()`
- Workflow setting `cpus` (cores to plan for), `queue_size` automatic by default;
  `workflow.thread_plan()` / `thread_report()`, `opennve workflow threads <file> [--cpus n]`

## [1.0.0] - 2026-11-20

First release of openNVE, the Open Neuromorphic Vision Engine: a Python library for event cameras
(DVS / EVS) with the SENSING SE1-S4 driver built in. Requires Python 3.14 or newer; wheels for
Windows x64, Linux x64 / ARM64 (Raspberry Pi 5) and macOS (Apple Silicon and Intel).

### Cameras

- Finding connected cameras, camera configurations in JSON (name, model, serial number, hardware
  settings, filter, output format, time window), several cameras at once (with clock synchronization)
- SENSING SE1-S4 (embedded neuromorphic_drivers with the SE1-S4 driver), Prophesee EVK4 and EVK3 HD
- Automatic WinUSB driver installation on Windows (`install_driver=True`, `opennve driver --install`)

### Events

- Background activity (noise) filter and polarity filter
- Output format with the fields x, y, p, t and l (label); CSV export
- Time windows (40 ms by default), aligned to the camera time

### Recordings

- `.raw` files (Prophesee / Metavision EVT 2.0, 2.1, 3.0) with the same interface as a live camera,
  optionally in real time
- HDF5 files (`.h5`, `.hdf5`) with the columns x, y, p, t and optional labels l: column, compound,
  matrix and pandas layouts; writing labeled events to HDF5
- `open_recording` chooses the reader by the file type

### Frames and tiles

- Frame engine: linear or exponential time surfaces, binary and count frames (for instance 1280 × 720)
- Tiles (for instance 80 × 80) with a minimum number of events, also after processing the frame
- Named frame configurations in their own file (`frames.json`)

### Agents and neural networks

- Agents run TensorFlow Lite (LiteRT) and TensorFlow / Keras models on the tiles or frames of every
  window: classification and segmentation (pixels per class in frame coordinates, statistics)
- Neural networks: U-Net and own architectures, loading models of earlier projects, training with
  Keras, TensorFlow Lite export with float16 / dynamic / int8 quantization, weight transfer
- Registries for new tasks, model runtimes, architectures and weight transfers

### Workflows

- Freely configurable chains of steps (`workflows.json`): camera / recording → time windows → frames
  → tiles → agent → labeled events → CSV / HDF5 / JSON lines
- Every step in its own threads, ordered output, statistics per step; own steps with `register_step`

### Tools

- Command line `opennve`: `list`, `template`, `frame-template`, `check`, `workflow`, `recording`,
  `driver`, `models`, `version`
- Version and build number (`<day of year>.<year>`): `opennve.__version__`, `opennve.BUILD_NUMBER`,
  `opennve version`
- Examples in `examples/`, documentation in `docs/` and in the wiki
