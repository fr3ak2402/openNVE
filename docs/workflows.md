# Workflows

A **workflow** is a freely configurable chain of steps, for instance: read the events of a camera → split them into time windows → build frames → split them into tiles → evaluate the tiles with a neural network → keep the blocks with detections → label the events → save them. Each step runs in its own thread(s), so reading, frame building, inference and writing run at the same time, and slow steps (the neural network) can use several threads.

```text
camera ──► windows ──► frames ×2 ──► agent ×4 ──► require ──► label_events ──► write
(source)               (threads)     (threads)                                 (sink)
   │  queue   │  queue    │  queue      │  queue     │  queue     │  queue      │
```

Workflows are defined in a JSON file (`workflows.json`) next to the [camera](configuration.md), [frame](frames.md) and [agent](agents.md) configurations, or in code.

## Example

`examples/workflows.json` (shortened):

```json
{
    "workflows": [
        {
            "name": "insects",
            "default": true,
            "cameras": "cameras.json",
            "frames": "frames.json",
            "agents": "agents.json",
            "ordered": true,
            "steps": [
                {"type": "camera", "cameras": ["left"], "block_ms": 1000},
                {"type": "windows", "count": 3, "overlap_ms": 200},
                {"type": "frames", "frame": "tiles80", "min_events_per_ms": 0.15},
                {"type": "agent", "agent": "insects"},
                {"type": "require", "agent": "insects", "min_windows": 1},
                {"type": "label_events", "agent": "insects", "label": 2},
                {"type": "log", "agent": "insects"},
                {"type": "write", "format": "csv", "path": "output/{workflow}_{camera}_{date}_{time}.csv"}
            ]
        }
    ]
}
```

Run it:

```sh
opennve workflow run examples/workflows.json                    # the default workflow, until 'stop' + Enter or Ctrl+C
opennve workflow run examples/workflows.json --name insects_raw --debug
opennve workflow list examples/workflows.json
opennve check examples/workflows.json                           # validates all workflows and steps
```

```python
import opennve

workflow = opennve.load_workflow("workflows.json", "insects")   # without a name: the default workflow
workflow.run()                                                   # blocks until the end, Ctrl+C or workflow.stop()
print(workflow.statistics_report())
```

## Workflow settings

| Field | Default | Description |
|---|---|---|
| `name` | – | Name of the workflow |
| `default` | `false` | Workflow used when no name is given (at most one per file) |
| `description` | `""` | Free text |
| `cameras`, `frames`, `agents` | `null` | Configuration files (relative to the workflow file) or the configurations themselves (lists) |
| `steps` | – | The steps, in order. The first step is a source |
| `queue_size` | `null` | Maximum number of items waiting between two steps. A full queue slows the step before it down (back pressure). `null`: automatic, 8 or twice the threads of the busiest step |
| `cpus` | `"auto"` | CPU cores the automatic threads are sized for. `"auto"`/`null`: detected (`opennve.cpu_count()`); a number, for instance to leave cores free for other programs |
| `ordered` | `true` | Sinks (`write`, `collect`) receive the items in the order they were read, also if threads finish them in another order |
| `debug` | `false` | Prints the steps at the start and the statistics at the end |

Every step has `type`, optionally `name` (for the statistics) and `threads`: a number or `"auto"` (default for `frames`, `tiles` and `agent`; the other steps default to 1). See [Multithreading](#multithreading).

## How items flow through the steps

The source creates one **item** (`WorkItem`) per block of events. The item then passes through all steps; each step adds its results:

| `WorkItem` | Set by | Content |
|---|---|---|
| `index`, `camera` | source | Sequence number (0, 1, 2, … over all cameras), camera name |
| `block` | source | The events of the block (`EventWindow`: `polarity_events`, `events`, `start_t`, `end_t`, …) |
| `windows` | `windows` | Time windows of the block (without the step: the block itself) |
| `frames` | `frames` | One `{frame configuration name: Frame}` per window |
| `results` | `agent` | One `{agent name: AgentResult}` per window |
| `events` | `label_events` | Output events with the label field |
| `data` | your steps | Free storage |
| `timings` | workflow | Seconds per step |

A step can drop an item (`require`, or a function that returns `None`); the next steps then do not see it.

## Steps

### Sources

**`camera`** – live cameras of the camera configuration.

| Parameter | Default | Description |
|---|---|---|
| `cameras` | `null` | Camera names (`null`: all cameras of the file). Several cameras are read in turn; each block keeps its camera name |
| `block_ms` | `null` | Block length in ms (`null`: the `window` duration of the camera configuration) |
| `max_blocks`, `duration_s` | `null` | Stop after this many blocks / seconds |
| `install_driver` | `false` | Install missing USB drivers first (Windows) |

**`recording`** (also `raw`, `hdf5`) – recordings: `.raw` files and [HDF5 files](hdf5-files.md) (`.h5`, `.hdf5`), chosen by the file type.

| Parameter | Default | Description |
|---|---|---|
| `path` | – | File, glob pattern (`"recordings/*.raw"`, `"data/*.h5"`) or list; files are read one after the other |
| `camera` | `null` | Camera of the camera configuration whose filter, output format and window are used |
| `block_ms` | `null` | Block length (`null`: window of the camera configuration, else 40 ms) |
| `speed` | `null` | `1.0` = real time, `null` = as fast as possible |
| `max_blocks` | `null` | Stop after this many blocks |
| `chunk_kb` | `null` | `.raw`: bytes read at once (1024 KB; 16 KB with a `speed`, for smooth playback) |
| `dataset`, `time_unit`, `sort` | `null`, `"auto"`, `false` | HDF5: dataset with the events, unit of the time stamps, sort by time (see [HDF5 files](hdf5-files.md)) |
| `sample` | `null` | Only this many blocks per file, evenly spread over its whole length: a quick look at long recordings. HDF5 files jump to each block directly; `.raw` files are decoded up to it |

Labels of HDF5 files are kept in `item.block.polarity_events["l"]` and, with the output field `l`, in the written events.

### Processing

**`windows`** – splits each block into time windows.

| Parameter | Description |
|---|---|
| `count`, `overlap_ms` | `count` windows of equal size that cover the block, neighbours overlapping by `overlap_ms`. Example: 1000 ms, 3 windows, 200 ms overlap → 0–467, 267–733, 533–1000 ms |
| `duration_ms`, `step_ms` | Alternatively: windows of `duration_ms` every `step_ms` (sliding windows) |
| `align` | `block` (default): the windows start at the start of the block. `first_event`: they start at the first event of the block (as `build_bounds` of the previous workflow engine) |

**`frames`** – builds the frames of each window.

| Parameter | Description |
|---|---|
| `frame` | Name of a frame configuration, an inline configuration (object), or a list (several frames per window) |
| `min_events_per_ms` | Minimum events per tile relative to the window length, for instance `0.15` = 50 events for a 333 ms window (overrides `min_events` of the configuration) |

**`tiles`** – splits frames that were built without tiles (after processing the frame, for instance).

| Parameter | Default | Description |
|---|---|---|
| `frame` | `null` | Frame configuration whose frames are split (`null`: all) |
| `size` | `80` | Tile size in pixels |
| `min_events` | `1` | Minimum events per tile (0 = all tiles) |
| `min_events_per_ms` | `null` | Minimum relative to the window length (overrides `min_events`) |

**`agent`** – runs agents on the frames / tiles of every window. Each thread loads its own copy of the model.

| Parameter | Description |
|---|---|
| `agent` | Agent name (from `agents`), an inline agent configuration, or a list |
| `frame` | Frame configuration the agent uses (default: the agent's `frame` setting, or the only frame) |

**`tile_filter`** – a small learned filter in front of the agent: drops tiles in which the agent would find nothing, so the model gets less work. Per tile it computes nine numbers from the events (how many, in how many 4 × 4 pixel cells, how concentrated in the densest cells, how clustered, how spread out, share of ON events) and scores them with a tiny neural network (9 → 16 → 1, numpy, about 5 µs per tile). Unlike a higher `min_events` it can keep a small insect with few events and drop a tile full of scattered noise. Train it with `opennve tile-filter train` (see the [command line](cli.md#opennve-tile-filter-train-workflowsjson)): it learns from what the agent finds, so check the workflow with it on a labeled recording (`opennve evaluate`).

| Parameter | Default | Description |
|---|---|---|
| `filter` | – | The filter file (`.json`, from `opennve tile-filter train`; relative to the workflows file) |
| `frame` | `null` | Frame configuration whose tiles are filtered (`null`: all) |
| `threshold` | the file's | Score a tile needs to be kept, 0 .. 1; lower keeps more tiles (and more detections) |

```json
{"type": "tile_filter", "filter": "../models/tile_filter.json"},
{"type": "agent", "agent": "unet", "batch_size": 64}
```

**`require`** – keeps only items in which an agent found something; drops the others.

| Parameter | Default | Description |
|---|---|---|
| `agent` | – | Agent name |
| `min_windows` | `1` | Minimum number of windows with at least one selected prediction |
| `min_pixels` | `null` | Segmentation: a prediction counts only with at least this many target pixels |

**`rain`** – recognizes rain in the events and drops rainy blocks, so nothing after it runs while it rains (no agent, nothing written). No trained model: on an event camera a falling drop is a thin streak in a time slice of a few milliseconds, and rain is **many similar streaks** everywhere in the image, with one common direction (vertical, or slanted in the wind) and about the same length, that **move together along that direction**. Insects, a car, swaying plants or noise are a few compact objects, have no common direction, or do not move along it. The step measures this in time slices of `slice_ms` (images of the events, isolated pixels left out as noise):

| Feature | Meaning | Rain |
|---|---|---|
| `rate` | events per ms and megapixel | many |
| `coverage` | share of the image (cells of `cell` pixels) with structured activity | almost everywhere |
| `alignment` | 0 .. 1: how strongly one direction dominates the gradients of the slices (structure tensor) | high |
| `angle` | direction of the structures in degrees from vertical (> 0: lower end to the right) | near 0, slanted in the wind |
| `streaks` | elongated objects (connected pixels, at least `streak_elongation` times as long as wide) within `streak_angle` degrees of the common direction, per slice and megapixel | many |
| `similarity` | 0 .. 1: share of all objects that are such similar streaks | high |
| `motion` | -1 .. 1: consecutive slices fit better moved along the common direction (> 0, falling) or against it | high |
| `verticality`, `fall` | vertical structures, motion straight down (vertical rain only) | – |

The features need about a second of events, so the step collects the blocks of each camera into **periods of `period_ms`** (1000 ms; with blocks of 40 ms that is 25 blocks) and judges every full period: it is rainy if every threshold that is set is reached, and a few periods in a row switch rain on and off (hysteresis), so the state does not flicker. The state holds until the next period: blocks after a rainy period are dropped. Blocks of at least `period_ms` are judged on their own. Put the step right after the source (it runs in one thread and gets the blocks in order).

```json
{"type": "camera"},
{"type": "rain", "min_motion": 0.5},
{"type": "windows", "count": 3},
...
```

| Parameter | Default | Description |
|---|---|---|
| `min_rate` | `20` | Events per ms and megapixel (leaves out almost empty periods) |
| `min_coverage` | `0.4` | Share of the image with activity |
| `min_alignment` | `0.3` | One common direction |
| `min_streaks` | `20` | Similar streaks per slice and megapixel |
| `min_similarity` | `0.3` | Share of the objects that are similar streaks |
| `min_motion` | `0.4` | Motion along the streaks, falling |
| `max_angle` | `45` | Largest angle of the streaks from vertical |
| `min_verticality`, `min_fall` | `null` | Vertical structures, motion straight down (only for vertical rain) |
| `period_ms` | `1000` | Length of the periods that are judged (blocks are collected into them) |
| `on_windows`, `off_windows` | `2`, `3` | Rainy periods in a row that switch rain on, dry periods that switch it off |
| `scope` | `"all"` | `all`: rain seen by one camera stops all cameras; `camera`: each camera on its own |
| `model` | `null` | A trained rain model (`.json` or `.tflite` of the small network or of the rain CNN from [`opennve rain-train`](cli.md#opennve-rain-train-recording---validation----output-modelsrainjson), relative to the workflows file): it judges every period instead of the thresholds (`min_…`, `max_angle` are not used, the period is the model's); the hysteresis stays |
| `model_threshold` | `null` | Probability from which the model calls a period rainy (default: the model's, 0.5) |
| `drop` | `true` | `false`: rainy blocks go on too, only marked (`item.data["rain"]["raining"]`, with a model also `["probability"]`), for instance to show rain live |
| `slice_ms`, `max_slices`, `scale`, `max_shift`, `cell`, `cell_level`, `streak_elongation`, `streak_angle` | `10`, `24`, `2`, `12`, `16`, `0.25`, `2.5`, `20` | How the features are measured |

**With a trained model** the step learns the decision from your recordings instead of thresholds set by hand: `opennve rain-train` trains a small neural network on the same features from recordings with a table of rain sections, rain labels per event, or recordings with and without rain, and reports precision and recall per period and per rain intensity (see the [command line](cli.md#opennve-rain-train-recording---validation----output-modelsrainjson)). `{"type": "rain", "model": "../models/rain.json"}`.

`null` switches a threshold off. The defaults are starting values from simulated rain (vertical, fast, light and slanted) against insects, swaying vegetation and grass, a cable and noise: the features depend on the sensor, the lens, the distance of the drops and the noise filter, so **calibrate them with your recordings**: `opennve rain --rain "data/rain/*.h5" --dry "data/dry/*.h5" --block-ms 1000` (use the `period_ms` of the step) shows the features of both and suggests thresholds that separate them (with the step to copy); `opennve rain recording.h5` shows which periods the thresholds find rainy (`--csv` per period). The workflow log says when rain starts and stops; the statistics count the dropped blocks (`rain_blocks`, `rain_periods`). Kept blocks carry the last features in `item.data["rain"]`. In Python: `opennve.events.rain.rain_features(window)`, `RainDetector`, `RainMonitor`.

**`label_events`** – labels the events of the block with the predictions: an event is labeled if, in a window containing its time stamp, the agent predicted a target pixel at its position (segmentation) or selected its tile (classification). With overlapping windows, one match is enough.

| Parameter | Default | Description |
|---|---|---|
| `agent` | – | Agent name |
| `label` | `null` | Value for labeled events (`null`: the predicted class id) |
| `field` | `"l"` | Name of the label field |
| `only_labeled` | `true` | Keep only labeled events (`false`: all events, unlabeled with 0) |

The result (`item.events`) has the output format of the camera (for instance `x, y, p, t`) plus the label field.

**`stereo`** (optional) – for two cameras (`camera` step with two cameras, ideally with the sync cable): pairs the blocks of both cameras that cover the same time and compares what the agent detected in each. Without this step both cameras are processed independently.

| Parameter | Default | Description |
|---|---|---|
| `agent` | – | Agent whose detections are compared |
| `cameras` | `null` | `[left, right]` (`null`: the first two cameras that come); `left` is the camera on the left (for the disparity) |
| `confirm` | `false` | Keep only detections both cameras saw: the others are deselected, so `require` and `label_events` after this step only see confirmed insects (fewer false positives) |
| `max_dy` | `null` | Cameras side by side and rectified (an object lies in the same rows of both images): pair the objects of both cameras whose rows differ by at most this many pixels. `null`: only "both cameras saw something in this window" |
| `min_disparity`, `max_disparity` | `0`, `null` | Allowed `x left - x right` of a pair (pixels) |
| `focal_px`, `baseline_mm` | `null` | Focal length in pixels and distance of the cameras: distance of each pair = `focal_px * baseline_mm / disparity` (needs `max_dy`) |
| `max_offset_ms` | `0` | Blocks whose start times differ by at most this much belong together (`0`: the same start, as with the sync cable) |
| `max_held` | `32` | Blocks of one camera kept while waiting for the other (then passed on alone) |

Objects are groups of neighbouring target pixels (segmentation) or neighbouring selected tiles (classification). The result is in `item.data["stereo"]` and in the JSON lines of `write`:

```json
"stereo": {"partner": "right", "side": "left", "windows": [
    {"objects": 1, "both": true, "matches": [{"left": {"x": 152.0, "y": 80.5, "pixels": 81},
     "right": {"x": 127.0, "y": 81.0, "pixels": 77}, "disparity": 25.0, "distance_mm": 2000.0}]}]}
```

A block without a block of the other camera (`"partner": null`) counts as seen by one camera only. The step runs in one thread and gets the blocks in order; `log` adds `stereo with right: 2/3 windows in both`, the statistics count `pairs`, `alone`, `confirmed` and `unconfirmed` windows.

```json
{"type": "camera", "cameras": ["left", "right"], "block_ms": 1000},
{"type": "windows", "count": 3, "overlap_ms": 200},
{"type": "frames", "frame": "tiles80"},
{"type": "agent", "agent": "insects"},
{"type": "stereo", "agent": "insects", "confirm": true},
{"type": "require", "agent": "insects"},
{"type": "label_events", "agent": "insects", "label": 1},
{"type": "write", "format": "csv", "path": "output/{workflow}_{camera}_{date}_{time}.csv"}
```

**`log`** – prints one line per item, in the order of the items (one thread): block, events, windows, tiles, positive windows and pixels per agent, step timings (`"timings": false` hides them; `"agent"` limits the output to one agent).

**`callback`** – calls a Python function (only from code, see below).

### Sinks

**`write`** – writes to files (one thread).

| Parameter | Default | Description |
|---|---|---|
| `format` | `"csv"` | `csv`: one row per event (`item.events`, or all events of the block if no step set events); `hdf5`: the same events in an [HDF5 file](hdf5-files.md) (one dataset per column, labels included); `jsonl`: one JSON line per item with its windows and the selected predictions (with pixels) |
| `path` | `"output/{workflow}_{date}_{time}.csv"` | File name with placeholders `{workflow}`, `{camera}`, `{date}`, `{time}`, `{datetime}` (start of the workflow) and `{index}`. Files are appended; the CSV header is written once |
| `camera_column` | `false` | CSV: camera name as the first column |

**`collect`** – keeps the items in memory (`workflow.results`), for use from code.

Several sinks are possible, for instance a CSV and a JSON lines file.

## Evaluating a workflow (`opennve evaluate`)

Run a workflow over a **labeled** recording (an HDF5 file with the column `l`, for instance 2 =
insect) and compare the events it wrote with the labels, event by event:

```sh
opennve evaluate output/insects_left.csv data/flight_labeled.h5 --labels 2 --output output/evaluation.json
```

Every event of the recording is matched with the written events by its time stamp, position and
polarity:

| | found (in the CSV) | not found |
|---|---|---|
| **target** (label 2) | true positive (TP) | false negative (FN) |
| **no target** | false positive (FP) | true negative (TN) |

The report gives precision (found events that are targets), recall (target events found), F1, IoU,
accuracy and the false positive rate, plus the counts per time bin and per label of the reference,
and warns if many written events are not in the recording (another recording, another time base).

- The predictions are a CSV with a header (as the `write` step writes it) or an HDF5 file. With a
  label column (`label_events`) only the rows with a label other than 0 count as found, so
  `"only_labeled": false` works too.
- Events the workflow dropped (filters, `require`, blocks without detection) count as not found.
- If the workflow processed only a part of the recording (`max_blocks`), give that part with
  `--start` / `--end`.

In Python:

```python
report = opennve.evaluate_events("output/insects_left.csv", "data/flight_labeled.h5", labels=[2])
print(report.text())
report.metrics["recall"], report.counts.fp, report.bins, report.labels
report.save("output/evaluation.json")
```

## Multithreading

- Every step runs in its own thread; `"threads": n` starts n threads for that step. Each thread has its own step instance, so every `agent` thread has its own model.
- **Automatic threads:** `"threads": "auto"` (the default of `frames`, `tiles` and `agent`) sizes the step to the hardware. openNVE reads the CPU cores this process may use (`opennve.cpu_count()`: affinity, container limits, environment variable `OPENNVE_CPUS`, or the workflow's `cpus`):
  - `agent`: one thread per core (at most 16) with **one TensorFlow Lite interpreter thread each** — several interpreters in parallel are faster than one interpreter with several threads, and *agent threads × interpreter threads* never exceeds the cores. Above 16 cores, the remaining cores go to the interpreters. Several agent steps share the cores equally. TensorFlow (Keras) models run in one thread, TensorFlow uses all cores itself.
  - With a fixed number of agent threads, agents with `"threads": "auto"` get *cores / agent threads* interpreter threads; with fixed interpreter threads in `agents.json`, the agent step gets *cores / interpreter threads* threads.
  - `frames`, `tiles`: 1 thread up to 7 cores, 2 from 8 cores (they need ~0.1 ms per tile against ~4 ms in the agent).
  - Agents on a GPU / NPU: with LiteRT 2.5 one thread per 4 cores, 2 to 4; with LiteRT 2.4 and other accelerator backends (Hailo, ...) 2. Agents with several devices (`"device": ["gpu", "cpu"]`): that many threads per accelerator, the other cores on the CPU; see [GPU and NPU](accelerators.md#gpu-and-cpu-together). `"accelerator_threads": n` on the agent step sets the number.
  - `opennve workflow threads workflows.json` (or `workflow.thread_report()`, `workflow.thread_plan()`) shows the threads for this machine; `--cpus 8` shows them for another one.
- Sources and `write` / `collect` run in one thread.
- The steps are connected by queues of `queue_size` items. When a step is slower than the source, the queue fills up and the source waits; for live cameras the camera buffer then grows, so give slow steps enough threads.
- With `"ordered": true`, the sinks write the items in the original order.
- Threads help where the work releases Python's global interpreter lock: numpy, OpenCV, the LiteRT interpreter (CPU) and TensorFlow do. LiteRT's GPU / NPU path (CompiledModel) does from LiteRT 2.5 on; 2.4 held the lock while the GPU computed, so the other threads waited (on a Mac Studio M4 Max a workflow reached only half of what the model alone could do). `opennve benchmark --devices cpu,gpu,cpu+gpu` measures it. On a 2-core machine, 2 `agent` threads with 1 interpreter thread each ran a U-Net (80 × 80 tiles) at 3.7 ms per tile, 1 agent thread with 2 interpreter threads at 4.7 ms, 1 × 1 at 6.9 ms; 2 × 2 (more threads than cores) made an int8 model 4 times slower.
- `workflow.statistics()` / `statistics_report()` show the items, dropped items and time per item of every step: the step with the highest time per item is the one to give more threads.

## Stopping and errors

- `opennve workflow run`: type `stop` and Enter, or press Ctrl+C. `--duration 60` stops after 60 s.
- In code: `workflow.run(duration_s=None)` blocks; `workflow.start()` returns immediately, `workflow.stop()` stops the source and `workflow.join()` waits.
- After a stop, the blocks already read are still processed and written.
- If a step raises an exception, the workflow stops and `run()` / `join()` raises it.

## Workflows in code

```python
import opennve

def count_on(item):                                   # a function as a step
    item.data["on_events"] = int(item.block.polarity_events["on"].sum())
    return item                                       # None drops the item

workflow = opennve.Workflow.from_steps(
    "my_workflow",
    [
        {"type": "raw", "path": "recording.raw", "block_ms": 1000},
        {"type": "frames", "frame": {"name": "t80", "tiles": {"size": 80}}},
        {"type": "agent", "agent": {"name": "insects", "model": "models/unet_int8.tflite",
                                    "prediction": {"task": "segmentation", "activation": "softmax", "target_classes": [2]}},
         "threads": 2},
        count_on,
        {"type": "collect"},
    ],
    frames="frames.json",                             # optional configuration files
)
workflow.run()
for item in workflow.results:
    print(item.index, item.data["on_events"], len(item.results[0]["insects"].selected))
```

`workflow.add_step(step, position=None, **params)` adds a step (type name, dictionary or function) before the start.

### Own step types

```python
@opennve.register_step("denoise_frames")
class DenoiseFrames(opennve.Step):
    PARAMETERS = {"kernel": 3}             # allowed parameters and defaults

    def validate(self):                    # when the workflow is created
        if self.params["kernel"] % 2 == 0:
            raise ValueError("kernel must be odd")

    def setup(self):                       # once per thread, before the first item
        ...

    def process(self, item):               # per item; return None to drop it
                                           # (or a list: items kept back earlier, see flush)
        for frames in item.frames:
            for frame in frames.values():
                ...
        return item

    def close(self):                       # once per thread, after the last item
        ...
```

Then `{"type": "denoise_frames", "kernel": 5, "threads": 2}` works in `workflows.json`. A step that has to wait for other items (like `stereo` for the block of the other camera) returns a list from `process()`: the items it passes on now (an empty list keeps the item for later), and the rest from `flush()` at the end. Sources set `kind = "source"` and implement `items(stop_event)` (a generator of `WorkItem`), sinks set `kind = "sink"`. `opennve.list_steps()` lists all registered step types. A step has access to `self.context` (workflow name, configuration files, `context.frame_config(name)`, `context.agent_config(name)`, `context.log(message)`).

## Migration from the previous workflow engine

| Previous code | openNVE |
|---|---|
| `workflow.json` with `event_cameras`, `workers`, `vision_engine`, `frame_engine`, `agent_name`, `output_file` | `workflows.json` with `cameras`, `frames`, `agents` and a list of `steps` |
| Worker `collector` (VisionEngine, `sequence_length_ms`, test data) | Step `camera` (`block_ms`) or `raw` (recordings instead of the test mode) |
| `frame_engine.sequence_windows`, `sequence_overlap_ms` (`build_bounds`) | Step `windows` with `count`, `overlap_ms` and `"align": "first_event"` (same window bounds) |
| `frame_weight_px`, `frame_height_px`, `tile_size_px` | Frame configuration (`width`, `height`, `tiles.size`) |
| Tile threshold `(upper - lower) / 10000 * 1.5` | `"min_events_per_ms": 0.15` |
| Worker `processor` (several) | Steps `frames`, `agent` (with `threads`), `require`, `label_events` |
| `true_count >= 1` | Step `require` with `min_windows` |
| Event matching per window, `l = 2` | Step `label_events` with `"label": 2` |
| Worker `writer` (CSV, `file_prefix`, date and time) | Step `write` with a `path` pattern |
| `stop` in the console | The same with `opennve workflow run` |
| Debug output (timings, detections) | Step `log`, `"debug": true`, `statistics_report()` |
