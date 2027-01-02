"""Command line interface.

    python -m opennve list [--json] [--config cameras.json]
    python -m opennve template SE1-S4 [--serial 05110634] [--name left]
    python -m opennve frame-template [--name tiles80] [--width 1280 --height 720] [--tiles 80]
    python -m opennve check cameras.json frames.json agents.json workflows.json [--load]
    python -m opennve workflow run workflows.json [--name insects] [--duration 60] [--debug]
    python -m opennve workflow list workflows.json
    python -m opennve models
    python -m opennve driver [--install] [--model SE1-S4] [--force]
    python -m opennve raw recording.raw [--json]
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys

from .cameras.config import CameraConfig, load_configs
from .frames import FrameConfig, TileConfig, TimeSurfaceConfig, frame_configs_from_data
from .agents import Agent, agent_configs_from_data
from .cameras.discovery import list_cameras
from .cameras.models import MODELS


def _list(args) -> int:
    configs = load_configs(args.config) if args.config else []
    cameras = list_cameras(configs)
    if args.json:
        print(json.dumps([camera.to_dict() for camera in cameras], indent=4))
        return 0
    if not cameras:
        print("No camera found")
        return 0
    for camera in cameras:
        name = f" ({camera.name})" if camera.name else ""
        state = "ok" if camera.available else f"error: {camera.error}"
        print(f"{camera.model:<10} {camera.serial or '-':<10} {camera.connection:<32} {state}{name}")
    return 0


def _template(args) -> int:
    config = CameraConfig(model=args.model, serial=args.serial, name=args.name)
    print(config.to_json())
    return 0


def _frame_template(args) -> int:
    config = FrameConfig(
        name=args.name,
        width=args.width,
        height=args.height,
        mode=args.mode,
        tiles=None if args.tiles is None else TileConfig(size=args.tiles),
        time_surface=TimeSurfaceConfig(decay=args.decay),
    )
    config.validate()
    print(json.dumps({"frames": [config.to_dict()]}, indent=4))
    return 0


def _describe_frame(config: FrameConfig) -> str:
    size = f"{config.width or 'sensor'} x {config.height or 'sensor'}"
    mode = config.mode + (f" ({config.time_surface.decay})" if config.mode == "time_surface" else "")
    tiles = f"tiles {config.tiles.size} px" if config.tiles else "no tiles"
    return f"{size}, {mode}, {tiles}"


def _workflow(args) -> int:
    from .workflows import Workflow, load_workflow_config, load_workflow_configs

    if args.action == "list":
        for config in load_workflow_configs(args.path):
            default = " (default)" if config.default else ""
            print(f"{config.name}{default}: {' -> '.join(step['type'] for step in config.steps)}")
        return 0
    config = load_workflow_config(args.path, args.name)
    if args.debug:
        config.debug = True
    if args.cpus is not None:
        config.cpus = args.cpus
    workflow = Workflow(config)
    if args.action == "threads":
        print(workflow.thread_report())
        return 0
    print(workflow.describe())
    print(workflow.thread_report())
    if not args.no_input:
        import sys
        import threading

        print("Enter 'stop' (or press Ctrl+C) to stop.", flush=True)

        def listen():
            for line in sys.stdin:
                if line.strip().lower() in ("stop", "q", "quit", "exit"):
                    print("stopping ...", flush=True)
                    workflow.stop()
                    return

        threading.Thread(target=listen, daemon=True).start()
    workflow.run(duration_s=args.duration)
    print(workflow.statistics_report())
    return 0


def _version(args) -> int:
    from ._version import version_info

    from .plugins import installed_plugins

    info = version_info()
    info["plugins"] = {name: plugin.version or "?" for name, plugin in installed_plugins().items()}
    if args.json:
        print(json.dumps(info, indent=4))
        return 0
    print(f"openNVE {info['version']} (build {info['build']})")
    source = {"wheel": "", "git": ", from the last git commit", "today": ", not a built wheel"}[info["build_source"]]
    print(f"  build date            {info['build_date']}{source}")
    for key, label in (
        ("neuromorphic_drivers", "neuromorphic_drivers"),
        ("python", "Python"),
        ("platform", "platform"),
        ("numpy", "numpy"),
        ("opencv", "OpenCV"),
        ("h5py", "h5py"),
        ("litert", "LiteRT"),
        ("flatbuffers", "flatbuffers"),
    ):
        print(f"  {label:<21} {info[key] or '-'}")
    print("  optional (extras):")
    for key, label, extra in (
        ("tensorflow", "TensorFlow", "tensorflow"),
        ("pytorch", "PyTorch", "pytorch"),
        ("pandas", "pandas", "pandas"),
        ("tables", "PyTables", "pandas"),
        ("hdf5plugin", "hdf5plugin", "hdf5"),
        ("npu_intel", "NPU Intel SDK", "npu-intel"),
        ("npu_qualcomm", "NPU Qualcomm SDK", "npu-qualcomm"),
    ):
        hint = f"extra {extra}"
        print(f"  {label:<21} {info[key] or f'- ({hint})'}")
    print("  plugins:" + ("" if info["plugins"] else "               - (opennve plugin list)"))
    for name, version in info["plugins"].items():
        print(f"  {name:<21} {version}")
    return 0


def _system(args) -> int:
    from .system import format_bytes, system_info

    info = system_info()
    if args.json:
        print(json.dumps(info, indent=4))
        return 0
    memory = info["memory"]
    ram = format_bytes(memory["total"])
    if memory["available"] is not None:
        ram += f" ({format_bytes(memory['available'])} available)"
    if memory["limit"] is not None:
        ram += f", limit {format_bytes(memory['limit'])}"

    def devices(items):
        if not items:
            return ["none found"]
        lines = []
        for item in items:
            details = [value for value in (format_bytes(item["memory"]) if item["memory"] else None, item["driver"]) if value]
            lines.append(item["name"] + (f" ({', '.join(details)})" if details else ""))
        return lines

    system = info["os"]
    build = f", build {system['build']}" if system.get("build") else ""
    print(f"{system['name']} ({info['machine']}{build}), Python {info['python']}")
    print(f"  kernel                {system['kernel']}")
    if info["model"]:
        identifier = info.get("model_identifier")
        print(f"  model                 {info['model']}" + (f" ({identifier})" if identifier and identifier != info["model"] else ""))
    print(f"  processor             {info['processor']}")
    print(f"  logical CPUs          {info['logical_cpus']}")
    print(f"  physical cores        {info['physical_cores'] or '-'}")
    print(f"  usable by openNVE     {info['usable_cpus']} ({info['usable_cpus_source']})")
    print(f"  RAM                   {ram}")
    for label, items in (("GPU", info["gpus"]), ("NPU", info["npus"])):
        for number, line in enumerate(devices(items)):
            print(f"  {label if number == 0 else '':<22}{line}")
    litert = info.get("litert") or {}
    if litert.get("version"):
        from .workflows.benchmark import _gpu_text

        parts = [_gpu_text(litert)]
        for npu in litert.get("npu", []):
            parts.append(f"NPU {npu['name']}" + ("" if npu["sdk_installed"] else
                                                 f" ({npu.get('reason') or 'needs pip install ' + npu['install']})"))
        if not litert.get("compiled_model"):
            parts = ["CPU only (GPU / NPU need ai-edge-litert 2.5 or newer)"]
        print(f"  LiteRT {litert['version']:<15}{', '.join(parts)}")
    else:
        print("  LiteRT                not installed")
    pytorch = info.get("pytorch") or {}
    if pytorch.get("installed"):
        gpu = {"cuda": "CUDA", "mps": "Apple MPS", "xpu": "Intel XPU"}.get(pytorch.get("gpu"), "")
        if pytorch.get("gpu_name"):
            gpu += f" ({pytorch['gpu_name']})"
        print(f"  PyTorch {pytorch['version']:<14}{'GPU via ' + gpu if gpu else 'CPU only (no GPU found)'}")
    from .plugins import catalog, installed_plugins

    plugins = installed_plugins()
    for name, installed in plugins.items():
        plugin = installed.plugin
        if plugin is not None and plugin.system_lines is not None:
            try:
                for line in plugin.system_lines(info.get("plugins", {}).get(name, {})):
                    print(f"  {line}")
            except Exception as error:
                print(f"  plugin {name}: {error}")
    # hardware that a plugin not yet installed would use
    if any(device.get("vendor") == "Hailo" for device in info.get("npus", [])) and "hailo" not in plugins:
        print("  Hailo                 plugin not installed: opennve plugin install hailo")
    kria = any(device.get("driver") == "zocl" for device in info.get("npus", [])) or any(
        name in (info.get("model") or "") for name in ("Kria", "K26", "K24", "KV260", "KR260", "KD240"))
    if kria and "vitis" not in plugins:
        print("  AMD Kria DPU          plugin not installed: opennve plugin install vitis")
    return 0


def _batch_sizes(text: str) -> list[int]:
    try:
        values = [int(item) for item in text.split(",") if item.strip()]
    except ValueError:
        raise argparse.ArgumentTypeError(f"must be integers, comma separated: {text}")
    if not values or any(value <= 0 for value in values):
        raise argparse.ArgumentTypeError(f"must be positive integers: {text}")
    return values


def _benchmark_workflow(args) -> int:
    from .workflows import benchmark_workflow

    settings = [item.strip() for item in args.settings.split(",") if item.strip()] if args.settings else None
    try:
        report = benchmark_workflow(args.workflows, args.workflow, settings=settings, recording=args.recording,
                                    precision=args.precision, cpus=args.cpus, blocks=10 if args.quick else None,
                                    model=not args.skip_model, output=args.output, usage=args.usage,
                                    batch_sizes=args.batch_size, accelerator_threads=args.accelerator_threads,
                                    profile=args.profile,
                                    say=(lambda line: None) if args.json else print)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report, indent=2, default=str))
    return 0


def _tile_thresholds(args) -> int:
    from .workflows import analyze_tile_thresholds, tile_thresholds_report

    try:
        report = analyze_tile_thresholds(args.workflows, args.workflow, recording=args.recording,
                                         thresholds=args.thresholds, blocks=args.blocks, cpus=args.cpus,
                                         output=args.output, say=(lambda line: None) if args.json else print)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, default=str) if args.json else "\n" + tile_thresholds_report(report))
    return 0


def _tile_filter(args) -> int:
    from .workflows import tile_filter_report, train_tile_filter

    try:
        targets = [int(value) for value in args.labels.split(",") if value.strip()] if args.labels else [2]
        validation_targets = ([int(value) for value in args.validation_labels.split(",") if value.strip()]
                              if args.validation_labels else None)
        report = train_tile_filter(args.workflows, args.workflow, recordings=args.recording or None,
                                   output=args.output, recall=args.recall, blocks=args.blocks, cpus=args.cpus,
                                   target=args.target, targets=targets, min_label_events=args.min_label_events,
                                   sample=args.sample, files=args.files,
                                   validation_recordings=args.validation_recording or None,
                                   validation_targets=validation_targets,
                                   say=(lambda line: None) if args.json else print)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    report.pop("model", None)
    print(json.dumps(report, indent=2, default=str) if args.json else "\n" + tile_filter_report(report))
    return 0


def _benchmark(args) -> int:
    from .agents import benchmark_agent, benchmark_report, load_agent_config
    from .frames import load_frame_config

    config = load_agent_config(args.agents, args.agent)
    frames = None
    if args.recording:
        if not args.frames:
            print("--recording needs --frames (the frame configuration file)", file=sys.stderr)
            return 2
        from .recordings import open_recording

        frame_config = load_frame_config(args.frames, args.frame or config.frame)
        frames = []
        with open_recording(args.recording, window={"duration_ms": args.window_ms}) as recording:
            for window in recording.windows():
                frame = window.frame(frame_config)
                if config.input != "tiles" or frame.tiles:
                    frames.append(frame)
                if len(frames) >= args.windows:
                    break
    devices = [device.strip() for device in args.devices.split(",") if device.strip()]
    print(f"agent {config.name}: {config.model_path.name}")
    results = benchmark_agent(config, devices, frames=frames, count=args.inputs,
                              usage_s=(args.usage_seconds or 2.0) if args.usage or args.usage_seconds else 0)
    if args.json:
        print(json.dumps(results, indent=4))
    else:
        print(benchmark_report(results))
    return 0


def _train(args) -> int:
    import glob

    from .agents import load_agent_config
    from .frames import load_frame_config
    from .networks.train import train_network, train_report

    config = load_agent_config(args.agents, args.agent)
    if config.frame is None and not args.frame:
        print("the agent has no \"frame\": give the frame configuration with --frame", file=sys.stderr)
        return 2
    recordings = []
    for pattern in args.data:
        matches = sorted(glob.glob(pattern, recursive=True))
        recordings.extend(matches or [pattern])
    missing = [path for path in recordings if not os.path.exists(path)]
    if missing:
        print(f"not found: {', '.join(missing)}", file=sys.stderr)
        return 2
    options = {}
    for item in args.set or []:
        key, separator, value = item.partition("=")
        if not separator:
            print(f"--set expects key=value, not {item!r}", file=sys.stderr)
            return 2
        try:
            options[key] = json.loads(value)
        except ValueError:
            options[key] = value
    labels = [int(value) for value in args.labels.split(",") if value.strip()] if args.labels else []
    if args.target != "teacher" and not labels:
        print("--labels: the labels of the objects in the recordings, for instance 1 or 2", file=sys.stderr)
        return 2
    frame_config = load_frame_config(args.frames, args.frame or config.frame)
    output = args.output or os.path.join(os.path.dirname(os.fspath(config.model_path)), "small_unet")
    progress = None if args.json else (lambda message: print(message, flush=True))
    try:
        report = train_network(
            config, recordings, frame_config, output, teacher=args.teacher, target=args.target, labels=labels,
            target_class=args.target_class, network=args.network, options=options, tiles=args.tiles,
            target_share=args.target_share, hard_negatives=args.hard_negatives, tile_weight=args.tile_weight,
            epochs=args.epochs, batch_size=args.batch_size,
            learning_rate=args.learning_rate, target_weight=args.target_weight, window_ms=args.window_ms,
            width=args.width, height=args.height, int8=not args.no_int8, seed=args.seed,
            say=progress or (lambda message: None),
        )
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report, indent=2, default=str))
        return 0
    print("\n" + train_report(report))
    chosen = report["files"]["int8"] or report["files"]["tflite"]
    try:
        model = os.path.relpath(chosen, pathlib.Path(args.agents).resolve().parent)
    except ValueError:
        model = chosen
    print(f"\nagent with the new model: \"model\": \"{pathlib.Path(model).as_posix()}\" "
          f"(or the float32 / float16 file; opennve benchmark compares them)")
    return 0


def _quantize(args) -> int:
    import glob

    from .agents import load_agent_config, quantize_agent, quantize_report
    from .frames import load_frame_config

    config = load_agent_config(args.agents, args.agent)
    if config.frame is None and not args.frame:
        print("the agent has no \"frame\": give the frame configuration with --frame", file=sys.stderr)
        return 2
    recordings = []
    for pattern in args.data:
        matches = sorted(glob.glob(pattern, recursive=True))
        recordings.extend(matches or [pattern])
    missing = [path for path in recordings if not os.path.exists(path)]
    if missing:
        print(f"not found: {', '.join(missing)}", file=sys.stderr)
        return 2
    frame_config = load_frame_config(args.frames, args.frame or config.frame)
    progress = None if args.json else (lambda message: print(message, flush=True))
    report = quantize_agent(
        config, recordings, frame_config, args.output, samples=args.samples, validation=args.validation,
        window_ms=args.window_ms, stride=args.stride, max_windows=args.max_windows, int8_io=args.int8_io,
        qat=args.qat, epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.learning_rate,
        target_weight=args.target_weight, seed=args.seed, sampling=args.sampling, width=args.width,
        height=args.height, target_share=args.target_share, progress=progress,
    )
    if args.json:
        print(json.dumps(report, indent=4))
    else:
        print(quantize_report(report))
        output = pathlib.Path(report["output"])
        try:
            model = os.path.relpath(output, pathlib.Path(args.agents).resolve().parent)
        except ValueError:
            model = str(output)
        print(f"\nagent with the quantized model: \"model\": \"{pathlib.Path(model).as_posix()}\" "
              f"(opennve benchmark compares it on CPU / GPU / NPU)")
    return 0


def _rain(args) -> int:
    import glob

    from .events.rain import FEATURES, RainConfig, analyze_recordings, suggest_thresholds, summarize

    def expand(patterns):
        paths = []
        for pattern in patterns or []:
            matches = sorted(glob.glob(pattern, recursive=True))
            paths.extend(matches or [pattern])
        return paths

    groups = {"recordings": expand(args.recordings), "rain": expand(args.rain), "dry": expand(args.dry)}
    missing = [path for paths in groups.values() for path in paths if not os.path.exists(path)]
    if missing:
        print(f"not found: {', '.join(missing)}", file=sys.stderr)
        return 2
    if not any(groups.values()):
        print("opennve rain needs recordings (or --rain and --dry)", file=sys.stderr)
        return 2
    names = [f"min_{feature}" for feature in FEATURES] + ["max_angle"]
    settings = {name: getattr(args, name) for name in names if getattr(args, name) is not None}
    settings.update({name: None for name in (args.off or [])})
    config = RainConfig.from_dict({**settings, "cell": args.cell, "slice_ms": args.slice_ms})
    progress = None if args.json else (lambda message: print(message, flush=True))
    rows = {name: analyze_recordings(paths, args.block_ms, config, args.max_blocks, progress)
            for name, paths in groups.items() if paths}
    result: dict = {"thresholds": config.thresholds(), "block_ms": args.block_ms,
                    "summary": {name: summarize(values) for name, values in rows.items()}}
    if rows.get("rain") and rows.get("dry"):
        result["suggested"] = suggest_thresholds(rows["rain"], rows["dry"])
    if args.model:
        from .events.rain_model import collect_periods, evaluate_rain_model, load_rain_model

        try:
            model = load_rain_model(args.model)
        except ValueError as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        checked = []
        for name, whole in (("recordings", None), ("rain", True), ("dry", False)):
            if groups[name]:
                try:
                    checked += collect_periods(groups[name], period_ms=model.period_ms, step_ms=model.period_ms,
                                               config=config, whole=whole, max_periods=args.max_blocks,
                                               image=getattr(model, "image", None))  # the rain cnn: its images
                except ValueError:
                    pass  # recordings without sections or labels: no targets, no scores
        if checked:
            result["model"] = {"path": args.model, **evaluate_rain_model(model, checked, config)}
    if args.csv:
        import csv

        with open(args.csv, "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["group", "file", "start_s", "events", *FEATURES, "angle", "rainy", "raining"])
            for name, values in rows.items():
                for row in values:
                    writer.writerow([name, row["file"], f"{row['start_s']:.3f}", row["events"],
                                     *(f"{row[feature]:.4f}" for feature in FEATURES + ("angle",)), int(row["rainy"]),
                                     int(row["raining"])])
    if args.json:
        print(json.dumps(result, indent=4))
        return 0
    titles = {"recordings": "recordings", "rain": "with rain (--rain)", "dry": "without rain (--dry)"}
    thresholds = ", ".join(f"|angle| <= {value:g}" if name == "angle" else f"{name} >= {value:g}"
                           for name, value in config.thresholds().items() if value is not None)
    print(f"\nthresholds: {thresholds or 'none'}; blocks of {args.block_ms:g} ms")
    for name, summary in result["summary"].items():
        print(f"\n{titles[name]}: {summary['blocks']} blocks, {summary['rainy']} rainy, "
              f"{summary['raining']} dropped (with hysteresis)")
        print(f"  {'feature':<12} {'5 %':>9} {'median':>9} {'95 %':>9}")
        for feature in FEATURES + ("angle",):
            low, median, high = summary[feature]
            print(f"  {feature:<12} {low:>9.3f} {median:>9.3f} {high:>9.3f}")
    if "suggested" in result:
        print("\nsuggested thresholds (between the 95 % of the dry and the 5 % of the rainy blocks):")
        step = {}
        for feature, values in result["suggested"].items():
            mark = "" if values["separates"] else "  (overlaps: not a good feature here)"
            print(f"  min_{feature:<12} {values['threshold']:>9.3f}   rain above {values['rain_above'] * 100:5.1f} %, "
                  f"dry below {values['dry_below'] * 100:5.1f} %{mark}")
            step[f"min_{feature}"] = round(values["threshold"], 3) if values["separates"] else None
        print("\nstep: " + json.dumps({"type": "rain", **step}))
    if "model" in result:
        print(f"\nrain model {args.model} against the thresholds (periods of the model):")
        print(f"  {'':<22}{'precision':>10}{'recall':>9}{'F1':>8}{'accuracy':>10}")
        for key, title in (("model", "rain model"), ("thresholds", "thresholds (no model)")):
            values = result["model"][key]
            print(f"  {title:<22}{values['precision'] * 100:>9.1f}%{values['recall'] * 100:>8.1f}%"
                  f"{values['f1'] * 100:>7.1f}%{values['accuracy'] * 100:>9.1f}%")
        if result["model"].get("model_by_intensity"):
            print(f"  {'mm/h':>8}{'periods':>9}{'model':>9}")
            for entry in result["model"]["model_by_intensity"]:
                print(f"  {entry['rain_mm_h']:>8g}{entry['periods']:>9}{entry['judged_rainy'] * 100:>8.1f}%")
    return 0


def _expand_paths(patterns) -> list[str]:
    import glob

    paths = []
    for pattern in patterns or []:
        matches = sorted(glob.glob(pattern, recursive=True))
        paths.extend(matches or [pattern])
    return paths


def _rain_train(args) -> int:
    from .events.rain_model import rain_report, train_rain_model

    groups = {name: _expand_paths(getattr(args, name)) for name in ("recordings", "rain", "dry", "validation")}
    missing = [path for paths in groups.values() for path in paths if not os.path.exists(path)]
    if missing:
        print(f"not found: {', '.join(missing)}", file=sys.stderr)
        return 2
    if not (groups["recordings"] or groups["rain"] or groups["dry"]):
        print("opennve rain-train needs labeled recordings (or --rain and --dry)", file=sys.stderr)
        return 2
    say = None if args.json else (lambda message: print(message, flush=True))
    image = None
    if args.network == "cnn":
        try:
            width, height = (int(value) for value in args.image.lower().split("x"))
        except ValueError:
            print("error: --image is WIDTHxHEIGHT, for instance 320x180", file=sys.stderr)
            return 2
        image = {"width": width, "height": height, "slices": args.slices, "slice_ms": args.slice_ms}
    output = args.output or ("models/rain_cnn.json" if args.network == "cnn" else "models/rain.json")
    try:
        model, report = train_rain_model(
            groups["recordings"], validation=groups["validation"] or None, rain=groups["rain"], dry=groups["dry"],
            period_ms=args.period_ms, step_ms=args.step_ms, rain_labels=args.labels, min_share=args.min_share,
            min_mm_h=args.min_mm_h, hidden=args.hidden, epochs=args.epochs, seed=args.seed,
            max_periods=args.max_periods, say=say, network=args.network, image=image, filters=args.filters,
            batch_size=args.batch_size, spread=args.spread)
    except ImportError as error:
        print(f"error: the rain cnn needs TensorFlow ({error})", file=sys.stderr)
        return 2
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    saved = model.save(output)
    report["model"] = str(saved)
    if args.network == "cnn":
        report["files"] = model.info.get("files", {})
    elif not args.no_tflite:
        try:
            report["tflite"] = str(model.to_tflite(pathlib.Path(saved).with_suffix(".tflite")))
        except ImportError:
            report["tflite"] = None  # no TensorFlow: opennve rain-export later
    if args.json:
        print(json.dumps(report, indent=4))
        return 0
    print()
    print(rain_report(report))
    print(f"\n  model  {saved}")
    if report.get("tflite"):
        print(f"  tflite {report['tflite']}")
    for name, file in (report.get("files") or {}).items():
        print(f"  {name:<6} {file}")
    print('  step   {"type": "rain", "model": "<path of the model, relative to the workflows file>"}')
    return 0


def _rain_export(args) -> int:
    from .events.rain_model import RainModel

    try:
        model = RainModel.load(args.model)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    output = pathlib.Path(args.output or pathlib.Path(args.model).with_suffix(".tflite"))
    try:
        written = model.to_tflite(output)
    except ImportError:
        print("error: writing TensorFlow Lite needs TensorFlow (pip install tensorflow)", file=sys.stderr)
        return 2
    print(f"tflite {written} ({written.stat().st_size} bytes): 9 rain features in, probability of rain out")
    return 0


def _compile(args) -> int:
    import glob

    from .agents import compile_agent, compile_report, compiler_status, load_agent_config
    from .agents.compile import TARGETS
    from .frames import load_frame_config

    if args.status:
        status = compiler_status(args.compiler_python if args.target and TARGETS[args.target].kind == "hailo" else None,
                                 args.compiler_python if args.target == "kria" else None)
        if args.json:
            print(json.dumps(status, indent=4))
            return 0
        print("targets: " + ", ".join(f"{t['name']} ({t['label']})" for t in status["targets"]))
        if not status["native"]:
            print(status["reason"])
            return 1
        for kind in ("hailo", "vitis"):
            found = status[kind]
            print(f"{found['name']}: {found['version']} ({found['python']})" if found["python"] else found["error"])
        return 0
    if not args.agents or not args.target or not args.data or not args.frames:
        print("opennve compile needs agents.json, --target, --data and --frames (or --status)", file=sys.stderr)
        return 2
    config = load_agent_config(args.agents, args.agent)
    if config.frame is None and not args.frame:
        print("the agent has no \"frame\": give the frame configuration with --frame", file=sys.stderr)
        return 2
    recordings = []
    for pattern in args.data:
        matches = sorted(glob.glob(pattern, recursive=True))
        recordings.extend(matches or [pattern])
    missing = [path for path in recordings if not os.path.exists(path)]
    if missing:
        print(f"not found: {', '.join(missing)}", file=sys.stderr)
        return 2
    frame_config = load_frame_config(args.frames, args.frame or config.frame)
    progress = None if args.json else (lambda message: print(message, flush=True))
    try:
        report = compile_agent(
            config, recordings, frame_config, args.target, args.output, compiler_python=args.compiler_python,
            samples=args.samples, validation=args.validation, window_ms=args.window_ms, stride=args.stride,
            max_windows=args.max_windows, seed=args.seed, sampling=args.sampling, width=args.width, height=args.height,
            optimization_level=args.optimization_level, compression_level=args.compression_level, arch=args.arch,
            keep=args.keep, progress=progress,
        )
    except RuntimeError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(report, indent=4))
    else:
        print(compile_report(report))
        output = pathlib.Path(report["output"])
        try:
            model = os.path.relpath(output, pathlib.Path(args.agents).resolve().parent)
        except ValueError:
            model = str(output)
        print(f"\nagent with the compiled model: \"model\": \"{pathlib.Path(model).as_posix()}\" "
              f"(runs on the {report['target_label']} with the plugin {'hailo' if output.suffix == '.hef' else 'vitis'})")
    return 0


def _transfer(args) -> int:
    from .networks import transfer_weights

    options = {}
    for item in args.set or []:
        key, separator, value = item.partition("=")
        if not separator:
            print(f"--set expects key=value, not {item!r}", file=sys.stderr)
            return 2
        try:
            options[key] = json.loads(value)
        except ValueError:
            options[key] = value
    input_size = None
    if args.input:
        try:
            height, width = (int(v) for v in args.input.lower().split("x")[:2])
        except ValueError:
            print("--input expects HEIGHTxWIDTH, for instance 80x80", file=sys.stderr)
            return 2
        input_size = (height, width)
    report = transfer_weights(args.source, args.to, output=args.output, reference=args.reference, match=args.match,
                              options=options, input_size=input_size, safe_mode=not args.unsafe)
    print(json.dumps(report.to_dict(), indent=4) if args.json else report.text())
    return 0 if report.ok else 1


def _evaluate(args) -> int:
    from .evaluation import evaluate_events

    def numbers(text):
        return None if text is None else [int(value) for value in text.split(",") if value.strip()]

    try:
        report = evaluate_events(
            args.predictions, args.reference, labels=numbers(args.labels), predicted_labels=numbers(args.predicted_labels),
            bin_ms=args.bin_ms, start_s=args.start, end_s=args.end,
            time_offset="auto" if args.time_offset == "auto" else int(args.time_offset),
            any_polarity=args.any_polarity, sort=args.sort,
        )
    except (FileNotFoundError, ValueError, ImportError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    if args.output:
        report.save(args.output)
    print(json.dumps(report.to_dict(), indent=2) if args.json else report.text())
    return 0


def _network(args) -> int:
    from .networks.inspect import inspect_network, network_report

    try:
        view = inspect_network(args.model, safe_mode=not args.unsafe)
        summary = view.summary()
        if args.values is not None:
            if not args.layer:
                print("error: --values needs --layer", file=sys.stderr)
                return 2
            weight = int(args.values) if args.values.isdigit() else args.values
            values = view.values(args.layer, weight)
            import numpy as np

            with np.printoptions(threshold=2000, linewidth=120, precision=5, suppress=True):
                print(f"{args.layer} / {weight}: shape {values.shape}")
                print(values)
            return 0
        if args.json:
            print(json.dumps(summary, indent=2, default=str))
        else:
            print(network_report(summary, args.layer))
    except (FileNotFoundError, KeyError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


def _check(args) -> int:
    for path in args.paths:
        with open(path, encoding="utf-8") as file:
            data = json.load(file)
        if isinstance(data, dict) and "workflows" in data:
            from .workflows import Workflow, load_workflow_configs

            print(path)
            for config in load_workflow_configs(path):
                print("  " + Workflow(config).describe().replace("\n", "\n  "))
            print("  configuration is valid")
            continue
        has_frames = isinstance(data, dict) and "frames" in data
        has_agents = isinstance(data, dict) and "agents" in data
        has_cameras = (not has_frames and not has_agents) or (isinstance(data, dict) and "cameras" in data)
        print(path)
        if has_cameras:
            configs = load_configs(path)
            for config in configs:
                print(f"  camera {config.name}: {config.model.id} {config.serial or '(first available)'}")
        if has_frames:
            frames = frame_configs_from_data(data, path)
            for frame in frames:
                print(f"  frame {frame.name}: {_describe_frame(frame)}")
        if has_agents:
            import pathlib

            agents = agent_configs_from_data(data, path, pathlib.Path(path).resolve().parent)
            for config in agents:
                frame = f", frame {config.frame}" if config.frame else ""
                print(f"  agent {config.name}: {config.model} ({config.resolved_backend}), input {config.input}{frame}")
                if args.load:
                    agent = Agent(config).load()
                    print(f"    model input {list(agent.input.shape)} {agent.input.dtype}")
                    agent.close()
        print("  configuration is valid")
    return 0


def _driver(args) -> int:
    from .cameras.driver import driver_status, install_driver

    if args.install:
        return 0 if install_driver(args.model, force=args.force) else 1
    statuses = driver_status(args.model)
    if not statuses:
        print("No camera found")
    for status in statuses:
        state = "ready" if status.ready else f"not ready: {status.message}"
        usb_id = f" ({status.usb_id})" if status.usb_id else ""
        driver = f" driver: {status.driver or '(none)'}" if status.usb_id else ""
        print(f"{status.device}{usb_id}{driver} | {state}")
    return 0 if all(status.ready for status in statuses) else 1


def _plugin(args) -> int:
    from .plugins import catalog, catalog_entry, installed_plugins, manager

    if args.action == "install":
        if not args.name:
            print("which plugin? opennve plugin list", file=sys.stderr)
            return 2
        try:
            return manager.install(args.name, args.extra, ref=args.ref, source=args.source)
        except KeyError as error:
            print(error.args[0], file=sys.stderr)
            return 2
    if args.action == "remove":
        return manager.remove(args.name) if args.name else 2
    installed = installed_plugins(reload=True)
    if args.action == "info":
        entry = catalog_entry(args.name) if args.name else None
        plugin = installed.get(args.name) if args.name else None
        if entry is None and plugin is None:
            print(f"unknown plugin {args.name!r}", file=sys.stderr)
            return 1
        print(f"{args.name}: {(plugin.description if plugin else entry.description)}")
        if plugin:
            state = f"installed {plugin.version or ''} ({plugin.distribution})"
            print(f"  state:       {state}" + (f", cannot be loaded: {plugin.error}" if plugin.error else ""))
        else:
            print("  state:       not installed" + ("" if entry.supported else f" (not available on {sys.platform})"))
        if entry:
            print(f"  repository:  {entry.repository}")
            print(f"  install:     opennve plugin install {entry.name}  ({entry.method})")
            if entry.backends:
                print(f"  backends:    {', '.join(entry.backends)} ({', '.join(entry.suffixes)} models)")
            if entry.commands:
                print(f"  commands:    {', '.join('opennve ' + command for command in entry.commands)}")
            if entry.notes:
                print(f"  notes:       {entry.notes}")
        return 0
    if args.json:
        result = {
            "installed": [{"name": p.name, "version": p.version, "distribution": p.distribution, "error": p.error,
                           "description": p.description} for p in installed.values()],
            "available": [{"name": e.name, "description": e.description, "installed": e.name in installed,
                           "supported": e.supported, "repository": e.repository} for e in catalog()],
        }
        print(json.dumps(result, indent=2))
        return 0
    print("Installed plugins:")
    if not installed:
        print("  (none)")
    for plugin in installed.values():
        state = f"{plugin.version or ''}" + (f"  cannot be loaded: {plugin.error}" if plugin.error else "")
        print(f"  {plugin.name:<12} {state:<10} {plugin.description}")
    print("Installable plugins (opennve plugin install <name>):")
    available = [entry for entry in catalog() if entry.name not in installed]
    if not available:
        print("  (all installed)")
    for entry in available:
        note = "" if entry.supported else f"  [not on {sys.platform}]"
        print(f"  {entry.name:<12} {entry.description}{note}")
    return 0


def _raw(args) -> int:
    import numpy as np

    from .recordings import HDF5_SUFFIXES, is_hdf5, open_hdf5, open_raw

    path = pathlib.Path(args.path)
    if path.suffix.lower() in HDF5_SUFFIXES or (path.suffix.lower() != ".raw" and is_hdf5(path)):
        reader = open_hdf5(path, dataset=args.dataset, width=args.width, height=args.height)
    else:
        reader = open_raw(path, format=args.format, width=args.width, height=args.height)
    with reader as raw:
        info = raw.info()
        count = on = 0
        triggers = 0
        first_t = last_t = None
        labels: dict[int, int] = {}
        for packet in raw.events():
            events = packet.polarity_events
            if len(events) > 0:
                count += len(events)
                on += int(np.count_nonzero(events["on"]))
                if "l" in events.dtype.names:
                    values, counts = np.unique(events["l"], return_counts=True)
                    for value, number in zip(values.tolist(), counts.tolist()):
                        labels[value] = labels.get(value, 0) + number
                first_t = int(events["t"][0]) if first_t is None else first_t
                last_t = int(events["t"][-1])
            if packet.trigger_events is not None:
                triggers += len(packet.trigger_events)
    duration_s = 0.0 if first_t is None else (last_t - first_t) / 1e6
    info.update(
        {
            "events": count,
            "on_events": on,
            "off_events": count - on,
            "trigger_events": triggers,
            "first_t": first_t,
            "last_t": last_t,
            "duration_s": duration_s,
            "event_rate": count / duration_s if duration_s > 0 else None,
        }
    )
    if labels:
        info["label_counts"] = {str(label): number for label, number in sorted(labels.items())}
    for key in ("filter", "output", "window"):
        info.pop(key)
    if args.json:
        print(json.dumps(info, indent=4))
        return 0
    print(f"{info['path']}")
    print(f"  format:     {info['format']}, {info['resolution']['width']} x {info['resolution']['height']}")
    if "serial" in info:
        print(f"  serial:     {info['serial'] or '-'}")
    if "layout" in info:
        print(f"  dataset:    {info['dataset']} ({info['layout']}, time unit {info['time_unit']})")
    print(f"  size:       {info['size_bytes'] / 1e6:.1f} MB")
    print(f"  events:     {count} ({on} ON, {count - on} OFF), {triggers} trigger events")
    if first_t is not None:
        rate = f", {info['event_rate'] / 1e6:.2f} Mev/s" if info["event_rate"] else ""
        print(f"  time:       {first_t / 1e6:.6f} s to {last_t / 1e6:.6f} s ({duration_s:.3f} s{rate})")
    if labels:
        print("  labels:     " + ", ".join(f"{label}: {number}" for label, number in sorted(labels.items())))
    return 0


def _models(args) -> int:
    for model in MODELS:
        print(f"{model.id:<16} {model.name}")
    return 0


def main(argv=None) -> int:
    from ._version import version_string

    parser = argparse.ArgumentParser(prog="opennve", description="openNVE camera tools")
    parser.add_argument("--version", action="version", version=version_string())
    commands = parser.add_subparsers(dest="command", required=True)

    command = commands.add_parser("version", help="show version, build number and dependencies")
    command.add_argument("--json", action="store_true", help="output as JSON")
    command.set_defaults(function=_version)

    command = commands.add_parser("system", help="show processor, CPU cores, RAM, GPUs and NPUs")
    command.add_argument("--json", action="store_true", help="output as JSON")
    command.set_defaults(function=_system)

    command = commands.add_parser("benchmark", help="compare CPU, GPU and NPU for an agent (speed and results)")
    command.add_argument("agents", help="agent configuration file (agents.json)")
    command.add_argument("--agent", help="agent name (default: the first)")
    command.add_argument("--devices", default="cpu,gpu,npu",
                         help="devices to compare (default cpu,gpu,npu); cpu+gpu runs both at the same time")
    command.add_argument("--recording", help="take the inputs from this recording (.h5, .hdf5, .raw)")
    command.add_argument("--frames", help="frame configuration file (with --recording)")
    command.add_argument("--frame", help="frame configuration name (default: the agent's \"frame\")")
    command.add_argument("--windows", type=int, default=20, help="time windows to read from the recording (default 20)")
    command.add_argument("--window-ms", type=float, default=40.0, help="window length in ms (default 40)")
    command.add_argument("--inputs", type=int, default=0, help="number of inputs (default: all of the windows, or 64 random)")
    command.add_argument("--usage", action="store_true", help="also measure the CPU, GPU and RAM usage of each device")
    command.add_argument("--usage-seconds", type=float, default=None,
                         help="with --usage: run each device at least this long for the measurement (default 2)")
    command.add_argument("--json", action="store_true", help="output as JSON")
    command.set_defaults(function=_benchmark)

    command = commands.add_parser(
        "benchmark-workflow", help="run a workflow once per device setting (cpu, gpu, gpu+cpu, ...) and compare time and results",
        epilog="example: opennve benchmark-workflow config/workflows.json --workflow insects --settings cpu,gpu,gpu+cpu "
               "--recording data/val_r_mixed_medium.h5",
    )
    command.add_argument("workflows", help="workflow configuration file (workflows.json)")
    command.add_argument("--workflow", help="workflow name (default: the default workflow)")
    command.add_argument("--settings", help="settings, comma separated: cpu, gpu, gpu+cpu, npu, npu+cpu "
                                            "(default: all this computer can run)")
    command.add_argument("--recording", help="recording instead of the path of the first step")
    command.add_argument("--precision", choices=("fp16", "fp32"), default="fp16",
                         help="GPU precision (default fp16; fp32 gives the results of the CPU)")
    command.add_argument("--cpus", type=int, help="CPU cores to use (default: all)")
    command.add_argument("--quick", action="store_true", help="only the first 10 blocks of the source")
    command.add_argument("--skip-model", action="store_true", help="skip the frame and model measurements")
    command.add_argument("--usage", action="store_true", help="also measure the CPU, GPU and RAM usage of each setting")
    command.add_argument("--batch-size", type=_batch_sizes, metavar="N[,N...]",
                         help="inputs per model call to try, for instance 8,32,64,128: each setting runs once per "
                              "batch size (default: the batch size of the agents)")
    command.add_argument("--accelerator-threads", type=_batch_sizes, metavar="N[,N...]",
                         help="agent threads per GPU / NPU to try, for instance 2,3,4: each setting with an "
                              "accelerator runs once per value (default: automatic, 2 to 4)")
    command.add_argument("--profile", action="store_true",
                         help="also measure where each step spends its time (functions per step, sampled every 5 ms); "
                              "the folder gets report.txt with everything")
    command.add_argument("--output", default="output", help="folder for the results (default output)")
    command.add_argument("--json", action="store_true", help="output the report as JSON")
    command.set_defaults(function=_benchmark_workflow)

    command = commands.add_parser(
        "tile-thresholds", help="how a higher tile threshold (min_events) would save model work and what it would lose",
        epilog="example: opennve tile-thresholds config/workflows.json --workflow insects --recording data/val.h5",
    )
    command.add_argument("workflows", help="workflow configuration file (workflows.json)")
    command.add_argument("--workflow", help="workflow name (default: the default workflow)")
    command.add_argument("--recording", help="recording instead of the path of the first step")
    command.add_argument("--thresholds", type=_batch_sizes, metavar="N[,N...]",
                         help="min_events values to compare (default: 1 to the event counts that occur)")
    command.add_argument("--blocks", type=int, help="only the first blocks of the source")
    command.add_argument("--cpus", type=int, help="CPU cores to use (default: all)")
    command.add_argument("--output", default="output", help="folder for the results (default output)")
    command.add_argument("--json", action="store_true", help="output the report as JSON")
    command.set_defaults(function=_tile_thresholds)

    command = commands.add_parser(
        "tile-filter", help="train a small, fast filter that decides which tiles go to the agent's model",
        epilog="examples: opennve tile-filter train config/workflows.json --workflow insects --recording data/a.h5 "
               "data/b.h5 --output models/tile_filter.json\n"
               "  opennve tile-filter train config/workflows.json --target labels --recording 'data/train/**/*.h5' "
               "--files 200 --sample 100 --validation-recording data/val_r_mixed_medium.h5",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    command.add_argument("action", choices=("train",), help="train: learn the filter from the agent's results")
    command.add_argument("workflows", help="workflow configuration file (workflows.json)")
    command.add_argument("--workflow", help="workflow name (default: the default workflow)")
    command.add_argument("--recording", nargs="+", action="extend",
                         help="recordings to learn from: files, folders or glob patterns in quotes, for instance "
                              "'data/train/**/*.h5' (default: the workflow's source)")
    command.add_argument("--target", choices=("agent", "labels"), default="agent",
                         help="what the filter learns to keep: agent = the tiles the agent selects (runs the model); "
                              "labels = tiles with labeled target events (no model; needs the label column l)")
    command.add_argument("--labels", help="labels that are targets with --target labels, comma separated (default 2)")
    command.add_argument("--validation-labels",
                         help="target labels of the validation recordings if they are coded differently, comma "
                              "separated (default: --labels)")
    command.add_argument("--min-label-events", type=int, default=1,
                         help="target events a tile needs to count as a target with --target labels (default 1)")
    command.add_argument("--files", type=int, help="a random choice of this many recordings (the same every time)")
    command.add_argument("--sample", type=int,
                         help="only this many blocks per recording, spread over its whole length (HDF5 files jump "
                              "there directly)")
    command.add_argument("--validation-recording", nargs="+", action="extend",
                         help="recordings not used in training: the workflow runs there with its agent and the "
                              "threshold is chosen there (default: the last 20 %% of the blocks of each recording)")
    command.add_argument("--output", default="models/tile_filter.json",
                         help="the filter (default models/tile_filter.json)")
    command.add_argument("--recall", type=float, default=0.995,
                         help="share of the tiles the agent selects that the filter must keep (default 0.995)")
    command.add_argument("--blocks", type=int, help="only the first blocks of each recording")
    command.add_argument("--cpus", type=int, help="CPU cores to use (default: all)")
    command.add_argument("--json", action="store_true", help="output the report as JSON")
    command.set_defaults(function=_tile_filter)

    command = commands.add_parser(
        "train", help="train a new, smaller network (Small_UNet) for an agent from labeled recordings and / or "
                      "its larger network",
        epilog="example: opennve train config/agents.json --agent unet --frames config/frames.json "
               "--data \"/data/train/*.h5\" --labels 1 --teacher models/unet_trained.keras --output models/small_unet",
    )
    command.add_argument("agents", help="agent configuration file (agents.json): the new network is made for this "
                                        "agent (frame, preprocessing, classes)")
    command.add_argument("--agent", help="agent name (default: the first)")
    command.add_argument("--data", nargs="+", required=True, help="HDF5 recordings with labels (globs allowed)")
    command.add_argument("--frames", required=True, help="frame configuration file (frames.json)")
    command.add_argument("--frame", help="frame configuration name (default: the agent's \"frame\")")
    command.add_argument("--teacher", help="the larger network (.keras / .h5), for instance the original of the agent")
    command.add_argument("--target", choices=("both", "labels", "teacher"),
                         help="what the network learns: both = labels for the target class, the teacher for the "
                              "others (default with --teacher); labels; teacher = distillation only")
    command.add_argument("--labels", help="labels of the objects in the recordings, comma separated, for instance 1")
    command.add_argument("--target-class", type=int,
                         help="class of the network for the labeled objects (default: the agent's first target class)")
    command.add_argument("--network", default="Small_UNet", help="architecture (default Small_UNet; Small_MNet: MobileNet-style separable convolutions; Small_HNet: full convolutions at full resolution, separable ones deeper; also UNet "
                              "or one registered with opennve.register_network)")
    command.add_argument("--set", action="append", metavar="KEY=VALUE",
                         help="network option, for instance --set filters=16 --set depth=3 --set kernel_size=3")
    command.add_argument("--tiles", type=int, default=60_000, help="training tiles (default 60000; 10 %% held out)")
    command.add_argument("--target-share", type=float, default=0.3,
                         help="share of the tiles with target labels (default 0.3)")
    command.add_argument("--hard-negatives", type=float, default=0.5,
                         help="share of the tiles without labels that are the busiest of their window (most events; "
                              "where false alarms come from; default 0.5, 0: all random)")
    command.add_argument("--tile-weight", type=float, default=1.0,
                         help="weight of the loss per tile: the highest target probability of a tile against whether "
                              "it contains the object, against single false pixels (default 1, 0: off)")
    command.add_argument("--epochs", type=int, default=10, help="passes over the tiles (default 10)")
    command.add_argument("--batch-size", type=int, default=64, help="tiles per training step (default 64)")
    command.add_argument("--learning-rate", type=float, default=1e-3, help="start learning rate (default 1e-3, cosine decay)")
    command.add_argument("--target-weight", type=float, default=1.0,
                         help="weight of target-class pixels in the loss (default 1; higher marks more pixels)")
    command.add_argument("--window-ms", type=float, default=40.0, help="window length in ms (default 40)")
    command.add_argument("--width", type=int, help="sensor width if the HDF5 file does not store it (else estimated)")
    command.add_argument("--height", type=int, help="sensor height if the HDF5 file does not store it (else estimated)")
    command.add_argument("--output", help="files <output>.keras / .tflite / _float16.tflite / _int8.tflite "
                                          "(default: small_unet next to the agent's model)")
    command.add_argument("--no-int8", action="store_true", help="no int8 model")
    command.add_argument("--seed", type=int, default=0, help="random seed (default 0)")
    command.add_argument("--json", action="store_true", help="output the report as JSON")
    command.set_defaults(function=_train)

    command = commands.add_parser(
        "quantize", help="int8 TensorFlow Lite model of an agent, calibrated with recordings (training data)",
        epilog="example: opennve quantize agents.json --agent prototyp --data \"data/*.h5\" --frames frames.json",
    )
    command.add_argument("agents", help="agent configuration file (agents.json); the agent's model is a .keras / .h5 / SavedModel")
    command.add_argument("--agent", help="agent name (default: the first)")
    command.add_argument("--data", nargs="+", required=True, help="recordings with typical data (.h5 / .hdf5 / .raw, globs allowed)")
    command.add_argument("--frames", required=True, help="frame configuration file (frames.json)")
    command.add_argument("--frame", help="frame configuration name (default: the agent's \"frame\")")
    command.add_argument("--output", help="quantized model (default: <model>_int8.tflite next to the model)")
    command.add_argument("--qat", action="store_true",
                         help="quantization aware training: train the U-Net further with the int8 rounding so that it gives "
                              "the same classes as the float network (as accurate as the original; takes longer)")
    command.add_argument("--samples", type=int, default=500,
                         help="inputs for the calibration (default 500), with --qat for the training (default 20000)")
    command.add_argument("--validation", type=int,
                         help="other inputs to compare with the original model (default 200, with --qat 1000; 0: no comparison)")
    command.add_argument("--epochs", type=int, default=5, help="--qat: passes over the training inputs (default 5)")
    command.add_argument("--batch-size", type=int, default=32, help="--qat: inputs per training step (default 32)")
    command.add_argument("--learning-rate", type=float, default=1e-4, help="--qat: start learning rate (default 1e-4, cosine decay)")
    command.add_argument("--target-weight", type=float, default=10.0,
                         help="--qat: weight of the pixels of the agent's target classes in the training (default 10)")
    command.add_argument("--target-share", type=float,
                         help="--qat: share of the training inputs that are tiles in which the float model finds one of "
                              "the agent's target classes (default 0.5 with HDF5 recordings; 0: all at random); the "
                              "comparison inputs stay at random")
    command.add_argument("--sampling", choices=["auto", "random", "sequential"], default="auto",
                         help="random: time windows at random places, read directly (default for HDF5, fast for very "
                              "large files); sequential: every --stride-th window of the whole files (default for .raw)")
    command.add_argument("--stride", type=int, default=5, help="sequential: use every n-th time window (default 5)")
    command.add_argument("--width", type=int, help="sensor width if the HDF5 file does not store it (else estimated)")
    command.add_argument("--height", type=int, help="sensor height if the HDF5 file does not store it (else estimated)")
    command.add_argument("--window-ms", type=float, default=40.0, help="window length in ms (default 40)")
    command.add_argument("--max-windows", type=int, help="use at most this many windows (default: all)")
    command.add_argument("--int8-io", action="store_true", help="int8 inputs and outputs too (default: float32, openNVE converts either way)")
    command.add_argument("--seed", type=int, default=0, help="random seed for choosing the inputs (default 0)")
    command.add_argument("--json", action="store_true", help="output the report as JSON")
    command.set_defaults(function=_quantize)

    from .agents.compile import TARGETS

    command = commands.add_parser(
        "compile", help="Hailo (.hef) or Kria DPU (.xmodel) model of an agent, calibrated with recordings (Linux x86_64, "
                        "with the vendor's compiler)",
        description="Writes the agent's float model with a fixed input size and runs the vendor's compiler with its own "
                    "Python: Hailo Dataflow Compiler 3.x (hailo8l, hailo8) or 5.x (hailo10h, hailo15h / m / l), Vitis AI "
                    "3.5 (kria: DPUCZDX8G B4096 of the KV260 / KR260). The compiler quantizes with inputs of the "
                    "recordings; other inputs compare the quantized model with the float one.",
        epilog="example: opennve compile agents.json --agent prototyp --target hailo8l --data \"data/*.h5\" --frames frames.json",
    )
    command.add_argument("agents", nargs="?", help="agent configuration file (agents.json); the agent's model is a .keras / "
                                                   ".h5 / SavedModel / float .tflite")
    command.add_argument("--target", choices=list(TARGETS), help="accelerator: " + ", ".join(
        f"{t.name} ({t.label})" for t in TARGETS.values()))
    command.add_argument("--status", action="store_true", help="show the targets and the compilers that were found")
    command.add_argument("--agent", help="agent name (default: the first)")
    command.add_argument("--data", nargs="+", help="recordings with typical data (.h5 / .hdf5 / .raw, globs allowed)")
    command.add_argument("--frames", help="frame configuration file (frames.json)")
    command.add_argument("--frame", help="frame configuration name (default: the agent's \"frame\")")
    command.add_argument("--output", help="compiled model (default: <model>_<target>.hef / .xmodel next to the model)")
    command.add_argument("--compiler-python",
                         help="Python with the compiler (default: OPENNVE_HAILO_PYTHON / OPENNVE_VITIS_PYTHON, the Vitis "
                              "AI conda env, python3 on PATH)")
    command.add_argument("--samples", type=int, default=500, help="inputs for the calibration (default 500)")
    command.add_argument("--validation", type=int, default=200,
                         help="other inputs to compare with the float model (default 200; 0: no comparison)")
    command.add_argument("--optimization-level", type=int, choices=range(0, 5),
                         help="Hailo: optimization level of the Dataflow Compiler (0..4; default: the compiler's, levels "
                              "above 1 want a GPU)")
    command.add_argument("--compression-level", type=int, choices=range(0, 6),
                         help="Hailo: compression level (0..5, 4 bit weights; default: the compiler's)")
    command.add_argument("--arch", help="Kria: arch.json of the DPU (default /opt/vitis_ai/compiler/arch/DPUCZDX8G/KV260/arch.json)")
    command.add_argument("--keep", help="folder for the intermediate files (float .tflite, graph, calibration inputs, "
                                        "quantized model)")
    command.add_argument("--sampling", choices=["auto", "random", "sequential"], default="auto",
                         help="random: time windows at random places (default for HDF5); sequential: every --stride-th "
                              "window (default for .raw)")
    command.add_argument("--stride", type=int, default=5, help="sequential: use every n-th time window (default 5)")
    command.add_argument("--width", type=int, help="sensor width if the HDF5 file does not store it (else estimated)")
    command.add_argument("--height", type=int, help="sensor height if the HDF5 file does not store it (else estimated)")
    command.add_argument("--window-ms", type=float, default=40.0, help="window length in ms (default 40)")
    command.add_argument("--max-windows", type=int, help="use at most this many windows (default: all)")
    command.add_argument("--seed", type=int, default=0, help="random seed for choosing the inputs (default 0)")
    command.add_argument("--json", action="store_true", help="output the report (or --status) as JSON")
    command.set_defaults(function=_compile)

    command = commands.add_parser(
        "rain", help="rain features of recordings, and thresholds for the workflow step rain from recordings with and "
                     "without rain",
        description="Measures per block what the workflow step rain uses (rate, coverage, verticality, fall) and how many "
                    "blocks the thresholds find rainy. With --rain and --dry: suggested thresholds that separate them.",
        epilog="example: opennve rain --rain \"data/rain/*.h5\" --dry \"data/dry/*.h5\"",
    )
    command.add_argument("recordings", nargs="*", help="recordings to check (.h5 / .hdf5 / .raw, globs allowed)")
    command.add_argument("--rain", nargs="+", help="recordings with rain")
    command.add_argument("--dry", nargs="+", help="recordings without rain")
    command.add_argument("--block-ms", type=float, default=1000.0, help="block length as in the workflow (default 1000)")
    command.add_argument("--max-blocks", type=int, help="at most this many blocks per recording")
    from .events.rain import FEATURES as RAIN_FEATURES, RainConfig as _RainConfig

    for feature in RAIN_FEATURES:
        default = getattr(_RainConfig, f"min_{feature}")
        command.add_argument(f"--min-{feature}", type=float,
                             help=f"threshold for {feature} (default {'off' if default is None else f'{default:g}'})")
    command.add_argument("--max-angle", type=float, help="largest angle of the streaks from vertical (default 45)")
    command.add_argument("--off", nargs="+", choices=[f"min_{feature}" for feature in RAIN_FEATURES] + ["max_angle"],
                         help="thresholds not to use")
    command.add_argument("--cell", type=int, default=16, help="cell size in pixels for the coverage (default 16)")
    command.add_argument("--slice-ms", type=float, default=10.0, help="time slices (default 10)")
    command.add_argument("--csv", help="write the features of every block to this CSV file")
    command.add_argument("--model", help="a trained rain model (.json from opennve rain-train): judge the blocks "
                                         "with it instead of the thresholds, and with --rain / --dry or recordings "
                                         "with sections or labels: precision and recall")
    command.add_argument("--json", action="store_true", help="output as JSON")
    command.set_defaults(function=_rain)

    command = commands.add_parser(
        "rain-train", help="train a rain model (small neural network) for the workflow step rain from labeled recordings",
        description="Learns from recordings which periods of events are rainy: the features of the step rain go "
                    "through a small neural network (--network mlp: numpy, no TensorFlow), or images of the events "
                    "through a small convolutional network (--network cnn: TensorFlow). Rain per period from a table of sections "
                    "in the recording (dataset abschnitte / sections with the rain in mm/h), else from event labels "
                    "(--labels, --min-share), else from whole recordings (--rain / --dry).",
        epilog="example: opennve rain-train data/rain1.h5 --validation data/rain2.h5 --output models/rain.json\n"
               'then in the workflow: {"type": "rain", "model": "../models/rain.json"}',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    command.add_argument("recordings", nargs="*", help="labeled recordings (.h5 / .hdf5 / .raw, globs allowed)")
    command.add_argument("--rain", nargs="+", help="recordings that are rainy throughout")
    command.add_argument("--dry", nargs="+", help="recordings without rain")
    command.add_argument("--validation", nargs="+", help="recordings to check the model on (not used in training; "
                                                         "default: the last 20 %% of each training recording)")
    command.add_argument("--period-ms", type=float, default=1000.0, help="length of a period (default 1000)")
    command.add_argument("--step-ms", type=float, default=250.0,
                         help="a new period every ... ms (overlapping, more training data; default 250)")
    command.add_argument("--labels", type=int, nargs="+", default=[1], help="event labels of rain (default 1)")
    command.add_argument("--min-share", type=float, default=0.05,
                         help="with event labels: a period is rainy if at least this share of its events has a "
                              "rain label (default 0.05)")
    command.add_argument("--min-mm-h", type=float, default=0.01,
                         help="with sections: a period is rainy from this rain in mm/h (default 0.01)")
    command.add_argument("--network", choices=["mlp", "cnn"], default="mlp",
                         help="mlp: small network on the nine rain features (numpy, default); cnn: convolutional "
                              "network on images of the events (TensorFlow; for rain the features miss, for "
                              "instance in storm and wind)")
    command.add_argument("--hidden", type=int, default=16, help="mlp: hidden units (default 16)")
    command.add_argument("--epochs", type=int, help="training epochs (default 300 for mlp, 20 for cnn)")
    command.add_argument("--image", default="320x180", help="cnn: size of the images of the events (default 320x180)")
    command.add_argument("--slices", type=int, default=8, help="cnn: short time slices per period (default 8)")
    command.add_argument("--slice-ms", type=float, default=10.0, help="cnn: length of a slice (default 10)")
    command.add_argument("--filters", type=int, default=16, help="cnn: filters of the first layer (default 16)")
    command.add_argument("--batch-size", type=int, default=32, help="cnn: batch size (default 32)")
    command.add_argument("--max-periods", type=int, help="at most this many periods per recording (the first ones)")
    command.add_argument("--spread", action="store_true",
                         help="with --max-periods: spread the periods evenly over each whole recording instead of "
                              "its first minutes (HDF5 jumps to them; more variety from long recordings)")
    command.add_argument("--seed", type=int, default=0)
    command.add_argument("--output", help="model file (default models/rain.json, with --network cnn "
                                          "models/rain_cnn.json and its .keras, .tflite and _int8.tflite)")
    command.add_argument("--no-tflite", action="store_true",
                         help="do not write the TensorFlow Lite model next to it (written if TensorFlow is installed)")
    command.add_argument("--json", action="store_true", help="output the report as JSON")
    command.set_defaults(function=_rain_train)

    command = commands.add_parser(
        "rain-export", help="write a rain model (.json from opennve rain-train) as TensorFlow Lite (.tflite)",
        description="The network of the rain model as TensorFlow Lite: 9 rain features in, the probability of rain "
                    "out (normalization built in). Needs TensorFlow.",
        epilog="example: opennve rain-export models/rain.json   (writes models/rain.tflite)",
    )
    command.add_argument("model", help="the rain model (.json)")
    command.add_argument("--output", help="the .tflite (default: next to the model)")
    command.set_defaults(function=_rain_export)

    command = commands.add_parser(
        "transfer", help="copy trained weights into another network of the same layers and check them",
        description="Copies the weights layer by layer (by name, else in order per layer type) and checks the shapes; "
                    "compares the result with the source (if it is a model) or --reference. Exit status 1 if the "
                    "outputs differ or the weights look untrained.",
        epilog="examples: opennve transfer unet.weights.h5 --to UNet --reference original.keras --output unet.keras\n"
               "          opennve transfer original.keras --to UNet --output unet.keras",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    command.add_argument("source", help="trained weights: .weights.h5 (Keras 3), .h5 (Keras 2), .keras")
    command.add_argument("--to", required=True,
                         help="destination: a .keras file (its structure) or a network name (UNet: options read from the weights)")
    command.add_argument("--output", help="save the destination with the weights (.keras)")
    command.add_argument("--reference", help="model to compare the outputs with (default: the source if it is a model)")
    command.add_argument("--match", choices=["auto", "name", "order"], default="auto",
                         help="pair the layers by name or in order per layer type (default auto: by name if possible)")
    command.add_argument("--input", help="input size HEIGHTxWIDTH of a destination network given by name (default: from the reference)")
    command.add_argument("--set", action="append", metavar="KEY=VALUE",
                         help="option of a destination network given by name, for instance --set final_activation=softmax")
    command.add_argument("--unsafe", action="store_true",
                         help="load Lambda layers without a registered replacement (Python bytecode: only with the Python version that saved the file)")
    command.add_argument("--json", action="store_true", help="output the report as JSON")
    command.set_defaults(function=_transfer)

    command = commands.add_parser(
        "network", help="show the layers of a model, their connections, weights and biases",
        epilog="examples: opennve network models/unet.keras; opennve network models/unet.keras --layer conv2d_1",
    )
    command.add_argument("model", help="model (.keras, .h5, .tflite, SavedModel folder) or weights (.weights.h5)")
    command.add_argument("--layer", help="one layer with its configuration and weight statistics")
    command.add_argument("--values", metavar="WEIGHT", help="with --layer: print the values of a weight (name or number)")
    command.add_argument("--unsafe", action="store_true", help="load Lambda layers without replacement (Python bytecode)")
    command.add_argument("--json", action="store_true", help="output the summary as JSON")
    command.set_defaults(function=_network)

    command = commands.add_parser(
        "evaluate", help="compare the events a workflow found (CSV) with a labeled HDF5 recording: TP, FP, FN, TN, precision, recall",
        epilog="examples: opennve evaluate output/insects_left.csv data/flight_labeled.h5; "
               "opennve evaluate output/insects.csv data/flight.h5 --labels 2 --output output/evaluation.json",
    )
    command.add_argument("predictions", help="found events: CSV with a header (t, x, y, p, label) or HDF5, for instance from the write step")
    command.add_argument("reference", help="labeled HDF5 recording (column l) with the true targets")
    command.add_argument("--labels", help="target labels of the reference, for instance 2 or 1,2 (default: all labels other than 0)")
    command.add_argument("--predicted-labels", help="labels of the predictions that count as found (default: all other than 0)")
    command.add_argument("--bin-ms", type=float, default=1000.0, help="time bins of the report (default 1000 ms)")
    command.add_argument("--start", type=float, help="evaluate from this time of the reference (s)")
    command.add_argument("--end", type=float, help="evaluate up to this time of the reference (s)")
    command.add_argument("--time-offset", default="auto", help="µs added to the predicted time stamps (default auto)")
    command.add_argument("--any-polarity", action="store_true", help="match events without their polarity")
    command.add_argument("--sort", action="store_true", help="sort the reference by time (reads it at once)")
    command.add_argument("--output", help="also save the report as JSON")
    command.add_argument("--json", action="store_true", help="output the report as JSON")
    command.set_defaults(function=_evaluate)

    command = commands.add_parser("list", help="list connected cameras")
    command.add_argument("--json", action="store_true", help="output JSON")
    command.add_argument("--config", help="configuration file, adds the camera names")
    command.set_defaults(function=_list)

    command = commands.add_parser("template", help="print a default JSON configuration")
    command.add_argument("model", help="camera model, for instance SE1-S4")
    command.add_argument("--serial")
    command.add_argument("--name")
    command.set_defaults(function=_template)

    command = commands.add_parser("frame-template", help="print a JSON frame configuration file")
    command.add_argument("--name", default="frame1")
    command.add_argument("--width", type=int, help="frame width in pixels (default: sensor width)")
    command.add_argument("--height", type=int, help="frame height in pixels (default: sensor height)")
    command.add_argument("--mode", default="time_surface", choices=("time_surface", "binary", "count"))
    command.add_argument("--decay", default="linear", choices=("linear", "exponential"))
    command.add_argument("--tiles", type=int, help="tile size in pixels, for instance 80 (default: no tiles)")
    command.set_defaults(function=_frame_template)

    command = commands.add_parser("workflow", help="list or run workflows, or show their threads")
    command.add_argument("action", choices=("run", "list", "threads"))
    command.add_argument("path", help="workflow configuration file")
    command.add_argument("--name", help="workflow name (default: the default workflow)")
    command.add_argument("--duration", type=float, help="stop after this many seconds")
    command.add_argument("--debug", action="store_true", help="print step timings")
    command.add_argument("--no-input", action="store_true", help="do not read 'stop' from the console")
    command.add_argument("--cpus", type=int, help="size the automatic threads for this many CPU cores")
    command.set_defaults(function=_workflow)

    command = commands.add_parser("check", help="validate camera, frame and agent configuration files")
    command.add_argument("paths", nargs="+")
    command.add_argument("--load", action="store_true", help="also load the agent models")
    command.set_defaults(function=_check)

    command = commands.add_parser("driver", help="show or install the USB driver of the cameras (WinUSB on Windows)")
    command.add_argument("--install", action="store_true", help="install the driver where it is missing")
    command.add_argument("--model", help="only cameras of this model, for instance SE1-S4")
    command.add_argument("--force", action="store_true", help="also replace another (vendor) driver")
    command.set_defaults(function=_driver)

    command = commands.add_parser(
        "plugin", help="list, install or remove plugins (for instance hailo)",
        epilog="options for the installer of a plugin come after --: opennve plugin install hailo -- --yes --reboot",
    )
    command.add_argument("action", nargs="?", choices=["list", "info", "install", "remove"], default="list")
    command.add_argument("name", nargs="?", help="plugin name, see opennve plugin list")
    command.add_argument("--ref", help="install: branch or tag of the plugin (script plugins)")
    command.add_argument("--source", help="install: a local copy of the plugin instead of downloading it")
    command.add_argument("--json", action="store_true", help="list: output as JSON")
    command.set_defaults(function=_plugin)

    # commands of the installed plugins, for instance `opennve hailo`
    from .plugins import installed_plugins as _installed_plugins

    for _name, _installed in _installed_plugins().items():
        if _installed.plugin is not None and _installed.plugin.commands is not None:
            try:
                _installed.plugin.commands(commands)
            except Exception as error:  # a broken plugin must not break the CLI
                print(f"plugin {_name}: commands not available ({error})", file=sys.stderr)

    for command_name in ("recording", "raw"):
        command = commands.add_parser(
            command_name, help="show the information and statistics of a recording (.raw or HDF5 .h5 / .hdf5)"
        )
        _recording_arguments(command)

    command = commands.add_parser("models", help="list supported camera models")
    command.set_defaults(function=_models)

    argv = list(sys.argv[1:] if argv is None else argv)
    extra = []
    if "--" in argv:  # opennve plugin install hailo -- --yes: options for the plugin's installer
        extra = argv[argv.index("--") + 1 :]
        argv = argv[: argv.index("--")]
    args = parser.parse_args(argv)
    args.extra = extra
    try:
        return args.function(args)
    except (ValueError, OSError, RuntimeError, ImportError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


def _recording_arguments(command):
    command.add_argument("path")
    command.add_argument("--json", action="store_true", help="output JSON")
    command.add_argument("--format", help="event format for files without header (EVT3, EVT2, EVT21)")
    command.add_argument("--width", type=int)
    command.add_argument("--height", type=int)
    command.set_defaults(function=_raw)
    command.add_argument("--dataset", help="HDF5: group or dataset with the events")


if __name__ == "__main__":
    sys.exit(main())
