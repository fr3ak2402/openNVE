"""Which device setting is the fastest for a workflow on this computer?

Runs the same workflow once per device setting of its agents and compares time and results:

    cpu        all CPU cores (one model per core)
    gpu        the GPU (2 threads)
    gpu+cpu    the GPU and the remaining CPU cores at the same time ("device": ["gpu", "cpu"])
    npu        the NPU; npu+cpu: NPU and CPU

    report = opennve.benchmark_workflow("config/workflows.json", "insects", settings=["cpu", "gpu", "gpu+cpu"],
                                        recording="data/val_r_mixed_medium.h5")
    print(opennve.benchmark_workflow_report(report))

Before the workflows it measures the frame generation and the model alone on each device
(benchmark_agent). The outputs of the write steps of each setting go to
<output>/benchmark_<date>_<time>/<setting>/; the events of the first setting are the reference
("same events": share of equal CSV rows). The report is saved there as benchmark.json.
Command line: opennve benchmark-workflow.
"""

from __future__ import annotations

import collections
import copy
import dataclasses
import datetime
import json
import pathlib
import time
import typing

SETTINGS: dict[str, typing.Union[str, list[str]]] = {
    "cpu": "cpu",
    "gpu": "gpu",
    "gpu+cpu": ["gpu", "cpu"],
    "npu": "npu",
    "npu+cpu": ["npu", "cpu"],
    "gpu+npu": ["gpu", "npu"],
}
# folder of each setting in the output folder
FOLDERS = {"cpu": "cpu", "gpu": "gpu", "gpu+cpu": "cpu_gpu", "npu": "npu", "npu+cpu": "cpu_npu", "gpu+npu": "gpu_npu"}

Say = typing.Callable[[str], None]


def _quiet(_: str) -> None:
    pass


def available_settings(info: typing.Optional[dict] = None) -> list[str]:
    """The settings this computer can try: GPU if LiteRT has a GPU accelerator, NPU if an NPU and
    its runtime are there (info: opennve.system_info(); found if None)."""
    if info is None:
        from ..system import system_info

        info = system_info()
    litert = info.get("litert") or {}
    settings = ["cpu"]
    if litert.get("compiled_model") and litert.get("gpu") and litert.get("gpu_usable") is not False:
        settings += ["gpu", "gpu+cpu"]
    if info.get("npus") and any(npu.get("sdk_installed") for npu in litert.get("npu", [])):
        settings += ["npu", "npu+cpu"]
        if "gpu" in settings:  # both accelerators at the same time
            settings.append("gpu+npu")
    return settings


def system_text(info: dict) -> str:
    """The computer in a few lines (as at the top of the report)."""
    from .._version import version_string

    memory = (info.get("memory") or {}).get("total")
    model = info.get("model")
    identifier = info.get("model_identifier")
    lines = [f"{info['os']['name']} ({info['machine']}), Python {info.get('python')}, {version_string()}"]
    if model:
        lines.append(f"  model       {model}" + (f" ({identifier})" if identifier and identifier != model else ""))
    lines.append(f"  processor   {info['processor']}")
    cores = f"{info['logical_cpus']} logical CPUs" + (f", {info['physical_cores']} physical cores" if info.get("physical_cores") else "")
    lines.append(f"  CPU         {cores}, openNVE uses {info['usable_cpus']}")
    lines.append(f"  RAM         {memory / 1024 ** 3:.1f} GB" if memory else "  RAM         unknown")
    for label, devices in (("GPU", info.get("gpus") or []), ("NPU", info.get("npus") or [])):
        names = ", ".join(device["name"] + (f" ({device['driver']})" if device.get("driver") else "") for device in devices)
        lines.append(f"  {label}         {names or 'none found'}")
    litert = info.get("litert") or {}
    if litert.get("version"):
        parts = [_gpu_text(litert)]
        parts += [f"NPU {npu['name']}" + ("" if npu["sdk_installed"] else f" ({npu.get('reason') or 'runtime not installed'})")
                  for npu in litert.get("npu", [])]
        lines.append(f"  LiteRT      {litert['version']}: {', '.join(parts)}")
    return "\n".join(lines)


def _gpu_text(litert: dict) -> str:
    if not litert.get("gpu"):
        return "no GPU accelerator"
    if litert.get("gpu_usable") is False:
        return f"GPU via {litert['gpu']} not usable ({litert.get('gpu_reason')})"
    return f"GPU via {litert['gpu']}"


def setting_label(setting: str, batch_size: typing.Optional[int] = None,
                  accelerator_threads: typing.Optional[int] = None) -> str:
    """Name of a run: the setting, with the batch size and the threads per accelerator if given
    ("gpu b32", "gpu b32 t3")."""
    return (setting + ("" if batch_size is None else f" b{batch_size}")
            + ("" if accelerator_threads is None else f" t{accelerator_threads}"))


def check_batch_sizes(batch_sizes, what: str = "batch sizes") -> list[int]:
    """The batch sizes (or other counts) as a list of positive integers without repeats
    (ValueError otherwise)."""
    values = []
    for value in batch_sizes or []:
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{what} must be positive integers, not {value!r}")
        if value not in values:
            values.append(value)
    return values


def _devices(setting: str) -> list[str]:
    wanted = SETTINGS[setting]
    return [wanted] if isinstance(wanted, str) else list(wanted)


def _agents(config) -> list:
    """The agent configurations of the workflow ("agents": file or list)."""
    from ..agents import AgentConfig, agent_configs_from_data, load_agent_configs

    agents = config.agents
    if agents is None:
        return []
    if isinstance(agents, (str, pathlib.Path)):
        path = pathlib.Path(agents)
        if not path.is_absolute() and config.base_dir is not None:
            path = config.base_dir / path
        return load_agent_configs(path)
    if isinstance(agents, (list, dict)) and not all(isinstance(agent, AgentConfig) for agent in agents):
        return agent_configs_from_data(agents, "agents", config.base_dir)
    return list(agents)


def _model_agent(config, agents: list):
    """The agent of the first agent step (by name or inline)."""
    from ..agents import AgentConfig

    for step in config.steps:
        if step.get("type") != "agent":
            continue
        value = step.get("agent")
        value = value[0] if isinstance(value, list) and value else value
        if isinstance(value, dict):
            return AgentConfig.from_dict(value, config.base_dir), step.get("frame")
        for agent in agents:
            if agent.name == value:
                return agent, step.get("frame")
    raise ValueError(f"workflow {config.name} has no agent step")


def _frame_config(config, agent, frame_name: typing.Optional[str]):
    from ..frames import load_frame_config

    name = frame_name or agent.frame
    if not name:
        raise ValueError(f"agent {agent.name} has no \"frame\"")
    from ..frames import FrameConfig, frame_configs_from_data

    frames = config.frames
    if isinstance(frames, (str, pathlib.Path)):
        path = pathlib.Path(frames)
        if not path.is_absolute() and config.base_dir is not None:
            path = config.base_dir / path
        return load_frame_config(path, name)
    if isinstance(frames, (list, dict)):
        items = frames if isinstance(frames, list) and all(isinstance(f, FrameConfig) for f in frames) else frame_configs_from_data(frames, "frames")
        for item in items:
            if item.name == name:
                return item
    raise ValueError(f"workflow {config.name}: no frame configuration {name!r}")


def _window_ms(config) -> float:
    for step in config.steps:
        if step.get("type") == "windows" and step.get("duration_ms"):
            return float(step["duration_ms"])
    return 40.0


def _source_path(config) -> typing.Optional[str]:
    path = config.steps[0].get("path")
    if isinstance(path, str) and config.base_dir is not None and not pathlib.Path(path).is_absolute():
        return str(config.base_dir / path)
    return path if isinstance(path, str) else None


def measure_frames(frame_config, windows) -> dict[str, typing.Any]:
    """Time to build the frames (and tiles) of the windows: best of three runs."""
    best = None
    tiles = 0
    for _ in range(3):
        start = time.perf_counter()
        frames = [window.frame(frame_config) for window in windows]
        elapsed = time.perf_counter() - start
        best = elapsed if best is None else min(best, elapsed)
        tiles = sum(len(frame.tiles) for frame in frames)
    width = frame_config.width or (getattr(windows[0], "width", None) if windows else None)
    height = frame_config.height or (getattr(windows[0], "height", None) if windows else None)
    return {"frame": frame_config.name, "width": width, "height": height, "windows": len(windows),
            "tiles": tiles, "ms_per_window": best * 1000 / max(1, len(windows)), "ms_per_tile": best * 1000 / max(1, tiles)}


def _workflow_config(config, agents: list, setting: str, recording, precision: str, cpus, blocks, folder: pathlib.Path,
                     batch_size: typing.Optional[int] = None, accelerator_threads: typing.Optional[int] = None):
    devices = SETTINGS[setting]
    changes = {"device": devices, "gpu_precision": precision}
    if batch_size is not None:
        changes["batch_size"] = batch_size
    names = set()
    steps = copy.deepcopy(config.steps)
    if accelerator_threads is not None:
        for step in steps:
            if step.get("type") == "agent":
                step["accelerator_threads"] = accelerator_threads
    for step in steps:  # inline agents
        if step.get("type") in ("agent", "require", "label_events", "log"):
            values = step.get("agent") if isinstance(step.get("agent"), list) else [step.get("agent")]
            for value in values:
                if isinstance(value, dict):
                    value.update(changes)
                elif isinstance(value, str):
                    names.add(value)
    agents = [agent.copy(**changes) if agent.name in names else agent for agent in agents]
    if recording is not None:
        steps[0]["path"] = str(recording)
    if blocks:
        steps[0]["max_blocks"] = blocks
    for step in steps:  # outputs into the folder of the setting
        if step.get("type") == "write":
            pattern = step.get("path") or "output/{workflow}_{date}_{time}.csv"
            step["path"] = str(folder / pathlib.PurePath(pattern).name)
    return dataclasses.replace(config, steps=steps, agents=agents if agents else config.agents,
                               cpus=cpus or config.cpus or "auto")


def _rows(path: str) -> collections.Counter:
    """The rows of a CSV file (without the header) as a multiset."""
    with open(path, encoding="utf-8") as file:
        return collections.Counter(file.read().splitlines()[1:])


def run_setting(config, agents: list, setting: str, recording, precision: str, cpus, blocks, folder: pathlib.Path,
                say: Say = _quiet, usage: bool = False, profile: bool = False,
                batch_size: typing.Optional[int] = None,
                accelerator_threads: typing.Optional[int] = None) -> dict[str, typing.Any]:
    """Runs the workflow once with the agents on the devices of the setting. profile: also
    sample where the threads of each step spend their time (opennve.profiler). batch_size:
    inputs per model call of the agents (None: as configured); the result is then named
    "<setting> b<batch_size>". accelerator_threads: agent threads per GPU / NPU (None: automatic, AgentStep.default_accelerator_threads);
    the name then ends with " t<threads>"."""
    import contextlib

    from ..profiler import SamplingProfiler
    from .engine import Workflow

    folder.mkdir(parents=True, exist_ok=True)
    workflow = Workflow(_workflow_config(config, agents, setting, recording, precision, cpus, blocks, folder, batch_size,
                                         accelerator_threads))
    label = setting_label(setting, batch_size, accelerator_threads)
    say(f"\n=== {label} ===")
    say(workflow.thread_report())
    from ..monitor import UsageMonitor, usage_text

    prefix = f"{workflow.name}:"
    profiler = SamplingProfiler(groups=lambda name: name.split(":")[1] if name.startswith(prefix) else None) \
        if profile else None
    start = time.perf_counter()
    with profiler if profiler is not None else contextlib.nullcontext():
        if usage:
            # one sample per second: the monitor thread takes Python's lock briefly each time
            with UsageMonitor(interval_s=1.0) as monitor:
                workflow.run()
            seconds = time.perf_counter() - start
            usage = monitor.summary()
        else:
            workflow.run()
            seconds = time.perf_counter() - start
            usage = None
    statistics = workflow.statistics()
    say(workflow.statistics_report())
    profile_text = None
    if profiler is not None:
        profile_text = profiler.report(order=[step["name"] for step in statistics["steps"]])
        (folder / "profile.txt").write_text(profile_text + "\n", encoding="utf-8")
        say(profile_text)
    inputs: dict[str, int] = {}
    files: dict[str, int] = {}
    frames_ms = None
    for step in statistics["steps"]:
        for name, count in (step.get("inputs_per_device") or {}).items():
            inputs[name] = inputs.get(name, 0) + count
        files.update(step.get("files") or {})
        if step["name"] == "frames" and frames_ms is None:
            frames_ms = step["mean_ms"]
    csv = next((path for path in files if path.endswith(".csv")), None)
    if csv:
        say(f"CSV: {csv}")
    if usage:
        say(f"Usage: {usage_text(usage)}")
    wanted = set(_devices(setting))
    used = {name.split("+")[0] for name in inputs}
    tiles = sum(inputs.values())
    return {
        "setting": label,
        "base_setting": setting,
        "batch_size": batch_size,
        "accelerator_threads": accelerator_threads,
        "devices": SETTINGS[setting],
        "seconds": seconds,
        "tiles": tiles,
        "tiles_per_second": tiles / seconds if seconds and tiles else None,
        "inputs_per_device": inputs,
        "fell_back": bool(inputs) and not (wanted - {"cpu"}) <= used,
        "frames_ms_per_item": frames_ms,
        "files": files,
        "csv": csv,
        "threads": workflow.thread_plan(),
        "usage": usage,
        "steps": statistics["steps"],
        "profile": profiler.result(groups=[step["name"] for step in statistics["steps"]]) if profiler is not None else None,
        "profile_text": profile_text,
    }


def compare(results: list[dict[str, typing.Any]]) -> dict[str, typing.Any]:
    """Speed compared with the first setting and the share of equal CSV rows; adds speedup,
    events and same_events to each result. Returns {"reference", "events", "fastest"}."""
    reference = results[0]
    reference_rows = _rows(reference["csv"]) if reference.get("csv") else None
    for result in results:
        result["speedup"] = reference["seconds"] / result["seconds"] if result["seconds"] else None
        if reference_rows is not None and result.get("csv"):
            rows = _rows(result["csv"])
            common = sum((rows & reference_rows).values())
            result["events"] = sum(rows.values())
            result["same_events"] = common / max(sum(rows.values()), sum(reference_rows.values()), 1)
        else:
            result["events"] = result["same_events"] = None
    candidates = [result for result in results if not result["fell_back"]] or results
    fastest = min(candidates, key=lambda item: item["seconds"])
    return {"reference": reference["setting"], "events": sum(reference_rows.values()) if reference_rows is not None else None,
            "fastest": fastest["setting"], "fastest_speedup": fastest["speedup"]}


def benchmark_workflow(
    workflows,
    name: typing.Optional[str] = None,
    settings: typing.Optional[typing.Sequence[str]] = None,
    recording=None,
    precision: str = "fp16",
    cpus: typing.Optional[int] = None,
    blocks: typing.Optional[int] = None,
    model: bool = True,
    output="output",
    say: Say = _quiet,
    usage: bool = False,
    profile: bool = False,
    batch_sizes: typing.Optional[typing.Sequence[int]] = None,
    accelerator_threads: typing.Optional[typing.Sequence[int]] = None,
) -> dict[str, typing.Any]:
    """Runs a workflow once per device setting and compares time and results.

    workflows: workflow configuration file (with name: the workflow, else the default one) or a
    WorkflowConfig. settings: names of SETTINGS (None: all this computer can run; "cpu" always
    runs first as the reference). recording: replaces the path of the first step. precision: GPU
    precision ("fp16" or "fp32"). cpus: CPU cores (None: all). blocks: only the first blocks of
    the source (a quick run). model: also measure the frames and the model alone. output: folder
    for benchmark_<date>_<time>/ with the outputs of each setting and benchmark.json. say: called
    with the lines of the text report while it runs (print for the command line). usage: also measure
    the CPU, GPU and RAM usage of each run and of the model alone (opennve.UsageMonitor; off by
    default). profile: also sample where the threads of each step spend their time (functions per
    step, opennve.profiler; off by default). batch_sizes: inputs per model call to try, for
    instance [8, 32, 64, 128]: each setting runs once per batch size, named "<setting> b<size>"
    (None: the batch size of the agent configurations). accelerator_threads: agent threads per
    GPU / NPU to try, for instance [2, 3, 4]: each setting with an accelerator runs once per
    value, named "<setting> t<threads>" (the cpu setting once).

    The folder also gets report.txt: the whole report as text (system, frames, model, the time
    per step of each setting, the profiles), to send when asking for help with the speed.

    Returns {"date", "system", "openNVE", "workflow", "recording", "precision", "settings",
    "frames", "model", "workflows" (one dict per setting), "comparison", "folder", "path"}.
    """
    from .._version import version_string
    from ..agents import benchmark_agent, benchmark_report
    from ..recordings import open_recording
    from ..system import system_info
    from .engine import WorkflowConfig, load_workflow_config

    config = workflows if isinstance(workflows, WorkflowConfig) else load_workflow_config(workflows, name)
    unknown = [item for item in settings or [] if item not in SETTINGS]
    if unknown:
        raise ValueError(f"unknown settings: {', '.join(unknown)} (possible: {', '.join(SETTINGS)})")
    if precision not in ("fp16", "fp32"):
        raise ValueError("precision must be fp16 or fp32")
    batch_sizes = check_batch_sizes(batch_sizes)
    accelerator_threads = check_batch_sizes(accelerator_threads, "accelerator threads")
    info = system_info()
    settings = list(dict.fromkeys(settings or available_settings(info)))
    if "cpu" in settings:  # the reference first
        settings = ["cpu"] + [item for item in settings if item != "cpu"]
    recording = pathlib.Path(recording).resolve() if recording else None
    if recording is not None and not recording.exists():
        raise ValueError(f"recording not found: {recording}")
    source = str(recording) if recording else _source_path(config)
    agents = _agents(config)
    stamp = datetime.datetime.now()
    folder = pathlib.Path(output).resolve() / f"benchmark_{stamp:%Y%m%d_%H%M%S}"

    say(system_text(info))
    if source:
        say(f"  recording   {source}")
    say(f"\nSettings: {', '.join(settings)}" + (f" (GPU {precision})" if any(s != "cpu" for s in settings) else "")
        + (f", batch sizes {', '.join(map(str, batch_sizes))}" if batch_sizes else "")
        + (f", accelerator threads {', '.join(map(str, accelerator_threads))}" if accelerator_threads else ""))
    report: dict[str, typing.Any] = {
        "date": stamp.isoformat(timespec="seconds"), "system": info, "openNVE": version_string(),
        "workflow": config.name, "recording": source, "precision": precision, "settings": settings,
        "batch_sizes": batch_sizes or None, "accelerator_threads": accelerator_threads or None,
        "folder": str(folder),
    }
    if model:
        agent, frame_name = _model_agent(config, agents)
        frame_config = _frame_config(config, agent, frame_name)
        if not source:
            raise ValueError("the frames and the model need a recording: give one (or model=False)")
        windows = []
        with open_recording(source, window={"duration_ms": _window_ms(config)}) as reader:
            for window in reader.windows():
                windows.append(window)
                if len(windows) >= 20:
                    break
        report["frames"] = measure_frames(frame_config, windows)
        say(f"\nFrames ({report['frames']['width']} x {report['frames']['height']}, {frame_config.name}): "
            f"{report['frames']['ms_per_window']:.2f} ms per window, {report['frames']['ms_per_tile']:.3f} ms per tile")
        devices = list(dict.fromkeys(device for setting in settings for device in _devices(setting)))
        say("\nModel alone (one model per device" + (", per batch size" if batch_sizes else "") + "):")
        frames = [window.frame(frame_config) for window in windows]
        report["model"] = []
        for batch_size in batch_sizes or [None]:  # the batch sizes of the runs: the ceiling for each
            changes = {"gpu_precision": precision, **({} if batch_size is None else {"batch_size": batch_size})}
            # a multiple of the batch size, so that no input is padding
            count = 512 if batch_size is None else max(1, -(-512 // batch_size)) * batch_size
            report["model"] += benchmark_agent(agent.copy(**changes), devices=devices, frames=frames, count=count,
                                               usage_s=2.0 if usage else 0)
        say(benchmark_report(report["model"]))

    results = []
    for setting in settings:
        threads_values = (accelerator_threads or [None]) if setting != "cpu" else [None]
        for batch_size in batch_sizes or [None]:
            for threads in threads_values:
                name = (FOLDERS[setting] + ("" if batch_size is None else f"_b{batch_size}")
                        + ("" if threads is None else f"_t{threads}"))
                results.append(run_setting(config, agents, setting, recording, precision, cpus, blocks,
                                           folder / name, say, usage=usage, profile=profile, batch_size=batch_size,
                                           accelerator_threads=threads))
    report["workflows"] = results
    report["comparison"] = compare(results)
    say("")
    say(benchmark_workflow_report(report, table_only=True))
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "benchmark.json"
    report["path"] = str(path)
    path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    text = folder / "report.txt"
    text.write_text(full_report(report) + "\n", encoding="utf-8")
    report["report"] = str(text)
    say(f"\nSaved: {path}")
    say(f"Report as text: {text}")
    return report


def _threads_text(plan) -> str:
    """thread_plan() as one line: cores, queue size and threads per step (with the agents' devices)."""
    if not isinstance(plan, dict):
        return f"threads: {plan}"
    steps = []
    for step in plan.get("steps", []):
        text = f"{step['name']} x{step['threads']}"
        if step.get("devices"):
            text += " (" + ", ".join(f"{agent}: {device}" for agent, device in step["devices"].items()) + ")"
        steps.append(text)
    return f"threads: {plan.get('cpus')} cores, queue {plan.get('queue_size')}; " + ", ".join(steps)


def full_report(report: dict[str, typing.Any]) -> str:
    """Everything as text: the comparison, the time per step of each setting and the profiles."""
    lines = [f"openNVE benchmark-workflow, {report['date']}, openNVE {report['openNVE']}, workflow {report['workflow']}",
             "", benchmark_workflow_report(report)]
    for result in report["workflows"]:
        lines += ["", f"=== {result['setting']}: {result['seconds']:.1f} s ===", _threads_text(result.get("threads"))]
        for step in result["steps"]:
            dropped = f", {step['dropped']} dropped" if step.get("dropped") else ""
            lines.append(f"  {step['name']:<16} x{step['threads']}  {step['items']} items{dropped}, "
                         f"{step['mean_ms']:.2f} ms per item, {step['seconds']:.2f} s")
        if result.get("profile_text"):
            lines += ["", result["profile_text"]]
    return "\n".join(lines)


def benchmark_workflow_report(report: dict[str, typing.Any], table_only: bool = False) -> str:
    """The comparison of the settings as text (table_only: without the system, frames and model)."""
    from ..agents import benchmark_report
    from ..agents.benchmark import USAGE_NOTE, _usage_columns

    lines: list[str] = []
    if not table_only:
        lines.append(system_text(report["system"]))
        if report.get("recording"):
            lines.append(f"  recording   {report['recording']}")
        lines.append(f"\nSettings: {', '.join(report['settings'])}"
                     + (f", batch sizes {', '.join(map(str, report['batch_sizes']))}" if report.get("batch_sizes") else "")
                     + (f", accelerator threads {', '.join(map(str, report['accelerator_threads']))}"
                        if report.get("accelerator_threads") else ""))
        if report.get("frames"):
            frames = report["frames"]
            lines.append(f"\nFrames ({frames['width']} x {frames['height']}, {frames['frame']}): "
                         f"{frames['ms_per_window']:.2f} ms per window, {frames['ms_per_tile']:.3f} ms per tile")
        if report.get("model"):
            lines.append("\nModel alone (one model per device" + (", per batch size" if report.get("batch_sizes") else "") + "):")
            lines.append(benchmark_report(report["model"]))
        lines.append("")
    comparison = report["comparison"]
    events = comparison.get("events")
    lines.append(f"Results ({events} events with {comparison['reference']}):" if events is not None
                 else f"Results (compared with {comparison['reference']}):")
    measured = any(result.get("usage") for result in report["workflows"])  # usage columns only when measured
    usage_header = f"{'CPU':>5} {'GPU':>5} {'RAM':>8}  " if measured else ""
    width = max([9] + [len(result["setting"]) for result in report["workflows"]])
    lines.append(f"{'setting':<{width}} {'time':>8} {'tiles/s':>9} {'speed':>7}  {'same events':>11}  {usage_header}tiles per device")
    for result in report["workflows"]:
        devices = ", ".join(f"{name} {count}" for name, count in result["inputs_per_device"].items())
        if result["fell_back"]:
            devices += "  (device not available: ran on the CPU)"
        same = "-" if result.get("same_events") is None else f"{result['same_events'] * 100:.2f}%"
        lines.append(f"{result['setting']:<{width}} {result['seconds']:>7.1f}s {result['tiles_per_second'] or 0:>9.0f} "
                     f"{result['speedup'] or 0:>6.2f}x  {same:>11}  "
                     + (f"{_usage_columns(result.get('usage'))}  " if measured else "") + devices)
    if any(result.get("usage") for result in report["workflows"]):
        lines.append(USAGE_NOTE.replace("while the inputs ran", "while the workflow ran"))
    lines.append(f"\nFastest: {comparison['fastest']} ({comparison['fastest_speedup']:.2f}x compared with {comparison['reference']})")
    if any(result.get("same_events") is not None and result["same_events"] < 1 for result in report["workflows"]):
        lines.append("Different events: the GPU / NPU computes with lower precision (fp16, int8); "
                     "precision fp32 gives the results of the CPU on the GPU.")
    return "\n".join(lines)
