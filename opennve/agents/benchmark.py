"""Compares the devices (CPU, GPU, NPU) for an agent: speed and agreement with the CPU.

    results = opennve.benchmark_agent(config, devices=("cpu", "gpu", "npu", "cpu+gpu"), frames=frames)
    print(opennve.benchmark_report(results))

A combination such as "cpu+gpu" runs the devices at the same time, as a workflow does with
"device": ["gpu", "cpu"]: one worker per device takes the next part of the inputs when it is free,
so a faster device does more of them.

On the command line: opennve benchmark agents.json --agent prototyp --recording data/rec.h5
--frames frames.json.
"""

from __future__ import annotations

import threading
import time
import typing

import numpy as np

from .agent import Agent
from .config import AgentConfig

DEVICE_NAMES = ("cpu", "gpu", "npu")


def device_parts(device) -> list[str]:
    """The devices of an entry: "gpu" -> ["gpu"], "cpu+gpu" or ["cpu", "gpu"] -> both."""
    parts = [part.strip() for part in (device if isinstance(device, (list, tuple)) else str(device).split("+"))]
    if not parts or any(part not in DEVICE_NAMES for part in parts) or len(set(parts)) != len(parts):
        raise ValueError(f"benchmark device {device!r}: cpu, gpu, npu or a combination such as cpu+gpu")
    return parts


def _inputs(config: AgentConfig, frames, count: int, seed: int) -> np.ndarray:
    agent = Agent(config.copy(device="cpu", delegate=None, fallback=True))
    if frames:
        images, pad_to = [], None
        for frame in frames:
            if config.input == "tiles":
                size = frame._tile_size or max([tile.width for tile in frame.tiles] + [tile.height for tile in frame.tiles] + [1])
                pad_to = (size, size)
                images.extend(tile.data for tile in frame.tiles)
            else:
                images.append(frame.data)
        if images:
            batch = agent.prepare(images[:count] if count else images, pad_to)
            agent.close()
            return batch
    shape = tuple(size or 1 for size in agent.input.shape[1:])
    agent.close()
    rng = np.random.default_rng(seed)
    data = rng.random((count or 64,) + shape)
    return data.astype(np.float32)


def benchmark_agent(
    config: AgentConfig,
    devices: typing.Sequence = ("cpu", "gpu", "npu"),
    frames: typing.Optional[typing.Sequence] = None,
    count: int = 0,
    repeat: int = 3,
    seed: int = 0,
    usage_s: float = 0.0,
) -> list[dict[str, typing.Any]]:
    """Runs the agent on the same inputs on every device.

    devices: "cpu", "gpu", "npu", or a combination of them that runs at the same time ("cpu+gpu",
    or a list ["cpu", "gpu"]).
    frames: frames to take the inputs from (their tiles, or the whole frames for "input":
    "frame"); without frames random inputs of the model's shape are used (count, default 64).
    Returns one dict per device: requested, device (where it really ran; "cpu+gpu" for a
    combination), description, note (why another device was used), batch_size, load_ms,
    ms_per_input, inputs_per_second, agreement (share of equal arg-max classes compared with the
    first device, 0..1), error; for a combination also shares ({device: share of the inputs});
    usage (only with usage_s > 0, for instance 2): mean and maximum CPU, GPU and RAM usage while
    the inputs ran (opennve.UsageMonitor: the runs repeat until they took usage_s seconds, so that
    there are enough samples).
    """
    from ..monitor import UsageMonitor

    batch = _inputs(config, frames, count, seed)
    results = []
    reference = None
    for requested in devices:
        name = "+".join(requested) if isinstance(requested, (list, tuple)) else str(requested)
        result: dict[str, typing.Any] = {"requested": name, "inputs": len(batch)}
        agents: list[Agent] = []
        try:
            parts = device_parts(requested)
            start = time.perf_counter()
            for part in parts:
                agent = Agent(config.copy(device=part, fallback=True))
                agents.append(agent)
                agent.load()
            result["load_ms"] = (time.perf_counter() - start) * 1000
            result["device"] = "+".join(agent.device for agent in agents)
            result["description"] = "; ".join(filter(None, (agent.device_description() for agent in agents))) or None
            notes = [(part, agent.backend.device_note) for part, agent in zip(parts, agents) if agent.backend.device_note]
            if len(agents) == 1:
                result["note"] = notes[0][1] if notes else None
            else:
                from ._litert import releases_interpreter_lock

                if (any(type(agent.backend).__name__ == "CompiledModelBackend" for agent in agents)
                        and not releases_interpreter_lock()):
                    # measured: run_by_index of LiteRT 2.4 does not release the GIL (2.5 does)
                    notes.append(("together", "LiteRT holds Python's interpreter lock while the GPU / NPU computes, "
                                  "so the other devices wait meanwhile (as in a workflow with a device list); "
                                  "LiteRT 2.5 releases it: pip install -U ai-edge-litert"))
                result["note"] = "; ".join(f"{part}: {note}" for part, note in notes) or None
            result["batch_size"] = getattr(agents[0].backend, "batch_size", None) or config.batch_size
            for agent in agents:  # warm up
                agent.predict_batch(batch[: max(1, getattr(agent.backend, "batch_size", 1))])
            # in chunks like the frames of a workflow: one call with thousands of inputs would
            # need gigabytes for the intermediate tensors
            chunk = config.batch_size or 128
            if len(agents) > 1:  # parts for every device to share
                chunk = max(1, min(chunk, -(-len(batch) // (8 * len(agents)))))
            best = None
            outputs = None
            monitor = UsageMonitor() if usage_s and usage_s > 0 else None
            if monitor is not None:
                monitor.start()
            began = time.perf_counter()
            runs = 0
            while runs < max(1, repeat) or (monitor is not None and time.perf_counter() - began < usage_s):
                runs += 1
                start = time.perf_counter()
                if len(agents) == 1:
                    pieces = [agents[0].predict_batch(batch[index : index + chunk])[0] for index in range(0, len(batch), chunk)]
                    done = {parts[0]: len(batch)}
                else:
                    pieces, done = _together(agents, parts, batch, chunk)
                elapsed = time.perf_counter() - start
                outputs = [np.concatenate(pieces)]
                if best is None or elapsed < best:
                    best = elapsed
                    if len(agents) > 1:
                        result["shares"] = {part: done[part] / len(batch) for part in parts}
            if monitor is not None:
                monitor.stop()
                result["usage"] = monitor.summary()
            result["ms_per_input"] = best * 1000 / len(batch)
            result["inputs_per_second"] = len(batch) / best if best else None
            layout = agents[0].layout
            axis = 1 if layout == "nchw" and outputs and outputs[0].ndim == 4 else -1  # class axis
            classes = np.argmax(outputs[0], axis=axis) if outputs and outputs[0].ndim > 1 else None
            if reference is None:
                reference = classes
                result["agreement"] = 1.0 if classes is not None else None
            elif classes is not None and reference is not None and classes.shape == reference.shape:
                result["agreement"] = float(np.mean(classes == reference))
            else:
                result["agreement"] = None
            result["error"] = None
        except Exception as error:  # report and go on with the next device
            result.update(device=None, description=None, ms_per_input=None, inputs_per_second=None, agreement=None,
                          error=str(error))
        finally:
            for agent in agents:
                agent.close()
        results.append(result)
    return results


def _together(agents: list[Agent], parts: list[str], batch: np.ndarray, chunk: int):
    """Runs the inputs on all agents at the same time: each worker takes the next chunk when it is
    free. Returns the outputs in the order of the inputs and the number of inputs per device."""
    starts = list(range(0, len(batch), chunk))
    pieces: list = [None] * len(starts)
    done = {part: 0 for part in parts}
    lock = threading.Lock()
    position = [0]
    errors: list[BaseException] = []

    def work(agent: Agent, part: str) -> None:
        while not errors:
            with lock:
                if position[0] >= len(starts):
                    return
                number = position[0]
                position[0] += 1
            index = starts[number]
            try:
                pieces[number] = agent.predict_batch(batch[index : index + chunk])[0]
            except BaseException as error:  # stops the others, raised below
                errors.append(error)
                return
            with lock:
                done[part] += min(chunk, len(batch) - index)

    workers = [threading.Thread(target=work, args=(agent, part), daemon=True) for agent, part in zip(agents, parts)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    if errors:
        raise errors[0]
    return pieces, done


USAGE_NOTE = ("CPU: mean load of all cores by openNVE, GPU: mean GPU load (whole GPU), "
              "RAM: mean memory of openNVE while the inputs ran")


def _usage_columns(usage: typing.Optional[dict]) -> str:
    """CPU %, GPU % and RAM (MB) means for the tables, '-' where unknown."""
    usage = usage or {}

    def percent(name):
        value = usage.get(name)
        return f"{value['mean']:.0f}%" if value else "-"

    ram = usage.get("ram_process_mb")
    ram_text = f"{ram['mean']:.0f} MB" if ram else "-"
    return f"{percent('cpu_process'):>5} {percent('gpu'):>5} {ram_text:>8}"


def benchmark_report(results: list[dict[str, typing.Any]]) -> str:
    width = max([8] + [len(result["requested"]) for result in results])
    runs_width = max([10] + [len(result.get("device") or "") for result in results])
    measured = any(result.get("usage") for result in results)  # the usage columns only when measured
    lines = [f"{'device':<{width}} {'runs on':<{runs_width}} {'batch':>5} {'ms/input':>9} {'inputs/s':>9} {'agreement':>10} {'load':>8}"
             + (f"  {'CPU':>5} {'GPU':>5} {'RAM':>8}" if measured else "")]
    notes = []
    for result in results:
        if result.get("error"):
            lines.append(f"{result['requested']:<{width}} error")
            notes.append(f"{result['requested']}: {result['error']}")
            continue
        agreement = "-" if result["agreement"] is None else f"{result['agreement'] * 100:.2f} %"
        lines.append(
            f"{result['requested']:<{width}} {result['device']:<{runs_width}} {result.get('batch_size') or '-':>5} "
            f"{result['ms_per_input']:>9.2f} {result['inputs_per_second']:>9.0f} {agreement:>10} {result['load_ms']:>6.0f}ms"
            + (f"  {_usage_columns(result.get('usage'))}" if measured else "")
        )
        if result.get("shares"):
            shares = ", ".join(f"{share * 100:.0f} % on {part}" for part, share in result["shares"].items())
            notes.append(f"{result['requested']}: at the same time, {shares}")
        if result.get("note"):
            notes.append(f"{result['requested']}: {result['note']}")
    inputs = results[0]["inputs"] if results else 0
    lines.append(f"{inputs} inputs; agreement: equal classes compared with {results[0]['requested'] if results else '-'}")
    if any(result.get("usage") for result in results):
        lines.append(USAGE_NOTE)
    lines.extend(notes)
    return "\n".join(lines)
