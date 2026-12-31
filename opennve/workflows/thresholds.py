"""How a higher tile threshold (frame "tiles": {"min_events": N}) would change a workflow.

A tile goes to the model only if it has at least min_events events. A higher threshold sends
fewer tiles to the model (less time), but the model never sees the dropped tiles: detections in
them are lost. This module runs the workflow once, up to its agent, with the configured
threshold, notes for every tile its event count and what the agent found in it, and then
computes for every threshold what would have happened:

- tiles to compute (and so the share of the model's work that is saved)
- detections lost: selected tiles (and their target pixels) below the threshold
- blocks lost: blocks that the workflow's require step kept and would drop
- windows without any tile (no model call at all)

    report = opennve.analyze_tile_thresholds("config/workflows.json", "insects")
    print(opennve.tile_thresholds_report(report))

Command line: opennve tile-thresholds config/workflows.json --workflow insects
"""

from __future__ import annotations

import copy
import dataclasses
import datetime
import json
import pathlib
import threading
import typing

import numpy as np

from .steps.base import Step, register_step

Say = typing.Callable[[str], None]

DEFAULT_THRESHOLDS = (1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60, 75, 100, 125, 150, 200, 300, 500)


def _quiet(_: str) -> None:
    pass


@register_step("tile_statistics")
class TileStatisticsStep(Step):
    """Notes for every tile of an agent its event count and what the agent found in it, and drops
    the items (used by analyze_tile_thresholds). agent: agent name."""

    kind = "sink"
    MAX_THREADS = 1
    PARAMETERS = {"agent": None}

    def validate(self):
        if not isinstance(self.params["agent"], str):
            raise ValueError("step tile_statistics: agent (name) is required")
        self.rows: list[tuple[int, int, int, bool, int]] = []  # block, window, events, selected, pixels
        self.windows: list[tuple[int, int]] = []  # block, window: every window, also those without tiles
        self._lock = threading.Lock()

    def process(self, item):
        agent = self.params["agent"]
        with self._lock:
            for window, results in enumerate(item.results):
                self.windows.append((item.index, window))
                result = results.get(agent)
                if result is None:
                    continue
                for prediction in result.predictions:
                    tile = prediction.tile
                    events = -1 if tile is None or tile.event_count is None else int(tile.event_count)
                    self.rows.append((item.index, window, events, bool(prediction.selected), int(prediction.pixel_count)))
        return None


def _agent_step(config) -> tuple[int, str, typing.Any]:
    """(index, agent name, agent value) of the first agent step."""
    for index, step in enumerate(config.steps):
        if step.get("type") != "agent":
            continue
        value = step.get("agent")
        value = value[0] if isinstance(value, list) and value else value
        name = value.get("name") if isinstance(value, dict) else value
        if not isinstance(name, str):
            raise ValueError(f"workflow {config.name}: the agent step needs an agent with a name")
        return index, name, step
    raise ValueError(f"workflow {config.name} has no agent step")


def _require(config, agent: str) -> typing.Optional[dict]:
    """min_windows and min_pixels of the workflow's require step for the agent (None: no such step)."""
    for step in config.steps:
        if step.get("type") == "require" and step.get("agent") == agent:
            return {"min_windows": int(step.get("min_windows", 1)), "min_pixels": step.get("min_pixels")}
    return None


def analyze_tile_thresholds(
    workflows,
    name: typing.Optional[str] = None,
    recording=None,
    thresholds: typing.Optional[typing.Sequence[int]] = None,
    blocks: typing.Optional[int] = None,
    cpus: typing.Optional[int] = None,
    output="output",
    say: Say = _quiet,
) -> dict[str, typing.Any]:
    """Runs the workflow up to its (first) agent and computes what higher tile thresholds would
    change (see the module documentation).

    workflows: workflow configuration file (with name: the workflow, else the default one) or a
    WorkflowConfig. recording: replaces the path of the first step. thresholds: min_events values
    to compare (default: from 1 up to the event counts that occur; values below the configured
    threshold are left out, the model never saw those tiles). blocks: only the first blocks of the
    source. cpus: CPU cores (None: all). output: folder for tile_thresholds_<date>_<time>/ with
    report.json and report.txt (None: write nothing). say: called with progress lines.

    Returns {"date", "workflow", "recording", "agent", "frame", "configured", "require",
    "blocks", "windows", "tiles", "selected_tiles", "target_pixels", "selected_events"
    (percentiles of the event counts of selected tiles), "thresholds" (one dict per threshold),
    "folder"}.
    """
    from .._version import version_string
    from .benchmark import _agents, _frame_config, _model_agent, _source_path
    from .engine import Workflow, WorkflowConfig, load_workflow_config

    config = workflows if isinstance(workflows, WorkflowConfig) else load_workflow_config(workflows, name)
    index, agent_name, _ = _agent_step(config)
    agents = _agents(config)
    agent, frame_name = _model_agent(config, agents)
    frame = _frame_config(config, agent, frame_name)
    if frame.tiles is None:
        raise ValueError(f"agent {agent_name} works on whole frames ({frame.name} has no tiles): no tile threshold")
    configured = int(frame.tiles.min_events)
    require = _require(config, agent_name)
    recording = pathlib.Path(recording).resolve() if recording else None
    if recording is not None and not recording.exists():
        raise ValueError(f"recording not found: {recording}")

    steps = copy.deepcopy(config.steps[: index + 1])
    if recording is not None:
        steps[0]["path"] = str(recording)
    if blocks:
        steps[0]["max_blocks"] = int(blocks)
    steps.append({"type": "tile_statistics", "name": "tile_statistics", "agent": agent_name})
    workflow = Workflow(dataclasses.replace(config, steps=steps, cpus=cpus or config.cpus or "auto"))
    source = str(recording) if recording else _source_path(config)
    say(f"Workflow {config.name}, agent {agent_name}, frame {frame.name} (tiles {frame.tiles.size}, "
        f"min_events {configured}); recording {source}")
    say("Running the workflow up to the agent ...")
    started = datetime.datetime.now()
    workflow.run()
    seconds = (datetime.datetime.now() - started).total_seconds()
    statistics = [instance for stage in workflow._stages for instance in stage.instances
                  if isinstance(instance, TileStatisticsStep)]
    rows = [row for instance in statistics for row in instance.rows]
    windows = [window for instance in statistics for window in instance.windows]
    say(f"{len(rows)} tiles in {len(windows)} windows ({seconds:.1f} s)")
    report = compute_thresholds(rows, windows, configured, require, thresholds)
    report.update({
        "date": started.isoformat(timespec="seconds"), "openNVE": version_string(), "workflow": config.name,
        "recording": source, "agent": agent_name, "frame": frame.name, "tile_size": frame.tiles.size,
        "seconds": round(seconds, 2),
    })
    report["folder"] = None
    if output is not None:
        folder = pathlib.Path(output).resolve() / f"tile_thresholds_{started:%Y%m%d_%H%M%S}"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        report["folder"] = str(folder)
        (folder / "report.txt").write_text(tile_thresholds_report(report) + "\n")
    return report


def compute_thresholds(rows, windows, configured: int, require: typing.Optional[dict],
                       thresholds: typing.Optional[typing.Sequence[int]] = None) -> dict[str, typing.Any]:
    """The comparison of thresholds from the noted tiles. rows: (block, window, events, selected,
    pixels) per tile; windows: (block, window) of every window; configured: the threshold the
    workflow ran with; require: {"min_windows", "min_pixels"} of its require step or None."""
    data = np.array(rows, dtype=np.int64).reshape(-1, 5)
    block, window, events, selected, pixels = (data[:, column] for column in range(5))
    selected = selected.astype(bool)
    if np.any(events < 0):
        raise ValueError("the frames have no event counts per tile")
    min_pixels = require.get("min_pixels") if require else None
    positive = selected & (pixels >= min_pixels if min_pixels is not None else True)
    all_windows = sorted(set(windows))
    window_index = {key: position for position, key in enumerate(all_windows)}
    tile_window = np.array([window_index[(int(b), int(w))] for b, w in zip(block, window)], dtype=np.int64)
    window_block = np.array([key[0] for key in all_windows], dtype=np.int64)
    blocks = np.unique(window_block)
    block_position = {int(b): position for position, b in enumerate(blocks)}
    window_block_index = np.array([block_position[int(b)] for b in window_block], dtype=np.int64)

    def kept_blocks(mask: np.ndarray) -> np.ndarray:
        """Blocks the require step keeps when only the tiles in mask go to the model."""
        windows_positive = np.zeros(len(all_windows), dtype=bool)
        windows_positive[tile_window[positive & mask]] = True
        counts = np.bincount(window_block_index[windows_positive], minlength=len(blocks))
        return counts >= (require["min_windows"] if require else 1)

    everything = np.ones(len(events), dtype=bool)
    base_blocks = kept_blocks(everything)
    if thresholds is None:
        top = int(events.max()) if len(events) else configured
        thresholds = [value for value in DEFAULT_THRESHOLDS if value <= max(top, configured)]
    values = sorted({int(value) for value in thresholds if int(value) >= configured} | {configured})
    results = []
    for value in values:
        mask = events >= value
        tiles = int(mask.sum())
        windows_with_tiles = len(np.unique(tile_window[mask])) if tiles else 0
        lost_selected = int((selected & ~mask).sum())
        blocks_now = kept_blocks(mask)
        results.append({
            "min_events": value,
            "tiles": tiles,
            "tiles_share": round(tiles / max(len(events), 1), 4),
            "saved": round(1 - tiles / max(len(events), 1), 4),
            "windows_without_tiles": len(all_windows) - windows_with_tiles,
            "selected_lost": lost_selected,
            "selected_lost_share": round(lost_selected / max(int(selected.sum()), 1), 4),
            "pixels_lost": int(pixels[selected & ~mask].sum()),
            "pixels_lost_share": round(int(pixels[selected & ~mask].sum()) / max(int(pixels[selected].sum()), 1), 4),
            "blocks_kept": int(blocks_now.sum()),
            "blocks_lost": int((base_blocks & ~blocks_now).sum()),
        })
    selected_events = events[selected]
    percentiles = ({f"p{p}": int(np.percentile(selected_events, p)) for p in (1, 5, 10, 25, 50)}
                   if len(selected_events) else {})
    return {
        "configured": configured, "require": require, "blocks": len(blocks), "blocks_kept": int(base_blocks.sum()),
        "windows": len(all_windows), "tiles": len(events), "selected_tiles": int(selected.sum()),
        "target_pixels": int(pixels[selected].sum()),
        "selected_events": {"min": int(selected_events.min()), **percentiles} if len(selected_events) else None,
        "thresholds": results,
        "suggestions": _suggestions(results),
    }


def _suggestions(results: list[dict]) -> dict[str, typing.Optional[int]]:
    """The highest thresholds that lose nothing, no block, and at most 1 % of the selected tiles."""
    def highest(condition) -> typing.Optional[int]:
        values = [item["min_events"] for item in results if condition(item)]
        return max(values) if values else None

    return {
        "nothing_lost": highest(lambda item: item["selected_lost"] == 0),
        "no_block_lost": highest(lambda item: item["blocks_lost"] == 0),
        "at_most_1_percent": highest(lambda item: item["selected_lost_share"] <= 0.01 and item["blocks_lost"] == 0),
    }


def tile_thresholds_report(report: dict[str, typing.Any]) -> str:
    """The report as text: the table of thresholds and the suggestions."""
    lines = []
    if report.get("workflow"):
        lines.append(f"openNVE tile-thresholds, {report.get('date', '')}, {report.get('openNVE', '')}, workflow {report['workflow']}")
        lines.append(f"  recording   {report.get('recording')}")
        lines.append(f"  agent       {report.get('agent')}, frame {report.get('frame')} (tiles {report.get('tile_size')}),"
                     f" configured min_events {report['configured']}")
    require = report.get("require")
    lines.append(f"  require     " + (f"min_windows {require['min_windows']}" + (f", min_pixels {require['min_pixels']}"
                                                                              if require.get("min_pixels") else "")
                                      if require else "none (blocks lost: blocks with a selected tile in no window)"))
    lines.append(f"  measured    {report['tiles']} tiles in {report['windows']} windows of {report['blocks']} blocks; "
                 f"{report['selected_tiles']} selected tiles ({report['target_pixels']} target pixels); "
                 f"{report['blocks_kept']} blocks kept")
    percentiles = report.get("selected_events")
    if percentiles:
        lines.append("  events in selected tiles: " + ", ".join(f"{key} {value}" for key, value in percentiles.items()))
    lines.append("")
    lines.append(f"{'min_events':>10} {'tiles':>9} {'model work':>10} {'saved':>7} {'selected lost':>14} "
                 f"{'pixels lost':>12} {'blocks lost':>12} {'empty windows':>14}")
    for item in report["thresholds"]:
        lines.append(f"{item['min_events']:>10} {item['tiles']:>9} {item['tiles_share'] * 100:>9.1f}% {item['saved'] * 100:>6.1f}% "
                     f"{item['selected_lost']:>6} {item['selected_lost_share'] * 100:>6.2f}% "
                     f"{item['pixels_lost_share'] * 100:>11.2f}% {item['blocks_lost']:>12} {item['windows_without_tiles']:>14}")
    lines.append("")
    import textwrap

    lines += textwrap.wrap(
        "model work: tiles that go to the model compared with the configured threshold (the time of the agent step "
        "goes down about as much); selected lost: tiles in which the agent found something, below the threshold; "
        "blocks lost: blocks the require step kept and would drop; empty windows: windows without any tile (no model "
        "call)", 100)
    suggestions = report.get("suggestions") or {}
    names = {"nothing_lost": "nothing lost", "no_block_lost": "no block lost",
             "at_most_1_percent": "no block and at most 1 % of the selected tiles lost"}
    for key, label in names.items():
        value = suggestions.get(key)
        if value is None:
            continue
        item = next(entry for entry in report["thresholds"] if entry["min_events"] == value)
        lines.append(f"Highest threshold with {label}: min_events {value} (model work {item['tiles_share'] * 100:.1f} %)")
    lines += textwrap.wrap(
        "Set it in the frame configuration: \"tiles\": {\"size\": ..., \"min_events\": N}. Check it with your "
        "ground truth: these numbers compare with what the model found, not with what is really there.", 100)
    if report.get("folder"):
        lines.append(f"\nSaved: {report['folder']}")
    return "\n".join(lines)
