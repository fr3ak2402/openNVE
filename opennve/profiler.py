"""Sampling profiler for workflows: where the threads of each step spend their time.

cProfile can not profile several threads at once (Python 3.12 and newer allow one profiler per
process), and a workflow runs its steps in threads. SamplingProfiler therefore looks at the call
stacks of all threads every interval_ms (sys._current_frames) and counts per thread group (the
step of a workflow thread "<workflow>:<step>:<n>") which functions run:

    self    the function itself was running (the innermost frame)
    total   the function was on the stack (itself or what it called)

Time in C code (a model on the GPU, numpy, OpenCV) counts for the Python function that called it.
Threads that wait for the next item (queue.get, a lock, sleep) are counted as waiting, not busy.

    with SamplingProfiler() as profiler:
        workflow.run()
    print(profiler.report())

opennve benchmark-workflow --profile writes the report of each setting to profile_<setting>.txt.
"""

from __future__ import annotations

import collections
import os
import sys
import threading
import time
import typing

# innermost frames that mean "waiting", not working (queues, locks, sleep, events)
_WAIT_FILES = ("queue.py", "threading.py", "selectors.py")
_WAIT_FUNCTIONS = {"wait", "get", "acquire", "sleep", "_wait_for_tstate_lock", "join", "select"}
# frames that are on every stack of a thread (threading, the loop of the workflow engine): not in "total"
_FRAME_FILES = ("threading.py",)
_ENGINE_LOOPS = {"_run_stage", "_run_source", "handle", "_profiled"}


def _short(filename: str) -> str:
    """site-packages/opennve/workflows/engine.py -> opennve/workflows/engine.py."""
    normalized = filename.replace("\\", "/")
    for marker in ("site-packages/", "dist-packages/", "/lib/python"):
        index = normalized.rfind(marker)
        if index >= 0:
            rest = normalized[index + len(marker):]
            return rest.split("/", 1)[1] if marker == "/lib/python" and "/" in rest else rest
    parts = normalized.split("/")
    return "/".join(parts[-3:])


def _group(name: str) -> typing.Optional[str]:
    """The step of a workflow thread "<workflow>:<step>:<n>" (None for other threads)."""
    parts = name.split(":")
    if len(parts) >= 2:
        return parts[1]
    return None


class SamplingProfiler:
    """Counts the call stacks of the workflow threads (see the module). groups: a function
    thread name -> group (None: ignore the thread); default: the step of workflow threads."""

    def __init__(self, interval_ms: float = 5.0, groups: typing.Optional[typing.Callable[[str], typing.Optional[str]]] = None,
                 depth: int = 60):
        self.interval = interval_ms / 1000
        self.groups = groups or _group
        self.depth = depth
        self.samples: dict[str, int] = collections.Counter()  # group -> samples
        self.waiting: dict[str, int] = collections.Counter()  # group -> samples while waiting
        self.self_counts: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
        self.total_counts: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
        self.threads: dict[str, set] = collections.defaultdict(set)
        self.seconds = 0.0
        self.ticks = 0
        self._stop = threading.Event()
        self._thread: typing.Optional[threading.Thread] = None

    def start(self) -> "SamplingProfiler":
        self._started = time.perf_counter()
        self._thread = threading.Thread(target=self._run, name="opennve-profiler", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> "SamplingProfiler":
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        self.seconds = time.perf_counter() - self._started
        return self

    def __enter__(self) -> "SamplingProfiler":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()

    def _run(self) -> None:
        own = threading.get_ident()
        while not self._stop.wait(self.interval):
            names = {thread.ident: thread.name for thread in threading.enumerate()}
            self.ticks += 1
            for ident, frame in sys._current_frames().items():
                if ident == own:
                    continue
                group = self.groups(names.get(ident, ""))
                if group is None:
                    continue
                self._sample(group, names.get(ident, ""), frame)

    def _sample(self, group: str, thread: str, frame) -> None:
        self.samples[group] += 1
        self.threads[group].add(thread)
        stack = []
        while frame is not None and len(stack) < self.depth:
            code = frame.f_code
            stack.append((code.co_filename, code.co_firstlineno, code.co_name))
            frame = frame.f_back
        if not stack:
            return
        filename, _, function = stack[0]
        if os.path.basename(filename) in _WAIT_FILES and function in _WAIT_FUNCTIONS:
            self.waiting[group] += 1
            return
        self.self_counts[group][stack[0]] += 1
        for key in set(stack):
            filename, _, function = key
            if os.path.basename(filename) in _FRAME_FILES or (
                    function in _ENGINE_LOOPS and filename.replace("\\", "/").endswith("workflows/engine.py")):
                continue
            self.total_counts[group][key] += 1

    def result(self, top: int = 15, groups: typing.Sequence[str] = ()) -> dict[str, typing.Any]:
        """Per group: samples, busy share, threads and the top functions (self and total), each
        with its share of the busy samples. groups: always in the result, also without samples
        (a step so short that no sample caught it)."""
        names = list(groups) + [group for group in self.samples if group not in groups]
        groups = {}
        for group in names:
            samples = self.samples.get(group, 0)
            busy = samples - self.waiting[group]

            def rows(counter):
                return [{"function": name, "file": f"{_short(filename)}:{line}", "share": count / busy if busy else 0.0,
                         "samples": count}
                        for (filename, line, name), count in counter.most_common(top)]

            groups[group] = {
                "samples": samples,
                "busy": busy / samples if samples else 0.0,
                "threads": len(self.threads[group]),
                "self": rows(self.self_counts[group]),
                "total": rows(self.total_counts[group]),
            }
        return {"seconds": self.seconds, "interval_ms": self.interval * 1000, "ticks": self.ticks, "groups": groups}

    def report(self, top: int = 15, order: typing.Optional[typing.Sequence[str]] = None) -> str:
        """The result as text: per group (in order) the busy share and the top functions."""
        result = self.result(top, order or ())
        lines = [f"Profile: {result['seconds']:.1f} s, a sample every {result['interval_ms']:g} ms "
                 f"({result['ticks']} samples per thread)"]
        names = list(order or []) + [group for group in result["groups"] if group not in (order or [])]
        for group in names:
            data = result["groups"].get(group)
            if data is None:
                continue
            lines.append("")
            if not data["samples"]:
                lines.append(f"== {group}: too short to be sampled")
                continue
            lines.append(f"== {group} ({data['threads']} thread{'s' if data['threads'] != 1 else ''}): "
                         f"busy {data['busy'] * 100:.0f} % of the time, waiting {100 - data['busy'] * 100:.0f} %")
            if not data["self"]:
                continue
            lines.append("  self (the function itself ran):")
            for row in data["self"]:
                lines.append(f"    {row['share'] * 100:5.1f} %  {row['function']:<32} {row['file']}")
            lines.append("  total (with what it called):")
            for row in data["total"]:
                lines.append(f"    {row['share'] * 100:5.1f} %  {row['function']:<32} {row['file']}")
        return "\n".join(lines)
