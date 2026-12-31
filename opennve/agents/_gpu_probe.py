"""Checks once per machine, in a child process, whether the LiteRT GPU accelerator can run a model.

On some boards LiteRT offers a GPU (its WebGPU library is installed) that cannot work, and trying it
does not raise an error but ends the process (for instance "Illegal instruction" on an AMD Kria
KV260, whose Mali-400 has no Vulkan). A child process runs a tiny model on the GPU first; if it
crashes, hangs or fails, the GPU counts as not usable and openNVE does not touch it in its own
process. The result is kept in ~/.cache/opennve/gpu_probe.json (per LiteRT version, Python, kernel
and GPU devices of the machine). OPENNVE_GPU_PROBE=0 skips the check (the GPU is tried directly).
"""

from __future__ import annotations

import base64
import functools
import glob
import hashlib
import json
import os
import pathlib
import platform
import signal
import subprocess
import sys
import tempfile
import typing

TIMEOUT_S = 120

# a tiny model with one input of 16 x 16 x 2 (tests/data/agent_tiles.tflite)
MODEL = base64.b64decode(
    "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"
)

_CHILD = """
import sys
from opennve.agents._litert import AcceleratorUnavailable, CompiledModelBackend
try:
    backend = CompiledModelBackend(sys.argv[1], "gpu", 1, verify=False, remainder=False)
    backend.close()
except AcceleratorUnavailable as error:
    print("UNAVAILABLE", error, flush=True)
    sys.exit(3)
print("OK", flush=True)
"""


def _cache_file() -> pathlib.Path:
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return pathlib.Path(base) / "opennve" / "gpu_probe.json"


def _key() -> str:
    try:
        import importlib.metadata

        litert = importlib.metadata.version("ai-edge-litert")
    except Exception:
        litert = "?"
    devices = sorted(glob.glob("/dev/dri/*")) + sorted(glob.glob("/usr/share/vulkan/icd.d/*")) + sorted(
        glob.glob("/etc/vulkan/icd.d/*"))
    text = json.dumps([litert, sys.executable, sys.version, platform.platform(), devices])
    return hashlib.sha1(text.encode()).hexdigest()[:16]


def _crash(code: int) -> str:
    try:
        number = -code
        name = signal.strsignal(number) or signal.Signals(number).name
    except (ValueError, AttributeError):
        name = f"signal {-code}"
    return f"the GPU test process crashed ({name})"


def _spawn(command: list, environment: dict):
    return subprocess.run(command, capture_output=True, text=True, timeout=TIMEOUT_S, env=environment)


def _run_probe() -> dict[str, typing.Any]:
    with tempfile.TemporaryDirectory(prefix="opennve-gpu-probe-") as folder:
        path = os.path.join(folder, "probe.tflite")
        with open(path, "wb") as file:
            file.write(MODEL)
        environment = {**os.environ, "OPENNVE_GPU_PROBE": "0"}
        try:
            done = _spawn([sys.executable, "-c", _CHILD, path], environment)
        except subprocess.TimeoutExpired:
            return {"usable": False, "reason": f"the GPU test process did not finish in {TIMEOUT_S} s"}
        except OSError as error:
            return {"usable": False, "reason": f"the GPU test process did not start ({error})"}
    lines = [line for line in done.stdout.splitlines() if line.strip()]
    if done.returncode == 0 and lines and lines[-1] == "OK":
        return {"usable": True, "reason": None}
    if done.returncode < 0:
        return {"usable": False, "reason": _crash(done.returncode)}
    unavailable = next((line[len("UNAVAILABLE "):] for line in lines if line.startswith("UNAVAILABLE ")), None)
    if unavailable:
        return {"usable": False, "reason": unavailable}
    tail = (done.stderr.strip().splitlines() or ["no output"])[-1][:200]
    return {"usable": False, "reason": f"the GPU test process failed (exit code {done.returncode}: {tail})"}


@functools.lru_cache(maxsize=1)
def gpu_probe() -> dict[str, typing.Any]:
    """{"usable": bool, "reason": why not (None if usable), "cached": from the cache file}.
    Only meaningful where LiteRT has a GPU accelerator."""
    if os.environ.get("OPENNVE_GPU_PROBE", "1").strip().lower() in ("0", "false", "no", "off"):
        return {"usable": True, "reason": None, "cached": False, "skipped": True}
    key = _key()
    path = _cache_file()
    try:
        cache = json.loads(path.read_text())
    except (OSError, ValueError):
        cache = {}
    if isinstance(cache, dict) and isinstance(cache.get(key), dict):
        return {**cache[key], "cached": True}
    result = _run_probe()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        cache = cache if isinstance(cache, dict) else {}
        cache[key] = result
        path.write_text(json.dumps(cache, indent=1))
    except OSError:
        pass
    return {**result, "cached": False}
