"""Usage of CPU, GPU and RAM while something runs (for the benchmarks).

    with opennve.UsageMonitor() as monitor:
        ...                                  # the work to measure
    monitor.summary()   # {"cpu_process": {"mean", "max"}, "cpu_system", "ram_process_mb", "ram_system", "gpu", ...}

A thread samples every interval_s:

- cpu_process: CPU time of this process (all its threads) as a share of all cores of the
  computer, in percent; cores_process: the same in cores (2.5 = two and a half cores busy)
- cpu_system: the whole computer (other programs included), in percent
- ram_process_mb: memory of this process (resident set); ram_system: memory in use of the whole
  computer, in percent (ram_system_mb in MB)
- gpu: utilization of the GPU in percent, gpu_memory_mb: its memory in use, where the system tells
  it without administrator rights: Apple silicon (IOAccelerator "Device Utilization %"), NVIDIA
  (nvidia-smi / NVML), AMD on Linux (gpu_busy_percent); else None ("gpu_source" says which)

The CPU and memory of the whole computer come from psutil (a dependency of openNVE). Without it
(an environment that was not updated) the process CPU comes from os.times(), the process memory
from /proc (Linux) or the peak of getrusage (macOS: "ram_process_mb" is then the peak so far), the
memory of the computer from /proc/meminfo (Linux); "psutil" in the summary says which.
"""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import threading
import time
import typing

try:
    import psutil
except ImportError:  # pragma: no cover - psutil is a dependency
    psutil = None


# ------------------------------------------------------------------ memory without psutil


def _process_memory_mb() -> typing.Optional[float]:
    """Resident memory of this process in MB without psutil (Linux: current, else the peak)."""
    try:
        with open("/proc/self/statm") as file:
            return int(file.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20
    except (OSError, ValueError, IndexError, AttributeError):
        pass
    try:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak / 2**20 if platform.system() == "Darwin" else peak / 2**10  # bytes on macOS, KB elsewhere
    except (ImportError, OSError, ValueError):
        return None


def _system_memory() -> typing.Optional[tuple[float, float, float]]:
    """(percent in use, MB in use, MB total) of the computer without psutil (Linux only)."""
    try:
        values = {}
        with open("/proc/meminfo") as file:
            for line in file:
                name, _, rest = line.partition(":")
                values[name] = int(rest.split()[0]) / 1024  # kB -> MB
        total, available = values["MemTotal"], values["MemAvailable"]
        return (total - available) / total * 100, total - available, total
    except (OSError, KeyError, ValueError, IndexError, ZeroDivisionError):
        return None


# ------------------------------------------------------------------ GPU


class _GpuReader:
    """Reads the GPU utilization (percent) and memory in use (MB) of the first GPU, if possible."""

    def __init__(self):
        self.source: typing.Optional[str] = None
        self._read: typing.Optional[typing.Callable[[], tuple[typing.Optional[float], typing.Optional[float]]]] = None
        for name, probe in (("apple", self._apple_iokit), ("apple-ioreg", self._apple), ("nvml", self._nvml),
                            ("nvidia-smi", self._nvidia_smi), ("amd", self._amd)):
            try:
                reader = probe()
            except Exception:  # noqa: BLE001 - not this kind of GPU
                reader = None
            if reader is not None:
                try:
                    value = reader()
                except Exception:  # noqa: BLE001
                    value = (None, None)
                if value[0] is not None:
                    self.source, self._read = name, reader
                    break

    def read(self) -> tuple[typing.Optional[float], typing.Optional[float]]:
        if self._read is None:
            return None, None
        try:
            return self._read()
        except Exception:  # noqa: BLE001 - a failed sample
            return None, None

    @staticmethod
    def _apple_iokit():
        """The IOAccelerator statistics straight from IOKit (ctypes): microseconds per sample,
        no process started (ioreg takes tens of milliseconds and a fork of this process)."""
        if platform.system() != "Darwin":
            return None
        import ctypes

        iokit = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/IOKit.framework/IOKit")
        cf = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
        void_p, uint32 = ctypes.c_void_p, ctypes.c_uint32
        iokit.IOServiceMatching.restype = void_p
        iokit.IOServiceMatching.argtypes = [ctypes.c_char_p]
        iokit.IOServiceGetMatchingServices.restype = ctypes.c_int
        iokit.IOServiceGetMatchingServices.argtypes = [uint32, void_p, ctypes.POINTER(uint32)]
        iokit.IOIteratorNext.restype = uint32
        iokit.IOIteratorNext.argtypes = [uint32]
        iokit.IOObjectRelease.argtypes = [uint32]
        iokit.IORegistryEntryCreateCFProperty.restype = void_p
        iokit.IORegistryEntryCreateCFProperty.argtypes = [uint32, void_p, void_p, uint32]
        cf.CFStringCreateWithCString.restype = void_p
        cf.CFStringCreateWithCString.argtypes = [void_p, ctypes.c_char_p, uint32]
        cf.CFDictionaryGetValue.restype = void_p
        cf.CFDictionaryGetValue.argtypes = [void_p, void_p]
        cf.CFNumberGetValue.restype = ctypes.c_bool
        cf.CFNumberGetValue.argtypes = [void_p, ctypes.c_int, void_p]
        cf.CFRelease.argtypes = [void_p]
        utf8 = 0x08000100
        keys = {name: cf.CFStringCreateWithCString(None, name.encode(), utf8)
                for name in ("PerformanceStatistics", "Device Utilization %", "In use system memory")}
        iterator = uint32()
        if iokit.IOServiceGetMatchingServices(0, iokit.IOServiceMatching(b"IOAccelerator"), ctypes.byref(iterator)) != 0:
            return None

        def number(dictionary, key):
            value = cf.CFDictionaryGetValue(dictionary, keys[key])
            if not value:
                return None
            result = ctypes.c_int64()
            return result.value if cf.CFNumberGetValue(value, 4, ctypes.byref(result)) else None  # kCFNumberSInt64Type

        def statistics(entry):
            properties = iokit.IORegistryEntryCreateCFProperty(entry, keys["PerformanceStatistics"], None, 0)
            if not properties:
                return None, None
            try:
                use, memory = number(properties, "Device Utilization %"), number(properties, "In use system memory")
            finally:
                cf.CFRelease(properties)
            return (float(use) if use is not None else None, memory / 2**20 if memory is not None else None)

        entry = None
        while True:  # the first accelerator with a utilization
            candidate = iokit.IOIteratorNext(iterator.value)
            if not candidate:
                break
            if entry is None and statistics(candidate)[0] is not None:
                entry = candidate
            else:
                iokit.IOObjectRelease(candidate)
        iokit.IOObjectRelease(iterator.value)
        if entry is None:
            return None
        return lambda: statistics(entry)

    @staticmethod
    def _apple():
        if platform.system() != "Darwin" or not shutil.which("ioreg"):
            return None
        pattern_use = re.compile(r'"Device Utilization %"\s*=\s*(\d+)')
        pattern_memory = re.compile(r'"In use system memory"\s*=\s*(\d+)')

        def read():
            text = subprocess.run(["ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"], capture_output=True,
                                  text=True, timeout=2).stdout
            use = pattern_use.search(text)
            memory = pattern_memory.search(text)
            return (float(use.group(1)) if use else None, int(memory.group(1)) / 2**20 if memory else None)

        return read

    @staticmethod
    def _nvml():
        import pynvml  # nvidia-ml-py

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)

        def read():
            use = pynvml.nvmlDeviceGetUtilizationRates(handle)
            memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
            return float(use.gpu), memory.used / 2**20

        return read

    @staticmethod
    def _nvidia_smi():
        command = shutil.which("nvidia-smi")
        if not command:
            return None

        def read():
            text = subprocess.run([command, "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                                  capture_output=True, text=True, timeout=2).stdout
            use, memory = (float(value) for value in text.splitlines()[0].split(",")[:2])
            return use, memory

        return read

    @staticmethod
    def _amd():
        import glob

        files = sorted(glob.glob("/sys/class/drm/card*/device/gpu_busy_percent"))
        if not files:
            return None
        busy = files[0]
        memory_file = busy.replace("gpu_busy_percent", "mem_info_vram_used")

        def read():
            with open(busy) as file:
                use = float(file.read().strip())
            memory = None
            if os.path.exists(memory_file):
                with open(memory_file) as file:
                    memory = int(file.read().strip()) / 2**20
            return use, memory

        return read


_gpu_reader: typing.Optional[_GpuReader] = None


def _gpu() -> _GpuReader:
    global _gpu_reader
    if _gpu_reader is None:
        _gpu_reader = _GpuReader()
    return _gpu_reader


# ------------------------------------------------------------------ monitor


def _stats(values: list) -> typing.Optional[dict[str, float]]:
    values = [value for value in values if value is not None]
    if not values:
        return None
    return {"mean": round(float(sum(values) / len(values)), 1), "max": round(float(max(values)), 1)}


class UsageMonitor:
    """Samples CPU, GPU and RAM usage in a thread while it is entered (see the module)."""

    def __init__(self, interval_s: float = 0.25, gpu: bool = True):
        self.interval_s = interval_s
        self.gpu = _gpu() if gpu else None
        self.cores = os.cpu_count() or 1
        self.samples: dict[str, list] = {name: [] for name in (
            "cpu_process", "cores_process", "cpu_system", "ram_process_mb", "ram_system", "ram_system_mb", "gpu", "gpu_memory_mb")}
        self.seconds = 0.0
        self._stop = threading.Event()
        self._thread: typing.Optional[threading.Thread] = None
        self._process = psutil.Process() if psutil is not None else None

    def _cpu_time(self) -> float:
        times = os.times()
        return times.user + times.system

    def __enter__(self) -> "UsageMonitor":
        self.start()
        return self

    def __exit__(self, *_) -> None:
        self.stop()

    def start(self) -> None:
        self._stop.clear()
        self._started = time.perf_counter()
        self._last = (self._started, self._cpu_time())
        if psutil is not None:
            psutil.cpu_percent(None)  # starts the interval of the next call
        self._thread = threading.Thread(target=self._run, name="opennve-usage", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._thread is None:
            return
        self._stop.set()
        self._thread.join()
        self._thread = None
        self._sample()  # the last part
        self.seconds = time.perf_counter() - self._started

    def _run(self) -> None:
        while not self._stop.wait(self.interval_s):
            self._sample()

    def _sample(self) -> None:
        now, cpu = time.perf_counter(), self._cpu_time()
        wall = now - self._last[0]
        if wall < 0.02:
            return
        busy = (cpu - self._last[1]) / wall  # cores
        self._last = (now, cpu)
        samples = self.samples
        samples["cores_process"].append(busy)
        samples["cpu_process"].append(min(100.0, busy / self.cores * 100))
        if psutil is not None:
            samples["cpu_system"].append(psutil.cpu_percent(None))
            memory = psutil.virtual_memory()
            samples["ram_system"].append(memory.percent)
            samples["ram_system_mb"].append((memory.total - memory.available) / 2**20)
            try:
                samples["ram_process_mb"].append(self._process.memory_info().rss / 2**20)
            except Exception:  # noqa: BLE001
                samples["ram_process_mb"].append(_process_memory_mb())
        else:
            samples["ram_process_mb"].append(_process_memory_mb())
            system = _system_memory()
            if system is not None:
                samples["ram_system"].append(system[0])
                samples["ram_system_mb"].append(system[1])
        if self.gpu is not None and self.gpu.source is not None:
            use, memory = self.gpu.read()
            samples["gpu"].append(use)
            samples["gpu_memory_mb"].append(memory)

    def summary(self) -> dict[str, typing.Any]:
        """Mean and maximum of each value ({"mean", "max"} or None), the GPU source, the number of
        cores and the measured seconds."""
        result: dict[str, typing.Any] = {name: _stats(values) for name, values in self.samples.items()}
        result["cores"] = self.cores
        result["gpu_source"] = self.gpu.source if self.gpu is not None else None
        if psutil is not None:
            result["ram_total_mb"] = round(psutil.virtual_memory().total / 2**20)
        else:
            system = _system_memory()
            result["ram_total_mb"] = round(system[2]) if system else None
        result["psutil"] = psutil is not None
        result["seconds"] = round(self.seconds, 2)
        result["samples"] = len(self.samples["cpu_process"])
        return result


def usage_text(usage: typing.Optional[dict]) -> str:
    """One line: CPU (process / system), GPU, RAM (process / system) as means."""
    if not usage:
        return "-"

    def mean(name, unit="%", digits=0):
        value = usage.get(name)
        return "-" if not value else f"{value['mean']:.{digits}f}{unit}"

    parts = [f"CPU {mean('cpu_process')} ({mean('cores_process', ' cores', 1)}), system {mean('cpu_system')}"]
    parts.append(f"GPU {mean('gpu')}" if usage.get("gpu") else "GPU -")
    ram = usage.get("ram_process_mb")
    parts.append(f"RAM {ram['mean']:.0f} MB" if ram else "RAM -")
    if usage.get("ram_system"):
        parts[-1] += f", system {mean('ram_system')}"
    return " · ".join(parts)


__all__ = ["UsageMonitor", "usage_text"]
