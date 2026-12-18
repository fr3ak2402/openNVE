"""The Apple Neural Engine for agents: LiteRT 2.5 with Apple Core AI (macOS 27 on Apple silicon).

LiteRT reaches the Neural Engine through the Core AI dispatch library of the package
ai-edge-litert-sdk-apple-coreai (pip install "opennve[npu-apple]"). Core AI runs only models that
were compiled for it ahead of time: LiteRT has no compiler for it at load time, and a plain
.tflite would silently run on the CPU. So openNVE compiles every model (already made static for
its batch size) with LiteRT's Core AI compiler before it loads it, in float16 for the Neural
Engine, and keeps the result in ~/.cache/opennve/coreai (the compiler output depends only on the
model, the batch size, the precision and the versions, so the next load takes it from there).
Core AI itself specializes the compiled model for the chip on its first load and keeps that in
the same folder.

    status()                      -> {"available", "reason", ...}
    compile_for_neural_engine()   -> the compiled model (bytes), cached
    runtime_options()             -> the AppleCoreAiOptions for CompiledModel
"""

from __future__ import annotations

import hashlib
import os
import pathlib
import platform
import sys
import threading
import typing

SDK_MODULE = "ai_edge_litert_sdk_apple_coreai"
INSTALL = "opennve[npu-apple]"
NAME = "Apple Neural Engine (Core AI)"
MIN_MACOS = 27

_compile_lock = threading.Lock()


class CoreAiError(RuntimeError):
    """The Neural Engine cannot run a model (not available here, or Core AI cannot compile it)."""


def _system() -> tuple[str, str, str]:
    """(sys.platform, machine, macOS version or ""): one place to read the system, so that tests
    can simulate a Mac by replacing this function (never sys.platform itself: LiteRT chooses its
    libraries by sys.platform when it is imported)."""
    return sys.platform, platform.machine(), platform.mac_ver()[0] if sys.platform == "darwin" else ""


def macos_major() -> typing.Optional[int]:
    """The major macOS version (27), None elsewhere."""
    system, _, version = _system()
    if system != "darwin":
        return None
    try:
        return int(version.split(".")[0])
    except ValueError:
        return None


def is_apple_silicon() -> bool:
    system, machine, _ = _system()
    return system == "darwin" and machine == "arm64"


def _sdk_dispatch_dir() -> typing.Optional[pathlib.Path]:
    import importlib.util

    if importlib.util.find_spec(SDK_MODULE) is None:
        return None
    try:
        module = __import__(SDK_MODULE)
        folder = module.get_dispatch_lib_dir()
    except Exception:
        return None
    return pathlib.Path(folder) if folder is not None else None


def status() -> dict[str, typing.Any]:
    """Whether the Neural Engine can run agents here: {"available": bool, "reason": text or None
    (why not), "sdk_installed": bool, "macos": major version or None}."""
    from ._litert import litert_version

    macos = macos_major()
    result: dict[str, typing.Any] = {"available": False, "reason": None, "sdk_installed": False, "macos": macos}
    if not is_apple_silicon():
        result["reason"] = "the Apple Neural Engine needs a Mac with Apple silicon"
        return result
    version = litert_version()
    if version is None or version < (2, 5):
        result["reason"] = "the Apple Neural Engine needs LiteRT 2.5 or newer: pip install -U ai-edge-litert"
        return result
    result["sdk_installed"] = _sdk_dispatch_dir() is not None
    if not result["sdk_installed"]:
        result["reason"] = f"the Apple Neural Engine needs the Core AI runtime: pip install \"{INSTALL}\""
        return result
    if macos is None or macos < MIN_MACOS:
        result["reason"] = f"the Apple Neural Engine needs macOS {MIN_MACOS} or newer (Core AI), this is macOS {macos}"
        return result
    result["available"] = True
    return result


def cache_dir() -> pathlib.Path:
    """Folder for the compiled models (and Core AI's own cache below it)."""
    return pathlib.Path(os.environ.get("XDG_CACHE_HOME", pathlib.Path.home() / ".cache")) / "opennve" / "coreai"


def _versions() -> str:
    import importlib.metadata

    parts = []
    for package in ("ai-edge-litert", "ai-edge-litert-sdk-apple-coreai", "coreai-core"):
        try:
            parts.append(f"{package}={importlib.metadata.version(package)}")
        except importlib.metadata.PackageNotFoundError:
            parts.append(f"{package}=-")
    return ",".join(parts)


def check_compiled(data: bytes) -> None:
    """Raises CoreAiError unless every operator of the compiled model runs in Core AI: one or more
    DISPATCH_OP and nothing else but CAST (float16 outputs to float32 on the CPU, because the
    Neural Engine cannot write float32)."""
    from ai_edge_litert import schema_py_generated as schema

    model = schema.Model.GetRootAsModel(data, 0)
    names = {value: key for key, value in vars(schema.BuiltinOperator).items() if not key.startswith("_")}
    dispatch = 0
    other: list[str] = []
    for index in range(model.SubgraphsLength()):
        subgraph = model.Subgraphs(index)
        for position in range(subgraph.OperatorsLength()):
            code = model.OperatorCodes(subgraph.Operators(position).OpcodeIndex())
            builtin = max(code.BuiltinCode(), code.DeprecatedBuiltinCode())
            if builtin == schema.BuiltinOperator.CUSTOM and code.CustomCode() == b"DISPATCH_OP":
                dispatch += 1
            elif builtin != schema.BuiltinOperator.CAST:
                other.append(names.get(builtin, str(builtin)) if builtin != schema.BuiltinOperator.CUSTOM
                             else (code.CustomCode() or b"CUSTOM").decode(errors="replace"))
    if not dispatch:
        raise CoreAiError("Core AI compiled no part of the model")
    if other:
        raise CoreAiError("Core AI cannot run these operators, they would run on the CPU: "
                          + ", ".join(sorted(set(other))))


def compile_for_neural_engine(data: bytes, precision: str = "fp16", allow_cpu: bool = False) -> bytes:
    """The model (a static .tflite, see static_model) compiled for Core AI, from the cache if it
    was compiled before. precision: "fp16" (the Neural Engine computes in float16) or "fp32"
    (keeps float32; Core AI then prefers the GPU). allow_cpu: accept models with operators that
    Core AI cannot run (they run on the CPU in between, device "npu+cpu"). Raises CoreAiError."""
    key = hashlib.sha256(data + f"|{precision}|{_versions()}".encode()).hexdigest()[:32]
    path = cache_dir() / f"{key}.tflite"
    with _compile_lock:  # several agent threads load the same model at the same time
        if path.exists():
            compiled = path.read_bytes()
        else:
            compiled = _compile(data, precision)
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(f".{os.getpid()}.tmp")
            temporary.write_bytes(compiled)
            os.replace(temporary, path)
    if not allow_cpu:
        check_compiled(compiled)
    return compiled


def _compile(data: bytes, precision: str) -> bytes:
    try:
        from ai_edge_litert.aot import aot_compile
        from ai_edge_litert.aot.core import aot_types
        from ai_edge_litert.aot.vendors.apple_coreai import apple_coreai_backend  # noqa: F401 (registers it)
        from ai_edge_litert.aot.vendors.apple_coreai import target
        from ai_edge_litert.aot.vendors.apple_coreai.core import options
    except ImportError as error:
        raise CoreAiError(f"the Core AI compiler of LiteRT is missing ({error}): pip install \"{INSTALL}\"") from error
    compiler_options = options.CompilerOptions(
        precision=options.Precision.FP16 if precision == "fp16" else options.Precision.PRESERVE,
        compute_unit=options.ComputeUnit.NEURAL_ENGINE,
    )
    from ._litert import _QuietStderr

    try:
        with _QuietStderr():
            result = aot_compile.aot_compile(
                aot_types.Model.create_from_bytes(data),
                target=target.Target(target.SocModel.APPLE_SILICON),  # portable: Core AI specializes it on first load
                keep_going=False,
                apple_coreai_options=compiler_options,
            )
    except Exception as error:  # the compiler raises ValueError, TypeError, ... for unsupported models
        raise CoreAiError(f"Core AI cannot compile the model: {str(error).strip().splitlines()[-1] if str(error).strip() else error}") from error
    if result.failed_backends or not result.models_with_backend:
        reason = "; ".join(str(item) for item in result.failed_backends) or "no result"
        raise CoreAiError(f"Core AI cannot compile the model: {reason}")
    return bytes(result.models_with_backend[0][1].model_bytes)


def runtime_options():
    """Options of a CompiledModel on the Neural Engine: prefer the Neural Engine, keep Core AI's
    specialized model in the cache folder (loading again is then fast)."""
    from ai_edge_litert.options import AppleCoreAiComputeUnit, AppleCoreAiOptions

    folder = cache_dir() / "runtime"
    folder.mkdir(parents=True, exist_ok=True)
    return AppleCoreAiOptions(compute_unit=AppleCoreAiComputeUnit.NEURAL_ENGINE, model_cache_directory=str(folder),
                              keep_model_cache=True)
