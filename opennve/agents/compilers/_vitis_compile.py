"""Quantizes and compiles a model for the DPU of AMD Kria boards (.xmodel) with Vitis AI 3.5.

Run by openNVE (opennve compile, opennve.compile_agent) with the Python of the Vitis AI TensorFlow 2
environment (conda env vitis-ai-tensorflow2, TensorFlow 2.12, Python 3.8), not the Python of
openNVE:

    <compiler python> _vitis_compile.py job.json

job.json: {"graph": graph.json, "weights": weights.npz (the float network, see _graph.py),
"name": network name, "arch": arch.json of the DPU, "calibration": .npy (N x H x W x C, float32),
"validation": .npy or null, "output": .xmodel, "result": result .json, "workdir": folder for
the quantized model and the compiler output}

Steps: rebuild the network with tf.keras (_graph.build_model), quantize it with the Vitis AI
quantizer (calibration inputs), run the validation inputs on the float and the quantized network,
compile with vai_c_tensorflow2, count the DPU subgraphs of the .xmodel (xir). Progress goes to
stdout, one line each. Does not import openNVE. Python 3.8 or newer.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time


def say(message):
    print(message, flush=True)


def _compiler(name):
    local = os.path.join(os.path.dirname(sys.executable), name)
    return local if os.path.exists(local) else shutil.which(name)


def _subgraphs(path):
    """(DPU subgraphs, CPU subgraphs) of the .xmodel, or None without xir."""
    try:
        import xir
    except ImportError:
        return None
    graph = xir.Graph.deserialize(path)
    children = graph.get_root_subgraph().toposort_child_subgraph()
    devices = [child.get_attr("device").upper() if child.has_attr("device") else "" for child in children]
    return devices.count("DPU"), devices.count("CPU")


def main(argv):
    if len(argv) != 2:
        say("usage: _vitis_compile.py job.json")
        return 2
    with open(argv[1]) as file:
        job = json.load(file)
    import numpy as np

    try:
        import tensorflow as tf
        from tensorflow_model_optimization.quantization.keras import vitis_quantize
    except ImportError as error:
        say("error: the Vitis AI quantizer (tensorflow_model_optimization with vitis_quantize) is not installed in "
            "this Python: " + str(error))
        return 3
    compiler = _compiler("vai_c_tensorflow2")
    if compiler is None:
        say("error: vai_c_tensorflow2 (Vitis AI compiler) not found next to this Python or on PATH")
        return 3
    if not os.path.exists(job["arch"]):
        say("error: arch.json of the DPU not found: " + job["arch"])
        return 3
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from _graph import build_model

    started = time.time()
    result = {"compiler": "Vitis AI", "version": getattr(vitis_quantize, "__version__", None) or tf.__version__,
              "notes": []}
    say("Vitis AI quantizer (TensorFlow %s), DPU %s" % (tf.__version__, job["arch"]))
    with open(job["graph"]) as file:
        graph = json.load(file)
    weights = dict(np.load(job["weights"]))
    model = build_model(graph, weights, tf.keras)
    say("network rebuilt with tf.keras: %d layers" % len(model.layers))
    calibration = np.load(job["calibration"]).astype(np.float32)
    say("quantizing with %d calibration inputs" % len(calibration))
    quantizer = vitis_quantize.VitisQuantizer(model)
    quantized = quantizer.quantize_model(calib_dataset=calibration, calib_batch_size=min(32, len(calibration)))
    workdir = job["workdir"]
    os.makedirs(workdir, exist_ok=True)
    quantized_path = os.path.join(workdir, job["name"] + "_quantized.h5")
    quantized.save(quantized_path)
    if job.get("validation"):
        validation = np.load(job["validation"]).astype(np.float32)
        say("running %d other inputs on the float and the quantized network" % len(validation))
        reference = model.predict(validation, verbose=0)
        outputs = quantized.predict(validation, verbose=0)
        np.savez(job["result"] + ".npz", np.asarray(outputs, np.float32))
        np.savez(job["result"] + ".float.npz", np.asarray(reference, np.float32))
        result["outputs"] = job["result"] + ".npz"
        result["float_outputs"] = job["result"] + ".float.npz"
    say("compiling with vai_c_tensorflow2")
    out = os.path.join(workdir, "compiled")
    process = subprocess.run([compiler, "-m", quantized_path, "-a", job["arch"], "-o", out, "-n", job["name"]],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    for line in process.stdout.splitlines():
        if line.strip():
            say("  " + line.rstrip())
    xmodel = os.path.join(out, job["name"] + ".xmodel")
    if process.returncode != 0 or not os.path.exists(xmodel):
        say("error: vai_c_tensorflow2 failed (exit code %d)" % process.returncode)
        return 4
    shutil.copyfile(xmodel, job["output"])
    subgraphs = _subgraphs(job["output"])
    if subgraphs is not None:
        result["dpu_subgraphs"], result["cpu_subgraphs"] = subgraphs
    result["seconds"] = round(time.time() - started, 1)
    with open(job["result"], "w") as file:
        json.dump(result, file)
    say("written " + job["output"])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
