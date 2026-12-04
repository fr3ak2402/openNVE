"""Compiles a float TensorFlow Lite model to a Hailo model (.hef) with the Hailo Dataflow Compiler.

Run by openNVE (opennve compile, opennve.compile_agent) with the Python of the Dataflow Compiler,
which is not the Python of openNVE (the compiler needs Python 3.8 - 3.12, openNVE 3.14):

    <compiler python> _hailo_compile.py job.json

job.json: {"model": float .tflite, "name": network name, "hw_arch": "hailo8l" | "hailo8" |
"hailo10h" | "hailo15h" | ..., "calibration": .npy (inputs, N x H x W x C, float32),
"validation": .npy or null, "output": .hef, "result": result .json, "optimization_level": null or
0..4, "compression_level": null or 0..5, "har": .har or null}

Steps: parse (translate_tf_model), optimize (quantization with the calibration inputs), run the
validation inputs on the quantized emulator, compile. Progress goes to stdout, one line each. Does
not import openNVE. Python 3.8 or newer.
"""

from __future__ import annotations

import json
import sys
import time


def say(message):
    print(message, flush=True)


def main(argv):
    if len(argv) != 2:
        say("usage: _hailo_compile.py job.json")
        return 2
    with open(argv[1]) as file:
        job = json.load(file)
    import numpy as np

    try:
        import hailo_sdk_client
        from hailo_sdk_client import ClientRunner
    except ImportError as error:
        say("error: the Hailo Dataflow Compiler (hailo_sdk_client) is not installed in this Python: " + str(error))
        return 3
    version = getattr(hailo_sdk_client, "__version__", None)
    result = {"compiler": "Hailo Dataflow Compiler", "version": version, "notes": []}
    started = time.time()
    say("Hailo Dataflow Compiler %s, target %s" % (version or "?", job["hw_arch"]))
    runner = ClientRunner(hw_arch=job["hw_arch"])
    say("parsing " + job["model"])
    runner.translate_tf_model(job["model"], job["name"])
    calibration = np.load(job["calibration"]).astype(np.float32)
    script = ["model_optimization_config(calibration, batch_size=%d, calibset_size=%d)"
              % (min(8, len(calibration)), len(calibration))]
    flavor = []
    if job.get("optimization_level") is not None:
        flavor.append("optimization_level=%d" % int(job["optimization_level"]))
    if job.get("compression_level") is not None:
        flavor.append("compression_level=%d" % int(job["compression_level"]))
    if flavor:
        script.append("model_optimization_flavor(%s)" % ", ".join(flavor))
    runner.load_model_script("\n".join(script) + "\n")
    say("optimizing (quantization with %d calibration inputs)" % len(calibration))
    runner.optimize(calibration)
    if job.get("validation"):
        validation = np.load(job["validation"]).astype(np.float32)
        say("running %d other inputs on the quantized emulator" % len(validation))
        from hailo_sdk_client import InferenceContext

        with runner.infer_context(InferenceContext.SDK_QUANTIZED) as context:
            outputs = runner.infer(context, validation)
        if not isinstance(outputs, (list, tuple)):
            outputs = [outputs]
        np.savez(job["result"] + ".npz", *[np.asarray(output, np.float32) for output in outputs])
        result["outputs"] = job["result"] + ".npz"
    if job.get("har"):
        runner.save_har(job["har"])
    say("compiling for " + job["hw_arch"])
    hef = runner.compile()
    with open(job["output"], "wb") as file:
        file.write(hef)
    result["seconds"] = round(time.time() - started, 1)
    with open(job["result"], "w") as file:
        json.dump(result, file)
    say("written " + job["output"])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
