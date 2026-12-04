"""Scripts that openNVE runs with the Python of a vendor compiler (see opennve.agents.compile).

_graph.py            rebuilds a network from openNVE's graph description with tf.keras / keras
_hailo_compile.py    Hailo Dataflow Compiler: float .tflite -> .hef
_vitis_compile.py    Vitis AI 3.5: graph -> quantized tf.keras model -> .xmodel (vai_c_tensorflow2)

They do not import openNVE and run with Python 3.8 or newer.
"""
