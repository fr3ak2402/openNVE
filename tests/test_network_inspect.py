"""inspect_network: the layers of a model, their connections, weights and biases."""

import json

import numpy as np
import pytest

import opennve
from opennve.cli import main
from test_agents import DATA, _has_tensorflow, _has_tflite

needs_tensorflow = pytest.mark.skipif(not _has_tensorflow(), reason="TensorFlow is not installed")
needs_tflite = pytest.mark.skipif(not _has_tflite(), reason="LiteRT is not installed")


def _connected(summary):
    ids = {layer["id"] for layer in summary["layers"]}
    return all(source in ids for layer in summary["layers"] for source in layer["inputs"])


@needs_tflite
def test_tflite(capsys):
    view = opennve.inspect_network(DATA / "agent_unet.tflite")
    summary = view.summary()
    assert summary["format"] == "tflite" and summary["graph"] and _connected(summary)
    assert summary["layers"][0]["category"] == "input" and summary["inputs"][0]["shape"] == [1, 16, 16, 2]
    conv = next(layer for layer in summary["layers"] if layer["type"] == "CONV_2D")
    assert conv["category"] == "conv" and [w["name"] for w in conv["weights"]] == ["filter", "bias"]
    assert not any(layer["type"] == "DELEGATE" for layer in summary["layers"])  # without XNNPACK
    filter_ = view.values(conv["id"], "filter")
    assert list(filter_.shape) == conv["weights"][0]["shape"] and filter_.dtype == np.float32
    stats = conv["weights"][0]["stats"]
    assert stats["min"] <= stats["mean"] <= stats["max"] and sum(stats["histogram"]["counts"]) == filter_.size
    json.dumps(summary)
    assert main(["network", str(DATA / "agent_unet.tflite")]) == 0
    assert "CONV_2D" in capsys.readouterr().out
    assert main(["network", str(DATA / "agent_unet.tflite"), "--layer", conv["id"], "--values", "bias"]) == 0
    assert "shape (" in capsys.readouterr().out


@needs_tensorflow
def test_keras_functional_and_weights_file(tmp_path):
    import keras

    inputs = keras.Input((16, 16, 2), name="tiles")
    a = keras.layers.Conv2D(4, 3, padding="same", name="conv_a")(inputs)
    b = keras.layers.BatchNormalization(name="norm")(a)
    c = keras.layers.Conv2D(4, 3, padding="same", activation="relu", name="conv_b")(b)
    merged = keras.layers.Concatenate(name="skip")([a, c])
    outputs = keras.layers.Conv2D(3, 1, name="classes")(merged)
    model = keras.Model(inputs, outputs, name="small")
    model.save(tmp_path / "small.keras")
    summary = opennve.inspect_network(tmp_path / "small.keras").summary()
    layers = {layer["id"]: layer for layer in summary["layers"]}
    assert summary["graph"] and _connected(summary) and summary["params"] == model.count_params()
    assert layers["skip"]["inputs"] == ["conv_a", "conv_b"] and layers["skip"]["category"] == "merge"
    assert layers["conv_a"]["config"]["filters"] == 4 and layers["conv_a"]["output_shape"] == [None, 16, 16, 4]
    assert [w["name"] for w in layers["norm"]["weights"]] == ["gamma", "beta", "moving_mean", "moving_variance"]
    np.testing.assert_array_equal(opennve.inspect_network(tmp_path / "small.keras").values("conv_b", "kernel"),
                                  model.get_layer("conv_b").get_weights()[0])
    # weights without a structure: the layers in order, no connections
    model.save_weights(tmp_path / "small.weights.h5")
    weights = opennve.inspect_network(tmp_path / "small.weights.h5").summary()
    assert weights["format"] == "weights" and not weights["graph"] and weights["params"] == model.count_params()
    assert {layer["category"] for layer in weights["layers"]} >= {"conv", "norm"}


@needs_tensorflow
def test_subclassed_unet_is_traced(tmp_path):
    network = opennve.Network.build("UNet", opennve.NetworkParameters(number_of_classes=3, tile_height=16, tile_width=16, channels=2),
                                    layer_depth=2, filters_orig=4)
    network.model.save(tmp_path / "unet.keras")
    summary = opennve.inspect_network(tmp_path / "unet.keras").summary()
    assert summary["graph"] and _connected(summary) and "traced" in summary["notes"][0]
    assert summary["params"] == network.model.count_params()
    kinds = [layer["type"] for layer in summary["layers"]]
    assert kinds[0] == "InputLayer" and kinds.count("Concatenate") == 2 and "Conv2DTranspose" in kinds
    # the skip connections: each concatenation gets the decoder and an encoder output
    for layer in summary["layers"]:
        if layer["type"] == "Concatenate":
            assert len(layer["inputs"]) == 2
    assert summary["layers"][-1]["output_shape"] == [None, 16, 16, 3]


def test_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        opennve.inspect_network(tmp_path / "missing.keras")
    (tmp_path / "x.txt").write_text("x")
    with pytest.raises(ValueError, match="not a model"):
        opennve.inspect_network(tmp_path / "x.txt")
    assert opennve.networks.inspect.category("Conv2DTranspose") == "conv"
    assert opennve.networks.inspect.category("MAX_POOL_2D") == "pool"
    assert opennve.networks.inspect.category("LeakyReLU") == "activation"
