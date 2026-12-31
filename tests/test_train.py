"""Small_UNet and opennve train: the architecture, the training targets, a whole training run."""

import contextlib
import io
import json
import shutil

import numpy as np
import pytest

from opennve.networks import train as training

DATA = __import__("pathlib").Path(__file__).parent / "data"


def test_training_targets():
    masks = np.zeros((1, 2, 2), bool)
    masks[0, 0, 0] = True  # labeled insect pixel
    teacher = np.array([[[[0.2, 0.3, 0.5], [0.1, 0.1, 0.8]], [[0.9, 0.1, 0.0], [0.0, 0.0, 1.0]]]], np.float32)
    both = training.training_targets(masks, teacher, 3, 2, "both", "softmax").astype(np.float32)
    assert np.allclose(both[0, 0, 0], [0, 0, 1])  # the label decides: insect
    assert np.allclose(both[0, 0, 1], [0.5, 0.5, 0], atol=1e-3)  # the teacher's insect share goes to the others
    assert np.allclose(both[0, 1, 0], [0.9, 0.1, 0], atol=1e-3)
    assert np.allclose(both[0, 1, 1], [1, 0, 0])  # the teacher was sure of an insect the labels do not have
    labels = training.training_targets(masks, None, 3, 2, "labels", "softmax").astype(np.float32)
    assert np.allclose(labels[0, 0, 0], [0, 0, 1]) and np.allclose(labels[0, 1, 1], [1, 0, 0])
    sigmoid = training.training_targets(masks, teacher, 3, 2, "both", "sigmoid").astype(np.float32)
    assert sigmoid[0, 0, 0, 2] == 1 and sigmoid[0, 0, 1, 2] == 0 and np.isclose(sigmoid[0, 0, 1, 0], 0.1, atol=1e-3)
    assert np.array_equal(training.training_targets(masks, teacher, 3, 2, "teacher", "softmax"),
                          teacher.astype(np.float16))


def test_hard_negatives_are_the_busiest_tiles(tmp_path):
    pytest.importorskip("h5py")
    pytest.importorskip("ai_edge_litert")
    import opennve
    from opennve.agents import Agent, AgentConfig
    from opennve.frames import FrameConfig

    from test_tile_filter import _labeled_recording

    path = _labeled_recording(tmp_path / "r.h5", 0, seconds=3)
    frame = FrameConfig.from_dict({"name": "t16", "mode": "binary", "tiles": {"size": 16, "min_events": 1}})
    agent = Agent(AgentConfig.from_dict({"name": "a", "model": str(DATA / "agent_unet.tflite"), "frame": "t16"}))

    def mean_events(hard):
        inputs, masks, stats = training.collect_labeled_tiles(agent, [path], frame, 400, labels=[2], target_share=0.0,
                                                              hard_negatives=hard, seed=1)
        assert not masks.any() and len(inputs) == 400
        return float(inputs.reshape(len(inputs), -1).astype(np.float32).sum(axis=1).mean()), stats

    busy, stats = mean_events(1.0)
    random, _ = mean_events(0.0)
    assert stats["hard_negatives"] == 400 and busy > random


def test_output_kind():
    assert training._output_kind(np.array([[0.2, 0.8], [0.5, 0.5]])) == "softmax"
    assert training._output_kind(np.array([[0.2, 0.9], [0.5, 0.1]])) == "sigmoid"
    assert training._output_kind(np.array([[-2.0, 3.0]])) == "logits"


def test_small_unet():
    pytest.importorskip("tensorflow")
    import opennve
    from opennve.networks.small_unet import tflite_multiply_adds

    assert "Small_UNet" in opennve.list_networks()
    with contextlib.redirect_stdout(io.StringIO()):
        network = opennve.Network.build("Small_UNet", {"number_of_classes": 3})
    assert network.model.output_shape == (None, 80, 80, 3)
    assert network.model.predict(np.zeros((2, 80, 80, 2), np.float32), verbose=0).shape == (2, 80, 80, 3)
    with pytest.raises(ValueError, match="divisible"):
        opennve.Network.build("Small_UNet", {"number_of_classes": 3, "tile_height": 20, "tile_width": 20})
    with pytest.raises(ValueError, match="unknown Small_UNet option"):
        opennve.Network.build("Small_UNet", {"number_of_classes": 3}, layers=3)
    pytest.importorskip("ai_edge_litert")
    path = __import__("pathlib").Path(__import__("tempfile").mkdtemp())
    with contextlib.redirect_stdout(io.StringIO()):
        small = opennve.Network.build("Small_UNet", {"number_of_classes": 3}, filters=8).to_tflite(path / "s.tflite")
        unet = opennve.Network.build("UNet", {"number_of_classes": 3}, filters_orig=32, layer_depth=4,
                                     kernel_size=4).to_tflite(path / "u.tflite")
    small_work, unet_work = tflite_multiply_adds(small.read_bytes()), tflite_multiply_adds(unet.read_bytes())
    assert 50e6 < small_work < 65e6 and unet_work > 20 * small_work  # 57 M and 1528 M


def test_small_unet_stem_stride():
    pytest.importorskip("tensorflow")
    import opennve

    with contextlib.redirect_stdout(io.StringIO()):
        network = opennve.Network.build("Small_UNet", {"number_of_classes": 3}, filters=8, stem_stride=2)
    assert network.model.output_shape == (None, 80, 80, 3)
    assert network.model.get_layer("stem_conv").output.shape[1:3] == (40, 40)
    assert network.model.predict(np.zeros((2, 80, 80, 2), np.float32), verbose=0).shape == (2, 80, 80, 3)
    with contextlib.redirect_stdout(io.StringIO()):
        refine = opennve.Network.build("Small_UNet", {"number_of_classes": 3}, filters=8, stem_stride=2,
                                       stem_head="refine", final_activation="softmax")
    assert refine.model.output_shape == (None, 80, 80, 3)
    assert np.allclose(refine.model.predict(np.zeros((1, 80, 80, 2), np.float32), verbose=0).sum(axis=-1), 1, atol=1e-4)
    with pytest.raises(ValueError, match="stem_stride"):
        opennve.Network.build("Small_UNet", {"number_of_classes": 3}, stem_stride=3)
    with pytest.raises(ValueError, match="stem_head"):
        opennve.Network.build("Small_UNet", {"number_of_classes": 3}, stem_stride=2, stem_head="nearest")
    with pytest.raises(ValueError, match="divisible"):  # 80 / (4 * 8) is not whole
        opennve.Network.build("Small_UNet", {"number_of_classes": 3}, stem_stride=4)
    pytest.importorskip("ai_edge_litert")
    from opennve.networks.small_unet import tflite_multiply_adds

    path = __import__("pathlib").Path(__import__("tempfile").mkdtemp())
    with contextlib.redirect_stdout(io.StringIO()):
        full = opennve.Network.build("Small_UNet", {"number_of_classes": 3}, filters=8).to_tflite(path / "f.tflite")
        half = network.to_tflite(path / "h.tflite")
    full_work, half_work = tflite_multiply_adds(full.read_bytes()), tflite_multiply_adds(half.read_bytes())
    assert half_work * 3 < full_work  # about a quarter


def test_train_from_labels_and_teacher(tmp_path):
    pytest.importorskip("tensorflow")
    pytest.importorskip("h5py")
    pytest.importorskip("ai_edge_litert")
    import opennve
    from opennve.cli import main

    from test_tile_filter import _labeled_recording

    for name in ("config", "models", "data"):
        (tmp_path / name).mkdir()
    for seed in range(2):
        _labeled_recording(tmp_path / "data" / f"r{seed}.h5", seed, seconds=4)
    shutil.copy(DATA / "agent_unet.tflite", tmp_path / "models" / "agent.tflite")
    (tmp_path / "config" / "frames.json").write_text(json.dumps(
        {"frames": [{"name": "t16", "mode": "binary", "tiles": {"size": 16, "min_events": 1}}]}))
    (tmp_path / "config" / "agents.json").write_text(json.dumps({"agents": [{
        "name": "unet", "model": "../models/agent.tflite", "frame": "t16",
        "prediction": {"task": "segmentation", "activation": "softmax", "target_classes": [2]}}]}))
    with contextlib.redirect_stdout(io.StringIO()):
        opennve.Network.build("UNet", {"number_of_classes": 3, "tile_height": 16, "tile_width": 16}, layer_depth=2,
                              final_activation="softmax").save(tmp_path / "models" / "teacher.keras")
    lines = []
    from opennve.agents import load_agent_config
    from opennve.frames import load_frame_config

    config = load_agent_config(tmp_path / "config" / "agents.json", "unet")
    report = opennve.train_network(
        config, sorted((tmp_path / "data").glob("*.h5")), load_frame_config(tmp_path / "config" / "frames.json", "t16"),
        tmp_path / "models" / "small", teacher=tmp_path / "models" / "teacher.keras", labels=[2], tiles=600,
        epochs=2, options={"filters": 8, "depth": 2}, say=lines.append)
    assert report["target"] == "both" and report["target_class"] == 2 and report["classes"] == 3
    assert report["target_tiles"] == 180 and len(report["history"]) == 2 and report["best"]["epoch"] in (1, 2)
    assert report["hard_negative_tiles"] > 100 and report["target_weight"] == 1.0 and report["tile_weight"] == 1.0
    assert "tiles_marked" in report["history"][0]
    assert report["teacher_output"] == "softmax" and report["options"]["final_activation"] == "softmax"
    for name in ("keras", "tflite", "float16", "int8"):
        assert __import__("pathlib").Path(report["files"][name]).exists()
    assert "IoU labels" in opennve.train_report(report)
    # the new model works as the agent's model
    data = json.loads((tmp_path / "config" / "agents.json").read_text())
    data["agents"][0]["model"] = "../models/small_int8.tflite"
    (tmp_path / "config" / "agents.json").write_text(json.dumps(data))
    agent = opennve.Agent(load_agent_config(tmp_path / "config" / "agents.json", "unet"))
    assert np.asarray(agent.predict_batch(np.zeros((4, 16, 16, 2), np.float32))[0]).shape == (4, 16, 16, 3)
    # a Small_MNet trains the same way
    mnet = opennve.train_network(
        config, sorted((tmp_path / "data").glob("*.h5")), load_frame_config(tmp_path / "config" / "frames.json", "t16"),
        tmp_path / "models" / "mnet", teacher=tmp_path / "models" / "teacher.keras", labels=[2], tiles=300,
        epochs=1, network="Small_MNet", options={"filters": 8, "depth": 2}, int8=True)
    assert mnet["network"] == "Small_MNet" and __import__("pathlib").Path(mnet["files"]["int8"]).exists()
    hnet = opennve.train_network(
        config, sorted((tmp_path / "data").glob("*.h5")), load_frame_config(tmp_path / "config" / "frames.json", "t16"),
        tmp_path / "models" / "hnet", teacher=tmp_path / "models" / "teacher.keras", labels=[2], tiles=300,
        epochs=1, network="Small_HNet", options={"filters": 8, "deep_filters": 8, "depth": 2}, int8=True)
    assert hnet["network"] == "Small_HNet" and __import__("pathlib").Path(hnet["files"]["int8"]).exists()
    # command line: labels are needed without --target teacher
    assert main(["train", str(tmp_path / "config" / "agents.json"), "--frames", str(tmp_path / "config" / "frames.json"),
                 "--data", str(tmp_path / "data" / "r0.h5")]) == 2


def test_small_mnet():
    pytest.importorskip("tensorflow")
    import opennve

    assert "Small_MNet" in opennve.list_networks()
    with contextlib.redirect_stdout(io.StringIO()):
        network = opennve.Network.build("Small_MNet", {"number_of_classes": 3})
        transpose = opennve.Network.build("Small_MNet", {"number_of_classes": 3}, filters=8, upsample="transpose", blocks=1)
    assert network.model.output_shape == (None, 80, 80, 3) and transpose.model.output_shape == (None, 80, 80, 3)
    kinds = {type(layer).__name__ for layer in network.model.layers}
    assert {"DepthwiseConv2D", "UpSampling2D"} <= kinds and "Conv2DTranspose" not in kinds
    assert "Conv2DTranspose" in {type(layer).__name__ for layer in transpose.model.layers}
    with pytest.raises(ValueError, match="upsample"):
        opennve.Network.build("Small_MNet", {"number_of_classes": 3}, upsample="nearest")
    with pytest.raises(ValueError, match="divisible"):
        opennve.Network.build("Small_MNet", {"number_of_classes": 3, "tile_height": 20, "tile_width": 20})
    pytest.importorskip("ai_edge_litert")
    from opennve.networks.small_unet import tflite_multiply_adds

    path = __import__("pathlib").Path(__import__("tempfile").mkdtemp())
    with contextlib.redirect_stdout(io.StringIO()):
        small = opennve.Network.build("Small_MNet", {"number_of_classes": 3}, filters=8).to_tflite(path / "m.tflite")
        unet = opennve.Network.build("Small_UNet", {"number_of_classes": 3}, filters=8).to_tflite(path / "u.tflite")
    assert tflite_multiply_adds(small.read_bytes()) < tflite_multiply_adds(unet.read_bytes()) / 3


def test_small_hnet():
    pytest.importorskip("tensorflow")
    import opennve

    assert "Small_HNet" in opennve.list_networks()
    with contextlib.redirect_stdout(io.StringIO()):
        network = opennve.Network.build("Small_HNet", {"number_of_classes": 3})
    model = network.model
    assert model.output_shape == (None, 80, 80, 3)
    assert model.predict(np.zeros((2, 80, 80, 2), np.float32), verbose=0).shape == (2, 80, 80, 3)
    # full convolutions at full resolution, separable ones deeper, four levels
    assert type(model.get_layer("enc0_conv1")).__name__ == "Conv2D" and model.get_layer("enc0_conv1").filters == 16
    assert type(model.get_layer("enc1_1_dw")).__name__ == "DepthwiseConv2D"
    assert model.get_layer("bottleneck_1_pw").output.shape[1:] == (5, 5, 256)
    assert "Conv2DTranspose" not in {type(layer).__name__ for layer in model.layers}
    with pytest.raises(ValueError, match="divisible"):
        opennve.Network.build("Small_HNet", {"number_of_classes": 3}, depth=5)
    with pytest.raises(ValueError, match="unknown Small_HNet option"):
        opennve.Network.build("Small_HNet", {"number_of_classes": 3}, upsample="transpose")
    with pytest.raises(ValueError, match="top_blocks"):
        opennve.Network.build("Small_HNet", {"number_of_classes": 3}, top_blocks=0)
