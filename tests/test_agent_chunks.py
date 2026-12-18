"""Batches in chunks: full chunks, the rest on the small model or padded, outputs in place."""

import pathlib

import numpy as np
import pytest

from opennve.agents.backends import plan_chunks, remainder_size, run_in_chunks

DATA = pathlib.Path(__file__).parent / "data"


def test_remainder_size():
    assert remainder_size(8) is None and remainder_size(1) is None
    assert remainder_size(16) == 4 and remainder_size(32) == 8 and remainder_size(128) == 32


@pytest.mark.parametrize("count, size, small, expected", [
    (261, 32, 8, [(i * 32, 32, False) for i in range(8)] + [(256, 5, True)]),
    (261, 128, 32, [(0, 128, False), (128, 128, False), (256, 5, True)]),
    (100, 128, 32, [(0, 100, False)]),  # 4 small chunks would compute as much as one chunk
    (90, 128, 32, [(0, 32, True), (32, 32, True), (64, 26, True)]),
    (64, 32, 8, [(0, 32, False), (32, 32, False)]),
    (5, 8, None, [(0, 5, False)]),
])
def test_plan_chunks(count, size, small, expected):
    plan = plan_chunks(count, size, small)
    assert plan == expected
    assert sum(inputs for _, inputs, _ in plan) == count


@pytest.mark.parametrize("count", [1, 7, 31, 32, 33, 100, 261])
def test_run_in_chunks(count):
    calls = []

    def model(size):
        def run(chunk):
            assert len(chunk) == size  # always the compiled size
            calls.append(size)
            return [chunk.sum(axis=(1, 2)) * 2, chunk[:, :1, :1, 0].copy()]
        return run

    batch = np.random.default_rng(count).random((count, 4, 4, 2)).astype(np.float32)
    pads = {}
    outputs = run_in_chunks(batch, 32, model(32), 8, model(8), pads)
    np.testing.assert_allclose(outputs[0], batch.sum(axis=(1, 2)) * 2, rtol=1e-6)
    np.testing.assert_array_equal(outputs[1], batch[:, :1, :1, 0])
    assert sum(calls) - count < 32  # less padding than one chunk
    # again with the reused padding buffers: the same results
    again = run_in_chunks(batch, 32, model(32), 8, model(8), pads)
    np.testing.assert_array_equal(again[0], outputs[0])


def _tflite():
    try:
        from opennve.agents.backends import _tflite_interpreter_class

        _tflite_interpreter_class()
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _tflite() or not (DATA / "agent_unet.tflite").exists(), reason="needs LiteRT and the test model")
def test_tflite_small_model_same_results():
    from opennve.agents.backends import TFLiteBackend

    path = DATA / "agent_unet.tflite"
    plain = TFLiteBackend(path, 1, static_batch=8)
    chunked = TFLiteBackend(path, 1, static_batch=16)
    if not chunked.static:
        pytest.skip("the model could not be made static")
    assert chunked._small is not None and chunked._small[0] == 4
    shape = (21,) + tuple(size for size in plain.input.shape[1:])
    batch = np.random.default_rng(0).random(shape).astype(np.float32)
    for expected, actual in zip(plain.predict(batch), chunked.predict(batch)):
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)


def _compiled_model():
    try:
        from opennve.agents._litert import _require_compiled_model

        _require_compiled_model()
        return (DATA / "agent_unet.tflite").exists()
    except Exception:
        return False


@pytest.mark.skipif(not _compiled_model(), reason="needs the LiteRT CompiledModel API and the test model")
def test_compiled_model_small_model_same_results():
    from opennve.agents._litert import CompiledModelBackend

    path = DATA / "agent_unet.tflite"
    plain = CompiledModelBackend(path, "cpu", 8, 1, remainder=False)
    chunked = CompiledModelBackend(path, "cpu", 32, 1)
    try:
        assert chunked._small is not None and chunked._small.batch_size == 8
        batch = np.random.default_rng(0).random((261,) + tuple(plain._shape[1:])).astype(np.float32)
        for expected, actual in zip(plain.predict(batch), chunked.predict(batch)):
            assert actual.shape[0] == 261
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
    finally:
        plain.close()
        chunked.close()
