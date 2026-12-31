"""Training a network (for instance a Small_UNet) for an agent from labeled recordings and / or a
larger network (opennve train, opennve.train_network).

The training inputs are tiles of time windows at random places of HDF5 recordings, prepared like
the agent prepares them (its frame configuration, channels, padding): a 300 GB file needs only the
windows that are used. Per tile the pixels with events of the target labels are noted (for
instance label 1 = insect in a foreground segmentation set). What the network learns:

- target "labels": pixels with target-label events are the agent's target class (for instance 2),
  all others class 0.
- target "teacher": the outputs of a larger network (the teacher, for instance the original .keras
  of the agent): distillation, the labels are not needed.
- target "both" (default with a teacher): the labels decide the target class (where they say
  insect it is one, where they do not it is not, whatever the teacher says), the teacher decides
  the other classes (for instance noise, which the labels of a foreground set do not have).

target_share of the training tiles (default 0.3) contain target-label events; of the others,
hard_negatives (default 0.5) are the tiles with the most events of their window (busy tiles
without an object: where false alarms come from), the rest are chosen at random. Pixels of the
target class count target_weight times in the loss (default 1: honest probabilities, no bias
towards the target class). tile_weight adds a loss per tile: the highest target-class
probability of a tile against whether it contains the object, so that single false pixels in an
empty tile cost as much as a missed object. After every epoch the network is
checked on held-out tiles (IoU of the target class with the labels, and with the teacher); the
best epoch is kept. The result: <output>.keras, <output>.tflite (float32), <output>_float16.tflite
and <output>_int8.tflite (int8 weights and activations, float inputs and outputs), with a report.
"""

from __future__ import annotations

import datetime
import os
import pathlib
import time
import typing

import numpy as np

PathLike = typing.Union[str, os.PathLike]
Say = typing.Callable[[str], None]

TARGETS = ("both", "labels", "teacher")
PER_WINDOW = 16  # at most this many target and other tiles of one window (variety)
STALE_WINDOWS = 2000  # stop looking for target tiles after this many windows without one


def _quiet(_: str) -> None:
    pass


# ------------------------------------------------------------------ training tiles from recordings


def _label_image(window, labels, height: int, width: int) -> np.ndarray:
    """Sensor image (height x width, bool) of the pixels with events of the target labels."""
    image = np.zeros((height, width), bool)
    events = window.polarity_events
    if events.dtype.names is None or "l" not in events.dtype.names:
        raise ValueError("the recording has no labels (column l): training from labels needs labeled recordings")
    marked = events[np.isin(events["l"], labels)]
    if len(marked):
        x = marked["x"].astype(np.int64)
        y = marked["y"].astype(np.int64)
        inside = (x < width) & (y < height)
        image[y[inside], x[inside]] = True
    return image


def collect_labeled_tiles(agent, recordings: typing.Sequence[PathLike], frame_config, count: int, *,
                          labels: typing.Sequence[int], target_share: float = 0.3, hard_negatives: float = 0.5,
                          window_ms: float = 40.0,
                          seed: int = 0, width: typing.Optional[int] = None, height: typing.Optional[int] = None,
                          say: Say = _quiet) -> tuple[np.ndarray, np.ndarray, dict]:
    """count prepared inputs (float16, n x H x W x C) and their target masks (bool, n x H x W):
    tiles of time windows at random places of HDF5 recordings; target_share of them contain events
    of the target labels; hard_negatives of the others are the busiest tiles (most events) without
    target labels of their window, the rest random. Returns (inputs, masks, stats)."""
    from ..agents.quantize import _is_hdf5, _pad_size
    from ..recordings.hdf5 import open_hdf5

    if not recordings or not all(_is_hdf5(path) for path in recordings):
        raise ValueError("training needs HDF5 recordings (.h5 / .hdf5) with labels")
    config = agent.config
    if config.input != "tiles":
        raise ValueError(f"agent {config.name}: training works on tiles (the agent's input is {config.input})")
    rng = np.random.default_rng(seed)
    wanted_targets = int(round(count * min(max(target_share, 0.0), 1.0)))
    wanted_others = count - wanted_targets
    inputs_t: list[np.ndarray] = []
    masks_t: list[np.ndarray] = []
    inputs_o: list[np.ndarray] = []
    masks_o: list[np.ndarray] = []
    stats = {"files": 0, "windows": 0, "tiles_seen": 0, "target_tiles": 0, "hard_negatives": 0}
    hard_share = min(max(float(hard_negatives), 0.0), 1.0)
    readers = []
    last = time.perf_counter()
    try:
        for path in recordings:
            reader = open_hdf5(path, window={"duration_ms": window_ms}, width=width, height=height,
                               estimate_size=True)
            readers.append(reader)
            stats["files"] += 1
            if not getattr(reader, "has_labels", True):
                raise ValueError(f"{os.path.basename(os.fspath(path))} has no labels (column l)")
            note = " (size estimated from samples)" if getattr(reader, "size_estimated", False) else ""
            say(f"  {os.path.basename(os.fspath(path))}: {reader.event_count:,} events, "
                f"{reader.width} x {reader.height}{note}")
        weights = np.array([reader.event_count for reader in readers], np.float64)
        if not weights.sum():
            raise ValueError("the recordings have no events")
        weights /= weights.sum()
        if not labels:
            wanted_others, wanted_targets = count, 0
        pad_to = None
        since_target = 0
        while len(inputs_t) < wanted_targets or len(inputs_o) < wanted_others:
            if len(inputs_o) >= wanted_others and since_target >= STALE_WINDOWS:
                break  # target labels are too rare: keep what was found
            reader = readers[int(rng.choice(len(readers), p=weights))]
            window = reader.window_at(int(rng.integers(0, reader.event_count)), window_ms)
            stats["windows"] += 1
            frame = window.frame(frame_config)
            tiles = list(frame.tiles or [])
            if not tiles:
                since_target += 1
                continue
            stats["tiles_seen"] += len(tiles)
            image = (_label_image(window, labels, window.height, window.width) if labels
                     else np.zeros((window.height, window.width), bool))
            masks = [image[tile.y:tile.y + tile.height, tile.x:tile.x + tile.width] for tile in tiles]
            found = np.array([mask.any() for mask in masks])
            hits, misses = np.flatnonzero(found), np.flatnonzero(~found)
            since_target = 0 if len(hits) else since_target + 1
            take_t = rng.permutation(hits)[:max(0, min(PER_WINDOW, wanted_targets - len(inputs_t)))]
            room = max(0, min(PER_WINDOW, wanted_others - len(inputs_o)))
            hard = []
            if room and len(misses) and hard_share:
                counts = np.array([tile.event_count if tile.event_count is not None else int(np.count_nonzero(tile.data))
                                   for tile in (tiles[index] for index in misses)])
                busiest = misses[np.argsort(-counts, kind="stable")]
                hard = list(busiest[:int(round(room * hard_share))])
            rest = rng.permutation([index for index in misses if index not in set(hard)])[:room - len(hard)]
            take_o = np.array(hard + list(rest), dtype=np.int64)
            stats["hard_negatives"] += len(hard)
            chosen = list(take_t) + list(take_o)
            if not chosen:
                continue
            images = [tiles[index].data for index in chosen]
            if pad_to is None:
                pad_to = _pad_size(config, frame_config, images)
            prepared = np.asarray(agent.prepare(images, pad_to), np.float32)
            size = prepared.shape[1:3]
            for position, index in enumerate(chosen):
                mask = masks[index]
                if mask.shape != size:
                    padded = np.zeros(size, bool)  # the agent pads at the bottom / right
                    padded[:min(size[0], mask.shape[0]), :min(size[1], mask.shape[1])] = mask[:size[0], :size[1]]
                    mask = padded
                target = position < len(take_t)
                (inputs_t if target else inputs_o).append(prepared[position].astype(np.float16))
                (masks_t if target else masks_o).append(mask)
            if time.perf_counter() - last >= 10:
                last = time.perf_counter()
                say(f"  {stats['windows']} windows: {len(inputs_t)} / {wanted_targets} tiles with target labels, "
                    f"{len(inputs_o)} / {wanted_others} others")
    finally:
        for reader in readers:
            reader.close()
    stats["target_tiles"] = len(inputs_t)
    if not inputs_t and labels and wanted_targets:
        raise ValueError(f"no tile with events labeled {', '.join(map(str, labels))} found "
                         f"in {stats['windows']} windows (wrong --labels?)")
    inputs = np.stack(inputs_t + inputs_o)
    masks = np.stack(masks_t + masks_o)
    order = rng.permutation(len(inputs))
    return inputs[order], masks[order], stats


# ------------------------------------------------------------------ teacher outputs


def _output_kind(outputs: np.ndarray) -> str:
    """What a network returns: "softmax" (probabilities summing to 1 per pixel), "sigmoid"
    (values in 0..1) or "logits"."""
    if outputs.size == 0:
        return "logits"
    low, high = float(outputs.min()), float(outputs.max())
    if low >= -1e-4 and high <= 1 + 1e-4:
        sums = outputs.sum(axis=-1)
        if outputs.shape[-1] > 1 and np.allclose(sums, 1.0, atol=1e-2):
            return "softmax"
        return "sigmoid"
    return "logits"


def _probabilities(outputs: np.ndarray, kind: str, activation: str) -> np.ndarray:
    """Per-pixel class probabilities of network outputs."""
    if kind in ("softmax", "sigmoid"):
        return outputs
    if activation == "sigmoid":
        return 1.0 / (1.0 + np.exp(-outputs))
    shifted = np.exp(outputs - outputs.max(axis=-1, keepdims=True))
    return shifted / shifted.sum(axis=-1, keepdims=True)


def teacher_probabilities(teacher, inputs: np.ndarray, kind: str, activation: str, batch_size: int = 64,
                          say: Say = _quiet) -> np.ndarray:
    """The teacher's class probabilities for all inputs (float16, n x H x W x classes)."""
    result = None
    last = time.perf_counter()
    for start in range(0, len(inputs), batch_size):
        batch = inputs[start:start + batch_size].astype(np.float32)
        probabilities = _probabilities(np.asarray(teacher(batch, training=False), np.float32), kind, activation)
        if result is None:
            result = np.zeros((len(inputs),) + probabilities.shape[1:], np.float16)
        result[start:start + len(batch)] = probabilities.astype(np.float16)
        if time.perf_counter() - last >= 10:
            last = time.perf_counter()
            say(f"  teacher: {start + len(batch)} / {len(inputs)} tiles")
    return result


def training_targets(masks: np.ndarray, teacher: typing.Optional[np.ndarray], classes: int, target_class: int,
                     target: str, mode: str) -> np.ndarray:
    """Per-pixel target probabilities (float16, n x H x W x classes) for the loss.

    labels: the target class where the mask is set, class 0 elsewhere (sigmoid: only the target
    channel set). teacher: the teacher's probabilities. both: the mask decides the target class,
    the teacher the others (its target-class share is given to the other classes where the mask
    is not set)."""
    one_hot = np.zeros(classes, np.float32)
    one_hot[target_class] = 1.0
    mask = masks[..., None].astype(np.float32)
    if target == "teacher":
        return teacher.astype(np.float16)
    if target == "labels" or teacher is None:
        if mode == "sigmoid":
            result = np.zeros(masks.shape + (classes,), np.float32)
            result[..., target_class] = masks
            return result.astype(np.float16)
        background = np.zeros(classes, np.float32)
        background[0] = 1.0
        return (mask * one_hot + (1 - mask) * background).astype(np.float16)
    probabilities = teacher.astype(np.float32)
    if mode == "sigmoid":
        probabilities[..., target_class] = masks
        return probabilities.astype(np.float16)
    others = probabilities * (1 - one_hot)
    total = others.sum(axis=-1, keepdims=True)
    background = np.zeros(classes, np.float32)
    background[0] = 1.0
    others = np.where(total > 1e-4, others / np.maximum(total, 1e-4), background)
    return (mask * one_hot + (1 - mask) * others).astype(np.float16)


# ------------------------------------------------------------------ the training


def _iou(predicted: np.ndarray, truth: np.ndarray) -> typing.Optional[float]:
    union = np.logical_or(predicted, truth).sum()
    return float(np.logical_and(predicted, truth).sum() / union) if union else None


def _target_pixels(probabilities: np.ndarray, target_class: int, mode: str, threshold: typing.Optional[float]):
    if mode == "sigmoid" or threshold is not None:
        return probabilities[..., target_class] >= (0.5 if threshold is None else threshold)
    return probabilities.argmax(axis=-1) == target_class


def _tile_scores(predicted: np.ndarray, truth: np.ndarray) -> dict:
    """Per tile: found (any target pixel predicted) against labeled (any target pixel)."""
    found = predicted.reshape(len(predicted), -1).any(axis=1)
    labeled = truth.reshape(len(truth), -1).any(axis=1)
    return {"tile_recall": round(float((found & labeled).sum() / max(labeled.sum(), 1)), 4),
            "tile_false_share": round(float((found & ~labeled).sum() / max((~labeled).sum(), 1)), 4),
            "tiles_marked": round(float(found.mean()), 4) if len(found) else 0.0}


def train_network(
    config,
    recordings: typing.Sequence[PathLike],
    frame_config,
    output: PathLike,
    *,
    teacher: typing.Optional[PathLike] = None,
    target: typing.Optional[str] = None,
    labels: typing.Sequence[int] = (2,),
    target_class: typing.Optional[int] = None,
    network: str = "Small_UNet",
    options: typing.Optional[dict] = None,
    tiles: int = 60_000,
    validation: float = 0.1,
    target_share: float = 0.3,
    hard_negatives: float = 0.5,
    tile_weight: float = 1.0,
    epochs: int = 10,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    target_weight: float = 1.0,
    window_ms: float = 40.0,
    width: typing.Optional[int] = None,
    height: typing.Optional[int] = None,
    int8: bool = True,
    seed: int = 0,
    say: Say = _quiet,
) -> dict[str, typing.Any]:
    """Trains a new network of a registered architecture (default Small_UNet) for the agent of
    config (its frame configuration, preprocessing, classes and target class) and writes
    <output>.keras, <output>.tflite, <output>_float16.tflite and <output>_int8.tflite. See the module
    documentation. Returns the report (history per epoch, the best epoch, sizes, multiply-adds of
    the new network and of the agent's model)."""
    from .._version import version_string
    from ..agents import Agent
    from ..agents.backends import _load_keras_model
    from .network import Network, NetworkParameters, _tensorflow
    from .small_unet import tflite_multiply_adds

    tf = _tensorflow()
    started = time.perf_counter()
    target = target or ("both" if teacher else "labels")
    if target not in TARGETS:
        raise ValueError(f"target must be one of {', '.join(TARGETS)}")
    if target in ("both", "teacher") and not teacher:
        raise ValueError(f'target "{target}" needs the teacher network (.keras / .h5)')
    if target in ("both", "labels") and not labels:
        raise ValueError("training from labels needs the target labels of the recordings")
    output = pathlib.Path(output)
    if output.suffix in (".keras", ".tflite", ".h5"):
        output = output.with_suffix("")
    output.parent.mkdir(parents=True, exist_ok=True)
    prediction = config.prediction
    activation = prediction.activation if prediction.activation in ("softmax", "sigmoid") else "softmax"
    if target_class is None:
        if not prediction.target_classes:
            raise ValueError(f"agent {config.name}: give the class of the labeled objects (--target-class) or "
                             "target_classes in the agent's prediction")
        target_class = int(list(prediction.target_classes)[0])

    agent = Agent(config.copy(device="cpu", fallback=True, delegate=None, batch_size=None))
    say(f"reading tiles from {len(recordings)} recording(s)")
    inputs, masks, stats = collect_labeled_tiles(
        agent, recordings, frame_config, tiles, labels=labels,
        target_share=target_share if labels else 0.0, hard_negatives=hard_negatives, window_ms=window_ms, seed=seed, width=width, height=height, say=say)
    say(f"  {len(inputs)} tiles ({stats['target_tiles']} with target labels, {stats['hard_negatives']} busy tiles "
        f"without) from {stats['windows']} windows")
    shape = tuple(int(size) for size in inputs.shape[1:])

    teacher_model = None
    teacher_kind = None
    teacher_probs = None
    agent_outputs = np.asarray(agent.predict_batch(inputs[:8].astype(np.float32))[0], np.float32)
    classes = int(agent_outputs.shape[-1])
    if teacher:
        say(f"teacher: {os.path.basename(os.fspath(teacher))}")
        teacher_model = _load_keras_model(os.fspath(teacher), config.safe_mode)
        sample = np.asarray(teacher_model(inputs[:8].astype(np.float32), training=False), np.float32)
        if sample.shape[1:] != agent_outputs.shape[1:]:
            raise ValueError(f"the teacher returns {sample.shape[1:]} per tile, the agent's model "
                             f"{agent_outputs.shape[1:]}: not the same network")
        teacher_kind = _output_kind(sample)
        teacher_probs = teacher_probabilities(teacher_model, inputs, teacher_kind, activation, batch_size, say)
    kind = teacher_kind or _output_kind(agent_outputs)
    mode = "sigmoid" if (kind == "sigmoid" or (kind == "logits" and activation == "sigmoid")) else "softmax"
    final_activation = {"softmax": "softmax", "sigmoid": "sigmoid"}.get(kind, "linear")
    targets = training_targets(masks, teacher_probs, classes, target_class, target, mode)

    # held-out tiles: the last validation share
    held = max(1, int(round(len(inputs) * validation)))
    train_x, val_x = inputs[:-held], inputs[-held:]
    train_y, val_y = targets[:-held], targets[-held:]
    train_m, val_m = masks[:-held], masks[-held:]
    val_teacher = teacher_probs[-held:] if teacher_probs is not None else None

    parameters = NetworkParameters(number_of_classes=classes, tile_height=shape[0], tile_width=shape[1],
                                   channels=shape[2])
    built_options = dict(options or {})
    built_options.setdefault("final_activation", final_activation)
    student = Network.build(network, parameters, **built_options)
    model = student.model
    say(f"{network} {', '.join(f'{k}={v}' for k, v in built_options.items())}: {model.count_params():,} weights; "
        f"{len(train_x)} training tiles, {held} held out; {epochs} epochs, batch {batch_size}")

    steps = max(1, len(train_x) // batch_size)
    schedule = tf.keras.optimizers.schedules.CosineDecay(learning_rate, decay_steps=steps * max(epochs, 1))
    optimizer = tf.keras.optimizers.Adam(schedule)
    weight_up = float(target_weight) - 1.0
    tile_term = float(tile_weight)
    eps = 1e-6

    def probs_of(outputs):
        if kind in ("softmax", "sigmoid"):
            return outputs
        return tf.sigmoid(outputs) if mode == "sigmoid" else tf.nn.softmax(outputs, axis=-1)

    @tf.function
    def step(x, y):
        with tf.GradientTape() as tape:
            p = tf.clip_by_value(probs_of(model(x, training=True)), eps, 1 - eps)
            if mode == "sigmoid":
                loss = -tf.reduce_mean(y * tf.math.log(p) + (1 - y) * tf.math.log(1 - p), axis=-1)
            else:
                loss = -tf.reduce_sum(y * tf.math.log(p), axis=-1)
            weights = 1.0 + weight_up * tf.cast(y[..., target_class] > 0.5, tf.float32)
            loss = tf.reduce_sum(loss * weights) / tf.reduce_sum(weights)
            if tile_term:
                # per tile: the highest target probability against "the tile contains the object"
                tile_true = tf.cast(tf.reduce_max(y[..., target_class], axis=[1, 2]) > 0.5, tf.float32)
                tile_p = tf.reduce_max(p[..., target_class], axis=[1, 2])
                tile_loss = -(tile_true * tf.math.log(tile_p) + (1 - tile_true) * tf.math.log(1 - tile_p))
                loss = loss + tile_term * tf.reduce_mean(tile_loss)
        gradients = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))
        return loss

    def evaluate() -> dict:
        predicted = []
        for start in range(0, len(val_x), batch_size):
            out = np.asarray(model(val_x[start:start + batch_size].astype(np.float32), training=False), np.float32)
            predicted.append(_target_pixels(_probabilities(out, kind, activation), target_class, mode,
                                            prediction.threshold))
        pixels = np.concatenate(predicted)
        result = {"iou_labels": _iou(pixels, val_m), **_tile_scores(pixels, val_m)}
        if val_teacher is not None:
            teacher_pixels = _target_pixels(val_teacher.astype(np.float32), target_class, mode, prediction.threshold)
            result["iou_teacher"] = _iou(pixels, teacher_pixels)
        return {key: (round(value, 4) if isinstance(value, float) else value) for key, value in result.items()}

    history = []
    reference = None
    if val_teacher is not None:
        teacher_pixels = _target_pixels(val_teacher.astype(np.float32), target_class, mode, prediction.threshold)
        reference = {"iou_labels": _iou(teacher_pixels, val_m), **_tile_scores(teacher_pixels, val_m)}
        reference = {key: (round(value, 4) if isinstance(value, float) else value) for key, value in reference.items()}
        say(f"teacher on the held-out tiles: IoU with the labels {reference['iou_labels']}, "
            f"labeled tiles found {reference['tile_recall'] * 100:.1f} %")
    key = "iou_teacher" if target == "teacher" else "iou_labels"
    best = None
    best_weights = None
    rng = np.random.default_rng(seed)
    for epoch in range(1, epochs + 1):
        began = time.perf_counter()
        order = rng.permutation(len(train_x))
        losses = []
        for index in range(steps):
            chosen = np.sort(order[index * batch_size:(index + 1) * batch_size])
            losses.append(float(step(tf.constant(train_x[chosen], tf.float32), tf.constant(train_y[chosen], tf.float32))))
        scores = evaluate()
        entry = {"epoch": epoch, "loss": round(float(np.mean(losses)), 5), **scores,
                 "seconds": round(time.perf_counter() - began, 1)}
        history.append(entry)
        teacher_text = f", IoU with the teacher {scores['iou_teacher']}" if "iou_teacher" in scores else ""
        say(f"epoch {epoch}/{epochs}: loss {entry['loss']}, IoU with the labels {scores['iou_labels']}{teacher_text}, "
            f"labeled tiles found {scores['tile_recall'] * 100:.1f} %, tiles without labels marked "
            f"{scores['tile_false_share'] * 100:.1f} % ({entry['seconds']} s)")
        value = scores.get(key) or 0.0
        if best is None or value > (best.get(key) or 0.0):
            best = entry
            best_weights = model.get_weights()
    if best_weights is not None:
        model.set_weights(best_weights)
    say(f"best epoch: {best['epoch']} ({key} {best.get(key)})")

    # the files (TensorFlow prints every captured variable while converting: kept quiet)
    say("writing the models")
    with _quiet_conversion():
        keras_path = output.with_suffix(".keras")
        student.save(keras_path)
        tflite_path = student.to_tflite(output.with_suffix(".tflite"))
        float16_path = student.to_tflite(output.with_name(output.name + "_float16.tflite"), quantization="float16")
        int8_path = None
        if int8:
            calibration = train_x[:min(len(train_x), 500)].astype(np.float32)

            def samples():
                for index in range(len(calibration)):
                    yield [calibration[index:index + 1]]

            int8_path = output.with_name(output.name + "_int8.tflite")
            converter = tf.lite.TFLiteConverter.from_keras_model(model)
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            converter.representative_dataset = samples
            converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
            int8_path.write_bytes(converter.convert())
    work = {"new": tflite_multiply_adds(tflite_path.read_bytes())}
    try:
        if config.model_path.suffix.lower() == ".tflite":
            work["agent"] = tflite_multiply_adds(config.model_path.read_bytes())
    except Exception:  # an unusual model: no comparison
        pass
    return {
        "date": datetime.datetime.now().isoformat(timespec="seconds"), "openNVE": version_string(),
        "agent": config.name, "network": network, "options": built_options, "weights": int(model.count_params()),
        "target": target, "labels": list(labels), "target_class": target_class, "classes": classes,
        "target_share": target_share, "hard_negatives": hard_negatives, "hard_negative_tiles": stats["hard_negatives"],
        "target_weight": target_weight, "tile_weight": tile_weight,
        "teacher": os.fspath(teacher) if teacher else None, "teacher_output": teacher_kind,
        "tiles": len(inputs), "target_tiles": stats["target_tiles"], "held_out": held, "windows": stats["windows"],
        "recordings": [os.fspath(path) for path in recordings], "teacher_scores": reference,
        "history": history, "best": best,
        "multiply_adds": work,
        "files": {"keras": str(keras_path), "tflite": str(tflite_path), "float16": str(float16_path),
                  "int8": str(int8_path) if int8_path else None},
        "sizes": {name: pathlib.Path(path).stat().st_size for name, path in
                  (("keras", keras_path), ("tflite", tflite_path), ("float16", float16_path),
                   ("int8", int8_path)) if path},
        "seconds": round(time.perf_counter() - started, 1),
    }


class _quiet_conversion:
    """Keeps TensorFlow's printing (Saved artifact ..., the list of captured tensors) and its
    deprecation warnings out of the output while models are converted."""

    def __enter__(self):
        import contextlib
        import io
        import logging
        import warnings

        self._stack = contextlib.ExitStack()
        self._stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        self._stack.enter_context(warnings.catch_warnings())
        warnings.simplefilter("ignore")
        logger = logging.getLogger("absl")
        level = logger.level
        logger.setLevel(logging.ERROR)
        self._stack.callback(logger.setLevel, level)
        return self

    def __exit__(self, *_):
        self._stack.close()
        return False


def train_report(report: dict[str, typing.Any]) -> str:
    """The report as text."""
    lines = [f"openNVE training, {report['date']}: {report['network']} for agent {report['agent']}"]
    options = ", ".join(f"{key}={value}" for key, value in report["options"].items())
    lines.append(f"  network     {report['network']} ({options}), {report['weights']:,} weights, "
                 f"{report['classes']} classes, target class {report['target_class']}")
    what = {"both": f"labels {', '.join(map(str, report['labels']))} + teacher", "labels":
            f"labels {', '.join(map(str, report['labels']))}", "teacher": "teacher (distillation)"}[report["target"]]
    lines.append(f"  learned     from {what}; {report['tiles']} tiles ({report['target_tiles']} with target labels, "
                 f"{report.get('hard_negative_tiles', 0)} busy tiles without, {report['held_out']} held out) "
                 f"from {report['windows']} windows")
    if "target_weight" in report:
        lines.append(f"  loss        target weight {report['target_weight']:g}, tile weight {report['tile_weight']:g}")
    work = report.get("multiply_adds") or {}
    if work.get("new"):
        text = f"  work        {work['new'] / 1e6:.0f} M multiply-adds per tile"
        if work.get("agent"):
            ratio = work["agent"] / max(work["new"], 1)
            text += (f"; the agent's model {work['agent'] / 1e6:.0f} M: " +
                     (f"{ratio:.1f} times less" if ratio >= 1 else f"{1 / ratio:.1f} times more"))
        lines.append(text)
        if work.get("agent") and work["agent"] / max(work["new"], 1) < 1.5:
            lines.append("  note        hardly less work than the agent's model: use fewer filters "
                         "(--set filters=8) or levels for a faster network")
    lines.append("")
    reference = report.get("teacher_scores")
    header = (f"  {'':<10} {'IoU labels':>10} {'IoU teacher':>11} {'tiles found':>11} {'false tiles':>11} "
              f"{'marked':>8}")
    lines.append(header)
    if reference:
        lines.append(f"  {'teacher':<10} {reference['iou_labels'] if reference['iou_labels'] is not None else '-':>10} "
                     f"{'':>11} {reference['tile_recall'] * 100:>10.1f}% {reference['tile_false_share'] * 100:>10.1f}% "
                     f"{reference.get('tiles_marked', 0) * 100:>7.1f}%")
    for entry in report["history"]:
        mark = " <- best" if entry["epoch"] == report["best"]["epoch"] else ""
        lines.append(f"  epoch {entry['epoch']:<4} {entry['iou_labels'] if entry['iou_labels'] is not None else '-':>10} "
                     f"{entry.get('iou_teacher', '-') if entry.get('iou_teacher') is not None else '-':>11} "
                     f"{entry['tile_recall'] * 100:>10.1f}% {entry['tile_false_share'] * 100:>10.1f}% "
                     f"{entry.get('tiles_marked', 0) * 100:>7.1f}%{mark}")
    lines.append("  (held-out tiles; tiles found: labeled tiles with a target pixel; false tiles: tiles without "
                 "labels with a target pixel;\n   marked: all held-out tiles with a target pixel; the held-out tiles have "
                 f"{report.get('target_share', 0.3) * 100:.0f} % with labels, so this is not the share on a recording: "
                 "opennve tile-thresholds gives that)")
    lines.append("")
    for name, path in report["files"].items():
        if path:
            lines.append(f"  {name:<8} {path} ({report['sizes'][name] / 1024:.0f} KB)")
    lines.append(f"\nTook {report['seconds']:.0f} s. Compare on the target computer: opennve benchmark (agent with the "
                 "new model), and check the detections with opennve evaluate on a labeled recording.")
    return "\n".join(lines)
