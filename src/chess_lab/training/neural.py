"""Training of the sparse network: initial weights and the Keras fit.

The first weight layer is the accumulator: the rows of the active features are summed, and the
sum is clipped to ``[0, 1]``. The output is a linear layer over the accumulators of both sides,
of which each position reads the unit of its piece count (one unit unless the model has output
buckets).
Keras (imported lazily by :func:`fit_stream`) trains the network and its weights are exported
to NumPy arrays, which are what the saved model stores.
"""

import json
import math
import time
import zipfile
from concurrent.futures import Executor
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from chess_engine import _core
from chess_lab.atomic import atomic_path
from chess_lab.models.definitions import Layer, NeuralEvalModel
from chess_lab.models.target import Representation

from .epochs import (
    EncodedFrame,
    FitConfig,
    encode_frame,
    encoded_frames,
    losses,
    run_epochs,
)

#: Standard deviation of the initial accumulator weights (He-normal is used for dense layers).
_ACCUMULATOR_STD = 0.05
#: Seed of the initial weights, so that an untrained model is reproducible.
_INIT_SEED = 0
#: Rows per call of the validation forward pass.
_PREDICT_BATCH = 4096

#: Piece rows of one block of the king of the view: the mover's pieces and then the rival's.
PIECE_INPUTS: int = _core.PIECE_INPUTS
#: Rows of a pawn kind for the mover's pawns and then for the rival's.
_PAWN_KIND_ROWS = 128


def new_model(model_class: type, rep: Optional[Representation] = None) -> NeuralEvalModel:
    """An untrained network: random He-normal weights, zero biases.

    :param model_class: A concrete :class:`NeuralEvalModel` subclass.
    :param rep: Representation of the target; defaults to :class:`Representation`.
    :return: The model, with ``rep`` saved as a dictionary.
    """
    rep = rep if rep is not None else Representation()
    return model_class(layers=_initial_layers(model_class.layer_shapes()), rep=rep.to_dict())


def _initial_layers(shapes: Sequence[Tuple[int, int]]) -> List[Layer]:
    """Random weights for the given layer shapes, zero biases.

    :param shapes: ``(fan_in, fan_out)`` of every weight layer, accumulator first.
    :return: One ``(weights, bias)`` pair per layer.
    """
    rng = np.random.default_rng(_INIT_SEED)
    layers: List[Layer] = []
    for position, (fan_in, fan_out) in enumerate(shapes):
        std = _ACCUMULATOR_STD if position == 0 else math.sqrt(2.0 / fan_in)
        layers.append((rng.normal(0.0, std, size=(fan_in, fan_out)), np.zeros(fan_out)))
    return layers


def warm_layers(source: NeuralEvalModel, model_class: type) -> List[Layer]:
    """The layers of a trained ``source`` as the initial weights of ``model_class``.

    :param source: The trained network to start from.
    :param model_class: A concrete :class:`NeuralEvalModel` subclass, the network to train.
    :return: Copies of the ``(weights, bias)`` pairs of ``source``.
    :raises ValueError: If ``source`` does not have the shapes of ``model_class``.
    """
    shapes = [weights.shape for weights, _ in source.layers]
    if shapes != model_class.layer_shapes():
        raise ValueError(
            f"cannot start {model_class.name} from a network of shapes {shapes}: "
            f"it has {model_class.layer_shapes()}"
        )
    return [(weights.copy(), bias.copy()) for weights, bias in source.layers]


def _padded(
    encoded: EncodedFrame, features: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The tensors of an encoded frame for the accumulator.

    Index ``0`` is padding, whose value is ``0``; a piece or pawn entry is worth 1 and the dense
    entries of each row, which come last, take the values of ``threats`` in order.

    :param encoded: ``(index, threats, targets[, rival_bucket])`` as made by :func:`encode_frame`.
    :param features: Name of the inputs of the frame, a key of ``_core.FEATURE_SETS``.
    :return: ``(index, value, rival_bucket, targets)`` with ``index`` and ``rival_bucket`` of dtype
        int32 and ``value`` of float32; ``index`` and ``value`` have the shape ``(rows,
        max_entries)``. A frame without ``rival_bucket`` gets zeros.
    """
    index, threats, targets, *rival_bucket = encoded
    family = _core.FEATURE_SETS[features]
    value = (index != 0).astype(np.float32)
    value[index > family["piece_inputs"] + family["pawn_inputs"]] = threats.ravel()
    rival = rival_bucket[0].astype(np.int32) if rival_bucket else np.zeros(len(index), np.int32)
    return index.astype(np.int32), value, rival, targets


def _import_keras() -> Any:
    """Import Keras lazily: only training needs it."""
    try:
        import keras
    except ImportError as error:  # pragma: no cover - depends on the environment
        raise ImportError("training needs the 'ml' extra: pip install -e '.[ml]'") from error
    return keras


def _training_keras(threads: int) -> Any:
    """Keras, with the training process limited to ``threads`` intra-op threads.

    The setting is global to TensorFlow and only takes effect before its runtime starts; the
    other cores feed the featurization pool.

    :param threads: Intra-op threads (see :attr:`FitConfig.threads`).
    :return: The ``keras`` module.
    """
    keras = _import_keras()
    import tensorflow as tf

    try:
        tf.config.threading.set_intra_op_parallelism_threads(threads)
    except RuntimeError:  # the TensorFlow runtime is already running: keep its setting
        effective = tf.config.threading.get_intra_op_parallelism_threads()
        if effective != threads:
            print(
                f"warning: threads={threads} could not be applied (TensorFlow is already "
                f"running); using {effective}"
            )
    return keras


def environment() -> Dict[str, Any]:
    """Versions and devices of this run, kept in the card: the weights depend on them.

    :return: ``python``, ``numpy``, ``tensorflow``, ``keras`` and the GPUs TensorFlow sees.
    """
    import platform
    import sys
    from importlib.metadata import version

    import tensorflow as tf

    gpus = [device.name for device in tf.config.list_physical_devices("GPU")]
    return {
        "python": platform.python_version(),
        "numpy": version("numpy"),
        "tensorflow": version("tensorflow"),
        "keras": version("keras"),
        "gpus": gpus,
        "platform": sys.platform,
    }


def _accumulator_class(keras: Any) -> type:
    """The accumulator layer class, defined once Keras is imported.

    :param keras: The ``keras`` module.
    :return: A Keras layer class; index ``0`` is padding and carries value ``0``.
    """

    class SparseAccumulator(keras.layers.Layer):
        """Value-weighted sum of the rows of a table, clipped to ``[0, 1]``."""

        def __init__(
            self,
            rows: int,
            units: int,
            l2: float,
            piece_inputs: int,
            pawn_inputs: int,
            **kwargs: Any,
        ):
            super().__init__(**kwargs)
            self.rows, self.units, self.l2 = rows, units, l2
            self.piece_inputs, self.pawn_inputs = piece_inputs, pawn_inputs

        def build(self, _input_shape: Any) -> None:
            # L2(c) penalises c * sum(w**2); half the coefficient gives gradient l2 * w.
            self.table = self.add_weight(
                name="table",
                shape=(self.rows, self.units),
                initializer="zeros",
                regularizer=keras.regularizers.L2(0.5 * self.l2),
            )
            self.bias = self.add_weight(name="bias", shape=(self.units,), initializer="zeros")

        def _sum(self, index: Any, value: Any) -> Any:
            rows = keras.ops.take(self.table, index, axis=0)
            total = keras.ops.sum(rows * keras.ops.expand_dims(value, -1), axis=1)
            return keras.ops.clip(total + self.bias, 0.0, 1.0)

        def call(self, inputs: Any) -> Any:
            index, value, rival_bucket = inputs
            ops = keras.ops
            mover = self._sum(index, value)
            # The rows of the rival's view (see the docstring of ``_core.encode_many``): a piece
            # goes to the other block of its square, in the block of the king of the rival; a pawn
            # input goes to the other block of 64 of its kind; the dense entries have no rival
            # view. Feature ``i`` is index ``i + 1`` and index 0 is padding.
            feature = index - 1
            piece = ops.logical_and(index > 0, feature < self.piece_inputs)
            pawn = ops.logical_and(
                ops.logical_and(
                    feature >= self.piece_inputs, feature < self.piece_inputs + self.pawn_inputs
                ),
                index > 0,
            )
            block = ops.expand_dims(rival_bucket, -1) * PIECE_INPUTS
            swapped = block + ops.mod(feature + PIECE_INPUTS // 2, PIECE_INPUTS)
            half = _PAWN_KIND_ROWS // 2
            other_pawns = feature + half - _PAWN_KIND_ROWS * ((feature // half) % 2)
            rival_index = ops.where(piece, swapped + 1, ops.where(pawn, other_pawns + 1, 0))
            rival = self._sum(rival_index, ops.where(ops.logical_or(piece, pawn), value, 0.0))
            return ops.concatenate([mover, rival], axis=-1)

    return SparseAccumulator


def _keras_network(
    keras: Any, shapes: Sequence[Tuple[int, int]], family: Dict[str, int], l2: float
) -> Tuple[Any, List[Any]]:
    """The training network: the accumulator and the output layer of ``shapes``.

    With several output units, each row keeps the one of its bucket: its pieces are the entries
    below ``piece_inputs``, as the core counts them.

    :param keras: The ``keras`` module.
    :param shapes: ``(fan_in, fan_out)`` of the weight layers, accumulator first (see
        :meth:`~chess_lab.models.definitions.NeuralEvalModel.layer_shapes`).
    :param family: The sizes of the inputs of the model, its entry of ``_core.FEATURE_SETS``.
    :param l2: Weight decay of the accumulator.
    :return: The model (inputs: indices, values, rival bucket; output: logit) and its weight
        layers in order.
    """
    accumulator = _accumulator_class(keras)(
        rows=shapes[0][0] + 1,
        units=shapes[0][1],
        l2=l2,
        piece_inputs=family["piece_inputs"],
        pawn_inputs=family["pawn_inputs"],
        name="accumulator",
    )
    index_in = keras.Input(shape=(family["max_entries"],), dtype="int32")
    value_in = keras.Input(shape=(family["max_entries"],), dtype="float32")
    rival_in = keras.Input(shape=(), dtype="int32")
    buckets = shapes[-1][1]
    output = keras.layers.Dense(buckets, kernel_initializer="he_normal", name="dense1")
    logits = output(accumulator([index_in, value_in, rival_in]))
    if buckets > 1:
        ops = keras.ops
        piece = ops.logical_and(index_in > 0, index_in - 1 < family["piece_inputs"])
        pieces = ops.sum(ops.cast(piece, "int32"), axis=1)
        bucket = ops.minimum((pieces - 1) * buckets // _core.MAX_OUTPUT_BUCKETS, buckets - 1)
        logits = ops.take_along_axis(logits, ops.expand_dims(bucket, -1), axis=1)
    model = keras.Model([index_in, value_in, rival_in], logits)
    return model, [accumulator, output]


def _assign(parts: Sequence[Any], layers: Sequence[Layer]) -> None:
    """Copy NumPy weights into the Keras weight layers (accumulator table without padding row).

    :param parts: The accumulator and then the dense layers.
    :param layers: ``(weights, bias)`` per layer, same order.
    """
    (accumulator, *dense), ((weights, bias), *dense_layers) = parts, layers
    table = np.vstack([np.zeros((1, weights.shape[1])), weights])
    accumulator.table.assign(table.astype(np.float32))
    accumulator.bias.assign(bias.astype(np.float32))
    for part, (kernel, dense_bias) in zip(dense, dense_layers, strict=True):
        part.kernel.assign(kernel.astype(np.float32))
        part.bias.assign(dense_bias.astype(np.float32))


def _export(parts: Sequence[Any]) -> List[Layer]:
    """NumPy copies of the Keras weights, accumulator first (padding row dropped).

    :param parts: The accumulator and then the dense layers.
    :return: ``(weights, bias)`` per layer, in float64.
    """
    accumulator, *dense = parts
    layers = [(np.asarray(accumulator.table)[1:], np.asarray(accumulator.bias))]
    layers += [(np.asarray(part.kernel), np.asarray(part.bias)) for part in dense]
    return [(np.asarray(w, dtype=np.float64), np.asarray(b, dtype=np.float64)) for w, b in layers]


def checkpoint_config(path: Optional[Path]) -> Optional[Dict[str, Any]]:
    """The fit configuration of the run that left the checkpoint ``path``, to resume it as it was.

    :param path: Checkpoint file of :func:`fit_stream`, or None.
    :return: The configuration, or None if there is no checkpoint there.
    :raises ValueError: If the file is not a readable checkpoint.
    """
    if path is None or not Path(path).exists():
        return None
    try:
        with np.load(path) as data:
            return json.loads(str(data["loop"]))["config"]
    except (OSError, KeyError, ValueError, EOFError, zipfile.BadZipFile) as error:
        raise ValueError(f"{path} is not a readable checkpoint ({error}): remove it") from error


def _save_checkpoint(path: Path, network: Any, loop: Dict[str, Any], best: List[Layer]) -> None:
    """Write the state of the fit after an epoch.

    The loop, the Keras weights and optimizer, and the best layers so far go in one file, replaced
    at once, so a cut while writing keeps the previous one.
    """
    arrays = {"loop": np.array(json.dumps(loop))}
    for i, weights in enumerate(network.get_weights()):
        arrays[f"weights{i}"] = weights
    for i, variable in enumerate(network.optimizer.variables):
        arrays[f"optimizer{i}"] = np.asarray(variable)
    for i, (weights, bias) in enumerate(best):
        arrays[f"best_weights{i}"], arrays[f"best_bias{i}"] = weights, bias
    with atomic_path(path) as temporary, open(temporary, "wb") as handle:
        np.savez(handle, **arrays)


def _load_checkpoint(path: Path, network: Any) -> Tuple[Dict[str, Any], List[Layer]]:
    """Put back into ``network`` the weights and optimizer of :func:`_save_checkpoint`.

    :return: The state of the loop and the best layers so far.
    """
    with np.load(path) as data:
        loop = json.loads(str(data["loop"]))
        network.set_weights([data[f"weights{i}"] for i in range(len(network.get_weights()))])
        network.optimizer.build(network.trainable_variables)
        for i, variable in enumerate(network.optimizer.variables):
            variable.assign(data[f"optimizer{i}"])
        count = sum(name.startswith("best_weights") for name in data.files)
        best = [(data[f"best_weights{i}"], data[f"best_bias{i}"]) for i in range(count)]
    return loop, best


class _KerasTrainer:
    """The Keras network seen by :func:`~.epochs.run_epochs` (see :class:`~.epochs.Trainer`)."""

    def __init__(
        self,
        network: Any,
        parts: Sequence[Any],
        rep: Representation,
        batches: Callable[[], Iterable[pd.DataFrame]],
        validation: pd.DataFrame,
        config: FitConfig,
        cache_dir: Optional[Path],
        features: str,
    ):
        self.network, self.parts, self.rep, self.batches = network, parts, rep, batches
        self.config, self.cache_dir, self.features = config, cache_dir, features
        self.val_index, self.val_value, self.val_rival, self.val_y = self.prepare(
            encode_frame(rep, validation, features)
        )

    def frames(self, executor: Optional[Executor]) -> Iterable[EncodedFrame]:
        return encoded_frames(
            self.rep, self.batches(), self.config.workers, executor, self.cache_dir, self.features
        )

    def prepare(
        self, encoded: EncodedFrame
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return _padded(encoded, self.features)

    def train_batch(
        self, padded: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ) -> Tuple[float, int]:
        index, value, rival, targets = padded
        size, loss_sum = self.config.batch_size, 0.0
        for start in range(0, len(targets), size):
            stop = min(len(targets), start + size)
            loss = self.network.train_on_batch(
                [index[start:stop], value[start:stop], rival[start:stop]], targets[start:stop, None]
            )
            loss_sum += float(loss) * (stop - start)
        return loss_sum, len(targets)

    def validation_loss(self) -> float:
        val_z = self.network.predict(
            [self.val_index, self.val_value, self.val_rival], batch_size=_PREDICT_BATCH, verbose=0
        ).reshape(-1)
        return float(np.mean(losses(val_z.astype(np.float64), self.val_y)))

    def get_lr(self) -> float:
        return float(self.network.optimizer.learning_rate.numpy())

    def set_lr(self, lr: float) -> None:
        self.network.optimizer.learning_rate.assign(lr)

    def snapshot(self) -> List[Layer]:
        return _export(self.parts)


def _compiled_network(model: NeuralEvalModel, config: FitConfig) -> Tuple[Any, List[Any]]:
    """The Keras network of ``model``, with its current layers and Adam at ``config.lr``.

    :return: The network and its weight layers (see :func:`_keras_network`).
    """
    keras = _training_keras(config.threads)
    shapes = [w.shape for w, _ in model.layers]
    network, parts = _keras_network(keras, shapes, _core.FEATURE_SETS[model.feature_set], config.l2)
    _assign(parts, model.layers)
    network.compile(
        optimizer=keras.optimizers.Adam(learning_rate=config.lr),
        loss=keras.losses.BinaryCrossentropy(from_logits=True),
    )
    return network, parts


def fit_stream(
    model: NeuralEvalModel,
    batches: Callable[[], Iterable[pd.DataFrame]],
    validation: pd.DataFrame,
    config: FitConfig,
    cache_dir: Optional[Path] = None,
    checkpoint: Optional[Path] = None,
    notes: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Train with Keras (Adam, binary cross-entropy against soft targets).

    Training starts from the current layers. The layers of the epoch with the lowest validation
    loss are kept. The train losses include the ``l2`` penalty of the accumulator (negligible at
    the default ``l2``).

    With ``workers > 1`` the frames are featurized in a process pool, in order, while the
    main process trains; the result is the same as with one worker.

    :param model: The network to train; its layers are replaced by the best epoch.
    :param batches: Called once per epoch, the DataFrames of that epoch, with columns
        ``fen, cp, mate, white_to_move``.
    :param validation: Same columns, used for early stopping; must not be empty.
    :param config: Fit configuration.
    :param cache_dir: Directory of the encoded frames, or None for no cache.
    :param checkpoint: File where every epoch leaves the state to resume from, or None. If it
        exists, the fit goes on after its last epoch (with the same ``config``); the caller
        deletes it once the model is saved.
    :param notes: Entries kept next to the configuration, in the checkpoint and the summary.
    :return: Summary with ``epochs``, ``best_epoch``, ``train_losses``, ``val_losses``,
        ``train_rows``, ``seconds`` and the ``config`` used.
    :raises ValueError: If an epoch yields no rows, the validation set is empty, or a
        validation loss is not finite.
    """
    saved_config = {**asdict(config), **(notes or {})}
    started = time.perf_counter()
    if len(validation) == 0:
        raise ValueError("validation set is empty; early stopping needs validation rows")
    network, parts = _compiled_network(model, config)
    trainer = _KerasTrainer(
        network,
        parts,
        Representation.from_dict(model.rep),
        batches,
        validation,
        config,
        cache_dir,
        model.feature_set,
    )
    resume, initial_best = None, model.layers
    save = None
    if checkpoint is not None:
        path = Path(checkpoint)
        if path.exists():
            resume, initial_best = _load_checkpoint(path, network)

        def save(loop: Dict[str, Any], best: List[Layer]) -> None:
            _save_checkpoint(path, network, {**loop, "config": saved_config}, best)

    summary, model.layers = run_epochs(config, trainer, started, initial_best, resume, save)
    del summary["lr_history"]  # not part of this model's summary
    summary["config"] = saved_config
    return summary
