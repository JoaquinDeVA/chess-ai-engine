"""Shared training plumbing: encoding of the frames, their cache and the epoch loop.

The networks are trained in :mod:`chess_lab.training.neural`; this module turns the frames
into network inputs with their soft targets and runs the epochs with early stopping.
"""

import functools
import itertools
import math
import multiprocessing
import os
import queue
import threading
import time
import zipfile
from collections import deque
from collections.abc import Iterable, Iterator
from concurrent.futures import Executor, ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, Tuple

import numpy as np
import pandas as pd

from chess_engine import _core
from chess_lab.atomic import atomic_path
from chess_lab.models.target import Representation, target

from .cache import EncodedFrame, load_frame, save_frame


@dataclass(frozen=True)
class FitConfig:
    """Configuration of one fit; the defaults are the recipe of every training run.

    An epoch without validation improvement multiplies the learning rate by ``lr_decay``; the fit
    stops when the rate falls below ``min_lr``, after ``patience`` such epochs in a row, or at
    ``max_epochs``. ``workers`` (featurization processes) and ``threads`` (intra-op threads of
    the training process) only set the speed: the weights are equivalent with any values, up to
    floating-point noise (the order of the parallel sums may change the last bits).
    """

    l2: float = 1e-6
    lr: float = 0.01
    batch_size: int = 4096
    max_epochs: int = 100
    patience: int = 3
    workers: int = 1
    threads: int = 2
    lr_decay: float = 0.5
    min_lr: float = 1e-5

    #: Fields that do not change the result, so a checkpoint may be resumed with other values.
    SPEED = ("workers", "threads")


@dataclass
class LoopState:
    """Progress of the epoch loop: what a checkpoint keeps to resume it."""

    best_loss: float = math.inf
    best_epoch: int = 0
    bad_epochs: int = 0
    train_losses: List[float] = field(default_factory=list)
    val_losses: List[float] = field(default_factory=list)
    lr_history: List[float] = field(default_factory=list)
    train_rows: int = 0
    seconds: float = 0.0
    stopped: bool = False


#: Thread-count variables pinned to 1 in the featurization workers (the BLAS threads of
#: numpy would otherwise oversubscribe the cores).
_THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")

#: Frames the reading thread keeps ready ahead of the training step.
_PREFETCH_DEPTH = 3

#: Seconds between the progress lines inside an epoch.
_PROGRESS_SECONDS = 60.0

#: File of a cache directory that holds the number of frames, written once all are stored.
_COMPLETE = "complete"


def _read_frame(cache_dir: Optional[Path], index: int) -> Optional[EncodedFrame]:
    """Frame ``index`` of the cache, or None if it is missing or unreadable."""
    try:
        return load_frame(cache_dir, index)
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        return None


def encoded_frames(
    rep: Representation,
    batches: Iterable[pd.DataFrame],
    workers: int,
    executor: Optional[Executor],
    cache_dir: Optional[Path] = None,
    features: str = _core.FEATURES,
) -> Iterator[EncodedFrame]:
    """Encoded frames in order, featurized by the pool when there is one.

    At most ``2 * workers`` frames are in flight, so memory stays bounded. With a cache, a
    frame already stored is read instead of encoded, and a new one is stored once encoded; after
    a whole pass the cache is marked complete, and later passes read it without ``batches``.

    :param rep: Representation of the target.
    :param batches: The frames of one epoch.
    :param workers: Number of workers (``1`` means no pool).
    :param executor: The pool, or None.
    :param cache_dir: Directory of the encoded frames, or None for no cache.
    :param features: Name of the inputs, a key of ``_core.FEATURE_SETS``.
    :return: Iterator of :data:`EncodedFrame`, in the order of ``batches``.
    """
    complete = None
    start = 0
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        complete = cache_dir / _COMPLETE
        total = None
        if complete.exists():
            try:
                total = int(complete.read_text())
            except (ValueError, OSError):
                # Corrupt marker: drop it and encode again from the start.
                complete.unlink(missing_ok=True)
        if total is not None:
            for index in range(total):
                cached = _read_frame(cache_dir, index)
                if cached is None:
                    # A missing or damaged file: the cache is no longer complete. Drop the marker
                    # and encode again from this frame on (the earlier ones were already read).
                    complete.unlink(missing_ok=True)
                    start = index
                    break
                yield cached
            else:
                return
    encode = functools.partial(encode_frame, rep, features=features)
    window = 2 * workers
    pending: deque = deque()  # (index, future)
    count = 0
    for index, frame in enumerate(itertools.islice(batches, start, None), start):
        count = index + 1
        cached = _read_frame(cache_dir, index)
        if cached is not None:
            pending.append((index, cached))
        elif executor is None:
            encoded = encode(frame)
            if cache_dir is not None:
                save_frame(cache_dir, index, encoded)
            pending.append((index, encoded))
        else:
            pending.append((index, executor.submit(encode, frame)))
        if len(pending) > window:
            yield _resolve(pending.popleft(), cache_dir)
    while pending:
        yield _resolve(pending.popleft(), cache_dir)
    if complete is not None:
        with atomic_path(complete) as temporary:
            temporary.write_text(str(count))


class Trainer(Protocol):
    """What the epoch loop asks of a model."""

    def frames(self, executor: Optional[Executor]) -> Iterable[EncodedFrame]:
        """Given the pool (or None), the encoded frames of one epoch."""

    def prepare(self, encoded: EncodedFrame) -> Any:
        """Turn an encoded frame into what :meth:`train_batch` takes.

        It runs, like the reading of the frames, in a thread ahead of the training step, so the
        step does not wait for them.
        """

    def train_batch(self, prepared: Any) -> Tuple[float, int]:
        """Train on one prepared frame; ``(loss_sum, rows)``."""

    def validation_loss(self) -> float:
        """Mean validation loss with the current weights."""

    def get_lr(self) -> float:
        """Current learning rate."""

    def set_lr(self, lr: float) -> None:
        """Set the learning rate."""

    def snapshot(self) -> Any:
        """State to keep when an epoch is the best so far."""


def run_epochs(
    cfg: FitConfig,
    trainer: Trainer,
    started: float,
    initial_best: Any,
    resume: Optional[Dict[str, Any]] = None,
    save: Optional[Callable[[Dict[str, Any], Any], None]] = None,
) -> Tuple[Dict[str, Any], Any]:
    """Epoch loop of a fit: encoded frames, rate decay and early stopping, best-epoch state.

    See :class:`FitConfig` for when the loop stops.

    :param cfg: Fit configuration.
    :param trainer: How the model trains on a frame and scores the validation set.
    :param started: ``time.perf_counter()`` at the start of the fit, for ``seconds``.
    :param initial_best: State to return if no epoch improves on infinity.
    :param resume: The state that ``save`` was last given by a run cut short; the loop goes on
        after its last epoch, with ``initial_best`` as the best state so far.
    :param save: Called at the end of every epoch with the state of the loop (a dictionary) and
        the best state, so that a cut run can be resumed.
    :return: ``(summary, best_state)``; the summary has ``epochs``, ``best_epoch``,
        ``train_losses``, ``val_losses``, ``lr_history``, ``train_rows`` and ``seconds``.
    :raises ValueError: If an epoch yields no rows or a validation loss is not finite.
    """
    saved = resume or {}
    state = LoopState(**{f.name: saved[f.name] for f in fields(LoopState) if f.name in saved})
    best_state = initial_best
    started -= state.seconds
    first_epoch = cfg.max_epochs + 1 if state.stopped else len(state.train_losses) + 1

    with _featurization_pool(cfg.workers) as executor:
        for epoch in range(first_epoch, cfg.max_epochs + 1):
            epoch_started = time.perf_counter()
            state.lr_history.append(trainer.get_lr())
            train_loss, state.train_rows = _train_epoch(trainer, executor)
            state.train_losses.append(train_loss)
            val_loss = trainer.validation_loss()
            if not math.isfinite(val_loss):
                raise ValueError(f"validation loss is not finite at epoch {epoch}: {val_loss}")
            state.val_losses.append(val_loss)
            print(
                f"epoch {epoch}/{cfg.max_epochs}: train {train_loss:.5f} "
                f"val {val_loss:.5f} lr {state.lr_history[-1]:.2e} "
                f"in {time.perf_counter() - epoch_started:.0f} s",
                flush=True,
            )
            if val_loss < state.best_loss:
                state.best_loss, state.best_epoch, state.bad_epochs = val_loss, epoch, 0
                best_state = trainer.snapshot()
            else:
                state.bad_epochs += 1
                lr = trainer.get_lr() * cfg.lr_decay
                state.stopped = lr < cfg.min_lr or state.bad_epochs >= cfg.patience
                if not state.stopped:
                    trainer.set_lr(lr)
            if save is not None:
                state.seconds = time.perf_counter() - started
                save(asdict(state), best_state)
            if state.stopped:
                break

    summary = {
        "epochs": len(state.train_losses),
        "best_epoch": state.best_epoch,
        "train_losses": state.train_losses,
        "val_losses": state.val_losses,
        "lr_history": state.lr_history,
        "train_rows": state.train_rows,
        "seconds": round(time.perf_counter() - started, 3),
    }
    return summary, best_state


def _train_epoch(trainer: Trainer, executor: Optional[Executor]) -> Tuple[float, int]:
    """Train on every frame once; the mean loss and the rows seen.

    A line with the rows, the mean loss and the rate so far is printed every
    :data:`_PROGRESS_SECONDS`.

    :raises ValueError: If there are no rows.
    """
    loss_sum, rows = 0.0, 0
    started = last = time.perf_counter()
    for prepared in _prefetched(trainer.frames(executor), trainer.prepare):
        frame_loss, frame_rows = trainer.train_batch(prepared)
        loss_sum += frame_loss
        rows += frame_rows
        now = time.perf_counter()
        if now - last >= _PROGRESS_SECONDS:
            last = now
            print(
                f"  {rows:,} rows, loss {loss_sum / rows:.5f}, "
                f"{rows / (now - started):,.0f} rows/s, {now - started:.0f} s",
                flush=True,
            )
    if rows == 0:
        raise ValueError("batches yielded no rows")
    return loss_sum / rows, rows


def _prefetched(frames: Iterable[EncodedFrame], prepare: Callable[[EncodedFrame], Any]) -> Iterator:
    """``prepare`` of each frame, in order, computed by a thread up to a few frames ahead.

    Reading from the cache and the padding release the GIL, so they overlap with the training
    step. An error in the thread is raised here; if the consumer stops early the thread ends.
    """
    ready: queue.Queue = queue.Queue(maxsize=_PREFETCH_DEPTH)
    stop = threading.Event()
    done = object()

    def put(item: Any) -> bool:
        while not stop.is_set():
            try:
                ready.put(item, timeout=0.1)
                return True
            except queue.Full:
                pass
        return False

    def produce() -> None:
        try:
            for frame in frames:
                if not put(prepare(frame)):
                    return
            put(done)
        except BaseException as error:  # handed to the consumer
            put(error)

    thread = threading.Thread(target=produce, daemon=True)
    thread.start()
    try:
        while True:
            item = ready.get()
            if item is done:
                return
            if isinstance(item, BaseException):
                raise item
            yield item
    finally:
        stop.set()
        thread.join()


def _resolve(item: Tuple[int, Any], cache_dir: Optional[Path]) -> EncodedFrame:
    """The encoded frame of a pending item; a future is awaited and its result cached."""
    index, value = item
    if isinstance(value, tuple):
        return value
    encoded = value.result()
    if cache_dir is not None:
        save_frame(cache_dir, index, encoded)
    return encoded


def encode_frame(
    rep: Representation, frame: pd.DataFrame, features: str = _core.FEATURES
) -> EncodedFrame:
    """Active inputs of the rows of a frame, with their soft targets.

    The features come from the core (``_core.encode_many``); ``tests/core/reference.py`` is its reference.
    Module-level so that featurization workers can run it.

    :param rep: Representation; it sets the targets.
    :param frame: Rows with ``fen, cp, mate, white_to_move``.
    :param features: Name of the inputs, a key of ``_core.FEATURE_SETS``.
    :return: ``(index, threats, targets)``: the padded input indices (uint16) and the dense
        values (float32) of ``_core.encode_many``, and one float32 target per row. With king
        blocks (``buckets > 1``) a fourth array, the ``rival_bucket`` (uint8); without them it
        is always 0 and is not kept, so the frames of ``pst_threats`` are as they were.
    """
    fens = frame["fen"].tolist()
    try:
        index, threats, rival_bucket = _core.encode_many(fens, features)
    except ValueError as error:
        first = fens[0] if fens else None
        raise ValueError(
            f"encoding a batch of {len(fens)} rows (first FEN {first!r}) failed: {error}"
        ) from error
    y = target(
        np.asarray(frame["cp"], dtype=np.float64),
        np.asarray(frame["mate"], dtype=np.float64),
        np.asarray(frame["white_to_move"], dtype=bool),
        rep,
    )
    y = np.asarray(y, dtype=np.float32)
    if not np.isfinite(y).all():
        bad = int(np.flatnonzero(~np.isfinite(y))[0])
        raise ValueError(
            f"non-finite target in a batch of {len(y)} rows: row {bad} "
            f"(fen {fens[bad]!r}, cp={frame['cp'].iloc[bad]}, mate={frame['mate'].iloc[bad]})"
        )
    if _core.FEATURE_SETS[features]["buckets"] == 1:
        return index, threats, y
    return index, threats, y, rival_bucket


@contextmanager
def _featurization_pool(workers: int) -> Iterator[Optional[ProcessPoolExecutor]]:
    """Process pool for featurization, with single-threaded children.

    The thread-count variables are set while the pool starts its (spawned) workers and restored
    on exit, so the parent environment is left as it was.

    :param workers: Number of processes; ``1`` yields None (no pool).
    :return: The pool, or None.
    :raises ValueError: If ``workers`` is below 1.
    """
    if workers < 1:
        raise ValueError(f"workers must be at least 1, got {workers}")
    if workers == 1:
        yield None
        return
    saved = {name: os.environ.get(name) for name in _THREAD_ENV}
    os.environ.update({name: "1" for name in _THREAD_ENV})
    try:
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("spawn")
        ) as executor:
            yield executor
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def losses(z: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Binary cross-entropy with soft targets, from logits.

    :return: ``log(1 + exp(z)) - y * z`` per row.
    """
    return np.logaddexp(0.0, z) - y * z
