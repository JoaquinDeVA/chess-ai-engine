"""Effort-based training of the networks: one number (0-100) sets the data size and the search.

:func:`effort_config` maps the effort to a plan; :func:`calibrate` times a short fit to
estimate the duration; :func:`search` runs the random hyper-parameter trials; :func:`fit` streams
the TRAIN split of the raw shards through :func:`chess_lab.training.neural.fit_stream`.
"""

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

import numpy as np
import pandas as pd

from chess_lab.datasets.sidecar import Selection, iter_batches
from chess_lab.datasets.split import TRAIN
from chess_lab.defaults import SAMPLE_SEED
from chess_lab.models.definitions import Layer, NeuralEvalModel
from chess_lab.models.target import Representation
from chess_lab.training.epochs import FitConfig, encode_frame
from chess_lab.training.neural import fit_stream, new_model

from .cache import cache_path

MAX_EFFORT = 100
#: Floor of the positions, so that effort 0 still trains on a meaningful sample.
MIN_POSITIONS = 1_000_000
#: Positions of the timed calibration run (one epoch).
TIMED_POSITIONS = 50_000
#: Share of ``positions`` used by each hyper-parameter trial.
TRIAL_FRACTION = 0.1
#: Cap on the rows of a trial: a search needs a ranking, not a long fit.
TRIAL_MAX_ROWS = 5_000_000
L2_RANGE = (1e-7, 1e-3)
LR_RANGE = (1e-3, 3e-2)


@dataclass(frozen=True)
class Plan:
    """What an effort level sets; the rest of the run is the recipe of :class:`FitConfig`.

    The field names are the keys printed and kept in the model card (``effort_config``).
    """

    positions: int
    trials: int


@dataclass(frozen=True)
class Data:
    """The rows a fit reads: the TRAIN split of the raw shards, and validation rows.

    :param raw_dir: Directory with the raw shards.
    :param sidecar_dir: Directory with their sidecars.
    :param validation: Validation rows, for early stopping.
    """

    raw_dir: Path
    sidecar_dir: Path
    validation: pd.DataFrame


def effort_config(effort: int, available: int) -> Plan:
    """Training plan for an effort level.

    The effort is a percentage of ``available``: effort 30 trains on 30 % of the TRAIN rows and
    effort 100 on all of them, with a floor of ``MIN_POSITIONS``. Hyper-parameter trials start at
    effort 40.

    :param effort: Effort level, ``0..100``.
    :param available: Number of TRAIN rows available.
    :return: The plan.
    :raises ValueError: If ``effort`` is outside ``0..100``.
    """
    if not 0 <= effort <= MAX_EFFORT:
        raise ValueError(f"effort must be between 0 and {MAX_EFFORT}, got {effort}")
    target = available * effort // MAX_EFFORT
    return Plan(
        positions=min(available, max(MIN_POSITIONS, target)),
        trials=0 if effort < 40 else 1 + (effort - 40) // 15,
    )


class Timing(NamedTuple):
    """Measured costs of a model on this machine, used by :func:`estimated_seconds`.

    :param seconds_per_position: Training time per position of one epoch.
    :param encode_seconds: Featurizing the validation set (paid once per fit).
    :param score_seconds: Scoring the validation set (paid once per epoch).
    """

    seconds_per_position: float
    encode_seconds: float
    score_seconds: float


def fit(
    model_class: type,
    rep: Representation,
    data: Data,
    positions: int,
    config: FitConfig,
    seed: int = SAMPLE_SEED,
    use_cache: bool = True,
    checkpoint: Optional[Path] = None,
    initial: Optional[List[Layer]] = None,
    notes: Optional[Dict[str, Any]] = None,
) -> Tuple[NeuralEvalModel, Dict[str, Any]]:
    """Fit a new model on ``positions`` TRAIN rows of the raw shards.

    :param model_class: A concrete :class:`NeuralEvalModel` subclass.
    :param rep: Representation of the target.
    :param data: The shards and the validation rows.
    :param positions: TRAIN rows used for each epoch.
    :param config: Fit configuration.
    :param seed: Seed of the TRAIN sample (the same seed gives the same rows).
    :param use_cache: Keep the encoded batches in ``data/cache`` and reuse them.
    :param checkpoint: Checkpoint file of :func:`chess_lab.training.neural.fit_stream`, or None.
    :param initial: Layers to start from (a warm start), or None for random ones.
    :param notes: See :func:`chess_lab.training.neural.fit_stream`.
    :return: The fitted model and the summary of :func:`chess_lab.training.neural.fit_stream`. The TRAIN
        rows are the quiet ones, undersampled in mates by ``rep.mate_keep``.
    """
    model = new_model(model_class, rep)
    if initial is not None:
        model.layers = initial
    selection = Selection(
        data.raw_dir, data.sidecar_dir, TRAIN, quiet_only=True, mate_keep=rep.mate_keep
    )
    cache = None
    if use_cache:
        cache = cache_path(
            model_class,
            rep,
            positions,
            seed,
            True,  # quiet positions only: part of the key of the cached batches
            config.batch_size,
            data.raw_dir,
            data.sidecar_dir,
        )
    summary = fit_stream(
        model,
        lambda: iter_batches(selection, config.batch_size, positions, seed),
        data.validation,
        config,
        cache_dir=cache,
        checkpoint=checkpoint,
        notes=notes,
    )
    return model, summary


def calibrate(
    model_class: type, rep: Representation, data: Data, plan: Plan, config: FitConfig
) -> Timing:
    """Time a one-epoch fit and split its cost into training and validation.

    The fit uses ``min(TIMED_POSITIONS, positions)`` training rows and the whole validation set,
    as the real runs do. Featurizing and scoring the validation set are timed separately, and the
    rest of the fit time is attributed to training.

    :param model_class: A concrete :class:`NeuralEvalModel` subclass.
    :param rep: Representation of the target.
    :param data: The shards and the validation rows (as used by the real runs).
    :param plan: Output of :func:`effort_config`.
    :param config: Configuration of the real runs; the timed fit has one epoch.
    :return: The measured :class:`Timing`.
    """
    rows = min(TIMED_POSITIONS, plan.positions)
    # Never on the cache: a warm one would hide the featurization cost the estimate must include.
    model, summary = fit(
        model_class, rep, data, rows, replace(config, max_epochs=1), use_cache=False
    )

    started = time.perf_counter()
    encode_frame(rep, data.validation, model_class.feature_set)
    encode_seconds = time.perf_counter() - started
    evaluator = model.evaluator()
    started = time.perf_counter()
    for fen in data.validation["fen"]:
        evaluator.evaluate(fen, True)
    score_seconds = time.perf_counter() - started

    train_seconds = max(0.0, summary["seconds"] - encode_seconds - score_seconds)
    return Timing(
        seconds_per_position=train_seconds / max(1, summary["train_rows"]),
        encode_seconds=encode_seconds,
        score_seconds=score_seconds,
    )


#: Seconds per position and epoch to fit on cached features (measured: 2.6 s per 500,000 rows).
CACHED_SECONDS_PER_ROW = 2.6 / 500_000


def trial_rows(positions: int) -> int:
    """Rows of each hyper-parameter trial: ``TRIAL_FRACTION`` of ``positions``, at most ``TRIAL_MAX_ROWS``.

    :param positions: Positions of the final fit.
    :return: Rows of one trial (at least 1).
    """
    return max(1, min(int(positions * TRIAL_FRACTION), TRIAL_MAX_ROWS))


def trial_count(plan: Plan) -> int:
    """Fits of the hyper-parameter search: the defaults and ``plan.trials`` random candidates.

    :param plan: Output of :func:`effort_config`.
    :return: 0 when the plan has no trials.
    """
    return plan.trials + 1 if plan.trials else 0


def estimated_seconds(plan: Plan, timing: Timing, max_epochs: int, cached: bool = False) -> float:
    """Estimated duration of the trials and the final fit.

    The trials refit on :func:`trial_rows` rows each, but each of them featurizes and scores
    the full validation set. Early stopping can make the real run shorter.

    :param plan: Output of :func:`effort_config`.
    :param timing: Output of :func:`calibrate`.
    :param max_epochs: Epochs of each fit (an upper bound).
    :param cached: True when the batches are cached (only the first epoch encodes).
    :return: Training part ``(positions + trials * trial_rows) * epochs * s_per_position``
        plus validation part ``(1 + trials) * (encode + epochs * score)``.
    """
    trials = trial_count(plan)
    fits = 1 + trials
    rows = plan.positions + trials * trial_rows(plan.positions)
    if cached:
        # The first epoch encodes and stores the batches; later epochs only fit on the cache.
        per_position = timing.seconds_per_position + (max_epochs - 1) * CACHED_SECONDS_PER_ROW
        training = rows * per_position
    else:
        training = rows * max_epochs * timing.seconds_per_position
    validation = fits * (timing.encode_seconds + max_epochs * timing.score_seconds)
    return training + validation


def search(
    model_class: type,
    rep: Representation,
    data: Data,
    plan: Plan,
    config: FitConfig,
    log: Callable[[str], None] = print,
    use_cache: bool = True,
) -> Dict[str, float]:
    """Random search over ``l2`` and ``lr``, scored by the best validation loss.

    The first candidate is the ``l2`` and ``lr`` of ``config``, so a random draw replaces them
    only if it does better. Each trial fits on :func:`trial_rows` rows.

    :param model_class: A concrete :class:`NeuralEvalModel` subclass.
    :param rep: Representation of the target.
    :param data: The shards and the validation rows.
    :param plan: Output of :func:`effort_config`.
    :param config: Configuration of the trials, but for ``l2`` and ``lr``.
    :param log: Receives one line per trial.
    :param use_cache: Keep the encoded batches in ``data/cache`` and reuse them.
    :return: The best ``{"l2": ..., "lr": ...}``; those of ``config`` if there are no trials. A
        trial that diverges (a ``ValueError`` from non-finite values) counts as ``loss=inf`` and
        the search goes on; if every candidate diverges the ``config`` ones are returned.
    """
    best = {"l2": config.l2, "lr": config.lr}
    if plan.trials == 0:
        return best
    rng = np.random.default_rng(SAMPLE_SEED)
    rows = trial_rows(plan.positions)
    candidates = [dict(best)] + [
        {"l2": _log_uniform(rng, *L2_RANGE), "lr": _log_uniform(rng, *LR_RANGE)}
        for _ in range(plan.trials)
    ]
    best_loss = math.inf
    for trial, candidate in enumerate(candidates, 1):
        label = f"trial {trial}/{len(candidates)}{' (defaults)' if trial == 1 else ''}"
        values = f"l2={candidate['l2']:.2e} lr={candidate['lr']:.2e}"
        try:
            _, summary = fit(
                model_class, rep, data, rows, replace(config, **candidate), use_cache=use_cache
            )
            loss = min(summary["val_losses"])
        except ValueError as error:
            loss = math.inf
            log(f"{label}: {values} diverged (loss=inf): {error}")
            if trial == 1:
                log("warning: the default l2 and lr diverged; the search goes on with the rest")
            continue
        log(f"{label}: {values} validation loss {loss:.5f}")
        if loss < best_loss:
            best, best_loss = candidate, loss
    return best


def _log_uniform(rng: np.random.Generator, low: float, high: float) -> float:
    """Sample uniformly on a log scale in ``[low, high]``."""
    return math.exp(rng.uniform(math.log(low), math.log(high)))
