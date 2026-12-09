"""Train a registered model.

Every model is trained from the raw shards and their sidecars, sized by effort:
``python -m chess_lab.training.train --model net_pst_threats_w128_ob8_both --effort <0-100>``.
With ``--init <model@tag> --tag <tag>`` the fit starts from a trained network instead of random
weights (:func:`~.neural.warm_layers`: the new network starts with its exact output).
"""

import argparse
import json
import os
import re
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Optional

from chess_engine.paths import ROOT
from chess_lab.datasets.sidecar import Selection, count_rows, data_fingerprint, load_sample
from chess_lab.datasets.split import TRAIN, VALIDATION
from chess_lab.defaults import (
    SAMPLE_SEED,
    add_data_arguments,
    format_duration,
)
from chess_lab.models.definitions import MODELS, Layer, load_model
from chess_lab.models.store.cards import clear_measurements, current_commit, today, update_card
from chess_lab.models.store.loader import artifact_path
from chess_lab.models.target import DEFAULT_MATE_KEEP, Representation

from .effort import MAX_EFFORT, Data, Plan, calibrate, effort_config, estimated_seconds, fit, search
from .epochs import FitConfig
from .neural import checkpoint_config, environment, warm_layers

MAX_VALIDATION_ROWS = 50_000


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse the command line.

    :param argv: Arguments (default: ``sys.argv[1:]``).
    :return: Parsed arguments.
    """
    parser = _parser()
    args = parser.parse_args(argv)
    if args.init is not None and args.tag is None:
        parser.error("--init needs --tag: the warm start would overwrite the untagged model")
    if args.tag is not None and not re.fullmatch(r"[A-Za-z0-9._-]+", args.tag):
        parser.error(f"--tag must contain only letters, digits, '.', '_' or '-': {args.tag!r}")
    if args.effort is not None and not 0 <= args.effort <= MAX_EFFORT:
        parser.error(f"--effort must be between 0 and {MAX_EFFORT}: {args.effort}")
    if args.lr is not None and not args.lr > 0:
        parser.error(f"--lr must be positive: {args.lr}")
    if args.l2 is not None and not args.l2 >= 0:
        parser.error(f"--l2 must not be negative: {args.l2}")
    if args.trials is not None and args.trials < 0:
        parser.error(f"--trials must not be negative: {args.trials}")
    return args


def _parser() -> argparse.ArgumentParser:
    """The options of the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=list(MODELS))
    parser.add_argument("--output", type=Path, help="where to save (default: data/models)")
    parser.add_argument("--effort", type=int, help="models: effort level 0-100")
    parser.add_argument("--seed", type=int, default=SAMPLE_SEED, help="seed of the TRAIN sample")
    parser.add_argument(
        "--representation",
        help='"default", or a JSON object with the fields of Representation (k, mate_keep)',
    )
    parser.add_argument(
        "--mate-keep",
        type=float,
        default=DEFAULT_MATE_KEEP,
        help="share of the mate positions kept in the TRAIN and validation sets, in (0, 1] "
        f"(default {DEFAULT_MATE_KEEP}; another value needs --tag)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        help="learning rate of the final fit instead of the one the search picks; e.g. a low "
        "one with --init, so the first epochs do not undo the source",
    )
    parser.add_argument(
        "--l2",
        type=float,
        help="L2 penalty of the final fit instead of the one the search picks",
    )
    parser.add_argument(
        "--trials",
        type=int,
        help="random hyper-parameter trials instead of the ones the effort sets (0 skips the search)",
    )
    parser.add_argument(
        "--tag",
        help="name a variant: artifact and card <model>@e<effort>-<tag> (letters, digits, ._-)",
    )
    parser.add_argument(
        "--no-cache", action="store_true", help="do not cache the encoded training batches"
    )
    add_data_arguments(parser)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="file left after every epoch of the final fit; if it exists the fit resumes from it "
        "(without the trials) and it is deleted once the model is saved",
    )
    parser.add_argument(
        "--init",
        help="start from this trained network (name@tag) instead of random weights; needs --tag",
    )
    return parser


def parse_representation(text: Optional[str]) -> Representation:
    """Read the ``--representation`` option.

    :param text: ``None`` or ``"default"`` for the default representation, otherwise a JSON object
        with the fields of :class:`Representation`.
    :return: The representation.
    :raises ValueError: If the JSON is invalid or a value is not allowed.
    :raises TypeError: If the JSON has a field that Representation does not have.
    """
    if text is None or text == "default":
        return Representation()
    return Representation.from_dict(json.loads(text))


def model_spec(args: argparse.Namespace) -> str:
    """Name of the model being trained: ``<model>@e<effort>`` or ``<model>@e<effort>-<tag>``.

    :param args: Parsed arguments (``model``, ``effort`` and ``tag``).
    :return: The specification, also used for the artifact and the card.
    """
    variant = f"-{args.tag}" if args.tag else ""
    return f"{args.model}@e{args.effort}{variant}"


def effort_representation(args: argparse.Namespace) -> Representation:
    """Representation of an effort run: ``--representation`` with ``--mate-keep`` applied.

    :param args: Parsed arguments.
    :return: The representation to train with.
    :raises ValueError: If ``--mate-keep`` disagrees with the ``mate_keep`` of
        ``--representation``, or is outside ``(0, 1]``.
    """
    rep = parse_representation(args.representation)
    if args.mate_keep == DEFAULT_MATE_KEEP:
        return rep
    if rep.mate_keep not in (DEFAULT_MATE_KEEP, args.mate_keep):
        raise ValueError(
            f"--mate-keep {args.mate_keep} disagrees with mate_keep {rep.mate_keep} "
            "of --representation"
        )
    return replace(rep, mate_keep=args.mate_keep)


@dataclass(frozen=True)
class Run:
    """What the arguments and the data resolve to, and the configuration of the final fit."""

    args: argparse.Namespace
    model_class: type
    rep: Representation
    plan: Plan
    data: Data
    initial: Optional[List[Layer]]
    #: What identifies the fit: a checkpoint is only resumed under the same recipe.
    recipe: Dict[str, Any]
    #: The fit: the recipe of :class:`FitConfig` until :func:`new_setup` or :func:`resume_setup`
    #: picks ``l2`` and ``lr``.
    config: FitConfig
    #: Kept next to the configuration in the checkpoint: the setup time and the recipe.
    notes: Dict[str, Any] = field(default_factory=dict)


def prepare_run(args: argparse.Namespace, model_class: type) -> Optional[Run]:
    """Representation, warm start, plan, recipe and validation rows of the run.

    :param args: Parsed arguments (``effort``, ``representation``, ``raw``, ``sidecar``, ...).
    :param model_class: A concrete :class:`NeuralEvalModel` subclass.
    :return: The run, or None (with the reason printed) if the arguments cannot be trained.
    """
    rep = effort_representation(args)
    if rep.mate_keep != DEFAULT_MATE_KEEP and not args.tag:
        print(
            f"a model with mate_keep other than {DEFAULT_MATE_KEEP} needs --tag (for example "
            "--mate-keep 1.0 --tag mates100): without it the untagged model would be overwritten"
        )
        return None
    initial = None
    if args.init is not None:
        source = load_model(args.init)
        if Representation.from_dict(source.rep) != rep:
            print(f"{args.init} was trained with another representation: {source.rep}")
            return None
        initial = warm_layers(source, model_class)
        print(f"Warm start from {args.init}")
    available = count_rows(
        Selection(args.raw, args.sidecar, TRAIN, quiet_only=True, mate_keep=rep.mate_keep)
    )
    if available == 0:
        print(f"no TRAIN rows found in {args.sidecar}")
        return None
    plan = effort_config(args.effort, available)
    if args.trials is not None:
        plan = replace(plan, trials=args.trials)
    # Featurization processes: all the cores but two.
    config = FitConfig(workers=max(1, (os.cpu_count() or 1) - 2))
    recipe = {
        "model": args.model,
        "effort": args.effort,
        "positions": plan.positions,
        "seed": args.seed,
        "representation": rep.to_dict(),
        "init": args.init,
        "lr": args.lr,
        "l2": args.l2,
        "trials": plan.trials,
        "data": data_fingerprint(args.raw, args.sidecar),
    }
    print(f"Effort {args.effort}: {available:,} TRAIN rows available")
    for key, value in asdict(plan).items():
        print(f"  {key}: {value:,}")
    for key in ("max_epochs", "patience", "batch_size"):
        print(f"  {key}: {getattr(config, key):,}")
    print(f"  representation: {rep.name}")
    validation = load_sample(
        Selection(args.raw, args.sidecar, VALIDATION, quiet_only=True, mate_keep=rep.mate_keep),
        MAX_VALIDATION_ROWS,
        seed=SAMPLE_SEED,
    )
    data = Data(args.raw, args.sidecar, validation)
    return Run(args, model_class, rep, plan, data, initial, recipe, config)


def resume_setup(run: Run, saved: Dict[str, Any]) -> Optional[Run]:
    """The run with the setup of the fit that left a checkpoint, if it is the same fit.

    :param run: This run.
    :param saved: The configuration stored in the checkpoint.
    :return: The run, or None (with the differences printed) if the recipe or the
        configuration changed; the fields of :attr:`FitConfig.SPEED` may differ.
    :raises ValueError: If the checkpoint lacks ``l2``, ``lr``, ``setup_seconds`` or ``recipe``.
    """
    missing = [k for k in ("l2", "lr", "setup_seconds", "recipe") if k not in saved]
    if missing:
        raise ValueError(
            f"{run.args.checkpoint} is damaged (no {', '.join(missing)}): remove it to start again"
        )
    config = replace(run.config, l2=saved["l2"], lr=saved["lr"])
    expected = asdict(config)
    changed = sorted(
        k for k in expected if k not in FitConfig.SPEED and saved.get(k) != expected[k]
    )
    left = saved.get("recipe", {})
    changed += [f"recipe.{k}" for k in run.recipe if left.get(k) != run.recipe[k]]
    if changed:
        print(
            f"{run.args.checkpoint} was left by a fit with other {', '.join(changed)}: "
            "remove it to start again"
        )
        return None
    print(f"Resuming the final fit from {run.args.checkpoint}")
    notes = {"setup_seconds": saved["setup_seconds"], "recipe": saved["recipe"]}
    return replace(run, config=config, notes=notes)


def new_setup(run: Run, started: float) -> Run:
    """Time the model, search the hyper-parameters and configure the final fit.

    :param run: This run.
    :param started: ``time.perf_counter()`` at the start of the run.
    :return: The run with its final configuration. Its notes keep the time spent and the recipe,
        so a resumed fit still counts the timing and the trials and refuses to go on under
        another recipe.
    """
    args, plan, config = run.args, run.plan, run.config
    timing = calibrate(run.model_class, run.rep, run.data, plan, config)
    estimate = estimated_seconds(plan, timing, config.max_epochs, cached=not args.no_cache)
    print(
        f"Timed: {timing.seconds_per_position * 1e6:.1f} us per position, "
        f"validation {timing.encode_seconds:.2f} s to featurize and "
        f"{timing.score_seconds:.2f} s per epoch"
    )
    print(
        f"Estimated duration (upper bound, early stopping ends sooner): {format_duration(estimate)}"
    )
    best = search(run.model_class, run.rep, run.data, plan, config, use_cache=not args.no_cache)
    lr = best["lr"] if args.lr is None else args.lr
    l2 = best["l2"] if args.l2 is None else args.l2
    notes = {"setup_seconds": round(time.perf_counter() - started, 3), "recipe": run.recipe}
    return replace(run, config=replace(config, l2=l2, lr=lr), notes=notes)


def write_card(run: Run, model: Any, path: Path, summary: Dict[str, Any]) -> None:
    """Replace the training section of the model card and drop its old measurements.

    :param run: This run.
    :param model: The fitted model.
    :param path: Where it was saved.
    :param summary: Summary of the final fit.
    """
    args, spec = run.args, model_spec(run.args)
    clear_measurements(spec)
    raw = args.raw.resolve()
    config = {k: v for k, v in summary["config"].items() if k != "recipe"}
    update_card(
        spec,
        status="current",
        architecture=run.model_class.architecture,
        features=run.model_class.feature_set,
        parameters=model.count_parameters(),
        size_kb=round(path.stat().st_size / 1024, 1),
        training={
            "dataset": str(raw.relative_to(ROOT) if raw.is_relative_to(ROOT) else raw),
            "data": run.recipe["data"],
            "date": today(),
            "commit": current_commit(),
            "environment": environment(),
            "recipe": run.recipe,
            **summary,
            "config": config,
            "seconds": round(run.notes["setup_seconds"] + summary["seconds"], 3),
            "train_samples": summary["train_rows"],
            "effort": args.effort,
            "effort_config": asdict(run.plan),
            "representation": run.rep.to_dict(),
            **({"init": args.init} if args.init else {}),
        },
    )


def train_by_effort(args: argparse.Namespace, model_class: type) -> int:
    """Train a network from the raw shards, sized by ``--effort``.

    Prints the plan and a duration estimate, then runs the trials and the final fit. With an
    existing ``--checkpoint`` the final fit resumes from it, with its configuration, and the
    timing and the trials are skipped.

    :param args: Parsed arguments.
    :param model_class: A concrete :class:`NeuralEvalModel` subclass.
    :return: Process exit code.
    """
    started = time.perf_counter()
    run = prepare_run(args, model_class)
    if run is None:
        return 2
    saved = checkpoint_config(args.checkpoint)
    run = new_setup(run, started) if saved is None else resume_setup(run, saved)
    if run is None:
        return 2
    print(f"Final fit with l2={run.config.l2:.2e}, lr={run.config.lr:.2e}")
    model, summary = fit(
        model_class,
        run.rep,
        run.data,
        run.plan.positions,
        run.config,
        seed=args.seed,
        use_cache=not args.no_cache,
        checkpoint=args.checkpoint,
        initial=run.initial,
        notes=run.notes,
    )

    path = model.save(args.output or artifact_path(model_spec(args)))
    # The card first: if it fails the checkpoint is still there to resume from.
    write_card(run, model, path, summary)
    if args.checkpoint is not None:
        args.checkpoint.unlink(missing_ok=True)
    print(f"Saved {path}")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    """Train the model chosen on the command line from the raw shards.

    :param argv: Command-line arguments.
    :return: Process exit code.
    """
    args = parse_args(argv)
    if args.effort is None:
        print("--effort is required")
        return 2
    try:
        return train_by_effort(args, MODELS[args.model])
    except (ValueError, TypeError) as error:
        print(error)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
