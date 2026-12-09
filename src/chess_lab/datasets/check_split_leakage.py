#!/usr/bin/env python3
"""Check the train/validation/test split for leakage.

python -m chess_lab.datasets.check_split_leakage --raw data/LichessPositions/raw --sidecar data/LichessPositions/sidecar

The split assigns each position to train, validation or test by a hash of its FEN. By construction a
position cannot be in two splits, but two *different* positions that are almost the same can: the data
has no game identifiers, so a split by game is not possible. The script measures:

1. duplicates: FENs that appear more than once in the shards, and whether any of them is in two splits;
2. mirror images: test positions whose colour-swapped image (``Board.mirror``) is in the data, and in train;
3. neighbours: test positions with a position one legal move away in the data, and in train.

Neighbours are counted through the moves of the test position (its children); the positions that lead
to it are not searched, so the shares are lower bounds.

Whether the neighbours flatter the models is measured by ``measure.split_leakage``.

Writes ``data/results/reports/SPLIT_LEAKAGE.md``.
"""

import argparse
from pathlib import Path
from typing import Dict, List, Sequence

import chess
import numpy as np
import pyarrow.parquet as pq

from chess_lab.datasets.book import position_key
from chess_lab.datasets.fen_index import lookup
from chess_lab.datasets.raw_shards import list_shards
from chess_lab.datasets.sidecar import data_fingerprint, sidecar_path
from chess_lab.datasets.split import TEST, TRAIN, VALIDATION
from chess_lab.datasets.split_index import child_splits, load_index
from chess_lab.defaults import ROOT, SAMPLE_SEED, add_data_arguments

SPLIT_NAMES = {TRAIN: "train", VALIDATION: "validation", TEST: "test"}


def duplicate_report(hashes: np.ndarray, splits: np.ndarray) -> Dict[str, int]:
    """Count repeated hashes and the repeated ones that sit in different splits.

    :param hashes: Sorted hashes.
    :param splits: Split of each row, in the same order.
    :return: ``rows``, ``repeated_rows`` (rows whose hash appears again) and ``cross_split_rows``.
    """
    same = hashes[1:] == hashes[:-1]
    repeated = np.zeros(len(hashes), dtype=bool)
    repeated[1:] |= same
    repeated[:-1] |= same
    crossing = np.zeros(len(hashes), dtype=bool)
    differs = same & (splits[1:] != splits[:-1])
    crossing[1:] |= differs
    crossing[:-1] |= differs
    return {
        "rows": int(len(hashes)),
        "repeated_rows": int(repeated.sum()),
        "cross_split_rows": int(crossing.sum()),
    }


def neighbour_report(
    hashes: np.ndarray, splits: np.ndarray, test_fens: Sequence[str]
) -> Dict[str, float]:
    """Mirror images and children of test positions that are in the data, and in train.

    :param hashes: Sorted hashes of the index.
    :param splits: Splits in the same order.
    :param test_fens: Positions of the test split to examine.
    :return: ``positions``, and the shares with a mirror image, a mirror in train, a child and a
        child in train.
    """
    mirror_any = mirror_train = child_any = child_train = 0
    for fen in test_fens:
        board = chess.Board(fen)
        mirror = lookup(hashes, splits, [position_key(board.mirror())], -1)[0]
        mirror_any += mirror != -1
        mirror_train += mirror == TRAIN
        found = child_splits(hashes, splits, board)
        child_any += bool((found != -1).any())
        child_train += bool((found == TRAIN).any())
    n = max(len(test_fens), 1)
    return {
        "positions": len(test_fens),
        "mirror_in_data": float(mirror_any / n),
        "mirror_in_train": float(mirror_train / n),
        "child_in_data": child_any / n,
        "child_in_train": child_train / n,
    }


def sample_test_fens(raw_dir: Path, sidecar_dir: Path, count: int, seed: int) -> List[str]:
    """Random test positions, spread over the shards.

    :param raw_dir: Folder with the shards.
    :param sidecar_dir: Folder with the sidecars.
    :param count: How many positions.
    :param seed: Seed of the random choice.
    :return: FEN strings of test rows (none if there are no shards or ``count`` is 0).
    """
    rng = np.random.default_rng(seed)
    shards = list_shards(raw_dir)
    if not shards or count <= 0:
        return []
    if len(shards) > count:  # one position each from shards drawn at random, not the first ones
        shards = [shards[i] for i in sorted(rng.choice(len(shards), size=count, replace=False))]
    per_shard = max(1, count // len(shards))
    fens: List[str] = []
    for shard in shards:
        split = pq.read_table(sidecar_path(shard, sidecar_dir), columns=["split"])
        rows = np.flatnonzero(split["split"].to_numpy() == TEST)
        if len(rows) == 0:
            continue
        chosen = rng.choice(rows, size=min(per_shard, len(rows)), replace=False)
        column = pq.read_table(shard, columns=["fen"])["fen"].to_pylist()
        fens.extend(column[i] for i in chosen)
    return fens[:count]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the command line.

    :param argv: Arguments (default: ``sys.argv[1:]``).
    :return: Parsed arguments.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.add_argument("--positions", type=int, default=20_000, help="test positions examined")
    parser.add_argument("--seed", type=int, default=SAMPLE_SEED)
    parser.add_argument(
        "--report", type=Path, default=ROOT / "data/results/reports/SPLIT_LEAKAGE.md"
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the checks and write the report.

    :param argv: Command-line arguments.
    :return: Process exit code.
    """
    args = parse_args(argv)
    hashes, splits = load_index(args.raw, args.sidecar)
    data = data_fingerprint(args.raw, args.sidecar)
    duplicates = duplicate_report(hashes, splits)
    counts = {SPLIT_NAMES[s]: int((splits == s).sum()) for s in SPLIT_NAMES}
    test_fens = sample_test_fens(args.raw, args.sidecar, args.positions, args.seed)
    near = neighbour_report(hashes, splits, test_fens)
    lines = [
        "# Split leakage check",
        "",
        f"Data: {data['shards']} shards, fingerprint `{data['sha12']}`.",
        "",
        f"{duplicates['rows']:,} rows ({', '.join(f'{k} {v:,}' for k, v in counts.items())}).",
        "",
        "## Exact duplicates",
        "",
        f"- Rows whose position appears more than once: {duplicates['repeated_rows']:,}",
        f"- Of those, in two different splits: {duplicates['cross_split_rows']:,}",
        "",
        f"## Near duplicates of {near['positions']:,} test positions (seed {args.seed})",
        "",
        "| relation | in the data | in train |",
        "|---|---|---|",
        f"| colour-swapped image | {near['mirror_in_data']:.1%} | {near['mirror_in_train']:.1%} |",
        f"| a position one move away | {near['child_in_data']:.1%} | {near['child_in_train']:.1%} |",
    ]
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
