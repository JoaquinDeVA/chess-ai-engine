"""Defaults shared by training, evaluation and the experiment scripts.

One place for the values that must agree everywhere: the seeds, the data directories and the duration
format. It sits outside the stages (models, datasets, training, measure), so all of them import it.
"""

import argparse
import math
from pathlib import Path

from chess_engine.paths import ROOT

#: Seed of every seeded sample (TRAIN, validation, test). The same seed gives the same positions.
SAMPLE_SEED = 42
#: Salt of the split hash and of the mate subsampling. Changing it changes the benchmark: keep it fixed.
SPLIT_SEED = 42

#: Raw Lichess shards and their sidecars, absolute so that any working directory finds them.
RAW_DIR = ROOT / "data" / "LichessPositions" / "raw"
SIDECAR_DIR = ROOT / "data" / "LichessPositions" / "sidecar"
#: Move-ranking test set: written by ``datasets.build_move_ranking``, read by ``measure``.
MOVE_RANKING_TABLE = ROOT / "data" / "LichessPositions" / "move_ranking" / "test.parquet"
#: Cache of encoded training batches, absolute like the rest.
CACHE_ROOT = ROOT / "data" / "cache"


def add_data_arguments(parser: argparse.ArgumentParser) -> None:
    """Add ``--raw`` and ``--sidecar``: the folders of the raw shards and of their sidecars.

    :param parser: Parser of a script that reads the shards.
    """
    parser.add_argument("--raw", type=Path, default=RAW_DIR, help="raw shards directory")
    parser.add_argument("--sidecar", type=Path, default=SIDECAR_DIR, help="sidecar directory")


def format_duration(seconds: float) -> str:
    """Format a duration as ``H:MM:SS``.

    :param seconds: Duration; negative values count as 0.
    :return: The text, or ``"?:??:??"`` if ``seconds`` is not finite.
    """
    if not math.isfinite(seconds):
        return "?:??:??"
    seconds = max(seconds, 0)
    return f"{int(seconds) // 3600}:{int(seconds) // 60 % 60:02d}:{int(seconds) % 60:02d}"
