"""Splitting and encoding of the Stockfish evaluation dataset."""

import zlib

import numpy as np
import pandas as pd

from chess_lab.defaults import SPLIT_SEED

TRAIN, VALIDATION, TEST = 0, 1, 2

#: Default benchmark split: 10% test, 10% validation, 80% train.
DEFAULT_TEST_FRACTION = 0.10
DEFAULT_VALIDATION_FRACTION = 0.10


def assign_split(
    fens: pd.Series,
    test_fraction: float = DEFAULT_TEST_FRACTION,
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION,
    seed: int = SPLIT_SEED,
) -> np.ndarray:
    """Assign every position to train / validation / test by hashing its FEN.

    The assignment depends only on the position itself, so it does not change with the row
    order, with ``max_rows`` or with the size of the file: a model can never be evaluated on
    a position it was trained on, whichever subset of the data was used for training.

    :param fens: FEN strings.
    :param test_fraction: Share of positions in the test split.
    :param validation_fraction: Share of positions in the validation split.
    :param seed: Salt of the hash.
    :raises ValueError: If a fraction is negative or they add up to more than 1.
    :return: Integer array with :data:`TRAIN`, :data:`VALIDATION` or :data:`TEST` per position.
    """
    if test_fraction < 0 or validation_fraction < 0 or test_fraction + validation_fraction > 1:
        raise ValueError(
            f"invalid fractions: test {test_fraction}, validation {validation_fraction} "
            "(each must be >= 0 and their sum <= 1)"
        )
    buckets = np.fromiter(
        (zlib.crc32(f"{seed}:{fen}".encode()) % 10_000 for fen in fens),
        dtype=np.int64,
        count=len(fens),
    )
    test_limit = round(test_fraction * 10_000)
    validation_limit = test_limit + round(validation_fraction * 10_000)
    split = np.full(len(fens), TRAIN, dtype=np.int8)
    split[buckets < validation_limit] = VALIDATION
    split[buckets < test_limit] = TEST
    return split
