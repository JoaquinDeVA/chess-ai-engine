"""Which split each position of the shards is in, and the splits of the positions next to one."""

from collections.abc import Sequence
from pathlib import Path

import chess
import numpy as np
import pyarrow.parquet as pq

from .book import fen_key, position_key
from .fen_index import hash_keys, lookup, sorted_index
from .raw_shards import list_shards
from .sidecar import sidecar_path
from .split import TRAIN


def load_index(raw_dir: Path, sidecar_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Hash and split of every row of the shards.

    :param raw_dir: Folder with the ``part-*.parquet`` shards.
    :param sidecar_dir: Folder with their ``part-*.sidecar.parquet`` files.
    :return: ``(hashes, splits)`` sorted by hash; the hash is Python's string hash, valid only in
        this process. The hash is of the :func:`~chess_lab.datasets.book.fen_key` of each FEN, as
        :func:`child_splits` looks it up.
    :raises ValueError: If there are no shards, or a sidecar does not have one row per shard row.
    """
    hashes, splits = [], []
    shards = list_shards(raw_dir)
    if not shards:
        raise ValueError(f"no shards in {raw_dir}")
    for shard in shards:
        side = pq.read_table(sidecar_path(shard, sidecar_dir), columns=["split"])
        fens = pq.read_table(shard, columns=["fen"])["fen"].to_pylist()
        if len(fens) != side.num_rows:
            raise ValueError(
                f"{shard.name} has {len(fens)} rows but its sidecar has {side.num_rows}"
            )
        hashes.append(hash_keys([fen_key(fen) for fen in fens]))
        splits.append(side["split"].to_numpy().astype(np.int8))
    return sorted_index(hashes, splits)


def child_splits(hashes: np.ndarray, splits: np.ndarray, board: chess.Board) -> np.ndarray:
    """Split of the position after each legal move, or -1 where it is not in the data.

    :param hashes: Sorted hashes of the index.
    :param splits: Splits in the same order.
    :param board: Position whose children are looked up; left as it was.
    :return: One value per legal move.
    """
    keys = []
    for move in list(board.legal_moves):
        board.push(move)
        keys.append(position_key(board))
        board.pop()
    return lookup(hashes, splits, keys, -1)


def has_train_child(hashes: np.ndarray, splits: np.ndarray, fens: Sequence[str]) -> np.ndarray:
    """Whether each position has a position one legal move away that is in train.

    :param hashes: Sorted hashes of the index.
    :param splits: Splits in the same order.
    :param fens: Positions to examine.
    :return: Boolean array, one per position.
    """
    found = (child_splits(hashes, splits, chess.Board(fen)) == TRAIN for fen in fens)
    return np.fromiter((bool(train.any()) for train in found), dtype=bool, count=len(fens))
