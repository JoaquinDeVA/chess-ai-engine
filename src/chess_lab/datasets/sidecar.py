"""Sidecar of the raw shards (split, quiet flag, side to move) and samplers over them.

The sidecar of ``part-NNNNN.parquet`` is ``part-NNNNN.sidecar.parquet``: same rows in the same
order and the same row-group layout, so a row group of the shard pairs with the same row group of
its sidecar and the samplers read only what they need.
"""

import hashlib
import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path

import chess
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from chess_lab.atomic import atomic_path
from chess_lab.defaults import CACHE_ROOT, SAMPLE_SEED, SPLIT_SEED
from chess_lab.models.target import is_quiet, keep_mate_rows, validate_mate_keep

from .raw_shards import list_shards
from .split import (
    DEFAULT_TEST_FRACTION,
    DEFAULT_VALIDATION_FRACTION,
    TEST,
    assign_split,
)

SIDECAR_SCHEMA = pa.schema(
    [("split", pa.int8()), ("quiet", pa.bool_()), ("white_to_move", pa.bool_())]
)
#: Columns returned by the samplers; ``depth`` is the raw search depth of the evaluation.
SAMPLE_COLUMNS = ["fen", "cp", "mate", "best_move", "quiet", "white_to_move", "depth"]
_RAW_COLUMNS = ("fen", "cp", "mate", "best_move", "depth")
#: Columns of the training batches: the ones ``encode_frame`` uses.
BATCH_COLUMNS = ["fen", "cp", "mate", "white_to_move"]


def sidecar_path(shard: Path, out_dir: Path) -> Path:
    """Path of the sidecar of a shard.

    :param shard: Raw shard path.
    :param out_dir: Sidecar directory.
    :return: ``out_dir/<shard stem>.sidecar.parquet``.
    """
    return out_dir / f"{shard.stem}.sidecar.parquet"


def build_sidecar(shard: Path, out_dir: Path) -> Path:
    """Compute the sidecar of a shard, streaming it by row group, atomically.

    :param shard: Raw shard.
    :param out_dir: Sidecar directory (created if missing).
    :return: Path of the sidecar, with the same rows and row groups as the shard.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    path = sidecar_path(shard, out_dir)
    source = pq.ParquetFile(shard)
    rows = 0
    with atomic_path(path) as temporary:
        with pq.ParquetWriter(temporary, SIDECAR_SCHEMA, compression="zstd") as writer:
            for group in range(source.num_row_groups):
                table = source.read_row_group(group, columns=["fen", "best_move"])
                fens, moves = table["fen"].to_pylist(), table["best_move"].to_pylist()
                boards = [chess.Board(fen) for fen in fens]
                writer.write_table(
                    pa.table(
                        {
                            "split": assign_split(pd.Series(fens)),
                            "quiet": [is_quiet(b, m) for b, m in zip(boards, moves, strict=True)],
                            "white_to_move": [b.turn == chess.WHITE for b in boards],
                        },
                        schema=SIDECAR_SCHEMA,
                    )
                )
                rows += table.num_rows
            writer.add_key_value_metadata(
                {"rows": json.dumps(rows), "source": json.dumps(shard.name)}
            )
    return path


def _open_pairs(raw_dir: Path, sidecar_dir: Path) -> list[tuple[pq.ParquetFile, pq.ParquetFile]]:
    """Open every shard with its sidecar, checking that they are aligned.

    :raises ValueError: If a sidecar is missing or its rows or row groups differ from the shard's.
    """
    pairs = []
    for shard in list_shards(raw_dir):
        side = sidecar_path(shard, sidecar_dir)
        if not side.exists():
            raise ValueError(f"missing sidecar for {shard.name}: {side}")
        raw_file, side_file = pq.ParquetFile(shard), pq.ParquetFile(side)
        raw_meta, side_meta = raw_file.metadata, side_file.metadata
        layout = [raw_meta.row_group(i).num_rows for i in range(raw_meta.num_row_groups)]
        side_layout = [side_meta.row_group(i).num_rows for i in range(side_meta.num_row_groups)]
        if layout != side_layout:
            raise ValueError(
                f"{shard.name}: sidecar has {side_meta.num_rows} rows, shard {raw_meta.num_rows}"
            )
        pairs.append((raw_file, side_file))
    return pairs


def _kept_mates(fens: np.ndarray, is_mate: np.ndarray, mate_keep: float) -> np.ndarray:
    """Rows kept by the mate undersampling: all non-mates, and the mates of :func:`keep_mate_rows`.

    :param fens: FENs of the rows.
    :param is_mate: Boolean array, True on the mate rows.
    :param mate_keep: Share of the mates to keep, in ``(0, 1]``.
    :return: Boolean array, one entry per row.
    """
    keep = np.ones(len(fens), dtype=bool)
    if mate_keep < 1.0:
        mates = np.flatnonzero(is_mate)
        keep[mates] = keep_mate_rows(fens[mates], mate_keep)
    return keep


@dataclass(frozen=True)
class Selection:
    """Rows of the raw shards that the samplers read: one split, quiet if asked, fewer mates.

    :param raw: Folder with the raw shards.
    :param sidecar: Folder with their sidecars.
    :param split: ``TRAIN``, ``VALIDATION`` or ``TEST``.
    :param quiet_only: Keep only the quiet positions.
    :param mate_keep: Share of the mate positions kept, in ``(0, 1]`` (see
        :func:`~chess_lab.models.target.keep_mate_rows`).
    :raises ValueError: If ``mate_keep`` is outside ``(0, 1]``.
    """

    raw: Path
    sidecar: Path
    split: int
    quiet_only: bool = False
    mate_keep: float = 1.0

    def __post_init__(self) -> None:
        validate_mate_keep(self.mate_keep)

    def keep(self, frame: pd.DataFrame) -> np.ndarray:
        """Rows of ``frame`` in the selection.

        :param frame: Rows with ``split``, ``quiet`` if :attr:`quiet_only`, and ``fen`` and
            ``mate`` if :attr:`mate_keep` is below 1.
        :return: Boolean array, one entry per row.
        """
        mask = frame["split"].to_numpy() == self.split
        if self.quiet_only:
            mask &= frame["quiet"].to_numpy(dtype=bool)
        if self.mate_keep < 1.0:
            fens = frame["fen"].to_numpy(dtype=object)
            mask &= _kept_mates(fens, frame["mate"].notna().to_numpy(), self.mate_keep)
        return mask


def _eligible(pair: tuple[pq.ParquetFile, pq.ParquetFile], selection: Selection) -> np.ndarray:
    """Row indices of a shard in ``selection``.

    Only the ``split`` and ``quiet`` columns of the sidecar are read; with ``mate_keep < 1`` the
    ``fen`` and ``mate`` columns of the shard are read too, and only the FENs of the mates of the
    split become Python strings.

    :param pair: Raw shard and its sidecar.
    :param selection: Rows wanted.
    :return: Row indices.
    """
    raw_file, side_file = pair
    frame = side_file.read(columns=["split", "quiet"]).to_pandas()
    rows = np.flatnonzero(replace(selection, mate_keep=1.0).keep(frame))
    if selection.mate_keep < 1.0:
        raw = raw_file.read(columns=["fen", "mate"])
        mates = rows[~pc.is_null(raw["mate"], nan_is_null=True).to_numpy()[rows]]
        kept = keep_mate_rows(raw["fen"].take(mates).to_pylist(), selection.mate_keep)
        rows = np.setdiff1d(rows, mates[~kept], assume_unique=True)
    return rows


def count_rows(selection: Selection) -> int:
    """Number of rows the samplers yield for ``selection``.

    :param selection: Rows wanted.
    :return: The row count (0 if there are no shards).
    :raises ValueError: If a shard and its sidecar differ.
    """
    return sum(
        len(_eligible(pair, selection)) for pair in _open_pairs(selection.raw, selection.sidecar)
    )


def _read_group(
    pair: tuple[pq.ParquetFile, pq.ParquetFile],
    group: int,
    raw_columns: tuple[str, ...] = _RAW_COLUMNS,
    side_columns: tuple[str, ...] = ("split", "quiet", "white_to_move"),
) -> pd.DataFrame:
    """One row group of a shard joined with the wanted columns of its sidecar."""
    raw_file, side_file = pair
    frame = raw_file.read_row_group(group, columns=list(raw_columns)).to_pandas()
    side = side_file.read_row_group(group, columns=list(side_columns)).to_pandas()
    for column in side_columns:
        frame[column] = side[column]
    return frame


def _group_bounds(raw_file: pq.ParquetFile) -> np.ndarray:
    """Cumulative row counts of the row groups, starting at 0."""
    meta = raw_file.metadata
    sizes = [meta.row_group(i).num_rows for i in range(meta.num_row_groups)]
    return np.concatenate([[0], np.cumsum(sizes)])


def load_sample(selection: Selection, n: int, seed: int = SAMPLE_SEED) -> pd.DataFrame:
    """Uniform random sample of ``n`` rows of ``selection``, without loading whole shards.

    Memory scales with one shard (the per-shard sample sizes are drawn from eligible counts). The
    sampling is uniform by row, so most row groups are read once per call: the cost is I/O.

    :param selection: Rows to sample from.
    :param n: Rows wanted (fewer are returned if the selection has fewer).
    :param seed: Seed of the sample; the same seed gives the same rows.
    :return: DataFrame with columns :data:`SAMPLE_COLUMNS`.
    :raises ValueError: If a sidecar is missing or misaligned with its shard.
    """
    pairs = _open_pairs(selection.raw, selection.sidecar)
    eligible = [_eligible(pair, selection).astype(np.int32) for pair in pairs]
    sizes = np.array([len(rows) for rows in eligible], dtype=np.int64)
    total = int(sizes.sum())
    rng = np.random.default_rng(seed)
    wanted = rng.multivariate_hypergeometric(sizes, min(n, total)) if total else sizes
    parts = []
    for pair, rows, count in zip(pairs, eligible, wanted, strict=True):
        if not count:
            continue
        local = np.sort(rng.choice(rows, size=int(count), replace=False))
        bounds = _group_bounds(pair[0])
        groups = np.searchsorted(bounds, local, side="right") - 1
        for group in np.unique(groups):
            frame = _read_group(pair, int(group))
            parts.append(frame.iloc[local[groups == group] - bounds[group]])
    if not parts:
        return pd.DataFrame(columns=SAMPLE_COLUMNS)
    frame = pd.concat(parts, ignore_index=True)
    return frame.iloc[rng.permutation(len(frame))][SAMPLE_COLUMNS].reset_index(drop=True)


def iter_batches(
    selection: Selection, batch_size: int, n: int | None, seed: int
) -> Iterator[pd.DataFrame]:
    """Stream shuffled batches of ``selection`` (shuffled shard order, shuffled within row groups).

    :param selection: Rows to stream.
    :param batch_size: Rows per batch (the last one may be smaller).
    :param n: Stop after this many rows in total, or None for one pass over the selection.
    :param seed: Seed of the shuffling.
    :return: Iterator of DataFrames with columns :data:`BATCH_COLUMNS`.
    :raises ValueError: If a sidecar is missing or misaligned with its shard.
    """
    pairs = _open_pairs(selection.raw, selection.sidecar)
    rng = np.random.default_rng(seed)
    if n == 0:
        return
    remaining = n
    side_columns = ("split", "white_to_move") + (("quiet",) if selection.quiet_only else ())
    buffer = None  # starts as the first non-empty frame, which keeps the native dtypes
    for shard_index in rng.permutation(len(pairs)):
        pair = pairs[shard_index]
        for group in rng.permutation(pair[0].num_row_groups):
            frame = _read_group(pair, int(group), ("fen", "cp", "mate"), side_columns)
            frame = frame[selection.keep(frame)]
            if frame.empty:
                continue
            frame = frame.iloc[rng.permutation(len(frame))][BATCH_COLUMNS]
            buffer = frame if buffer is None else pd.concat([buffer, frame], ignore_index=True)
            while len(buffer) >= batch_size:
                batch, buffer = buffer.iloc[:batch_size], buffer.iloc[batch_size:]
                if remaining is not None:
                    batch = batch.iloc[:remaining]
                    remaining -= len(batch)
                yield batch.reset_index(drop=True)
                if remaining == 0:
                    return
    if buffer is not None and len(buffer):
        yield buffer.iloc[:remaining].reset_index(drop=True)


def data_fingerprint(raw_dir: Path, sidecar_dir: Path) -> dict[str, int | str]:
    """Identity of the data a model is trained on: the shards and their sidecars.

    :param raw_dir: Directory with the raw shards.
    :param sidecar_dir: Directory with their sidecars.
    :return: ``{"shards": count, "sha12": first 12 hex digits of the hash of the names and sizes}``.
    """
    digest = hashlib.sha256()
    shards = list_shards(raw_dir)
    for shard in shards:
        for path in (shard, sidecar_path(shard, sidecar_dir)):
            size = path.stat().st_size if path.exists() else -1
            digest.update(f"{path.name}:{size}\n".encode())
    return {"shards": len(shards), "sha12": digest.hexdigest()[:12]}


#: Rows of the test sample that the accuracy and the move ranking are measured on.
TEST_SAMPLE_ROWS = 200_000


def sample_hash(fens: Iterable[str]) -> str:
    """Fingerprint of a test sample: the first 16 hex digits of the SHA-256 of its FENs, in order.

    The sample is the first rows of a seeded draw, so its identity is the list of positions and
    their order (``agreement_n`` and the cost section read the leading rows). It reads only the
    sample already in memory (0.03 s for 200,000 rows), and two cards with the same value were
    judged on the same positions however many shards the raw had.

    :param fens: Positions of the sample, in sample order.
    :return: 16 hex digits.
    """
    digest = hashlib.sha256()
    for fen in fens:
        digest.update(fen.encode())
        digest.update(b"\n")
    return digest.hexdigest()[:16]


def load_test_sample(raw_dir: Path, sidecar_dir: Path, root: Path = CACHE_ROOT) -> pd.DataFrame:
    """The fixed test sample: ``TEST_SAMPLE_ROWS`` positions of the test split, seeded.

    Drawing it reads almost every row group, so it is kept in ``root`` as
    ``test_sample-<key>-<sample hash>.parquet``. The key holds the data, the split and the size
    of the sample; a file whose positions do not give its hash is drawn again.

    :param raw_dir: Directory with the raw shards.
    :param sidecar_dir: Directory with their sidecars.
    :param root: Directory of the cache.
    :return: DataFrame with columns :data:`SAMPLE_COLUMNS`.
    """
    data = data_fingerprint(raw_dir, sidecar_dir)
    parts = (
        data["shards"],
        data["sha12"],
        SAMPLE_SEED,
        TEST_SAMPLE_ROWS,
        SPLIT_SEED,
        DEFAULT_TEST_FRACTION,
        DEFAULT_VALIDATION_FRACTION,
        SAMPLE_COLUMNS,
    )
    key = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:16]
    for path in root.glob(f"test_sample-{key}-*.parquet"):
        sample = pd.read_parquet(path)
        if path.stem.endswith(sample_hash(sample["fen"])):
            return sample
    sample = load_sample(Selection(raw_dir, sidecar_dir, TEST), TEST_SAMPLE_ROWS, seed=SAMPLE_SEED)
    with atomic_path(root / f"test_sample-{key}-{sample_hash(sample['fen'])}.parquet") as temporary:
        sample.to_parquet(temporary, index=False)
    return sample
