"""Raw (lossless) Parquet export of the public Lichess evaluation database.

One row per database line, with the deepest evaluation exactly as stored (no sign change). The
perspective of ``cp``/``mate`` (see :func:`detect_perspective`) is
recorded in the metadata of every Parquet file under the ``perspective`` key. Its documentation does
not say whose point of view the numbers are from, so :func:`detect_perspective` measures it from
the data instead of assuming it.
"""

import json
from collections.abc import Iterable
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import chess
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from chess_lab.atomic import atomic_path

#: Rough piece values, used only to probe the perspective of ``cp`` (:func:`detect_perspective`).
PROBE_PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
}
WHITE, SIDE_TO_MOVE = "white", "side-to-move"
#: Records inspected to detect the perspective.
DETECTION_SAMPLE = 5000


def probe_material_balance(fen: str) -> int:
    """White material minus Black material, in pawns (kings excluded).

    :param fen: Position.
    :return: The balance, positive when White has more.
    """
    board = chess.Board(fen)
    return sum(
        PROBE_PIECE_VALUES.get(piece.piece_type, 0) * (1 if piece.color == chess.WHITE else -1)
        for piece in board.piece_map().values()
    )


def detect_perspective(records: Iterable[dict[str, Any]]) -> str:
    """Find out whether ``cp`` is from White's or from the side to move's point of view.

    Looks at positions where Black is to move: if ``cp`` grows with White's material advantage
    the numbers are from White's point of view, if it shrinks they are from Black's (the side to
    move's).

    :param records: Records with at least ``fen`` and ``cp`` (``cp`` None for mates).
    :return: :data:`WHITE` or :data:`SIDE_TO_MOVE`.
    :raises ValueError: If there is not enough data to decide.
    """
    cps, balances = [], []
    for record in records:
        if record["cp"] is None or " b " not in f" {record['fen']} ":
            continue
        cps.append(record["cp"])
        balances.append(probe_material_balance(record["fen"]))
    if len(cps) < 50 or np.std(balances) == 0 or np.std(cps) == 0:
        raise ValueError("not enough Black-to-move positions to detect the perspective")
    correlation = np.corrcoef(cps, balances)[0, 1]
    return WHITE if correlation > 0 else SIDE_TO_MOVE


#: Largest ``knodes`` that fits the ``int32`` column; bigger values are clamped.
INT32_MAX = 2**31 - 1

RAW_COLUMNS = (
    "fen",
    "cp",
    "mate",
    "depth",
    "knodes",
    "best_move",
    "n_evals",
    "n_pvs",
)
RAW_SCHEMA = pa.schema(
    [
        ("fen", pa.string()),
        ("cp", pa.int16()),
        ("mate", pa.int16()),
        ("depth", pa.int16()),
        ("knodes", pa.int32()),
        ("best_move", pa.string()),
        ("n_evals", pa.uint8()),
        ("n_pvs", pa.uint8()),
    ]
)
#: Rows per Parquet row group.
ROW_GROUP_SIZE = 100_000


def parse_raw_record(line: str, min_depth: int = 0) -> dict[str, Any] | None:
    """Extract the deepest evaluation of a database line, keeping its metadata.

    :param line: One JSON line of the database.
    :param min_depth: Shallowest depth accepted; a line whose deepest evaluation is shallower is
        unusable.
    :return: Dict with the :data:`RAW_COLUMNS` keys (``cp`` and ``mate`` as in the database,
        exactly one of them not None), or None if the line has no usable evaluation. Ties in
        depth are broken by ``knodes``.
    """
    try:
        record = json.loads(line)
        evals = record["evals"]
        best = max(evals, key=lambda e: (e["depth"], e.get("knodes", 0)))
        if best["depth"] < min_depth:
            return None
        pvs = best["pvs"]
        principal = pvs[0]
        cp, mate = principal.get("cp"), principal.get("mate")
        if (cp is None) == (mate is None):
            return None
        moves = principal.get("line", "").split()
        return {
            "fen": record["fen"],
            "cp": cp,
            "mate": mate,
            "depth": best["depth"],
            "knodes": min(best.get("knodes", 0), INT32_MAX),
            "best_move": moves[0] if moves else None,
            "n_evals": min(len(evals), 255),
            "n_pvs": min(len(pvs), 255),
        }
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        return None


def is_legal_position(fen: str) -> bool:
    """Tell whether a FEN is a legal standard-chess position (``chess.Board.is_valid``).

    :param fen: Position as stored in the database.
    :return: False for unparsable FENs and for positions such as Chess960 setups or boards with
        more than 32 pieces.
    """
    try:
        return chess.Board(fen).is_valid()
    except ValueError:
        return False


def parse_chunk(lines: list[str], min_depth: int = 0) -> tuple[pa.Table, int, int]:
    """Parse lines and keep the legal positions (the unit of work of the parallel conversion).

    :param lines: Lines of the database.
    :param min_depth: Shallowest depth accepted (see :func:`parse_raw_record`).
    :return: Table of the kept records, number of unusable lines and number of lines whose
        position is not legal (see :func:`is_legal_position`).
    """
    records, unusable, illegal = [], 0, 0
    for line in lines:
        record = parse_raw_record(line, min_depth)
        if record is None:
            unusable += 1
        elif is_legal_position(record["fen"]):
            records.append(record)
        else:
            illegal += 1
    return to_table(records), unusable, illegal


def to_table(records: list[dict[str, Any]]) -> pa.Table:
    """Build an Arrow table with :data:`RAW_SCHEMA` from parsed records.

    :param records: Records from :func:`parse_raw_record`.
    :return: The table (raises ``pyarrow.ArrowInvalid`` if a value overflows its dtype).
    """
    columns = {name: [r[name] for r in records] for name in RAW_COLUMNS}
    return pa.table(columns, schema=RAW_SCHEMA)


class _AbortedError(Exception):
    """Raised into the file context of a :class:`ShardWriter` that is abandoned."""


class ShardWriter:
    """Write one shard row group by row group (bounded memory), atomically.

    Data goes to a temporary file (:func:`chess_lab.atomic.atomic_path`) that is renamed on
    :meth:`close`, so a shard either exists complete or does not exist. Use it as a context
    manager: on an exception the writer is closed and the temporary file is removed.
    """

    def __init__(self, path: Path):
        """Open the temporary file.

        :param path: Final ``.parquet`` path.
        """
        self.path = path
        self._stack = ExitStack()
        try:
            self.temporary = self._stack.enter_context(atomic_path(path))
            self.writer = self._stack.enter_context(
                pq.ParquetWriter(
                    self.temporary, RAW_SCHEMA, compression="zstd", write_statistics=True
                )
            )
        except BaseException as error:
            self._stack.__exit__(type(error), error, error.__traceback__)
            raise

    def __enter__(self) -> "ShardWriter":
        """Use the writer in a ``with`` block.

        :return: The writer itself.
        """
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        """Close the writer; on an exception also remove the temporary file."""
        self._stack.__exit__(exc_type, exc, traceback)

    def abort(self) -> None:
        """Close the writer and remove the temporary file without creating the shard."""
        error = _AbortedError()
        self._stack.__exit__(_AbortedError, error, None)

    def write(self, records: list[dict[str, Any]]) -> None:
        """Append a row group.

        :param records: Records from :func:`parse_raw_record`.
        """
        if records:
            self.write_table(to_table(records))

    def write_table(self, table: pa.Table) -> None:
        """Append a table as row groups.

        :param table: Table with :data:`RAW_SCHEMA`.
        """
        if table.num_rows:
            self.writer.write_table(table, row_group_size=ROW_GROUP_SIZE)

    def close(self, metadata: dict[str, Any]) -> None:
        """Store the metadata, close the file and move it into place.

        :param metadata: JSON-serializable values stored in the file metadata.
        """
        try:
            self.writer.add_key_value_metadata({k: json.dumps(v) for k, v in metadata.items()})
        except BaseException:
            self.abort()
            raise
        self._stack.close()


def write_shard(path: Path, records: list[dict[str, Any]], metadata: dict[str, Any]) -> None:
    """Write a whole shard from memory (see :class:`ShardWriter`).

    :param path: Final ``.parquet`` path.
    :param records: Records of the shard.
    :param metadata: JSON-serializable values stored in the file metadata.
    """
    with ShardWriter(path) as writer:
        writer.write(records)
        writer.close(metadata)


def list_shards(directory: Path) -> list[Path]:
    """The shards of a directory, in order.

    :param directory: Folder with the ``part-NNNNN.parquet`` shards (see :func:`shard_path`).
    :return: Their paths, sorted (empty if there are none).
    """
    return sorted(directory.glob("part-*.parquet"))


def shard_path(directory: Path, index: int) -> Path:
    """Path of the ``index``-th shard.

    :param directory: Output directory.
    :param index: Shard number, from 0.
    :return: ``directory/part-00000.parquet``-style path.
    """
    return directory / f"part-{index:05d}.parquet"


def read_metadata(path: Path) -> dict[str, Any]:
    """Read the metadata written by :func:`write_shard`.

    :param path: Shard path.
    :return: The decoded metadata dict.
    """
    raw = pq.read_metadata(path).metadata or {}
    return {key.decode(): json.loads(value) for key, value in raw.items() if key != b"ARROW:schema"}
