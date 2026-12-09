"""Data representation: how Stockfish evaluations become training targets.

Raw evaluations (``cp`` / ``mate``) are always from **White's point of view**; a row has either
``cp`` or ``mate`` (the other is NaN). A :class:`Representation` fixes the slope of the target
(win probability) and which positions are kept; the target is always
the score of the player to move.
"""

import math
import zlib
from dataclasses import asdict, dataclass

import chess
import numpy as np
import pandas as pd

from chess_lab.defaults import SPLIT_SEED

#: Slope of the Lichess win-probability curve (``1 / (1 + exp(-k * cp))``).
LICHESS_K = 0.00368208

#: Salt of the hash that picks the mates kept by :func:`keep_mate_rows`.
_MATE_SALT = "mate-keep"

#: Fields of the representation that earlier versions wrote, with the only value they could take.
_OLD_FIELDS = {"scale": "winprob", "filter": "quiet", "perspective": "side_to_move"}

#: Default share of the mate positions kept in training (the 100 % variant needs ``--tag``).
DEFAULT_MATE_KEEP = 0.10


def mates_suffix(mate_keep: float) -> str:
    """Name suffix of a representation whose mate share is not the default, e.g. ``"-mates5"``.

    :param mate_keep: Share of the mates kept, in ``(0, 1]``; 1 keeps them all.
    :return: ``""`` when ``mate_keep`` is :data:`DEFAULT_MATE_KEEP`; otherwise
        ``"-mates{100 * mate_keep}"`` (``"-mates100"`` when every mate is kept).
    """
    return "" if mate_keep == DEFAULT_MATE_KEEP else f"-mates{100 * mate_keep:g}"


def validate_mate_keep(mate_keep: float) -> None:
    """Check the share of mate positions kept.

    :param mate_keep: Share in ``(0, 1]``; 1 keeps every mate.
    :raises ValueError: If it is outside ``(0, 1]``.
    """
    if not 0.0 < mate_keep <= 1.0:
        raise ValueError(f"mate_keep must be in (0, 1], got {mate_keep}")


@dataclass(frozen=True)
class Representation:
    """Choice of target, seen from the player to move. Training always uses the quiet positions (see :func:`is_quiet`).

    :param k: Slope of the logistic curve. It is the scale of the targets, not the one of the engine's
        centipawns (``400 / ln 10`` per logit, see ``SCORE_PER_LOGIT`` in ``rust/src/eval/accumulator/logit.rs``).
    :param mate_keep: Share of the mate positions kept in the training data, in ``(0, 1]``
        (see :func:`keep_mate_rows`); 1 keeps them all. Defaults to :data:`DEFAULT_MATE_KEEP`.
    """

    k: float = LICHESS_K
    mate_keep: float = DEFAULT_MATE_KEEP

    def __post_init__(self) -> None:
        if not (math.isfinite(self.k) and self.k > 0):
            raise ValueError(f"k must be finite and positive, got {self.k}")
        validate_mate_keep(self.mate_keep)

    @property
    def name(self) -> str:
        """Short identifier, e.g. ``"winprob-k0.00368-stm-quiet"`` (the default mate share).

        Another mate share adds a suffix: ``-mates5`` for 5 %, ``-mates100`` for all of them. The
        ``stm`` (side to move) part is kept so that the names of the saved caches and models stay
        valid.
        """
        return f"winprob-k{self.k:.5f}-stm-quiet{mates_suffix(self.mate_keep)}"

    def to_dict(self) -> dict:
        """Fields as a plain dictionary.

        :return: ``{"k": ..., "mate_keep": ...}``.
        """
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Representation":
        """Build a representation from a dictionary.

        :param d: Dictionary produced by :meth:`to_dict`. The ``"scale": "winprob"``,
            ``"filter": "quiet"`` and ``"perspective": "side_to_move"`` entries, written by earlier
            versions (the model cards keep them), are ignored.
        :return: The equivalent representation.
        :raises ValueError: If one of those entries has another value, or a key is unknown.
        """
        fields = dict(d)
        for key, only in _OLD_FIELDS.items():
            if fields.pop(key, only) != only:
                raise ValueError(f"only the {only} {key} exists")
        unknown = set(fields) - {"k", "mate_keep"}
        if unknown:
            raise ValueError(f"unknown representation fields: {sorted(unknown)}")
        return cls(**fields)


def white_score(cp: np.ndarray, mate: np.ndarray, rep: Representation) -> np.ndarray:
    """Expected score for White in ``[0, 1]``.

    :param cp: Centipawns, White's point of view (NaN on mate rows).
    :param mate: Moves to mate, positive when White mates (NaN on non-mate rows).
    :param rep: Representation, whose ``k`` is the slope of the logistic curve.
    :return: Mates give ``1.0`` (White mates) or ``0.0``; the rest the logistic of ``cp``.
    """
    cp = np.asarray(cp, dtype=np.float64)
    mate = np.asarray(mate, dtype=np.float64)
    is_mate = ~np.isnan(mate)
    safe_cp = np.where(np.isnan(cp), 0.0, cp)
    score = 1.0 / (1.0 + np.exp(-rep.k * safe_cp))
    return np.where(is_mate, (mate > 0).astype(np.float64), score)


def target(
    cp: np.ndarray, mate: np.ndarray, white_to_move: np.ndarray, rep: Representation
) -> np.ndarray:
    """Training target under ``rep``.

    :param cp: Centipawns, White's point of view.
    :param mate: Moves to mate, White's point of view.
    :param white_to_move: Boolean array, True where White is to move.
    :param rep: Representation.
    :return: :func:`white_score`, as ``1 - s`` where Black moves (the score of the player to
        move).
    """
    score = white_score(cp, mate, rep)
    return np.where(np.asarray(white_to_move, dtype=bool), score, 1.0 - score)


def is_quiet(board: chess.Board, best_move: "str | float | None") -> bool:
    """Whether a position is quiet.

    :param board: The position.
    :param best_move: Best move in UCI notation; None, NaN, ``""`` and ``"(none)"`` mean unknown.
    :return: True if not in check and the best move is neither a capture nor a promotion.
    """
    if board.is_check():
        return False
    if best_move is None or pd.isna(best_move) or best_move in ("", "(none)"):
        return True
    move = chess.Move.from_uci(best_move)
    return not (board.is_capture(move) or move.promotion is not None)


def keep_mate_rows(fens: pd.Series, mate_keep: float, seed: int = SPLIT_SEED) -> np.ndarray:
    """Which mate positions to keep when only a share ``mate_keep`` of them is wanted.

    Each FEN gets a CRC32 hash (salted with ``seed``) mapped to ``[0, 1)``; it is kept when the
    hash is below ``mate_keep``. The kept set of a smaller share is therefore a subset of a larger
    one. The mask covers every given row: the caller keeps the non-mate rows itself.

    :param fens: FENs of the mate positions (any iterable of strings).
    :param mate_keep: Share to keep, in ``(0, 1]``.
    :param seed: Salt of the hash.
    :return: Boolean array, one entry per FEN.
    :raises ValueError: If ``mate_keep`` is outside ``(0, 1]``.
    """
    validate_mate_keep(mate_keep)
    salt = f"{_MATE_SALT}:{seed}:"
    hashes = np.fromiter((zlib.crc32(f"{salt}{fen}".encode()) for fen in fens), dtype=np.float64)
    return hashes / 2.0**32 < mate_keep
