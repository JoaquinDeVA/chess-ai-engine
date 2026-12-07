"""Slow reference of the network inputs, in python-chess, for the parity tests of the core.

A position becomes a list of active input indices and their values, seen from the side to move: one
entry per piece (``type * 64 + square`` for the mover's, 384 more for the opponent's, the square
seen from the home rank of its colour), then the five threat inputs (``pst_threats``, :func:`active`).
The second family, ``pst_threats_kpz`` (:func:`active_kpz`), puts the pieces in four blocks by the
king of the view, adds the pawn structure (passed, isolated, doubled) and two king-zone inputs.
"""

from typing import List, Tuple

import chess

#: Material value of each piece type for the capture gains; the king outweighs any gain.
_ROLE_VALUE = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 100,
}
#: Number of threat inputs.
THREAT_COUNT = 5
_GAIN_SCALE = 9.0
_EN_PRISE_SCALE = 4.0


def _en_prise(board: chess.Board, attacker: chess.Color) -> Tuple[int, int]:
    """What ``attacker`` can win at once on the board as it stands.

    A piece (kings aside) of the other side that ``attacker`` attacks gains its value when no
    piece defends it, else its value minus that of the cheapest attacker when that is positive.
    Attacks are those of the board as it stands: no x-rays, pins or en passant.

    :param board: The position.
    :param attacker: The side that captures.
    :return: ``(best gain, number of pieces it wins something on)``.
    """
    best = count = 0
    for square in chess.scan_forward(board.occupied_co[not attacker] & ~board.kings):
        attackers = board.attackers_mask(attacker, square)
        if not attackers:
            continue
        target = _ROLE_VALUE[board.piece_type_at(square)]
        if board.attackers_mask(not attacker, square):
            cheapest = min(
                _ROLE_VALUE[board.piece_type_at(s)] for s in chess.scan_forward(attackers)
            )
            gain = target - cheapest
        else:
            gain = target
        if gain > 0:
            best = max(best, gain)
            count += 1
    return best, count


def _threat_entries(board: chess.Board, base: int) -> Tuple[List[int], List[float]]:
    """The five threat inputs, from ``base`` on.

    In order: the best capture of the side to move, the best capture of its rival (both over
    ``9``), the number of rival pieces the mover wins something on, the number of the mover's
    pieces the rival does (both over ``4``), and ``1`` when the mover is in check.

    :param board: The position.
    :param base: Index of the first threat entry.
    :return: Two parallel lists of :data:`THREAT_COUNT` entries.
    """
    mover_gain, mover_count = _en_prise(board, board.turn)
    rival_gain, rival_count = _en_prise(board, not board.turn)
    values = [
        mover_gain / _GAIN_SCALE,
        rival_gain / _GAIN_SCALE,
        mover_count / _EN_PRISE_SCALE,
        rival_count / _EN_PRISE_SCALE,
        1.0 if board.is_check() else 0.0,
    ]
    return list(range(base, base + THREAT_COUNT)), values


#: Piece inputs: the mover's block of 384, then the opponent's.
PIECE_INPUTS = 2 * 6 * 64
#: Number of inputs: the pieces and the threats.
INPUTS = PIECE_INPUTS + THREAT_COUNT


def active(board: chess.Board) -> Tuple[List[int], List[float]]:
    """The active inputs of ``board``: its pieces, then the threats.

    :param board: The position.
    :return: Two parallel lists, indices and values.
    """
    indices: List[int] = []
    for square, piece in board.piece_map().items():
        offset = (piece.piece_type - 1) * 64
        if piece.color != board.turn:
            offset += PIECE_INPUTS // 2
        oriented = chess.square_mirror(square) if piece.color == chess.BLACK else square
        indices.append(offset + oriented)
    threat_indices, threat_values = _threat_entries(board, PIECE_INPUTS)
    return indices + threat_indices, [1.0] * len(indices) + threat_values


#: Blocks of the piece rows of ``pst_threats_kpz``, by the king of the view.
KPZ_BUCKETS = 4
#: Piece rows, pawn-structure rows and dense inputs of ``pst_threats_kpz``.
KPZ_PIECE_INPUTS = KPZ_BUCKETS * PIECE_INPUTS
KPZ_PAWN_INPUTS = 3 * 2 * 64
KPZ_DENSE_BASE = KPZ_PIECE_INPUTS + KPZ_PAWN_INPUTS
KPZ_DENSE_COUNT = THREAT_COUNT + 2
#: Number of rows of the first layer of ``pst_threats_kpz``.
KPZ_INPUTS = KPZ_DENSE_BASE + KPZ_DENSE_COUNT
_ZONE_SCALE = 9.0


def _oriented(square: int, color: chess.Color) -> int:
    """``square`` seen from the home rank of ``color``."""
    return chess.square_mirror(square) if color == chess.BLACK else square


def king_bucket(board: chess.Board, view: chess.Color) -> int:
    """The block of the piece rows for the view of ``view``: its king seen from its home rank,
    f1-h1 is 0, a1-c1 is 1, d1-e1 is 2, anywhere else 3."""
    square = _oriented(board.king(view), view)
    if square in (chess.F1, chess.G1, chess.H1):
        return 0
    if square in (chess.A1, chess.B1, chess.C1):
        return 1
    if square in (chess.D1, chess.E1):
        return 2
    return 3


def pawn_kinds(board: chess.Board, color: chess.Color) -> List[List[int]]:
    """The pawns of ``color`` that are passed, isolated and doubled, as three lists of squares.

    Passed: no rival pawn on its file or a neighbouring one, ahead of it from its colour's side.
    Isolated: no pawn of its own colour on a neighbouring file. Doubled: another of its colour on
    its file (all of them are listed).
    """
    own = list(board.pieces(chess.PAWN, color))
    rival = list(board.pieces(chess.PAWN, not color))
    step = 1 if color == chess.WHITE else -1
    kinds: List[List[int]] = [[], [], []]
    for square in own:
        file, rank = chess.square_file(square), chess.square_rank(square)
        near = {file - 1, file, file + 1}
        if not any(
            chess.square_file(q) in near and (chess.square_rank(q) - rank) * step > 0 for q in rival
        ):
            kinds[0].append(square)
        if not any(abs(chess.square_file(q) - file) == 1 for q in own):
            kinds[1].append(square)
        if sum(chess.square_file(q) == file for q in own) > 1:
            kinds[2].append(square)
    return kinds


def _king_zone(board: chess.Board, color: chess.Color) -> List[int]:
    """The king of ``color`` and the squares it attacks."""
    king = board.king(color)
    return [king, *board.attacks(king)]


def active_kpz(board: chess.Board) -> Tuple[List[int], List[float], int]:
    """The active inputs of ``board`` as ``pst_threats_kpz`` has them, for the side to move.

    In order: the pieces from the highest square down, in the block of the mover's king
    (``bucket * 768 + `` the row of ``pst_threats``); the pawn structure, by kind, the mover's
    pawns before the rival's, from the highest square down (``3072 + kind * 128 + 64`` for the
    rival's ``+`` the square seen from the home rank of the pawn's colour); then the five threats
    and two king-zone inputs: the squares of the mover's king zone that the rival attacks and
    those of the rival's that the mover attacks, each over 9.

    :param board: The position.
    :return: Indices, values and the block of the king of the rival's view.
    """
    mover, rival = board.turn, not board.turn
    bucket = king_bucket(board, mover)
    indices: List[int] = []
    for square, piece in sorted(board.piece_map().items(), reverse=True):
        offset = (piece.piece_type - 1) * 64
        if piece.color != mover:
            offset += PIECE_INPUTS // 2
        indices.append(bucket * PIECE_INPUTS + offset + _oriented(square, piece.color))
    kinds = {color: pawn_kinds(board, color) for color in (mover, rival)}
    for kind in range(3):
        for color in (mover, rival):
            for square in sorted(kinds[color][kind], reverse=True):
                row = KPZ_PIECE_INPUTS + kind * 128 + (64 if color != mover else 0)
                indices.append(row + _oriented(square, color))
    pieces = len(indices)
    threat_indices, values = _threat_entries(board, KPZ_DENSE_BASE)
    zones = [
        sum(board.is_attacked_by(rival, q) for q in _king_zone(board, mover)),
        sum(board.is_attacked_by(mover, q) for q in _king_zone(board, rival)),
    ]
    values = [1.0] * pieces + values + [count / _ZONE_SCALE for count in zones]
    indices += threat_indices + [KPZ_DENSE_BASE + THREAT_COUNT, KPZ_DENSE_BASE + THREAT_COUNT + 1]
    return indices, values, king_bucket(board, rival)
