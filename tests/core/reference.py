"""Slow reference of the network inputs, in python-chess, for the parity tests of the core.

A position becomes a list of active input indices and their values, seen from the side to move: one
entry per piece (``type * 64 + square`` for the mover's, 384 more for the opponent's, the square
seen from the home rank of its colour), then the five threat inputs.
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
