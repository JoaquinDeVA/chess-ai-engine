"""Parity of the core encoder (``_core.encode_many``) with its reference, ``reference.py``."""

from pathlib import Path

import chess
import numpy as np
import pytest

from chess_engine import _core
from tests.conftest import random_positions
from tests.core.reference import INPUTS, PIECE_INPUTS, active

#: Edge cases first (bare kings, both castlings, nine queens, a full pawn rank, en passant), then
#: positions reached by random play; versioned so that the test does not depend on the generator.
FENS = (Path(__file__).parents[1] / "data" / "encoder_fens.txt").read_text().split("\n")[:-1]


def test_the_fen_file_has_over_a_thousand_positions():
    assert len(FENS) >= 1000


@pytest.mark.slow  # python-chess encodes each position at ~100 us
def test_the_core_encodes_every_position_like_python():
    index, threats = _core.encode_many(FENS)
    assert index.shape == (len(FENS), _core.MAX_ENTRIES)
    assert threats.shape == (len(FENS), _core.THREAT_INPUTS)
    for row, fen in enumerate(FENS):
        indices, wanted = active(chess.Board(fen))
        padding = [0] * (_core.MAX_ENTRIES - len(indices))
        assert index[row].tolist() == [i + 1 for i in indices] + padding, fen
        values = [1.0] * (len(indices) - _core.THREAT_INPUTS) + threats[row].tolist()
        assert np.allclose(values, wanted, rtol=1e-6, atol=0), fen


def test_an_illegal_fen_is_a_value_error():
    with pytest.raises(ValueError):
        _core.encode_many(["not a fen"])


def test_the_sizes_of_the_reference_are_those_of_the_core():
    assert (INPUTS, PIECE_INPUTS) == (_core.INPUTS, _core.PIECE_INPUTS)
    for board in random_positions(200, seed=21):
        assert len(active(board)[0]) <= _core.MAX_ENTRIES


def test_the_reference_is_mirror_symmetric():
    for board in random_positions(30, seed=7):
        got = sorted(zip(*active(board), strict=True))
        want = sorted(zip(*active(board.mirror()), strict=True))
        assert [i for i, _ in got] == [i for i, _ in want]
        assert [v for _, v in got] == pytest.approx([v for _, v in want])
