"""Parity of the core encoder (``_core.encode_many``) with its reference, ``reference.py``."""

from pathlib import Path

import chess
import numpy as np
import pytest

from chess_engine import _core
from tests.conftest import random_positions
from tests.core.reference import (
    INPUTS,
    KPZ_BUCKETS,
    KPZ_DENSE_COUNT,
    KPZ_INPUTS,
    KPZ_PAWN_INPUTS,
    KPZ_PIECE_INPUTS,
    PIECE_INPUTS,
    THREAT_COUNT,
    active,
    active_kpz,
)

#: The two families of inputs by their ``features`` name, each with the reference of its encoder.
FAMILIES = ("pst_threats", "pst_threats_kpz")


def reference(features: str, board: chess.Board) -> tuple[list[int], list[float], int]:
    """The reference of the family ``features``: indices, values and the rival's king block."""
    if features == "pst_threats_kpz":
        return active_kpz(board)
    indices, values = active(board)
    return indices, values, 0


#: Edge cases first (bare kings, both castlings, nine queens, a full pawn rank, en passant), then
#: positions reached by random play; versioned so that the test does not depend on the generator.
FENS = (Path(__file__).parents[1] / "data" / "encoder_fens.txt").read_text().split("\n")[:-1]

#: Rules of the king block and of the pawn structure that a random game seldom reaches together.
KPZ_FENS = [
    "r3k2r/pppq1ppp/2npbn2/2b5/2B1P3/2NP1N2/PPP2PPP/R3K2R w KQkq - 0 1",  # nobody has castled
    "2kr3r/pppq1ppp/2npbn2/2b5/2B1P3/2NP1N2/PPP2PPP/R4RK1 b - - 0 1",  # long vs short castling
    "r4rk1/ppp2ppp/2npbn2/1B6/4P3/2NP1N2/PPP2PPP/2KR3R w - - 0 1",  # the other way round
    "8/8/3k4/8/8/4K3/8/8 w - - 0 1",  # both kings off their home rank: block 3
    "4k3/1p4p1/3p4/3P4/3P4/8/PP5P/4K3 w - - 0 1",  # doubled, isolated and blocked pawns
    "4k3/p7/2p5/4P3/8/8/8/4K3 w - - 0 1",  # passed and isolated pawns of both colours
    "4k3/8/8/pP6/PpP5/8/8/4K3 b - a3 0 1",  # doubled and isolated pawns, en passant
    "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",  # en passant available
    "8/P6k/8/8/8/8/6p1/K7 w - - 0 1",  # a promotion ahead for each side
    "1r2k3/P7/8/8/8/8/p7/4K1R1 w - - 0 1",  # promotion with capture ahead
    "6k1/5ppp/8/8/8/8/5PPP/6K1 b - - 0 1",  # both castled short, black to move
    "4k3/pppppppp/8/8/8/8/PPPPPPPP/4K3 w - - 0 1",  # sixteen pawns, no structure
]


def test_the_fen_file_has_over_a_thousand_positions():
    assert len(FENS) >= 1000


@pytest.mark.parametrize("features", FAMILIES)
def test_the_core_encodes_the_rare_cases_like_python(features):
    check(features, KPZ_FENS)


@pytest.mark.slow  # python-chess encodes each position at ~100 us
@pytest.mark.parametrize("features", FAMILIES)
def test_the_core_encodes_every_position_like_python(features):
    check(features, FENS)


def check(features: str, fens: list[str]) -> None:
    sizes = _core.FEATURE_SETS[features]
    index, dense, rival_bucket = _core.encode_many(fens, features)
    assert index.shape == (len(fens), sizes["max_entries"])
    assert dense.shape == (len(fens), sizes["dense_inputs"])
    assert rival_bucket.shape == (len(fens),) and rival_bucket.dtype == np.uint8
    for row, fen in enumerate(fens):
        indices, wanted, rival = reference(features, chess.Board(fen))
        padding = [0] * (sizes["max_entries"] - len(indices))
        assert index[row].tolist() == [i + 1 for i in indices] + padding, fen
        values = [1.0] * (len(indices) - sizes["dense_inputs"]) + dense[row].tolist()
        assert np.allclose(values, wanted, rtol=1e-6, atol=0), fen
        assert rival_bucket[row] == rival, fen


def test_an_illegal_fen_is_a_value_error():
    with pytest.raises(ValueError):
        _core.encode_many(["not a fen"])


@pytest.mark.parametrize("features", FAMILIES)
def test_more_than_32_pieces_is_a_value_error(features):
    fen = "rnbqkbnr/pppppppp/pppppppp/8/8/PPPPPPPP/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    with pytest.raises(ValueError, match="too many"):
        _core.encode_many([fen], features)


def test_an_unknown_features_name_is_a_value_error():
    with pytest.raises(ValueError, match="pst_threats_kpz"):
        _core.encode_many([chess.STARTING_FEN], "pst_slotted")


def test_the_default_is_the_family_that_plays():
    fens = FENS[:20]
    assert all(
        np.array_equal(a, b)
        for a, b in zip(
            _core.encode_many(fens), _core.encode_many(fens, _core.FEATURES), strict=True
        )
    )


def test_the_sizes_of_the_reference_are_those_of_the_core():
    assert (INPUTS, PIECE_INPUTS) == (_core.INPUTS, _core.PIECE_INPUTS)
    assert _core.FEATURE_SETS[_core.FEATURES] == {
        "inputs": _core.INPUTS,
        "piece_inputs": _core.PIECE_INPUTS,
        "pawn_inputs": 0,
        "dense_inputs": THREAT_COUNT,
        "max_entries": _core.MAX_ENTRIES,
        "buckets": 1,
    }
    assert _core.FEATURE_SETS["pst_threats_kpz"] == {
        "inputs": KPZ_INPUTS,
        "piece_inputs": KPZ_PIECE_INPUTS,
        "pawn_inputs": KPZ_PAWN_INPUTS,
        "dense_inputs": KPZ_DENSE_COUNT,
        "max_entries": 32 + 3 * 16 + KPZ_DENSE_COUNT,
        "buckets": KPZ_BUCKETS,
    }
    for board in random_positions(200, seed=21):
        assert len(active(board)[0]) <= _core.MAX_ENTRIES
        assert len(active_kpz(board)[0]) <= _core.FEATURE_SETS["pst_threats_kpz"]["max_entries"]


@pytest.mark.parametrize("features", FAMILIES)
def test_the_reference_is_mirror_symmetric(features):
    for board in random_positions(30, seed=7):
        got = sorted(zip(*reference(features, board)[:2], strict=True))
        want = sorted(zip(*reference(features, board.mirror())[:2], strict=True))
        assert [i for i, _ in got] == [i for i, _ in want]
        assert [v for _, v in got] == pytest.approx([v for _, v in want])
        assert reference(features, board)[2] == reference(features, board.mirror())[2]
