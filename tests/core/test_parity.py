"""Parity of the Rust core with the Python side: the dense reference of each network and the training graph."""

import chess
import numpy as np
import pytest

from chess_engine import _core
from chess_lab.models.definitions import KingPawnZoneModel, NeuralEvalModel
from chess_lab.models.target import Representation
from tests.conftest import SmallModel, mover_score, random_net, random_positions
from tests.core.reference import (
    INPUTS,
    KPZ_BUCKETS,
    KPZ_INPUTS,
    KPZ_PAWN_INPUTS,
    KPZ_PIECE_INPUTS,
    PIECE_INPUTS,
    active,
    active_kpz,
)
from tests.lab.models.positions import frame


def reference_bucket(model: NeuralEvalModel, board: chess.Board) -> int:
    """The output unit of ``board``: its pieces on the board, four counts per bucket of eight."""
    buckets = model.layers[-1][0].shape[1]
    return (len(board.piece_map()) - 1) * buckets // _core.MAX_OUTPUT_BUCKETS


def dense_logit(model: NeuralEvalModel, board: chess.Board) -> float:
    """Reference forward pass on a dense input vector, same weights as ``model``."""
    indices, values = active(board)
    x = np.zeros(INPUTS)
    for index, value in zip(indices, values, strict=True):
        x[index] += value
    w0, b0 = model.layers[0]
    h = np.clip(x @ w0 + b0, 0.0, 1.0)
    # the rival's view: every piece in the other block of its square; the dense entries have no
    # rival view
    rival = np.zeros_like(x)
    for index, value in zip(indices, values, strict=True):
        if index < PIECE_INPUTS:
            rival[(index + PIECE_INPUTS // 2) % PIECE_INPUTS] += value
    h = np.concatenate([h, np.clip(rival @ w0 + b0, 0.0, 1.0)])
    w1, b1 = model.layers[1]
    return float((h @ w1 + b1)[reference_bucket(model, board)])


#: One output, and the size of the model that plays (eight buckets).
BOTH_MODELS = [SmallModel, NeuralEvalModel]


@pytest.mark.parametrize("model_class", BOTH_MODELS)
def test_core_score_matches_a_dense_numpy_reference(model_class):
    model = random_net(seed=6, model_class=model_class)
    evaluator = model.evaluator()
    for board in random_positions(10, seed=8):
        assert evaluator.evaluate(board.fen(), board.turn) == pytest.approx(
            mover_score(dense_logit(model, board))
        )


def keras_logits(model: NeuralEvalModel, boards: list[chess.Board]) -> np.ndarray:
    """The logits of the training graph of ``model`` for ``boards``."""
    from chess_lab.training.epochs import FitConfig, encode_frame
    from chess_lab.training.neural import _assign, _keras_network, _padded, _training_keras

    family = _core.FEATURE_SETS[model.feature_set]
    network, parts = _keras_network(
        _training_keras(FitConfig.threads), [w.shape for w, _ in model.layers], family, 0.0
    )
    _assign(parts, model.layers)
    encoded = encode_frame(Representation(), frame(boards), model.feature_set)
    index, value, rival, _ = _padded(encoded, model.feature_set)
    return np.asarray(network.predict([index, value, rival], verbose=0)).reshape(-1)


@pytest.mark.parametrize("model_class", BOTH_MODELS)
def test_the_training_graph_computes_what_the_core_does(model_class):
    model = random_net(seed=5, model_class=model_class)
    boards = random_positions(40, seed=9)
    for board, logit in zip(boards, keras_logits(model, boards), strict=True):
        assert logit == pytest.approx(dense_logit(model, board), abs=1e-4)


def one_board_per_bucket() -> list[chess.Board]:
    """The start position with pieces removed: 3, 7, ..., 31 pieces, one in each of 8 buckets."""
    boards = []
    for pieces in range(3, 33, 4):
        board = chess.Board()
        for square in [s for s, p in board.piece_map().items() if p.piece_type != chess.KING][
            : 32 - pieces
        ]:
            board.remove_piece_at(square)
        boards.append(board)
    return boards


def test_every_output_bucket_is_read_alike_by_the_core_and_the_training_graph():
    model = random_net(seed=4, model_class=NeuralEvalModel)
    boards = one_board_per_bucket()
    assert [reference_bucket(model, b) for b in boards] == list(range(8))
    evaluator = model.evaluator()
    for board, logit in zip(boards, keras_logits(model, boards), strict=True):
        assert logit == pytest.approx(dense_logit(model, board), abs=1e-4)
        assert evaluator.evaluate(board.fen(), board.turn) == pytest.approx(
            mover_score(logit), abs=1e-5
        )


def boards_by_piece_count() -> list[chess.Board]:
    """From the start position, one board for each count of pieces from 32 down to the two kings."""
    boards, board = [], chess.Board()
    for _ in range(30):
        boards.append(board.copy())
        victim = next(s for s, p in board.piece_map().items() if p.piece_type != chess.KING)
        board.remove_piece_at(victim)
    boards.append(board.copy())
    return boards


@pytest.mark.parametrize("buckets", [1, 2, 4, 16, 32])
def test_the_core_picks_the_output_unit_by_pieces_for_any_number_of_buckets(buckets):
    model_class = type("Buckets", (SmallModel,), {"output_buckets": buckets})
    model = random_net(seed=2, model_class=model_class)
    evaluator = model.evaluator()
    boards = boards_by_piece_count()
    assert len({reference_bucket(model, b) for b in boards}) == min(buckets, len(boards))
    for board in boards:
        assert evaluator.evaluate(board.fen(), board.turn) == pytest.approx(
            mover_score(dense_logit(model, board))
        )


#: Rare cases of every input rule: the bare ones are the ones a random game seldom reaches.
EDGE_FENS = [
    "8/P6k/8/8/8/8/6p1/K7 w - - 0 1",  # a promotion ahead for each side
    "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",  # en passant available
    "4k3/8/8/8/8/8/8/QQQQKQQQ w - - 0 1",  # seven queens on the board
    "7k/8/8/8/8/8/QQQQQQQQ/QQQQKQQQ b - - 0 1",  # fifteen queens
    "4k3/8/8/8/8/8/8/NNN1K3 b - - 0 1",  # three knights, black to move
    "k7/8/8/8/8/8/8/7K w - - 0 1",  # kings in the corners
    "4k3/8/8/8/8/8/8/4K3 b - - 0 1",  # bare kings, black to move
    "4k3/pppp4/8/8/8/8/PPPPPPPP/4K3 w - - 0 1",  # columns with 0, 1 and 2 pawns
    "4k3/8/8/8/PPPP4/PPPP4/PPPP4/4K3 w - - 0 1",  # columns with 3 pawns
    "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",  # castling rights
    "r3k2r/8/8/8/8/8/8/R3K2R b Kq - 0 1",  # half of them, black to move
    "7k/8/8/8/8/8/8/K6R b - - 0 1",  # black in check, the king on the edge
]


@pytest.mark.parametrize("model_class", BOTH_MODELS)
def test_the_core_agrees_with_the_reference_on_the_rare_cases_of_every_input_rule(model_class):
    model = random_net(seed=7, model_class=model_class)
    evaluator = model.evaluator()
    for fen in EDGE_FENS:
        board = chess.Board(fen)
        assert evaluator.evaluate(fen, board.turn) == pytest.approx(
            mover_score(dense_logit(model, board)), abs=1e-6
        ), fen


@pytest.mark.parametrize("model_class", BOTH_MODELS)
def test_the_two_sides_score_a_position_as_complements(model_class):
    model = random_net(seed=3, model_class=model_class)
    evaluator = model.evaluator()
    for board in random_positions(20, seed=5):
        white = evaluator.evaluate(board.fen(), True)
        black = evaluator.evaluate(board.fen(), False)
        assert white + black == pytest.approx(1.0, abs=1e-6)


def kpz_logit(weights, board: chess.Board) -> float:
    """Dense forward pass of a ``pst_threats_kpz`` network: the rows of the rival's view are built
    from the mover's as the docstring of ``_core.encode_many`` says, so this checks that rule too."""
    (w0, b0), (w1, b1) = weights
    indices, values, rival_bucket = active_kpz(board)
    mover, rival = np.zeros(KPZ_INPUTS), np.zeros(KPZ_INPUTS)
    for index, value in zip(indices, values, strict=True):
        mover[index] += value
        if index < KPZ_PIECE_INPUTS:
            swapped = (index % 768 + 384) % 768
            rival[rival_bucket * 768 + swapped] += value
        elif index < KPZ_PIECE_INPUTS + KPZ_PAWN_INPUTS:
            rival[index - index % 128 + (index % 128 + 64) % 128] += value
    h = np.concatenate([np.clip(mover @ w0 + b0, 0.0, 1.0), np.clip(rival @ w0 + b0, 0.0, 1.0)])
    buckets = w1.shape[1]
    return float((h @ w1 + b1)[(len(board.piece_map()) - 1) * buckets // 32])


def test_the_core_scores_kpz_as_its_rows_say_with_the_rival_rows_derived_from_them():
    rng = np.random.default_rng(11)
    w0, b0 = rng.uniform(-0.5, 0.5, (KPZ_INPUTS, 16)), rng.uniform(-0.2, 0.2, 16)
    w1, b1 = rng.uniform(-0.5, 0.5, (32, 8)), rng.uniform(-0.2, 0.2, 8)
    evaluator = _core.Evaluator.network((w0, b0), (w1, b1), "pst_threats_kpz")
    assert KPZ_BUCKETS == _core.FEATURE_SETS["pst_threats_kpz"]["buckets"]
    boards = random_positions(40, seed=12) + [chess.Board(fen) for fen in EDGE_FENS]
    for board in boards:
        assert evaluator.evaluate(board.fen(), board.turn) == pytest.approx(
            mover_score(kpz_logit(((w0, b0), (w1, b1)), board)), abs=1e-5
        ), board.fen()


def test_a_network_must_have_the_rows_of_its_features():
    w0, b0 = np.zeros((INPUTS, 8)), np.zeros(8)
    w1, b1 = np.zeros((16, 1)), np.zeros(1)
    _core.Evaluator.network((w0, b0), (w1, b1))
    with pytest.raises(ValueError):
        _core.Evaluator.network((w0, b0), (w1, b1), "pst_threats_kpz")
    with pytest.raises(ValueError):
        _core.Evaluator.network((w0, b0), (w1, b1), "pst_slotted")


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_a_network_with_weights_that_are_not_finite_is_a_value_error(bad):
    w1, b1 = np.zeros((16, 1)), np.zeros(1)
    for where in ("weights", "bias"):
        w0, b0 = np.zeros((INPUTS, 8)), np.zeros(8)
        (w0 if where == "weights" else b0).flat[0] = bad
        with pytest.raises(ValueError, match="finite"):
            _core.Evaluator.network((w0, b0), (w1, b1))


def test_a_network_of_accumulator_width_0_is_a_value_error():
    with pytest.raises(ValueError, match="width"):
        _core.Evaluator.network(
            (np.zeros((INPUTS, 0)), np.zeros(0)), (np.zeros((0, 1)), np.zeros(1))
        )


#: Squares of the kings in each block of the piece rows: f1-h1, a1-c1, d1-e1 and anywhere else.
WHITE_KINGS = [chess.G1, chess.B1, chess.E1, chess.E4]
BLACK_KINGS = [chess.G8, chess.B8, chess.E8, chess.E5]
#: The other pieces, pawns first and with every structure: doubled (a2, a3, f6, f7), isolated
#: (a3, h7, c5), passed (c5, g3) and blocked.
PIECE_POOL = [
    (chess.A2, "P"), (chess.A3, "P"), (chess.C5, "P"), (chess.G3, "P"), (chess.F2, "P"),
    (chess.H2, "P"), (chess.D4, "P"), (chess.C2, "P"),
    (chess.H7, "p"), (chess.F7, "p"), (chess.F6, "p"), (chess.B7, "p"), (chess.D6, "p"),
    (chess.C7, "p"), (chess.G7, "p"), (chess.A6, "p"),
    (chess.D1, "Q"), (chess.A1, "R"), (chess.H1, "R"), (chess.C1, "B"), (chess.C3, "N"),
    (chess.F3, "N"), (chess.D3, "B"),
    (chess.D8, "q"), (chess.A8, "r"), (chess.H8, "r"), (chess.C8, "b"), (chess.C6, "n"),
    (chess.F8, "b"), (chess.H5, "n"),
]  # fmt: skip


def kpz_boards() -> list[chess.Board]:
    """Boards with each king in each of its four blocks, in each of the eight output buckets
    (3, 7, ..., 31 pieces), with either side to move; the illegal ones are left out."""
    boards = []
    for white in WHITE_KINGS:
        for black in BLACK_KINGS:
            for pieces in range(3, 33, 4):
                for turn in (chess.WHITE, chess.BLACK):
                    board = chess.Board(None)
                    board.set_piece_at(white, chess.Piece.from_symbol("K"))
                    board.set_piece_at(black, chess.Piece.from_symbol("k"))
                    for square, symbol in PIECE_POOL[: pieces - 2]:
                        board.set_piece_at(square, chess.Piece.from_symbol(symbol))
                    board.turn = turn
                    if board.is_valid():
                        boards.append(board)
    return boards


def kpz_net(seed: int) -> KingPawnZoneModel:
    """A kpz network whose weights keep the accumulators inside ``(0, 1)`` most of the time."""
    model = random_net(seed=seed, model_class=KingPawnZoneModel)
    rng = np.random.default_rng(seed)
    (w0, b0), (w1, b1) = model.layers
    model.layers = [
        (rng.normal(0.0, 0.1, w0.shape), rng.normal(0.3, 0.1, b0.shape)),
        (w1, b1),
    ]
    return model


def test_the_training_graph_computes_what_the_core_does_for_kpz_in_every_output_bucket():
    model = kpz_net(seed=13)
    boards = kpz_boards()
    evaluator = model.evaluator()
    _, _, rival_bucket = _core.encode_many([b.fen() for b in boards], "pst_threats_kpz")
    assert set(rival_bucket.tolist()) == {0, 1, 2, 3}
    assert {reference_bucket(model, b) for b in boards} == set(range(8))
    kinds = {(i - KPZ_PIECE_INPUTS) // 128 for b in boards for i in active_kpz(b)[0] if
             KPZ_PIECE_INPUTS <= i < KPZ_PIECE_INPUTS + KPZ_PAWN_INPUTS}  # fmt: skip
    assert kinds == {0, 1, 2}
    for board, logit in zip(boards, keras_logits(model, boards), strict=True):
        assert logit == pytest.approx(kpz_logit(model.layers, board), abs=1e-4), board.fen()
        assert evaluator.evaluate(board.fen(), board.turn) == pytest.approx(
            mover_score(logit), abs=1e-5
        ), board.fen()
