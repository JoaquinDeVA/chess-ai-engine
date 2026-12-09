"""Sidecar (split + quiet flag) and sampler over raw shards."""

import chess
import pandas as pd
import pyarrow.parquet as pq
import pytest

from chess_lab.datasets import sidecar
from chess_lab.datasets.raw_shards import read_metadata, shard_path, write_shard
from chess_lab.datasets.sidecar import (
    BATCH_COLUMNS,
    Selection,
    build_sidecar,
    data_fingerprint,
    iter_batches,
    load_sample,
)
from chess_lab.datasets.split import TEST, TRAIN, VALIDATION, assign_split
from chess_lab.models.target import is_quiet
from tests.conftest import write_fixture_shard

START = chess.STARTING_FEN
CHECK = "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"  # white in check
CAPTURE = "4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1"  # best move e4d5 captures


def record(fen, best_move="e2e4", cp=10):
    return {
        "fen": fen, "cp": cp, "mate": None, "depth": 20, "knodes": 1,
        "best_move": best_move, "n_evals": 1, "n_pvs": 1,
    }  # fmt: skip


def random_fens(count, offset=0):
    """Distinct legal positions: the start position after random-ish pawn/knight walks."""
    fens = []
    board = chess.Board()
    moves = list(board.legal_moves)
    for i in range(count):
        b = chess.Board()
        b.push(moves[(i + offset) % len(moves)])
        reply = list(b.legal_moves)
        b.push(reply[(i // len(moves)) % len(reply)])
        fens.append(b.fen())
    return list(dict.fromkeys(fens))


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    monkeypatch.setattr("chess_lab.datasets.raw_shards.ROW_GROUP_SIZE", 64)  # many groups
    raw, side = tmp_path / "raw", tmp_path / "side"
    fens = random_fens(400)
    for index, chunk in enumerate((fens[:250], fens[250:])):
        records = [record(fen, "e7e5" if " b " in fen else "e2e4") for fen in chunk]
        write_fixture_shard(raw, side, records, index=index)
    return raw, side


def test_sidecar_aligns_with_shard(tmp_path):
    shard = shard_path(tmp_path, 0)
    records = [
        record(START),
        record(CHECK, "g1f3"),
        record(CAPTURE, "e4d5"),
        record("4k3/8/8/8/8/8/p7/4K3 b - - 0 1", "a2a1q"),
        record("4k3/8/8/8/8/8/8/4K3 b - - 0 1", None),
    ]
    write_shard(shard, records, {})
    out = build_sidecar(shard, tmp_path / "side")
    assert out == tmp_path / "side" / "part-00000.sidecar.parquet"
    table = pq.read_table(out)
    assert table.column_names == ["split", "quiet", "white_to_move"]
    assert table.num_rows == len(records)
    frame = table.to_pandas()
    fens = pd.Series([r["fen"] for r in records])
    assert frame["split"].tolist() == assign_split(fens).tolist()
    assert frame["quiet"].tolist() == [True, False, False, False, True]
    assert frame["white_to_move"].tolist() == [True, True, True, False, False]
    assert read_metadata(out) == {"rows": 5, "source": "part-00000.parquet"}


def test_load_sample_is_deterministic_and_respects_split(dirs):
    raw, side = dirs
    a = load_sample(Selection(raw, side, VALIDATION), 20, seed=1)
    b = load_sample(Selection(raw, side, VALIDATION), 20, seed=1)
    c = load_sample(Selection(raw, side, VALIDATION), 20, seed=2)
    pd.testing.assert_frame_equal(a, b)
    assert not a["fen"].equals(c["fen"])
    assert list(a.columns) == ["fen", "cp", "mate", "best_move", "quiet", "white_to_move", "depth"]
    assert len(a) == 20
    assert (assign_split(a["fen"]) == VALIDATION).all()
    assert a["fen"].is_unique
    for split in (TRAIN, TEST):
        assert (assign_split(load_sample(Selection(raw, side, split), 5)["fen"]) == split).all()


def test_load_sample_quiet_only(dirs):
    raw, side = dirs
    everything = load_sample(Selection(raw, side, TRAIN), 10_000)
    quiet = load_sample(Selection(raw, side, TRAIN, quiet_only=True), 10_000)
    assert quiet["quiet"].all() and len(quiet) <= len(everything)
    assert not everything["quiet"].all() or len(quiet) == len(everything)


def test_misaligned_sidecar_raises(dirs):
    raw, side = dirs
    path = side / "part-00001.sidecar.parquet"
    table = pq.read_table(path)
    pq.write_table(table.slice(0, table.num_rows - 1), path)
    with pytest.raises(ValueError):
        load_sample(Selection(raw, side, TRAIN), 5)
    path.unlink()
    with pytest.raises(ValueError):
        load_sample(Selection(raw, side, TRAIN), 5)


def test_iter_batches_yields_n_rows_in_total(dirs):
    raw, side = dirs
    batches = list(iter_batches(Selection(raw, side, TRAIN), 16, 100, seed=3))
    assert sum(len(b) for b in batches) == 100
    assert all(len(b) <= 16 for b in batches)
    assert all((assign_split(b["fen"]) == TRAIN).all() for b in batches)
    again = list(iter_batches(Selection(raw, side, TRAIN), 16, 100, seed=3))
    pd.testing.assert_frame_equal(pd.concat(batches), pd.concat(again))
    everything = sum(len(b) for b in iter_batches(Selection(raw, side, TRAIN), 64, None, seed=3))
    assert everything == (assign_split(pd.Series(random_fens(400))) == TRAIN).sum()


def test_iter_batches_carry_only_the_columns_the_encoder_uses(dirs):
    raw, side = dirs
    for quiet_only in (False, True):
        batches = list(
            iter_batches(Selection(raw, side, TRAIN, quiet_only=quiet_only), 16, 40, seed=3)
        )
        assert all(list(b.columns) == BATCH_COLUMNS for b in batches)
        sample = load_sample(Selection(raw, side, TRAIN, quiet_only=quiet_only), 10_000)
        cp_of = dict(zip(sample["fen"], sample["cp"], strict=True))
        for batch in batches:
            assert all(cp_of[fen] == cp for fen, cp in zip(batch["fen"], batch["cp"], strict=True))


def test_load_sample_computes_the_eligible_rows_once_per_shard(dirs, monkeypatch):
    raw, side = dirs
    calls = []
    original = sidecar._eligible

    def counting(pair, *args):
        calls.append(pair)
        return original(pair, *args)

    monkeypatch.setattr(sidecar, "_eligible", counting)
    load_sample(Selection(raw, side, TRAIN, mate_keep=0.5), 100)
    assert len(calls) == 2  # two shards, however many are sampled


def test_sampled_flags_match_own_fen(dirs):
    raw, side = dirs
    sample = load_sample(Selection(raw, side, TRAIN), 10_000)
    assert len(sample) > 100
    for row in sample.itertuples():
        board = chess.Board(row.fen)
        assert row.quiet == is_quiet(board, row.best_move)
        assert row.white_to_move == (board.turn == chess.WHITE)


def test_iter_batches_n_zero_yields_nothing(dirs):
    raw, side = dirs
    assert list(iter_batches(Selection(raw, side, TRAIN), 16, 0, seed=1)) == []
    assert all(len(b) for b in iter_batches(Selection(raw, side, TRAIN), 16, None, seed=1))


@pytest.fixture
def mate_dirs(tmp_path, monkeypatch):
    """Two shards where every fourth position is a mate in 3 (cp is then NaN)."""
    monkeypatch.setattr("chess_lab.datasets.raw_shards.ROW_GROUP_SIZE", 64)
    raw, side = tmp_path / "raw", tmp_path / "side"
    fens = random_fens(400)
    for index, chunk in enumerate((fens[:250], fens[250:])):
        records = []
        for position, fen in enumerate(chunk):
            rec = record(fen, "e7e5" if " b " in fen else "e2e4")
            if position % 4 == 0:
                rec.update(cp=None, mate=3)
            records.append(rec)
        write_fixture_shard(raw, side, records, index=index)
    return raw, side


def test_load_sample_mate_keep_filters_only_mates(mate_dirs):
    raw, side = mate_dirs
    everything = load_sample(Selection(raw, side, TRAIN), 10_000)
    kept = load_sample(Selection(raw, side, TRAIN, mate_keep=0.2), 10_000)
    is_mate = everything["mate"].notna()
    assert is_mate.any() and not is_mate.all()
    assert kept["mate"].notna().sum() < is_mate.sum()
    assert kept["mate"].notna().mean() < 0.3
    assert (kept["mate"].isna().sum()) == (~is_mate).sum(), "non-mate rows are untouched"
    assert set(kept["fen"][kept["mate"].notna()]) <= set(everything["fen"][is_mate])
    assert len(load_sample(Selection(raw, side, TRAIN, mate_keep=1.0), 10_000)) == len(everything)


def test_load_sample_mate_keep_counts_rows_after_the_filter(mate_dirs):
    raw, side = mate_dirs
    sample = load_sample(Selection(raw, side, TRAIN, mate_keep=0.5), 60)
    assert len(sample) == 60
    assert (assign_split(sample["fen"]) == TRAIN).all()


def test_iter_batches_mate_keep(mate_dirs):
    raw, side = mate_dirs
    everything = pd.concat(iter_batches(Selection(raw, side, TRAIN), 16, None, seed=3))
    kept = pd.concat(iter_batches(Selection(raw, side, TRAIN, mate_keep=0.2), 16, None, seed=3))
    assert kept["mate"].notna().sum() < everything["mate"].notna().sum()
    assert kept["mate"].isna().sum() == everything["mate"].isna().sum()
    capped = list(iter_batches(Selection(raw, side, TRAIN, mate_keep=0.2), 16, 40, seed=3))
    assert sum(len(b) for b in capped) == 40


def test_samplers_return_the_raw_depth(tmp_path):
    raw, side = tmp_path / "raw", tmp_path / "side"
    fens = random_fens(120)
    records = [
        dict(record(fen, "e7e5" if " b " in fen else "e2e4"), depth=10 + 5 * (index % 3))
        for index, fen in enumerate(fens)
    ]
    write_fixture_shard(raw, side, records)
    depth_of = {r["fen"]: r["depth"] for r in records}

    sample = load_sample(Selection(raw, side, TRAIN), 10_000)
    assert list(sample.columns)[-1] == "depth"
    assert len(set(sample["depth"])) > 1
    assert all(
        depth_of[fen] == depth for fen, depth in zip(sample["fen"], sample["depth"], strict=True)
    )

    streamed = pd.concat(iter_batches(Selection(raw, side, TRAIN), 16, None, seed=3))
    assert list(streamed.columns) == BATCH_COLUMNS  # the training batches carry no depth


def test_data_fingerprint_changes_with_any_shard_or_sidecar(tmp_path):
    raw, side = tmp_path / "raw", tmp_path / "side"
    raw.mkdir()
    fen = chess.Board().fen()
    record = {"fen": fen, "cp": 10, "mate": None, "depth": 20, "knodes": 1,
              "best_move": None, "n_evals": 1, "n_pvs": 1}  # fmt: skip
    write_shard(shard_path(raw, 0), [record], {"perspective": "white"})
    build_sidecar(shard_path(raw, 0), side)
    first = data_fingerprint(raw, side)
    assert first["shards"] == 1 and data_fingerprint(raw, side) == first
    write_shard(shard_path(raw, 1), [record, record], {"perspective": "white"})
    build_sidecar(shard_path(raw, 1), side)
    second = data_fingerprint(raw, side)
    assert second["shards"] == 2 and second["sha12"] != first["sha12"]
    side.joinpath("part-00001.sidecar.parquet").unlink()
    assert data_fingerprint(raw, side)["sha12"] != second["sha12"]


def test_the_test_sample_is_drawn_once_per_data(dirs, tmp_path, monkeypatch):
    raw, side = dirs
    root = tmp_path / "cache"
    drawn = sidecar.load_test_sample(raw, side, root)
    (cached,) = root.iterdir()

    def refuse(*args, **kwargs):
        raise AssertionError("the sample was drawn again")

    monkeypatch.setattr(sidecar, "load_sample", refuse)
    pd.testing.assert_frame_equal(sidecar.load_test_sample(raw, side, root), drawn)

    # a file that is not the sample its name says is drawn again
    drawn.iloc[::-1].to_parquet(cached, index=False)
    with pytest.raises(AssertionError, match="drawn again"):
        sidecar.load_test_sample(raw, side, root)


def test_iter_batches_keep_native_dtypes(dirs):
    raw, side = dirs
    for quiet_only in (False, True):
        for batch in iter_batches(Selection(raw, side, TRAIN, quiet_only=quiet_only), 16, 40, 3):
            assert batch["fen"].dtype == object or pd.api.types.is_string_dtype(batch["fen"])
            assert pd.api.types.is_numeric_dtype(batch["cp"])
            assert pd.api.types.is_numeric_dtype(batch["mate"])
            assert batch["white_to_move"].dtype == bool


def test_iter_batches_of_an_empty_selection_yield_nothing(dirs):
    raw, side = dirs
    nothing = Selection(raw, side, TRAIN, quiet_only=True)
    # a selection that keeps no row at all: every group is skipped without touching the dtypes
    for path in side.glob("*.parquet"):
        table = pq.read_table(path)
        quiet = pa_false_like(table)
        # same row groups as the raw shard, which the sidecar must mirror
        meta = pq.ParquetFile(raw / path.name.replace(".sidecar", "")).metadata
        with pq.ParquetWriter(path, quiet.schema) as writer:
            start = 0
            for i in range(meta.num_row_groups):
                size = meta.row_group(i).num_rows
                writer.write_table(quiet.slice(start, size))
                start += size
    assert list(iter_batches(nothing, 16, None, seed=1)) == []


def pa_false_like(table):
    """The sidecar with ``quiet`` False everywhere."""
    import pyarrow as pa

    index = table.column_names.index("quiet")
    return table.set_column(index, "quiet", pa.array([False] * table.num_rows))
