"""Tests of src/chess_lab/datasets/split_index.py."""

import chess
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from chess_lab.datasets.split import TEST, TRAIN
from chess_lab.datasets.split_index import child_splits, has_train_child, load_index


def write_pair(tmp_path, fens, splits):
    raw, side = tmp_path / "raw", tmp_path / "side"
    raw.mkdir(exist_ok=True)
    side.mkdir(exist_ok=True)
    pq.write_table(pa.table({"fen": fens}), raw / "part-00000.parquet")
    pq.write_table(
        pa.table({"split": pa.array(splits, pa.int8())}), side / "part-00000.sidecar.parquet"
    )
    return raw, side


def test_six_field_fens_are_found_by_position_key(tmp_path):
    after_e4 = chess.Board()
    after_e4.push_uci("e2e4")
    raw, side = write_pair(tmp_path, [after_e4.fen(), chess.STARTING_FEN], [TRAIN, TEST])
    hashes, splits = load_index(raw, side)
    found = child_splits(hashes, splits, chess.Board())
    assert (found == TRAIN).sum() == 1
    assert has_train_child(hashes, splits, [chess.STARTING_FEN]).tolist() == [True]


def test_misaligned_sidecar_raises(tmp_path):
    raw, side = write_pair(tmp_path, ["a", "b", "c"], [TRAIN, TRAIN])
    with pytest.raises(ValueError, match="sidecar"):
        load_index(raw, side)


def test_no_shards_raises(tmp_path):
    raw, side = tmp_path / "raw", tmp_path / "side"
    raw.mkdir()
    side.mkdir()
    with pytest.raises(ValueError, match="no shards"):
        load_index(raw, side)
