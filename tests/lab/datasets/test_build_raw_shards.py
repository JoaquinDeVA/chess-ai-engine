"""Tests of src/chess_lab/datasets/build_raw_shards.py (one process, a handful of lines)."""

import json
import sys

import pytest
import zstandard

from chess_lab.datasets import build_raw_shards as module
from chess_lab.datasets.raw_shards import read_metadata, shard_path

FENS = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -",
    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq -",
    "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq -",
    "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq -",
]


@pytest.fixture(autouse=True)
def fixed_perspective(monkeypatch):
    monkeypatch.setattr(module, "detect_perspective", lambda records: "white")


def make_source(tmp_path, lines):
    path = tmp_path / "db.jsonl.zst"
    path.write_bytes(zstandard.ZstdCompressor().compress(("\n".join(lines) + "\n").encode()))
    return path


def db_lines(count, depth=lambda i: 20):
    return [
        json.dumps(
            {
                "fen": FENS[i % len(FENS)],
                "evals": [{"pvs": [{"cp": i, "line": "e2e4"}], "knodes": 1, "depth": depth(i)}],
            }
        )
        for i in range(count)
    ]


def shards(directory):
    return sorted(p.name for p in directory.glob("*.parquet"))


def test_exact_multiple_of_shard_rows_writes_no_empty_shard(tmp_path):
    source = make_source(tmp_path, db_lines(4))
    out = tmp_path / "raw"
    result = module.fetch(str(source), None, out, 2)
    assert (result["lines"], result["kept"]) == (4, 4)
    assert shards(out) == ["part-00000.parquet", "part-00001.parquet"]
    assert list(out.glob("*.tmp")) == [] and not list(out.glob(".*"))
    assert result["truncated"] is False


def test_min_depth_is_stored_and_a_shard_of_another_depth_is_redone(tmp_path):
    source = make_source(tmp_path, db_lines(4, depth=lambda i: 10 if i % 2 else 30))
    out = tmp_path / "raw"
    first = module.fetch(str(source), None, out, 4)
    assert first["kept"] == 4 and read_metadata(shard_path(out, 0))["min_depth"] == 0
    again = module.fetch(str(source), None, out, 4, min_depth=20)
    assert (again["kept"], again["dropped"]) == (2, 2)
    assert read_metadata(shard_path(out, 0))["min_depth"] == 20


def test_skip_shard_checks_min_depth_and_tolerates_old_shards(tmp_path):
    from chess_lab.datasets.raw_shards import write_shard

    path = shard_path(tmp_path, 0)
    write_shard(path, [], {"lines": 2, "kept": 0, "dropped": 2})  # no ``min_depth`` key (old)
    for depth, skipped in ((0, True), (20, False)):
        counts = module.Counts()
        assert module.skip_shard(path, iter(["a", "b"]), 2, counts, depth) is skipped


def test_truncated_stream_is_detected_and_fails(tmp_path, monkeypatch):
    source = make_source(tmp_path, db_lines(3))
    real_size = source.stat().st_size

    def open_source(_):
        return open(source, "rb"), real_size + 1000  # the server announced more than it sent

    monkeypatch.setattr(module, "open_source", open_source)
    result = module.fetch("ignored", None, tmp_path / "raw", 10)
    assert result["truncated"] is True
    monkeypatch.setattr(
        sys, "argv", ["x", "--input", "ignored", "--output-dir", str(tmp_path / "o")]
    )
    assert module.main() == 1


def test_complete_stream_is_not_truncated(tmp_path, monkeypatch):
    source = make_source(tmp_path, db_lines(3))
    monkeypatch.setattr(
        sys, "argv", ["x", "--input", str(source), "--output-dir", str(tmp_path / "o")]
    )
    assert module.main() == 0
