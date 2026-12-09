"""Tests of the atomic write: a cut leaves the previous file, never a half one."""

import pytest

from chess_lab import atomic
from chess_lab.atomic import atomic_path
from chess_lab.measure import roundrobin
from tests.conftest import random_net


def test_the_file_appears_whole_under_its_name(tmp_path):
    path = tmp_path / "sub" / "out.txt"
    with atomic_path(path) as temporary:
        temporary.write_text("done")
        assert not path.exists()
    assert path.read_text() == "done"
    assert not list(path.parent.glob("*.tmp"))


def test_an_error_while_writing_keeps_the_previous_file_and_leaves_no_temporary(tmp_path):
    path = tmp_path / "out.txt"
    path.write_text("old")
    with pytest.raises(RuntimeError), atomic_path(path) as temporary:
        temporary.write_text("half")
        raise RuntimeError("cut")
    assert path.read_text() == "old"
    assert not list(tmp_path.glob("*.tmp"))


def test_a_cut_while_saving_a_model_keeps_the_previous_weights(tmp_path, monkeypatch):
    model = random_net(seed=1)
    path = model.save(tmp_path / "net.json")
    before = path.read_bytes()

    def cut(*_):
        raise OSError("cut")

    monkeypatch.setattr(atomic.os, "replace", cut)
    with pytest.raises(OSError):
        random_net(seed=2).save(path)
    assert path.read_bytes() == before


def test_the_round_robin_state_is_written_atomically(tmp_path, monkeypatch):
    path = tmp_path / "state.json"
    roundrobin.write_atomic(path, '{"status": "running"}')

    def cut(*_):
        raise OSError("cut")

    monkeypatch.setattr(roundrobin.os, "replace", cut)
    with pytest.raises(OSError):
        roundrobin.write_atomic(path, "{")
    assert path.read_text() == '{"status": "running"}'


def test_concurrent_writers_use_distinct_temporaries_and_leave_none(tmp_path):
    path = tmp_path / "out.txt"
    with atomic_path(path) as first, atomic_path(path) as second:
        assert first != second
        assert first.parent == second.parent == tmp_path
        assert first.name.startswith(f".{path.name}.") and first.name.endswith(".tmp")
        first.write_text("first")
        second.write_text("second")
    assert path.read_text() == "first"  # the outer writer renames last
    assert not list(tmp_path.glob("*.tmp"))


def test_a_cut_on_rename_removes_the_temporary(tmp_path, monkeypatch):
    def cut(*_):
        raise OSError("cut")

    monkeypatch.setattr(atomic.os, "replace", cut)
    with pytest.raises(OSError), atomic_path(tmp_path / "out.txt") as temporary:
        temporary.write_text("x")
    assert not list(tmp_path.glob("*.tmp"))


def test_the_final_file_has_the_usual_umask_permissions(tmp_path):
    reference = tmp_path / "reference.txt"
    reference.write_text("x")
    path = tmp_path / "out.txt"
    with atomic_path(path) as temporary:
        temporary.write_text("x")
    assert path.stat().st_mode == reference.stat().st_mode


def test_format_duration_clamps_negatives_and_marks_non_finite_values():
    from chess_lab.defaults import format_duration

    assert format_duration(3725) == "1:02:05"
    assert format_duration(-5) == "0:00:00"
    for value in (float("nan"), float("inf"), float("-inf")):
        assert format_duration(value) == "?:??:??"
