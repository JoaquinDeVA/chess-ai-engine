"""Tests of the shared fit plumbing: encoding, its cache, the workers and the epoch loop."""

import os
import re
import threading
import time

import numpy as np
import pytest

from chess_engine import _core
from chess_lab.models.target import Representation
from chess_lab.training import epochs
from chess_lab.training.neural import _padded
from tests.conftest import random_positions
from tests.core.reference import active, active_kpz
from tests.lab.models.positions import frame


def _batches():
    boards = random_positions(120, seed=21)
    return [frame(boards[i : i + 40]) for i in range(0, len(boards), 40)]


def _encoded(batches, workers=1, cache_dir=None, features="pst_threats"):
    with epochs._featurization_pool(workers) as executor:
        return list(
            epochs.encoded_frames(Representation(), batches, workers, executor, cache_dir, features)
        )


def _same(a, b):
    return all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))


def test_an_encoded_frame_gives_the_tensors_of_the_reference():
    boards = random_positions(10, seed=3)
    encoded = epochs.encode_frame(Representation(), frame(boards))
    assert len(encoded) == 3  # the frames of pst_threats have no rival bucket, as when first cached
    index, value, rival, targets = _padded(encoded, "pst_threats")
    assert index.dtype == rival.dtype == np.int32 and value.dtype == targets.dtype == np.float32
    assert len(targets) == 10 and not rival.any()
    for row, board in enumerate(boards):
        indices, wanted = active(board)
        padding = [0] * (_core.MAX_ENTRIES - len(indices))
        assert index[row].tolist() == [i + 1 for i in indices] + padding
        np.testing.assert_allclose(value[row], wanted + padding, rtol=1e-6)


def test_a_kpz_frame_holds_the_rows_of_the_reference_and_the_king_block_of_the_rival():
    boards = random_positions(10, seed=3)
    encoded = epochs.encode_frame(Representation(), frame(boards), "pst_threats_kpz")
    assert len(encoded) == 4 and encoded[3].dtype == np.uint8
    index, value, rival, targets = _padded(encoded, "pst_threats_kpz")
    max_entries = _core.FEATURE_SETS["pst_threats_kpz"]["max_entries"]
    assert index.shape == value.shape == (10, max_entries) and len(targets) == 10
    for row, board in enumerate(boards):
        indices, wanted, rival_bucket = active_kpz(board)
        padding = [0] * (max_entries - len(indices))
        assert index[row].tolist() == [i + 1 for i in indices] + padding
        np.testing.assert_allclose(value[row], wanted + padding, rtol=1e-6)
        assert rival[row] == rival_bucket


def test_the_cache_keeps_the_rival_bucket_of_kpz_and_reads_it_back_without_encoding(
    tmp_path, monkeypatch
):
    plain = _encoded(_batches(), features="pst_threats_kpz")
    cached = _encoded(_batches(), cache_dir=tmp_path, features="pst_threats_kpz")
    assert all(len(frame_) == 4 for frame_ in plain)
    assert all(_same(a, b) for a, b in zip(plain, cached, strict=True))

    def never(*_, **__):
        raise AssertionError("encoded a batch despite the cache")

    monkeypatch.setattr(epochs, "encode_frame", never)
    again = _encoded([], cache_dir=tmp_path, features="pst_threats_kpz")
    assert all(_same(a, b) for a, b in zip(plain, again, strict=True))


def test_the_cache_gives_the_same_frames_and_a_second_run_does_not_encode(tmp_path, monkeypatch):
    plain = _encoded(_batches())
    cached = _encoded(_batches(), cache_dir=tmp_path)
    assert all(_same(a, b) for a, b in zip(plain, cached, strict=True))
    assert len(list(tmp_path.glob("*.npz"))) == 3
    assert not list(tmp_path.glob("*.tmp"))

    def never(*_):
        raise AssertionError("encoded a batch despite the cache")

    def unread():
        raise AssertionError("read the data despite the complete cache")
        yield

    monkeypatch.setattr(epochs, "encode_frame", never)
    again = _encoded(unread(), cache_dir=tmp_path)
    assert all(_same(a, b) for a, b in zip(plain, again, strict=True))


def test_workers_give_the_same_frames_as_one_worker_and_restore_the_environment():
    env_before = {name: os.environ.get(name) for name in epochs._THREAD_ENV}
    serial = _encoded(_batches(), workers=1)
    parallel = _encoded(_batches(), workers=2)
    assert all(_same(a, b) for a, b in zip(serial, parallel, strict=True))
    assert {name: os.environ.get(name) for name in epochs._THREAD_ENV} == env_before


class FakeTrainer:
    """One frame of one row per epoch, with the given validation loss per epoch."""

    def __init__(self, val_losses, frame=(None,)):
        self.lr, self.epoch, self.losses, self.frame = 0.1, 0, iter(val_losses), frame

    def frames(self, executor):
        return list(self.frame)

    def prepare(self, encoded):
        return encoded

    def train_batch(self, prepared):
        return 1.0, 1

    def validation_loss(self):
        self.epoch += 1
        return next(self.losses)

    def get_lr(self):
        return self.lr

    def set_lr(self, lr):
        self.lr = lr

    def snapshot(self):
        return self.epoch


def _run(val_losses, **cfg):
    """The epoch loop on one fake frame, with the given validation loss per epoch."""
    config = epochs.FitConfig(**{"max_epochs": len(val_losses), "patience": 99, **cfg})
    return epochs.run_epochs(config, FakeTrainer(val_losses), time.perf_counter(), 0)


def test_lr_decay_keeps_training_with_a_smaller_rate_until_max_epochs():
    summary, best = _run([0.5, 0.6, 0.4, 0.45, 0.3, 0.35], lr_decay=0.5, min_lr=1e-9)
    assert summary["epochs"] == 6
    # An epoch without improvement halves the rate for the next one; one that improves keeps it.
    assert summary["lr_history"] == pytest.approx([0.1, 0.1, 0.05, 0.05, 0.025, 0.025])
    assert best == summary["best_epoch"] == 5


def test_it_stops_after_patience_epochs_in_a_row_without_improvement():
    summary, _ = _run([0.5, 0.6, 0.4, 0.45, 0.46, 0.3], patience=2)
    assert summary["epochs"] == 5  # epochs 4 and 5 do not improve: two in a row


def test_lr_decay_stops_when_the_rate_falls_below_min_lr():
    summary, _ = _run([0.5, 0.6, 0.4], lr_decay=0.5, min_lr=0.06)
    # Epoch 2 does not improve: 0.1 * 0.5 = 0.05 < 0.06, and the run ends there.
    assert summary["epochs"] == 2
    assert summary["lr_history"] == [0.1, 0.1]


def test_each_epoch_line_ends_with_its_seconds(capsys):
    _run([0.5, 0.4])
    lines = capsys.readouterr().out.splitlines()
    assert [line.split(":")[0] for line in lines] == ["epoch 1/2", "epoch 2/2"]
    assert all(re.search(r" lr \S+ in \d+ s$", line) for line in lines)


def test_a_long_epoch_prints_its_progress(capsys, monkeypatch):
    monkeypatch.setattr(epochs, "_PROGRESS_SECONDS", 0.0)
    _run([0.5], max_epochs=1)
    assert " rows, loss " in capsys.readouterr().out


def test_a_non_finite_validation_loss_is_refused():
    with pytest.raises(ValueError, match="not finite"):
        _run([0.5, float("nan")])


def test_an_epoch_without_rows_is_refused():
    with pytest.raises(ValueError, match="no rows"):
        epochs.run_epochs(
            epochs.FitConfig(max_epochs=1), FakeTrainer([0.5], frame=()), time.perf_counter(), None
        )


def test_prefetched_keeps_order_and_applies_prepare():
    assert list(epochs._prefetched(range(20), lambda n: n * 2)) == [n * 2 for n in range(20)]


def test_prefetched_raises_the_error_of_the_reading_thread():
    def frames():
        yield 1
        raise RuntimeError("bad frame")

    with pytest.raises(RuntimeError, match="bad frame"):
        list(epochs._prefetched(frames(), lambda n: n))


def test_prefetched_thread_ends_when_the_consumer_stops_early():
    before = threading.active_count()
    items = epochs._prefetched(iter(range(1000)), lambda n: n)
    assert next(items) == 0
    items.close()
    assert threading.active_count() == before


def test_a_target_that_is_not_finite_is_refused_with_its_row(monkeypatch):
    boards = random_positions(4, seed=5)
    rows = frame(boards)
    # white_score maps a NaN cp to a finite value, so the target itself is made non-finite
    monkeypatch.setattr(
        epochs, "target", lambda *a: np.array([0.5, 0.5, np.nan, 0.5], dtype=np.float32)
    )
    with pytest.raises(ValueError, match=r"non-finite target.*row 2"):
        epochs.encode_frame(Representation(), rows)


def test_an_error_of_the_core_names_the_batch_and_its_first_fen(monkeypatch):
    def failing(fens, features):
        raise ValueError("bad fen")

    monkeypatch.setattr(epochs._core, "encode_many", failing)
    rows = frame(random_positions(3, seed=5))
    with pytest.raises(ValueError, match=r"batch of 3 rows.*first FEN.*bad fen"):
        epochs.encode_frame(Representation(), rows)


def _complete_cache(tmp_path):
    plain = _encoded(_batches(), cache_dir=tmp_path)
    assert (tmp_path / "complete").exists()
    return plain


def test_a_complete_cache_with_a_missing_frame_is_encoded_again(tmp_path):
    plain = _complete_cache(tmp_path)
    (tmp_path / "0000001.npz").unlink()
    again = _encoded(_batches(), cache_dir=tmp_path)
    assert len(again) == 3 and all(_same(a, b) for a, b in zip(plain, again, strict=True))
    assert (tmp_path / "0000001.npz").exists() and (tmp_path / "complete").read_text() == "3"


def test_a_complete_cache_with_a_corrupt_frame_is_encoded_again(tmp_path):
    plain = _complete_cache(tmp_path)
    (tmp_path / "0000000.npz").write_bytes(b"not a zip")
    again = _encoded(_batches(), cache_dir=tmp_path)
    assert len(again) == 3 and all(_same(a, b) for a, b in zip(plain, again, strict=True))
    assert _same(epochs.load_frame(tmp_path, 0), plain[0])


def test_the_marker_is_dropped_while_a_damaged_cache_is_recoded(tmp_path):
    _complete_cache(tmp_path)
    (tmp_path / "0000002.npz").unlink()
    frames = epochs.encoded_frames(Representation(), _batches(), 1, None, tmp_path, "pst_threats")
    next(frames)
    next(frames)
    next(frames)  # the damaged frame is encoded: the marker is already gone
    assert not (tmp_path / "complete").exists()
    list(frames)
    assert (tmp_path / "complete").exists()
