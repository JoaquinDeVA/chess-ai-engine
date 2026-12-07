"""Cache of the encoded training batches: where it lives and which directory a run uses.

Encoding half a million rows takes minutes and reading them back from the cache takes seconds, so
the batches of a run are kept in data/cache/<hash>. Every network with the same feature set shares
it, whatever its width or perspective: the encoding depends only on the inputs.
"""

import hashlib
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from chess_lab.atomic import atomic_path
from chess_lab.datasets.sidecar import data_fingerprint
from chess_lab.datasets.split import DEFAULT_TEST_FRACTION, DEFAULT_VALIDATION_FRACTION
from chess_lab.defaults import CACHE_ROOT, SPLIT_SEED
from chess_lab.models.target import Representation

#: Version of the encoded-batch cache; bump it when the encoding changes without a visible key.
#: 2: the key holds the fingerprint of the data and the split.
#: 3: padded frames in narrow types (about 100 bytes per row instead of 610).
CACHE_VERSION = 3

#: One encoded frame: ``index, threats, targets``, and for the inputs with king blocks also
#: ``rival_bucket`` (see ``epochs.encode_frame``). The frames of ``pst_threats`` have three arrays,
#: as they were when they were first cached.
EncodedFrame = Tuple[np.ndarray, ...]


def cache_path(
    model_class: type,
    rep: Representation,
    positions: int,
    seed: int,
    quiet_only: bool,
    batch_size: int,
    raw_dir: Path,
    sidecar_dir: Path,
    root: Path = CACHE_ROOT,
) -> Path:
    """Directory of the encoded batches: a short hash of everything that shapes them.

    Besides the encoding, the key holds the fingerprint of the shards and sidecars and the split
    (seed and fractions): other data or another split select other rows.

    :return: ``root/<hash>``.
    """
    data = data_fingerprint(raw_dir, sidecar_dir)
    key = "|".join(
        str(part)
        for part in (
            model_class.feature_set,
            rep.name,
            positions,
            seed,
            quiet_only,
            rep.mate_keep,
            batch_size,
            data["shards"],
            data["sha12"],
            SPLIT_SEED,
            DEFAULT_TEST_FRACTION,
            DEFAULT_VALIDATION_FRACTION,
            CACHE_VERSION,
        )
    )
    return root / hashlib.sha256(key.encode()).hexdigest()[:16]


def load_frame(cache_dir: Optional[Path], index: int) -> Optional[EncodedFrame]:
    """Encoded frame ``index`` read from the cache, or None if it is not there."""
    if cache_dir is None:
        return None
    path = cache_dir / f"{index:07d}.npz"
    if not path.exists():
        return None
    with np.load(path) as data:
        frame = (data["index"], data["threats"], data["targets"])
        return frame + (data["rival_bucket"],) if "rival_bucket" in data.files else frame


def save_frame(cache_dir: Path, index: int, encoded: EncodedFrame) -> None:
    """Write an encoded frame to the cache, atomically (temporary name, then rename)."""
    path = cache_dir / f"{index:07d}.npz"
    index, threats, targets, *rival_bucket = encoded
    arrays = {"rival_bucket": rival_bucket[0]} if rival_bucket else {}
    with atomic_path(path) as temporary, open(temporary, "wb") as handle:
        np.savez(handle, index=index, threats=threats, targets=targets, **arrays)
