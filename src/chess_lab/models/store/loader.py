"""Where the trained models are saved.

A saved model is a JSON file in :data:`ARTIFACTS_DIR` (``data/models/``, outside git); :mod:`chess_lab.models.definitions`
reads and writes it, and the UCI binary loads it.
"""

from pathlib import Path
from typing import Optional, Tuple

from chess_engine.paths import ROOT

#: Folder of the trained model files (ignored by git: the model cards are the record).
ARTIFACTS_DIR = ROOT / "data" / "models"


def split_spec(spec: str) -> Tuple[str, Optional[str]]:
    r"""Split a model specification ``name`` or ``name@tag``.

    The tag is ``e<effort>`` and, for a variant, ``e<effort>-<variant>`` (e.g. ``e100-mates100``).

    :param spec: Model name, optionally followed by ``@`` and a tag.
    :return: ``(name, tag)``; the tag is None for an untagged name.
    :raises ValueError: If the tag after ``@`` or the name before it is empty, there is more than
        one ``@``, or the spec has a path separator (``/``, ``\\``) or ``..``.
    """
    if "/" in spec or "\\" in spec or ".." in spec:
        raise ValueError(f"model spec must not contain path separators or '..', got {spec!r}")
    if spec.count("@") > 1:
        raise ValueError(f"model spec must have at most one '@', got {spec!r}")
    name, separator, tag = spec.partition("@")
    if not separator:
        return name, None
    if not name or not tag:
        raise ValueError(f"model spec must look like name@tag, got {spec!r}")
    return name, tag


def artifact_path(spec: str) -> Path:
    """Where the artifact of a model specification is saved.

    :param spec: Model name, or ``name@tag``.
    :return: ``ARTIFACTS_DIR/<spec>.json``.
    """
    split_spec(spec)
    return ARTIFACTS_DIR / f"{spec}.json"
