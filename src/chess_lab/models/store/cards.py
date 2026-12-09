"""Model cards: small JSON files with everything known about a model.

Cards live in ``chess_lab/models/store/cards/<name>.json``. ``chess_lab.training.train`` and ``measure.evaluate`` fill
them in; ``measure.report`` renders them into ``RESULTS.md``.
"""

import json
import os
import subprocess
from datetime import date
from pathlib import Path
from typing import Any, Dict, List

from chess_engine.paths import ROOT
from chess_lab.atomic import atomic_path

CARDS_DIR = Path(__file__).resolve().parent / "cards"
#: Card sections that hold what belongs to one particular trained model; retraining drops them.
#: ``training``: written by ``train`` (recipe, data, environment, result). ``accuracy`` and ``cost``:
#: ``evaluate``, read by ``report``. ``ordering``: ``evaluate --ranking``. ``games``: ``evaluate
#: --games``. The identity (``name``, ``status``, ``architecture``, ``features``, ``parameters``,
#: ``size_kb``) is written by ``train``; ``evaluate`` only fills it in when it is missing.
MEASUREMENT_SECTIONS = ("training", "accuracy", "cost", "ordering", "games")


def card_path(name: str) -> Path:
    """Path of the card of model ``name``.

    :param name: Model name.
    :return: ``chess_lab/models/store/cards/<name>.json``.
    """
    return CARDS_DIR / f"{name}.json"


def load_card(name: str) -> Dict[str, Any]:
    """Read the card of a model, or an empty skeleton if it has none yet.

    :param name: Model name.
    :return: The card as a dictionary.
    """
    path = card_path(name)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"name": name}


def save_card(name: str, card: Dict[str, Any]) -> Path:
    """Write a card to disk (pretty-printed, keys in insertion order).

    :param name: Model name.
    :param card: Card contents.
    :return: The path that was written.
    """
    CARDS_DIR.mkdir(parents=True, exist_ok=True)
    path = card_path(name)
    with atomic_path(path) as temporary:
        temporary.write_text(
            json.dumps(card, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    return path


def update_card(name: str, **sections: Any) -> Dict[str, Any]:
    """Merge ``sections`` into the card of ``name`` and save it.

    Dictionary sections are merged key by key; other values replace the old ones.

    :param name: Model name.
    :param sections: Top-level card entries to set.
    :return: The updated card.
    """
    card = load_card(name)
    for key, value in sections.items():
        if isinstance(value, dict) and isinstance(card.get(key), dict):
            card[key].update(value)
        else:
            card[key] = value
    save_card(name, card)
    return card


def clear_measurements(name: str) -> None:
    """Remove the sections that describe a trained model, keeping its identity.

    Used after retraining: the :data:`MEASUREMENT_SECTIONS` belong to the previous model
    and would otherwise survive the merge of :func:`update_card`.
    Nothing happens if the card does not exist.

    :param name: Model name.
    """
    if not card_path(name).exists():
        return
    card = load_card(name)
    for key in MEASUREMENT_SECTIONS:
        card.pop(key, None)
    save_card(name, card)


def load_all_cards() -> List[Dict[str, Any]]:
    """Read every card.

    :return: Cards sorted by name.
    """
    if not CARDS_DIR.exists():
        return []
    return [
        json.loads(path.read_text(encoding="utf-8")) for path in sorted(CARDS_DIR.glob("*.json"))
    ]


def current_commit() -> str:
    """Short hash of the code revision, with ``+dirty`` if the working tree has changes.

    ``CHESS_LAB_COMMIT`` replaces it, for a copy of the code that is not a git checkout (the one on
    the compute node).

    :return: The hash, or ``"unknown"`` outside a git checkout.
    """
    if given := os.environ.get("CHESS_LAB_COMMIT"):
        return given
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--", ".", ":!src/chess_lab/models/store/cards"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout.strip()
        return commit + ("+dirty" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def today() -> str:
    """Today's date in ISO format.

    :return: ``YYYY-MM-DD``.
    """
    return date.today().isoformat()
