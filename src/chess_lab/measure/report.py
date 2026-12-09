"""Render the model cards into the table of ``RESULTS.md``.

The file is hand-written except for the block between the ``BEGIN``/``END`` markers, which
this module regenerates: ``python -m chess_lab.measure.report``.

Each row reads the card sections ``accuracy`` and ``cost``, written by ``measure.evaluate``, and the
positions and the epoch limit the model was really trained with (``training.effort_config`` and
``training.config``).
A missing value shows a dash.
"""

from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from chess_engine.paths import ROOT
from chess_lab.atomic import atomic_path
from chess_lab.models.store.cards import load_all_cards
from chess_lab.models.store.loader import split_spec
from chess_lab.models.target import Representation

HISTORY_FILE = ROOT / "docs" / "RESULTS.md"
BEGIN_MARKER = "<!-- BEGIN GENERATED TABLES -->"
END_MARKER = "<!-- END GENERATED TABLES -->"

_STATUS_ORDER = {"current": 0, "reference": 1, "retired": 2}
_DASH = "—"
_HEADER = (
    "| Model | Params | Representation | Effort | Positions (M) | Max epochs | Spearman | MAE | "
    "Excess (nats) | "
    "Best move, all / non-quiet | µs per eval |"
)
_ALIGNMENT = "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"
_OTHER_SAMPLE = "†"
_OLD_EFFORT = "‡"
#: Training date from which ``effort`` is a share of the TRAIN rows; before it, millions of positions.
EFFORT_CHANGE_DATE = "2026-11-16"
_NOTES = {
    _OTHER_SAMPLE: (
        "† Judged on another test sample than most rows, or before the sample hash was recorded: "
        "its accuracy columns are not comparable with the unmarked rows."
    ),
    _OLD_EFFORT: (
        "‡ Effort of the old meaning (millions of positions, until 2026-11-16); since then it is a "
        "share of the TRAIN rows, so the number of positions behind it depends on the data. "
        "Compare the Positions column, not the Effort one."
    ),
}


def _dig(card: Dict[str, Any], *keys: str) -> Any:
    """Follow nested keys of a card; None as soon as one is missing.

    :param card: Model card.
    :param keys: Keys to follow.
    :return: The value found, or None.
    """
    value: Any = card
    for key in keys:
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    return value


def _percent(value: Optional[float]) -> str:
    """Format a share in ``[0, 1]`` as a percentage."""
    return _DASH if value is None else f"{100 * value:.1f}%"


def _number(value: Optional[float], digits: int = 1) -> str:
    """Format a number, or a dash when it is missing."""
    return _DASH if value is None else f"{value:,.{digits}f}"


def _representation(card: Dict[str, Any]) -> str:
    """Short name of the target representation of a model."""
    fields = _dig(card, "training", "representation")
    return _DASH if not fields else Representation.from_dict(fields).name


def _effort(card: Dict[str, Any]) -> int:
    """Training effort of a card, -1 when it has none."""
    effort = _dig(card, "training", "effort")
    return -1 if effort is None else int(effort)


def _is_variant(card: Dict[str, Any]) -> bool:
    """Whether the card is a labelled variant (``name@e15-warm``) and not the plain ``name@e15``."""
    return "-" in (split_spec(card["name"])[1] or "")


def _best_key(card: Dict[str, Any]) -> Tuple[int, bool]:
    """Order of the cards of one model: highest effort, and at equal effort the plain one."""
    return _effort(card), not _is_variant(card)


def _sample_hash(card: Dict[str, Any]) -> Optional[str]:
    """Hash of the test sample a card was judged on (``accuracy.sample.hash``), if recorded."""
    return _dig(card, "accuracy", "sample", "hash")


def _reference_sample(cards: List[Dict[str, Any]]) -> Optional[str]:
    """The test sample most rows were judged on.

    :param cards: Cards of the table rows (in table order).
    :return: The most common recorded hash (the first one of the table on a tie), or None when no
        card has one, in which case nothing can be told apart.
    """
    counts = Counter(h for h in map(_sample_hash, cards) if h is not None)
    return counts.most_common(1)[0][0] if counts else None


def _positions(card: Dict[str, Any]) -> Optional[int]:
    """Positions the model was trained on, as the card recorded them (None on old cards)."""
    positions = _dig(card, "training", "effort_config", "positions")
    return _dig(card, "training", "recipe", "positions") if positions is None else positions


def _old_effort(card: Dict[str, Any]) -> bool:
    """Whether the effort of a card has the meaning it had before :data:`EFFORT_CHANGE_DATE`."""
    date = _dig(card, "training", "date")
    return (
        _dig(card, "training", "effort") is not None
        and date is not None
        and date < EFFORT_CHANGE_DATE
    )


def _other_sample(card: Dict[str, Any], reference: Optional[str]) -> bool:
    """Whether a card was judged on another sample than ``reference`` (only if it has accuracy)."""
    return (
        reference is not None
        and _dig(card, "accuracy") is not None
        and _sample_hash(card) != reference
    )


def _base_name(card: Dict[str, Any]) -> str:
    """Name of the model of a card, without the ``@tag``."""
    return split_spec(card["name"])[0]


def _row(card: Dict[str, Any], reference: Optional[str] = None) -> str:
    """One line of the history table.

    :param card: Model card.
    :param reference: Hash of the reference test sample; a card with another one (or none) is
        marked.
    :return: Markdown table row.
    """
    name = f"`{_base_name(card)}`"
    if card.get("status") == "retired":
        name += " (retired)"
    if _other_sample(card, reference):
        name += f" {_OTHER_SAMPLE}"
    accuracy = _dig(card, "accuracy", "all") or {}
    non_quiet = _dig(card, "accuracy", "non_quiet") or {}
    best_move = (
        f"{_percent(accuracy.get('best_move_agreement'))} / "
        f"{_percent(non_quiet.get('best_move_agreement'))}"
        if accuracy
        else _DASH
    )
    effort = _dig(card, "training", "effort")
    positions = _positions(card)
    cells = [
        name,
        _number(card.get("parameters"), 0),
        _representation(card),
        _DASH if effort is None else f"{effort}{' ' + _OLD_EFFORT if _old_effort(card) else ''}",
        _DASH if positions is None else f"{positions / 1e6:,.1f}",
        _number(_dig(card, "training", "config", "max_epochs"), 0),
        _number(accuracy.get("spearman"), 3),
        _number(accuracy.get("mae"), 3),
        _number(accuracy.get("excess"), 4),
        best_move,
        _number(_dig(card, "cost", "us_per_eval")),
    ]
    return "| " + " | ".join(cells) + " |"


def render_tables(cards: Optional[List[Dict[str, Any]]] = None) -> str:
    """The comparison table of all models.

    One row per model, the card of its highest effort; at equal effort, the plain ``name@e<effort>``
    and not a labelled variant, whatever the order the cards are loaded in.
    Models with status ``current``, ``reference`` (the retired heuristic ``h1``, kept as the record
    of the anchor) or ``retired`` are listed, in that order and by name within each status; a
    retired model is marked as such.

    :param cards: Model cards (default: all cards on disk).
    :return: Markdown, without the markers.
    """
    best: Dict[str, Dict[str, Any]] = {}
    for card in load_all_cards() if cards is None else cards:
        if card.get("status") not in _STATUS_ORDER:
            continue
        base = _base_name(card)
        if base not in best or _best_key(card) > _best_key(best[base]):
            best[base] = card
    rows = list(best.values())
    rows.sort(key=lambda card: (_STATUS_ORDER[card["status"]], _base_name(card)))
    reference = _reference_sample(rows)
    lines = [_HEADER, _ALIGNMENT, *(_row(card, reference) for card in rows)]
    notes = []
    if any(_other_sample(card, reference) for card in rows):
        notes.append(_NOTES[_OTHER_SAMPLE])
    if any(_old_effort(card) for card in rows):
        notes.append(_NOTES[_OLD_EFFORT])
    for note in notes:
        lines += ["", note]
    return "\n".join(lines)


def update_history_file(path: Optional[Path] = None) -> bool:
    """Replace the generated block of ``RESULTS.md``.

    :param path: File to update (default: ``RESULTS.md`` of the project).
    :return: True if the file was rewritten, False if it does not exist or has no markers yet.
    :raises ValueError: If the END marker comes before the BEGIN one.
    """
    path = HISTORY_FILE if path is None else path
    if not path.exists():
        return False
    text = path.read_text(encoding="utf-8")
    begin, end = text.find(BEGIN_MARKER), text.find(END_MARKER)
    if begin < 0 or end < 0:
        return False
    if end < begin:
        raise ValueError(f"{path}: END marker comes before BEGIN marker")
    head = text[:begin]
    tail = text[end + len(END_MARKER) :]
    with atomic_path(path) as temporary:
        temporary.write_text(
            f"{head}{BEGIN_MARKER}\n{render_tables()}\n{END_MARKER}{tail}", encoding="utf-8"
        )
    return True


if __name__ == "__main__":
    print("updated" if update_history_file() else f"nothing to update in {HISTORY_FILE}")
