//! Scores of the search: bounds, mate values and their conversion for the table.

use crate::eval::EVAL_LIMIT;

/// A bound beyond every value, the window of the root.
pub const INFINITE: i32 = 32_000;
/// Value of a mate on the board; a mate `n` plies from the root is worth `MATE - n` to the winner,
/// so a quicker mate is preferred one unit per ply.
pub const MATE: i32 = 31_000;
/// Values from here out are mates: no line is longer than `MATE - MATE_BOUND` plies, and every
/// evaluation is within `EVAL_LIMIT`, far below.
pub const MATE_BOUND: i32 = MATE - 1_000;

/// Value of a position the endgame tables win for the side to move: far above every evaluation
/// (`EVAL_LIMIT`) and below every mate, so a tablebase win is worth more than any position the
/// search judges and less than a mate it found.
pub const TB_WIN: i32 = 20_000;
/// Values from here to `MATE_BOUND` are tablebase wins/losses (`±(TB_WIN - ply)`), so quicker
/// tablebase wins and slower tablebase losses are preferred.
pub const TB_BOUND: i32 = TB_WIN - 1_000;

// The order of the scores: evaluations, tablebase wins, mates and the bound beyond them all.
const _: () = assert!(
    EVAL_LIMIT < TB_BOUND
        && TB_BOUND < TB_WIN
        && TB_WIN < MATE_BOUND
        && MATE_BOUND < MATE
        && MATE < INFINITE
);

/// A value as the table keeps it: the distance to a mate or tablebase result counts from the node,
/// not from the root. The map is increasing, so the bounds of the window can go through it as well.
pub(super) fn for_table(value: i32, ply: i32) -> i32 {
    if (TB_BOUND..INFINITE).contains(&value) {
        value + ply
    } else if (-INFINITE + 1..=-TB_BOUND).contains(&value) {
        value - ply
    } else {
        value
    }
}

/// The inverse of [`for_table`] for a node at `ply`.
pub(super) fn at_ply(value: i32, ply: i32) -> i32 {
    if (TB_BOUND..INFINITE).contains(&value) {
        value - ply
    } else if (-INFINITE + 1..=-TB_BOUND).contains(&value) {
        value + ply
    } else {
        value
    }
}
