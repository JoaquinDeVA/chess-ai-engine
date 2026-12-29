//! Selection helper shared by the move pickers.

use crate::board::Move;

/// The best by score of the moves from `cursor` to the end of `scores`, moved to `cursor`.
#[inline(always)]
pub(super) fn select<K: Ord + Copy>(moves: &mut [Move], scores: &mut [K], cursor: usize) -> Move {
    // The best score is kept apart: reading it back through `best` is slower.
    let (mut best, mut top) = (cursor, scores[cursor]);
    for (i, &score) in scores.iter().enumerate().skip(cursor + 1) {
        if score > top {
            (best, top) = (i, score);
        }
    }
    moves.swap(cursor, best);
    scores.swap(cursor, best);
    moves[cursor]
}
