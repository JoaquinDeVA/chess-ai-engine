//! Selection keys shared by the move pickers: a score with the position the move had before
//! sorting in the low bits, so keys never tie.

use shakmaty::Move;

/// Most moves of a position, the capacity of `MoveList`: a game reaches 218 at most, but a FEN
/// with too much material reaches 270.
pub(super) const MAX_MOVES: usize = 270;
/// Bits of a key that hold the position before sorting.
pub(super) const ORDER_BITS: u32 = 9;
// The position before sorting must fit in those bits.
const _: () = assert!(MAX_MOVES <= 1 << ORDER_BITS);

/// Largest magnitude accepted by [`key`] before shifting by `ORDER_BITS` so keys always fit `i32`.
const MAX_KEY_SCORE: i32 = 1 << 21;

/// Key of a move that came `incoming`-th: the higher `score`, the earlier; at equal scores the
/// lower `incoming`.
pub(super) fn key(score: i32, incoming: usize) -> i32 {
    (score.clamp(-MAX_KEY_SCORE, MAX_KEY_SCORE) << ORDER_BITS) | (MAX_MOVES - 1 - incoming) as i32
}

/// The best by key of the moves from `cursor` to the end of `keys`, moved to `cursor`.
#[inline(always)]
pub(super) fn select<K: Ord + Copy>(moves: &mut [Move], keys: &mut [K], cursor: usize) -> Move {
    // The best key is kept apart: reading it back through `best` is slower.
    let (mut best, mut top) = (cursor, keys[cursor]);
    for (i, &key) in keys.iter().enumerate().skip(cursor + 1) {
        if key > top {
            (best, top) = (i, key);
        }
    }
    moves.swap(cursor, best);
    keys.swap(cursor, best);
    moves[cursor]
}
