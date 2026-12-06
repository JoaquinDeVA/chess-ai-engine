//! The active inputs of a position as the laboratory stores them in its caches: one entry per
//! piece, then the threats, in the index space of the network. It is the one encoder of the
//! laboratory; `tests/core/reference.py` is its slow reference.

use arrayvec::ArrayVec;
use shakmaty::{Chess, Position};

use super::{dense_inputs, input_index, MAX_ENTRIES};

/// The active entries of `pos` (index and value), in the order of the reference: the pieces from
/// the highest square down (as `piece_map` lists them), then the threats.
pub fn encode(pos: &Chess) -> ArrayVec<(usize, f32), MAX_ENTRIES> {
    let mover = pos.turn();
    let board = pos.board();
    let pieces = board.occupied().into_iter().rev().map(|square| {
        let piece = board.piece_at(square).expect("occupied");
        (input_index(mover, piece.color, piece.role, square), 1.0)
    });
    pieces.chain(dense_inputs(pos)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::position_from_fen;

    #[test]
    fn the_start_position_has_a_piece_entry_per_piece_and_then_the_threats() {
        let start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
        let entries = encode(&position_from_fen(start).unwrap());
        let indices: Vec<usize> = entries.iter().map(|&(index, _)| index).collect();
        let values: Vec<f32> = entries.iter().map(|&(_, value)| value).collect();
        assert_eq!(indices.len(), 37);
        // h8 rook of the rival comes first; a1 rook of the mover is the last piece
        assert_eq!(indices[0], 384 + 3 * 64 + 7);
        assert_eq!(indices[31], 3 * 64);
        assert_eq!(indices[32..], [768, 769, 770, 771, 772]);
        assert!(values[..32].iter().all(|&v| v == 1.0));
        assert_eq!(values[32..], [0.0; 5]);
    }
}
