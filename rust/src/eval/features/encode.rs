//! The active inputs of a position as the laboratory stores them in its caches: one entry per
//! piece, then the threats, in the index space of `chess_lab/models/features.py`. It is the one
//! encoder of the laboratory; `features.py` stays as its slow reference in the tests.

use shakmaty::{Chess, Position};

use super::{dense_inputs, input_index};

/// Appends the active entries of `pos` (index and value) to `indices` and `values`, in the order of
/// `features.py`: the pieces from the highest square down (as `piece_map` lists them), then the
/// threats.
pub fn encode(pos: &Chess, indices: &mut Vec<i64>, values: &mut Vec<f32>) {
    let mover = pos.turn();
    let board = pos.board();
    for square in board.occupied().into_iter().rev() {
        let piece = board.piece_at(square).expect("occupied");
        indices.push(input_index(mover, piece.color, piece.role, square) as i64);
        values.push(1.0);
    }
    for (index, value) in dense_inputs(pos) {
        indices.push(index as i64);
        values.push(value);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::position_from_fen;

    #[test]
    fn the_start_position_has_a_piece_entry_per_piece_and_then_the_threats() {
        let start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
        let (mut indices, mut values) = (Vec::new(), Vec::new());
        encode(
            &position_from_fen(start).unwrap(),
            &mut indices,
            &mut values,
        );
        assert_eq!(indices.len(), 37);
        // h8 rook of the rival comes first; a1 rook of the mover is the last piece
        assert_eq!(indices[0], 384 + 3 * 64 + 7);
        assert_eq!(indices[31], 3 * 64);
        assert_eq!(indices[32..], [768, 769, 770, 771, 772]);
        assert!(values[..32].iter().all(|&v| v == 1.0));
        assert_eq!(values[32..], [0.0; 5]);
    }
}
