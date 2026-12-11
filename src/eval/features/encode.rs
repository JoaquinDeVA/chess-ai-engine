//! The active inputs of a position as the laboratory stores them in its caches: one entry per
//! piece, then the threats, in the index space of the network. It is the one encoder of the
//! laboratory; `tests/core/reference.py` is its slow reference.

use arrayvec::ArrayVec;
use shakmaty::{Chess, Position};

use super::{dense_inputs, input_index, too_many_entries, MAX_ENTRIES};

/// The active entries of `pos` (index and value), in the order of the reference: the pieces from
/// the highest square down (as `piece_map` lists them), then the threats.
/// A position with more entries than the family has room for (more than 32 pieces) is an error.
#[cfg_attr(not(feature = "python"), allow(dead_code))]
pub(crate) fn encode(pos: &Chess) -> Result<ArrayVec<(usize, f32), MAX_ENTRIES>, String> {
    let mover = pos.turn();
    let board = pos.board();
    let pieces = board.occupied().into_iter().rev().map(|square| {
        let piece = board.piece_at(square).expect("occupied");
        (input_index(mover, piece.color, piece.role, square), 1.0)
    });
    let mut entries = ArrayVec::new();
    for entry in pieces.chain(dense_inputs(pos)) {
        entries.try_push(entry).map_err(|_| too_many_entries())?;
    }
    Ok(entries)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::position_from_fen;
    use crate::board::START_FEN;

    #[test]
    fn the_start_position_has_a_piece_entry_per_piece_and_then_the_threats() {
        let start = START_FEN;
        let entries = encode(&position_from_fen(start).unwrap()).unwrap();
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

    #[test]
    fn more_than_32_pieces_is_an_error_not_a_panic() {
        let fen = "rnbqkbnr/pppppppp/pppppppp/8/8/PPPPPPPP/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
        let error = encode(&position_from_fen(fen).unwrap()).err().unwrap();
        assert!(error.contains("too many"), "{error}");
    }
}
