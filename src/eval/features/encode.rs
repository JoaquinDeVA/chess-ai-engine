//! The active inputs of a position as the laboratory stores them in its caches: the piece entries
//! of the side to move's view, those of its rival's view, and the five dense threats. It is the one
//! encoder of the laboratory; `chess_lab.features.encode_many_python`, in the laboratory, is its slow reference.

use arrayvec::ArrayVec;
use shakmaty::{Chess, Position};

use super::threats::threats;
use super::{king_view, piece_index, too_many_entries, MAX_ENTRIES, THREAT_INPUTS};

/// The active inputs of a position.
#[derive(Debug, Clone, PartialEq)]
pub struct Encoded {
    /// Piece rows (0-based) of the view of the side to move.
    pub mover: ArrayVec<usize, MAX_ENTRIES>,
    /// Piece rows (0-based) of the view of the rival.
    pub rival: ArrayVec<usize, MAX_ENTRIES>,
    /// The dense threat inputs, which only reach the mover's view.
    pub dense: [f32; THREAT_INPUTS],
}

/// The active entries of `pos`: for each view the pieces from the highest square down (as
/// `piece_map` lists them), then the threats. A position with more than 32 pieces, or without a
/// king of each color, is an error.
pub fn encode(pos: &Chess) -> Result<Encoded, String> {
    let board = pos.board();
    let occupied = board.occupied();
    if occupied.count() > MAX_ENTRIES {
        return Err(too_many_entries());
    }
    let mover = pos.turn();
    let mut views = [ArrayVec::new(), ArrayVec::new()];
    for (list, view) in views.iter_mut().zip([mover, !mover]) {
        let king = board
            .king_of(view)
            .ok_or_else(|| format!("{view:?} has no king"))?;
        let (mirror, bucket) = king_view(view, king);
        for square in occupied.into_iter().rev() {
            let piece = board.piece_at(square).expect("occupied");
            list.push(piece_index(
                view,
                mirror,
                bucket,
                piece.color,
                piece.role,
                square,
            ));
        }
    }
    let [mover, rival] = views;
    Ok(Encoded {
        mover,
        rival,
        dense: threats(pos),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::position_from_fen;
    use crate::board::START_FEN;

    #[test]
    fn the_start_position_has_a_piece_entry_per_piece_in_each_view() {
        let encoded = encode(&position_from_fen(START_FEN).unwrap()).unwrap();
        assert_eq!((encoded.mover.len(), encoded.rival.len()), (32, 32));
        // White's king on e1 is mirrored to d1: bucket 1.
        // h8 rook of the rival comes first, mirrored to a8; a1 rook of the mover is the last
        // piece, mirrored to h1.
        assert_eq!(encoded.mover[0], BUCKET_1 + 384 + 3 * 64 + 56);
        assert_eq!(encoded.mover[31], BUCKET_1 + 3 * 64 + 7);
        // Black's king on e8 is seen from e1 and the board is symmetric, so both views hold the
        // same rows, listed in another order.
        let sorted = |rows: &[usize]| {
            let mut rows = rows.to_vec();
            rows.sort_unstable();
            rows
        };
        assert_eq!(sorted(&encoded.mover), sorted(&encoded.rival));
        assert_eq!(encoded.dense, [0.0; 5]);
    }

    /// First row of bucket 1, where both kings of the start position are.
    const BUCKET_1: usize = super::super::BUCKET_STRIDE;

    #[test]
    fn more_than_32_pieces_is_an_error_not_a_panic() {
        let fen = "rnbqkbnr/pppppppp/pppppppp/8/8/PPPPPPPP/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
        let error = encode(&position_from_fen(fen).unwrap()).err().unwrap();
        assert!(error.contains("too many"), "{error}");
    }
}
