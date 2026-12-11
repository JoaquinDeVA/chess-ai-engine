//! The inputs of the network, seen from one side (the `view`): `pst_threats_kb8` has one entry per
//! piece, color and square for each of eight king buckets of the viewing side's king, the view's
//! own pieces in the first half of a bucket and the opponent's in the second, then the five dense
//! threat inputs ([`threats`]). The board is seen from the view's home rank and, when its king is
//! on files `e..=h`, mirrored left-right so that the king always stands on files `a..=d`.
//! `chess_lab.features.encode_many_python`, in the laboratory, is the slow reference of the inputs.

mod encode;
mod threats;

pub use encode::{encode, Encoded};
pub use threats::THREAT_INPUTS;

use shakmaty::{Chess, Color, Role, Square};
use threats::threats;

/// Name of the inputs of the network, the `features` of its model file.
pub const FEATURES: &str = "pst_threats_kb8";

/// The error of a position with more pieces than there is room for.
pub(in crate::eval) fn too_many_entries() -> String {
    format!("too many pieces to encode: at most {MAX_PIECES} are supported")
}

/// The side of an accumulator, by color: White 0, Black 1.
pub(in crate::eval) fn slot(color: Color) -> usize {
    usize::from(color == Color::Black)
}
const OPPONENT_PIECE_BLOCK: usize = 6 * 64;
/// Rows of one king bucket: one per piece, color and square.
pub const BUCKET_STRIDE: usize = 2 * OPPONENT_PIECE_BLOCK;
/// King buckets of a view.
pub const KING_BUCKETS: usize = 8;
/// Piece inputs: one block of [`BUCKET_STRIDE`] per king bucket.
pub const PIECE_INPUTS: usize = KING_BUCKETS * BUCKET_STRIDE;
/// Number of inputs (rows of the first layer).
pub const INPUTS: usize = PIECE_INPUTS + THREAT_INPUTS;
/// Most pieces on a board.
pub const MAX_PIECES: usize = 32;
/// Most active piece entries of a view.
pub const MAX_ENTRIES: usize = MAX_PIECES;
// The laboratory stores an input as `index + 1` in a `u16` (0 pads).
const _: () = assert!(INPUTS < u16::MAX as usize);

/// Whether the board of `view` is mirrored left-right, and its king bucket (0..8), for the king of
/// the color `view` on `king_sq`.
pub(in crate::eval) fn king_view(view: Color, king_sq: Square) -> (bool, usize) {
    let mirror = (u32::from(king_sq) & 7) >= 4;
    let k = if view == Color::Black {
        king_sq.flip_vertical()
    } else {
        king_sq
    };
    let k = if mirror { k.flip_horizontal() } else { k };
    let (rank, file) = (u32::from(k) >> 3, u32::from(k) & 7);
    let right = usize::from(file >= 2);
    let bucket = match rank {
        0 => right,
        1 => 2 + right,
        2 | 3 => 4 + right,
        4 | 5 => 6,
        _ => 7,
    };
    (mirror, bucket)
}

/// Index of a piece among the piece inputs of `view`, whose king stands on `king_sq`.
pub(in crate::eval) fn input_index(
    view: Color,
    king_sq: Square,
    color: Color,
    role: Role,
    square: Square,
) -> usize {
    let (mirror, bucket) = king_view(view, king_sq);
    let mut sq = if view == Color::Black {
        square.flip_vertical()
    } else {
        square
    };
    if mirror {
        sq = sq.flip_horizontal();
    }
    let mut base = (role as usize - 1) * 64 + u32::from(sq) as usize;
    if color != view {
        base += OPPONENT_PIECE_BLOCK;
    }
    bucket * BUCKET_STRIDE + base
}

/// The dense inputs of `pos` (the threats), each with its row of the first layer; they are not
/// pieces, so they are computed from the board at every evaluation.
pub(in crate::eval) fn dense_inputs(pos: &Chess) -> impl Iterator<Item = (usize, f32)> {
    (PIECE_INPUTS..).zip(threats(pos))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_king_square_has_its_mirror_flag_and_bucket() {
        // Buckets by rank from the view's side, files a to h.
        let ranks = [
            [0, 0, 1, 1, 1, 1, 0, 0],
            [2, 2, 3, 3, 3, 3, 2, 2],
            [4, 4, 5, 5, 5, 5, 4, 4],
            [4, 4, 5, 5, 5, 5, 4, 4],
            [6; 8],
            [6; 8],
            [7; 8],
            [7; 8],
        ];
        for square in Square::ALL {
            let (rank, file) = (usize::from(square) / 8, usize::from(square) % 8);
            let expected = (file >= 4, ranks[rank][file]);
            assert_eq!(king_view(Color::White, square), expected, "{square}");
            let flipped = square.flip_vertical();
            assert_eq!(king_view(Color::Black, flipped), expected, "{flipped}");
        }
    }
}
