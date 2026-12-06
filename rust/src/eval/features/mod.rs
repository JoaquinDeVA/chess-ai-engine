//! The inputs of the network, seen from the side to move: one entry per piece, color and square,
//! the mover's pieces in the first block and the opponent's in the second, each color seen from its
//! own home rank, then the five dense threat inputs ([`threats`]). The sizes are defined here and
//! read by the laboratory through `_core`; `tests/core/reference.py` is the slow reference of the inputs.

mod encode;
mod threats;

pub use encode::encode;

use shakmaty::{Chess, Color, Role, Square};
use threats::threats;
pub use threats::THREAT_INPUTS;

/// Name of these inputs: the only `features` a model file may carry.
pub const FEATURES: &str = "pst_threats";
const OPPONENT_PIECE_BLOCK: usize = 6 * 64;
/// Piece inputs: one per piece, color and square.
pub const PIECE_INPUTS: usize = 2 * OPPONENT_PIECE_BLOCK;
/// Number of inputs (rows of the first layer).
pub const INPUTS: usize = PIECE_INPUTS + THREAT_INPUTS;
/// Most pieces on a board.
const MAX_PIECES: usize = 32;
/// Most active inputs of a position: every piece and every threat input.
pub const MAX_ENTRIES: usize = MAX_PIECES + THREAT_INPUTS;
// The laboratory stores an input as `index + 1` in a `u16` (0 pads).
const _: () = assert!(INPUTS < u16::MAX as usize);

/// Index of a piece among the piece inputs when `mover` is the side to move.
pub(in crate::eval) fn input_index(
    mover: Color,
    color: Color,
    role: Role,
    square: Square,
) -> usize {
    let mut index = (role as usize - 1) * 64;
    if color != mover {
        index += OPPONENT_PIECE_BLOCK;
    }
    let square = if color == Color::Black {
        square.flip_vertical()
    } else {
        square
    };
    index + u32::from(square) as usize
}

/// The dense inputs of `pos` (the threats), each with its row of the first layer; they are not
/// pieces, so they are computed from the board at every evaluation.
pub(in crate::eval) fn dense_inputs(pos: &Chess) -> impl Iterator<Item = (usize, f32)> {
    (PIECE_INPUTS..).zip(threats(pos))
}
