//! The inputs of the network, seen from the side to move. There are two families, named by the
//! `features` of a model file: `pst_threats` (here, the network that plays) has one entry per
//! piece, color and square, the mover's pieces in the first block and the opponent's in the
//! second, each color seen from its own home rank, then the five dense threat inputs
//! ([`threats`]); `pst_threats_kpz` ([`kpz`]) adds the king of the view, the pawn structure and the
//! king zone. The sizes are defined here and read by the laboratory through `_core`;
//! `tests/core/reference.py` is the slow reference of the inputs.

mod encode;
mod kpz;
mod threats;

pub(crate) use encode::encode;
pub(in crate::eval) use kpz::{
    dense_inputs as kpz_dense_inputs, king_bucket, pawn_kinds, pawn_row, piece_row, PawnKinds,
};
pub(crate) use kpz::{encode_kpz, KPZ_FEATURES};

use shakmaty::{Chess, Color, Role, Square};
use threats::{threats, THREAT_INPUTS};

/// Name of the inputs of the network that plays, the `features` of its model file.
pub(crate) const FEATURES: &str = "pst_threats";

/// The sizes of a family of inputs, which the laboratory reads.
#[cfg_attr(not(feature = "python"), allow(dead_code))]
#[derive(Clone, Copy, Debug)]
pub(crate) struct FeatureSet {
    /// Rows of the first layer.
    pub(crate) inputs: usize,
    /// Rows of the pieces, all the blocks.
    pub(crate) piece_inputs: usize,
    /// Rows of the pawn structure (they come right after the pieces).
    pub(crate) pawn_inputs: usize,
    /// Dense inputs (the last rows).
    pub(crate) dense_inputs: usize,
    /// Most active entries of a position.
    pub(crate) max_entries: usize,
    /// Blocks of the piece rows by the king of the view.
    pub(crate) buckets: usize,
}

/// A family of inputs: the one a model file names with its `features`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Family {
    /// [`FEATURES`]: the network that plays.
    PstThreats,
    /// [`KPZ_FEATURES`].
    PstThreatsKpz,
}

impl Family {
    /// Every family.
    #[cfg_attr(not(feature = "python"), allow(dead_code))]
    pub(crate) const ALL: &'static [Family] = &[Family::PstThreats, Family::PstThreatsKpz];

    /// The family called `name`, if there is one.
    pub(crate) fn from_name(name: &str) -> Option<Family> {
        match name {
            FEATURES => Some(Family::PstThreats),
            KPZ_FEATURES => Some(Family::PstThreatsKpz),
            _ => None,
        }
    }

    /// The `features` name of the family.
    #[cfg_attr(not(feature = "python"), allow(dead_code))]
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Family::PstThreats => FEATURES,
            Family::PstThreatsKpz => KPZ_FEATURES,
        }
    }

    /// The sizes of the family.
    pub(crate) const fn set(self) -> FeatureSet {
        match self {
            Family::PstThreats => PST_SET,
            Family::PstThreatsKpz => kpz::KPZ_SET,
        }
    }
}

const PST_SET: FeatureSet = FeatureSet {
    inputs: INPUTS,
    piece_inputs: PIECE_INPUTS,
    pawn_inputs: 0,
    dense_inputs: THREAT_INPUTS,
    max_entries: MAX_ENTRIES,
    buckets: 1,
};

/// The error of a position with more active entries than a family has room for.
pub(in crate::eval) fn too_many_entries() -> String {
    format!("too many pieces to encode: at most {MAX_PIECES} are supported")
}

/// The side of an accumulator, by color: White 0, Black 1.
pub(in crate::eval) fn slot(color: Color) -> usize {
    usize::from(color == Color::Black)
}
const OPPONENT_PIECE_BLOCK: usize = 6 * 64;
/// Piece inputs: one per piece, color and square.
pub(crate) const PIECE_INPUTS: usize = 2 * OPPONENT_PIECE_BLOCK;
/// Number of inputs (rows of the first layer).
pub(crate) const INPUTS: usize = PIECE_INPUTS + THREAT_INPUTS;
/// Most pieces on a board.
pub(super) const MAX_PIECES: usize = 32;
/// Most active inputs of a position: every piece and every threat input.
pub(crate) const MAX_ENTRIES: usize = MAX_PIECES + THREAT_INPUTS;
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
