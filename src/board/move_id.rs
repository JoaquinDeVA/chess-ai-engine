//! Identity of moves.

use shakmaty::{File, Move, Role, Square};

/// Identity of a move by its squares and promotion (as `chess.Move` compares moves), a number
/// that orders like the UCI string (`e2e4` < `e7e8q`). Captured pieces do not count. It is
/// `(from · 64 + to) · 8 + promotion`: 15 bits, so it fits in a `u16`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MoveId(u16);

impl MoveId {
    /// The largest value of the 15 bits of an id (32767), above every id a move can have: the
    /// largest real one is `h8h8` with the last promotion code, 32765.
    pub(crate) const MAX: MoveId = MoveId(64 * 64 * 8 - 1);

    /// The id as the number it is made of, to pack it.
    pub(crate) const fn bits(self) -> u16 {
        self.0
    }

    /// The id that `bits` came from.
    pub(crate) const fn from_bits(bits: u16) -> MoveId {
        MoveId(bits)
    }

    /// Index of the pair `(from, to)` in `0..4096`: the id without the promotion.
    pub(crate) const fn square_pair(self) -> usize {
        (self.0 >> PROMOTION_BITS) as usize
    }
}

/// Bits of a `MoveId` that hold the promotion, below the pair of squares.
const PROMOTION_BITS: u32 = 3;

pub fn move_id(m: &Move) -> MoveId {
    let (from, to, promotion) = match *m {
        Move::Normal {
            from,
            to,
            promotion,
            ..
        } => (from, to, promotion),
        Move::EnPassant { from, to } => (from, to, None),
        Move::Castle { king, rook } => {
            let file = if rook.file() > king.file() { 6 } else { 2 };
            let to = Square::from_coords(File::new(file), king.rank());
            (king, to, None)
        }
        Move::Put { to, .. } => (to, to, None),
    };
    let promo = match promotion {
        None => 0,
        Some(Role::Bishop) => 1,
        Some(Role::Knight) => 2,
        Some(Role::Queen) => 3,
        Some(Role::Rook) => 4,
        Some(_) => 5,
    };
    let square = |s: Square| (s.file() as u16) * 8 + s.rank() as u16;
    MoveId((((square(from) * 64) + square(to)) << PROMOTION_BITS) + promo)
}
