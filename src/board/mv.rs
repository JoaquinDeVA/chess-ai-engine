//! Compact 16-bit move encoding, stack-allocated move list, and move identity.

use arrayvec::ArrayVec;

use super::types::{CastlingSide, File, Rank, Role, Square};

/// Most legal moves of a position supported by `MoveList`: a standard game reaches at most 218,
/// while synthetic FENs with extra material can reach 270.
pub const MAX_MOVES: usize = 270;

/// Fixed-capacity stack list of moves (544 bytes with 2-byte `Move`).
pub type MoveList = ArrayVec<Move, MAX_MOVES>;

/// Compact 16-bit move: `from` (bits `0..6`), `to` (bits `6..12`), `flags` (bits `12..16`).
///
/// For castling, `to` is the king's destination square (`g1`/`c1`/`g8`/`c8`).
/// Flag bit 2 (`0b0100`) marks captures (including en passant and capturing promotions).
/// Flag bit 3 (`0b1000`) marks promotions; low two bits encode `N=0, B=1, R=2, Q=3`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Move(u16);

const _: () = assert!(size_of::<Move>() == 2);

impl Move {
    pub const QUIET: u16 = 0;
    pub const DOUBLE_PAWN: u16 = 1;
    pub const KING_CASTLE: u16 = 2;
    pub const QUEEN_CASTLE: u16 = 3;
    pub const CAPTURE: u16 = 4;
    pub const EP_CAPTURE: u16 = 5;
    pub const PROMO_KNIGHT: u16 = 8;
    pub const PROMO_BISHOP: u16 = 9;
    pub const PROMO_ROOK: u16 = 10;
    pub const PROMO_QUEEN: u16 = 11;
    pub const PROMO_CAP_KNIGHT: u16 = 12;
    pub const PROMO_CAP_BISHOP: u16 = 13;
    pub const PROMO_CAP_ROOK: u16 = 14;
    pub const PROMO_CAP_QUEEN: u16 = 15;

    #[inline(always)]
    pub const fn new(from: Square, to: Square, flags: u16) -> Move {
        Move((from as u16) | ((to as u16) << 6) | (flags << 12))
    }

    #[inline(always)]
    pub const fn quiet(from: Square, to: Square) -> Move {
        Move::new(from, to, Self::QUIET)
    }

    #[inline(always)]
    pub const fn double_pawn(from: Square, to: Square) -> Move {
        Move::new(from, to, Self::DOUBLE_PAWN)
    }

    #[inline(always)]
    pub const fn capture(from: Square, to: Square) -> Move {
        Move::new(from, to, Self::CAPTURE)
    }

    #[inline(always)]
    pub const fn en_passant(from: Square, to: Square) -> Move {
        Move::new(from, to, Self::EP_CAPTURE)
    }

    #[inline(always)]
    pub const fn castle(king_from: Square, king_to: Square, side: CastlingSide) -> Move {
        let flag = match side {
            CastlingSide::KingSide => Self::KING_CASTLE,
            CastlingSide::QueenSide => Self::QUEEN_CASTLE,
        };
        Move::new(king_from, king_to, flag)
    }

    #[inline(always)]
    pub const fn promotion_move(from: Square, to: Square, promo: Role, capture: bool) -> Move {
        let code = match promo {
            Role::Knight => 0,
            Role::Bishop => 1,
            Role::Rook => 2,
            Role::Queen => 3,
            _ => panic!("invalid promotion role"),
        };
        let flag = if capture {
            Self::PROMO_CAP_KNIGHT + code
        } else {
            Self::PROMO_KNIGHT + code
        };
        Move::new(from, to, flag)
    }

    #[inline(always)]
    pub const fn from(self) -> Square {
        Square::new((self.0 & 0x3F) as u8)
    }

    #[inline(always)]
    pub const fn to(self) -> Square {
        Square::new(((self.0 >> 6) & 0x3F) as u8)
    }

    #[inline(always)]
    pub const fn flags(self) -> u16 {
        self.0 >> 12
    }

    #[inline(always)]
    pub const fn is_capture(self) -> bool {
        (self.flags() & 0b0100) != 0
    }

    #[inline(always)]
    pub const fn is_promotion(self) -> bool {
        (self.flags() & 0b1000) != 0
    }

    #[inline(always)]
    pub const fn is_noisy(self) -> bool {
        (self.flags() & 0b1100) != 0
    }

    #[inline(always)]
    pub const fn is_en_passant(self) -> bool {
        self.flags() == Self::EP_CAPTURE
    }

    #[inline(always)]
    pub const fn is_double_pawn(self) -> bool {
        self.flags() == Self::DOUBLE_PAWN
    }

    #[inline(always)]
    pub const fn is_castle(self) -> bool {
        let f = self.flags();
        f == Self::KING_CASTLE || f == Self::QUEEN_CASTLE
    }

    #[inline(always)]
    pub const fn castle_side(self) -> Option<CastlingSide> {
        match self.flags() {
            Self::KING_CASTLE => Some(CastlingSide::KingSide),
            Self::QUEEN_CASTLE => Some(CastlingSide::QueenSide),
            _ => None,
        }
    }

    #[inline(always)]
    pub const fn promotion(self) -> Option<Role> {
        if self.is_promotion() {
            Some(Role::from_index(((self.flags() & 0b0011) + 1) as usize))
        } else {
            None
        }
    }

    /// The square of the pawn captured by an en passant move.
    #[inline(always)]
    pub const fn ep_captured_square(self) -> Square {
        Square::from_coords(
            File::ALL[self.to().file() as usize],
            Rank::ALL[self.from().rank() as usize],
        )
    }

    #[inline(always)]
    pub const fn raw(self) -> u16 {
        self.0
    }
}

/// Identity of a move by its squares and promotion, packed into 15 bits:
/// `(from · 64 + to) · 8 + promotion` where square is `file * 8 + rank` and promotion is
/// `None=0, B=1, N=2, Q=3, R=4` (matching UCI alphabetical order).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MoveId(u16);

impl MoveId {
    /// Largest value of the 15 bits of an id (32767).
    pub(crate) const MAX: MoveId = MoveId(64 * 64 * 8 - 1);

    #[inline(always)]
    pub(crate) const fn bits(self) -> u16 {
        self.0
    }

    #[inline(always)]
    pub(crate) const fn from_bits(bits: u16) -> MoveId {
        MoveId(bits)
    }

    /// Index of the pair `(from, to)` in `0..4096`.
    #[inline(always)]
    pub(crate) const fn square_pair(self) -> usize {
        (self.0 >> PROMOTION_BITS) as usize
    }
}

const PROMOTION_BITS: u32 = 3;

#[inline(always)]
pub fn move_id(m: Move) -> MoveId {
    let from = m.from();
    let to = m.to();
    let promo = match m.promotion() {
        None => 0,
        Some(Role::Bishop) => 1,
        Some(Role::Knight) => 2,
        Some(Role::Queen) => 3,
        Some(Role::Rook) => 4,
        Some(_) => 5,
    };
    let sq = |s: Square| (s.file() as u16) * 8 + s.rank() as u16;
    MoveId((((sq(from) * 64) + sq(to)) << PROMOTION_BITS) + promo)
}
