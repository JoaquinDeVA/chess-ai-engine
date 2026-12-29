//! The pieces a move takes off and puts on the board, which the accumulator follows.

use crate::board::{Color, Move, Piece, Role, Square};

/// The pieces a move takes off and puts on the board: `(removed, added)` for quiet moves and
/// promotions, plus `captured` for captures and en passant, or both king and rook pairs for
/// castling.
pub(super) enum MoveChanges {
    Quiet([(Piece, Square); 2]),
    Capture([(Piece, Square); 3]),
    Castle([(Piece, Square); 4]),
}

/// The pieces a move takes off and puts on the board.
///
/// Inlined: returned through memory, the list is written byte by byte and read back in wide loads,
/// which stalls the processor on every move.
#[inline(always)]
pub(super) fn changes(
    mover: Color,
    m: Move,
    moved_role: Role,
    captured: Option<Role>,
) -> MoveChanges {
    let own = |role| Piece::new(mover, role);
    let other = |role| Piece::new(!mover, role);
    if let Some(side) = m.castle_side() {
        return MoveChanges::Castle([
            (own(Role::King), m.from()),
            (own(Role::King), m.to()),
            (own(Role::Rook), side.rook_from(mover)),
            (own(Role::Rook), side.rook_to(mover)),
        ]);
    }
    if m.is_en_passant() {
        return MoveChanges::Capture([
            (own(Role::Pawn), m.from()),
            (own(Role::Pawn), m.to()),
            (other(Role::Pawn), m.ep_captured_square()),
        ]);
    }
    let removed = (own(moved_role), m.from());
    let added = (own(m.promotion().unwrap_or(moved_role)), m.to());
    match captured {
        Some(taken) => MoveChanges::Capture([removed, added, (other(taken), m.to())]),
        None => MoveChanges::Quiet([removed, added]),
    }
}
