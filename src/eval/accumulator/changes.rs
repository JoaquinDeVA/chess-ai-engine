//! The pieces a move takes off and puts on the board, which the accumulator follows.

use shakmaty::{Color, Move, Piece, Role, Square};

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
pub(super) fn changes(mover: Color, m: &Move) -> MoveChanges {
    let own = |role| Piece { color: mover, role };
    let other = |role| Piece {
        color: !mover,
        role,
    };
    match *m {
        Move::Normal {
            role,
            from,
            capture,
            to,
            promotion,
        } => {
            let removed = (own(role), from);
            let added = (own(promotion.unwrap_or(role)), to);
            match capture {
                Some(taken) => MoveChanges::Capture([removed, added, (other(taken), to)]),
                None => MoveChanges::Quiet([removed, added]),
            }
        }
        Move::EnPassant { from, to } => MoveChanges::Capture([
            (own(Role::Pawn), from),
            (own(Role::Pawn), to),
            (
                other(Role::Pawn),
                Square::from_coords(to.file(), from.rank()),
            ),
        ]),
        Move::Castle { king, rook } => {
            let kingside = rook.file() > king.file();
            let (king_file, rook_file) = if kingside {
                (shakmaty::File::G, shakmaty::File::F)
            } else {
                (shakmaty::File::C, shakmaty::File::D)
            };
            let king_to = Square::from_coords(king_file, king.rank());
            MoveChanges::Castle([
                (own(Role::King), king),
                (own(Role::King), king_to),
                (own(Role::Rook), rook),
                (own(Role::Rook), Square::from_coords(rook_file, rook.rank())),
            ])
        }
        Move::Put { .. } => unreachable!("there are no drops in chess"),
    }
}
