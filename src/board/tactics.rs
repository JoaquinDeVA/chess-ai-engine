//! Tactical facts about a position that the search and evaluation share: piece values, the
//! cheapest attacker of a square, whether a move is noisy, and whether it gives check.

use super::attacks::{bishop_attacks, king_attacks, knight_attacks, pawn_attacks, rook_attacks};
use super::mv::Move;
use super::position::Position;
use super::types::{Bitboard, Color, Role, Square};

/// Material value of a role in pawns; the king is worth more than any gain.
#[inline(always)]
pub(crate) const fn piece_value(role: Role) -> i32 {
    match role {
        Role::Pawn => 1,
        Role::Knight | Role::Bishop => 3,
        Role::Rook => 5,
        Role::Queen => 9,
        Role::King => 100,
    }
}

/// The least valuable piece of `side` that attacks `square`, and where it stands, among the pieces
/// in `occupied` (SEE lifts pieces that have already traded). Attacks are those on the board as it
/// stands: no pins or en passant.
pub(crate) fn least_valuable_attacker(
    pos: &Position,
    square: Square,
    side: Color,
    occupied: Bitboard,
) -> Option<(Role, Square)> {
    let mine = pos.by_color(side) & occupied;
    let first = |role: Role, attacks: Bitboard| {
        (attacks & pos.by_role(role) & mine)
            .first()
            .map(|from| (role, from))
    };
    if let Some(m) = first(Role::Pawn, pawn_attacks(!side, square)) {
        return Some(m);
    }
    if let Some(m) = first(Role::Knight, knight_attacks(square)) {
        return Some(m);
    }
    let diag = bishop_attacks(square, occupied);
    if let Some(m) = first(Role::Bishop, diag) {
        return Some(m);
    }
    let ortho = rook_attacks(square, occupied);
    if let Some(m) = first(Role::Rook, ortho) {
        return Some(m);
    }
    if let Some(m) = first(Role::Queen, diag | ortho) {
        return Some(m);
    }
    first(Role::King, king_attacks(square))
}

/// Whether the move is a capture or a promotion (the moves of the quiescence search).
#[inline(always)]
pub(crate) const fn is_noisy(m: Move) -> bool {
    m.is_noisy()
}

/// Whether playing the legal move `m` of `pos` gives check.
#[inline(always)]
pub(crate) fn gives_check(pos: &Position, m: Move) -> bool {
    pos.gives_check(m)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::{legal_moves, position_from_fen};

    #[test]
    fn castling_gives_check_with_the_rook() {
        for (fen, check) in [
            // From its new square, on each side.
            ("5k2/8/8/8/8/8/8/4K2R w K - 0 1", true),
            ("3k4/8/8/8/8/8/8/R3K3 w Q - 0 1", true),
            // Along the rank that the king leaves.
            ("8/8/8/8/8/8/8/1k2K2R w K - 0 1", true),
            ("8/8/8/8/8/8/8/R3K2k w Q - 0 1", true),
            // No check.
            ("k7/8/8/8/8/8/8/4K2R w K - 0 1", false),
        ] {
            let mut pos = position_from_fen(fen).unwrap();
            let castle = legal_moves(&pos)
                .into_iter()
                .find(|m| m.is_castle())
                .expect("the position allows castling");
            assert_eq!(gives_check(&pos, castle), check, "{fen}");
            let undo = pos.make_move(castle);
            assert_eq!(pos.is_check(), check, "{fen}");
            pos.unmake_move(castle, undo);
        }
    }
}
