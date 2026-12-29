//! Tactical facts about a position that the search and the evaluation share: the value of a piece,
//! the cheapest attacker of a square, whether a move is a capture or promotion, and whether it
//! gives check.

use shakmaty::attacks::{
    bishop_attacks, king_attacks, knight_attacks, pawn_attacks, queen_attacks, rook_attacks,
};
use shakmaty::{Bitboard, Board, CastlingSide, Chess, Color, Move, Position, Role, Square};

/// Material value of a role in pawns; the king is worth more than any gain.
pub(crate) fn piece_value(role: Role) -> i32 {
    match role {
        Role::Pawn => 1,
        Role::Knight | Role::Bishop => 3,
        Role::Rook => 5,
        Role::Queen => 9,
        Role::King => 100,
    }
}

/// The least valuable piece of `side` that attacks `square`, and where it stands, among the pieces
/// in `occupied` (the exchanges of the search lift the pieces that have already traded). Attacks
/// are those of the board as it stands: no pins or en passant.
pub(crate) fn least_valuable_attacker(
    board: &Board,
    square: Square,
    side: Color,
    occupied: Bitboard,
) -> Option<(Role, Square)> {
    // Role by role, cheapest first, so the slider attacks are looked up only when no cheaper
    // piece attacks.
    let mine = board.by_color(side) & occupied;
    let first = |role: Role, attacks: Bitboard| {
        (attacks & board.by_role(role) & mine)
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

/// Whether the move is a capture or a promotion, the moves of the quiescence search.
pub(crate) fn is_noisy(m: &Move) -> bool {
    m.is_capture() || m.is_promotion()
}

/// Whether the legal move `m` of `pos` gives check, without playing it where that is simple.
pub(crate) fn gives_check(pos: &Chess, m: &Move) -> bool {
    if let Move::Castle { king, rook } = *m {
        return castle_gives_check(pos, king, rook);
    }
    let Move::Normal {
        role,
        from,
        to,
        capture: None,
        promotion: None,
    } = *m
    else {
        let mut after = pos.clone();
        after.play_unchecked(*m);
        return after.is_check();
    };
    let board = pos.board();
    let us = pos.turn();
    let king = board
        .king_of(!us)
        .expect("a position has a king of each side");
    let left = Bitboard::from_square(from);
    let direct_non_slider = match role {
        Role::Pawn => pawn_attacks(us, to).contains(king),
        Role::Knight => knight_attacks(to).contains(king),
        Role::King => false,
        Role::Bishop | Role::Rook | Role::Queen => {
            let occupied = (board.occupied() ^ left) | Bitboard::from_square(to);
            let direct = match role {
                Role::Bishop => bishop_attacks(to, occupied),
                Role::Rook => rook_attacks(to, occupied),
                _ => queen_attacks(to, occupied),
            };
            if direct.contains(king) {
                return true;
            }
            return discovered_check(board, us, king, left, occupied);
        }
    };
    if direct_non_slider {
        return true;
    }
    // Check if vacating `from` could lie on a diagonal or rank/file through the enemy king.
    if (bishop_attacks(king, Bitboard::EMPTY) & left).any() {
        let occupied = (board.occupied() ^ left) | Bitboard::from_square(to);
        return (bishop_attacks(king, occupied)
            & (board.by_color(us) & !left)
            & board.bishops_and_queens())
        .any();
    }
    if (rook_attacks(king, Bitboard::EMPTY) & left).any() {
        let occupied = (board.occupied() ^ left) | Bitboard::from_square(to);
        return (rook_attacks(king, occupied)
            & (board.by_color(us) & !left)
            & board.rooks_and_queens())
        .any();
    }
    false
}

/// Whether vacating `left` uncovers a slider check against `king` in `occupied`.
fn discovered_check(
    board: &Board,
    us: Color,
    king: Square,
    left: Bitboard,
    occupied: Bitboard,
) -> bool {
    let behind = board.by_color(us) & !left;
    if (bishop_attacks(king, Bitboard::EMPTY) & left).any() {
        return (bishop_attacks(king, occupied) & behind & board.bishops_and_queens()).any();
    }
    if (rook_attacks(king, Bitboard::EMPTY) & left).any() {
        return (rook_attacks(king, occupied) & behind & board.rooks_and_queens()).any();
    }
    false
}

/// Whether castling `king` with `rook` gives check, along a line to the rook's new square or
/// through the squares the two pieces leave.
fn castle_gives_check(pos: &Chess, king: Square, rook: Square) -> bool {
    let board = pos.board();
    let us = pos.turn();
    let enemy_king = board
        .king_of(!us)
        .expect("a position has a king of each side");
    let side = CastlingSide::from_king_side(rook.file() > king.file());
    let king_to = side.king_to(us);
    let rook_to = side.rook_to(us);
    let after = (board.occupied() ^ Bitboard::from_square(king) ^ Bitboard::from_square(rook))
        | Bitboard::from_square(king_to)
        | Bitboard::from_square(rook_to);
    // Castling only vacates back-rank squares, so it can only give direct/discovered rook checks.
    let straight = (board.by_color(us) & !Bitboard::from_square(rook) & board.rooks_and_queens())
        | Bitboard::from_square(rook_to);
    (rook_attacks(enemy_king, after) & straight).any()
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
            let pos = position_from_fen(fen).unwrap();
            let castle = legal_moves(&pos)
                .into_iter()
                .find(|m| matches!(m, Move::Castle { .. }))
                .expect("the position allows castling");
            let mut after = pos.clone();
            after.play_unchecked(castle);
            assert_eq!(after.is_check(), check, "{fen}");
            assert_eq!(gives_check(&pos, &castle), check, "{fen}");
        }
    }
}
