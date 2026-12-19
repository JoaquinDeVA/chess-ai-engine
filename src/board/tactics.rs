//! Tactical facts about a position that the search and the evaluation share: the value of a piece,
//! the cheapest attacker of a square, whether a move is a capture or promotion, and whether it
//! gives check.

use shakmaty::attacks::{
    bishop_attacks, king_attacks, knight_attacks, pawn_attacks, queen_attacks, rook_attacks,
};
use shakmaty::{Bitboard, Board, Chess, Color, Move, Position, Role, Square};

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
    first(Role::Pawn, pawn_attacks(!side, square))
        .or_else(|| first(Role::Knight, knight_attacks(square)))
        .or_else(|| first(Role::Bishop, bishop_attacks(square, occupied)))
        .or_else(|| first(Role::Rook, rook_attacks(square, occupied)))
        .or_else(|| first(Role::Queen, queen_attacks(square, occupied)))
        .or_else(|| first(Role::King, king_attacks(square)))
}

/// Whether the move is a capture or a promotion, the moves of the quiescence search.
pub(crate) fn is_noisy(m: &Move) -> bool {
    m.is_capture() || m.is_promotion()
}

/// Whether the legal move `m` of `pos` gives check, without playing it where that is simple.
pub(crate) fn gives_check(pos: &Chess, m: &Move) -> bool {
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
    let occupied = (board.occupied() ^ left) | Bitboard::from_square(to);
    let direct = match role {
        Role::Pawn => pawn_attacks(us, to),
        Role::Knight => knight_attacks(to),
        Role::Bishop => bishop_attacks(to, occupied),
        Role::Rook => rook_attacks(to, occupied),
        Role::Queen => queen_attacks(to, occupied),
        Role::King => Bitboard::EMPTY,
    };
    if direct.contains(king) {
        return true;
    }
    // A check uncovered by the piece that left.
    if (queen_attacks(king, Bitboard::EMPTY) & left).is_empty() {
        return false;
    }
    let behind = board.by_color(us) & !left;
    (bishop_attacks(king, occupied) & behind & (board.bishops() | board.queens())).any()
        || (rook_attacks(king, occupied) & behind & (board.rooks() | board.queens())).any()
}
