//! Static exchange evaluation: whether a capture wins material once both sides have traded.

use crate::board::{least_valuable_attacker, piece_value};
use shakmaty::{Chess, Move, Position, Role, Square};

/// Static exchange evaluation: whether the capture `m` wins at least `threshold` pawns once both
/// sides have traded on its target square, each always with its least valuable attacker and free to
/// stop. Moves that are not captures, and promotions, count as winning.
pub fn see_ge(pos: &Chess, m: &Move, threshold: i32) -> bool {
    let (from, to, attacker, victim) = match *m {
        Move::Normal {
            role,
            from,
            to,
            capture: Some(victim),
            promotion: None,
        } => (from, to, role, victim),
        Move::EnPassant { from, to } => (from, to, Role::Pawn, Role::Pawn),
        _ => return true,
    };
    let board = pos.board();
    let mut occupied = board.occupied();
    occupied.discard(from);
    if matches!(m, Move::EnPassant { .. }) {
        occupied.discard(Square::from_coords(to.file(), from.rank()));
    }
    // `balance` is what the side to move wins if it stops now, from the point of view of the side
    // that captured last.
    let mut balance = piece_value(victim) - threshold;
    if balance < 0 {
        return false;
    }
    balance = piece_value(attacker) - balance;
    if balance <= 0 {
        return true;
    }
    let mut side = pos.turn();
    let mut result = true;
    loop {
        side = !side;
        let Some((role, first)) = least_valuable_attacker(board, to, side, occupied) else {
            return result;
        };
        result = !result;
        if role == Role::King {
            // The king can only capture if nobody defends the square any more.
            let defended = least_valuable_attacker(board, to, !side, occupied).is_some();
            return if defended { !result } else { result };
        }
        balance = piece_value(role) - balance;
        if balance < i32::from(result) {
            return result;
        }
        occupied.discard(first);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::ordering::test_support::position;
    use shakmaty::CastlingMode;

    fn see(fen: &str, uci: &str, threshold: i32) -> bool {
        let pos = position(fen);
        let m = pos
            .legal_moves()
            .into_iter()
            .find(|m| m.to_uci(CastlingMode::Standard).to_string() == uci)
            .unwrap();
        see_ge(&pos, &m, threshold)
    }

    #[test]
    fn see_tells_winning_from_losing_captures() {
        // A free pawn, and a pawn defended by a pawn that a rook takes.
        assert!(see("4k3/8/8/3p4/8/8/3R4/4K3 w - - 0 1", "d2d5", 1));
        assert!(!see("4k3/8/2p5/3p4/8/8/3R4/4K3 w - - 0 1", "d2d5", 0));
        // Pawn takes a pawn defended by a pawn: an even trade.
        assert!(see("4k3/8/2p5/3p4/4P3/8/8/4K3 w - - 0 1", "e4d5", 0));
        // Knight takes a defended pawn: loses two pawns.
        assert!(!see("4k3/8/2p5/3p4/8/4N3/8/4K3 w - - 0 1", "e3d5", 0));
        // A battery behind the attacker: two rooks against a rook and its defender win a rook.
        assert!(see("3rk3/8/8/3r4/8/8/3R4/3RK3 w - - 0 1", "d2d5", 0));
        assert!(!see("3rk3/8/8/3r4/8/8/3R4/4K3 w - - 0 1", "d2d5", 1));
    }
}
