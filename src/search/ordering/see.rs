//! Static exchange evaluation: whether a capture wins material once both sides have traded.

use crate::board::{least_valuable_attacker, piece_value};
use shakmaty::{Chess, Move, Position, Role, Square};

/// Static exchange evaluation: whether the capture `m` wins at least `threshold` pawns once both
/// sides have traded on its target square, each always with its least valuable attacker and free to
/// stop. Moves that neither capture nor promote count as winning. A promotion by `m` counts its
/// gain and leaves the new piece on the square.
pub fn see_ge(pos: &Chess, m: &Move, threshold: i32) -> bool {
    // `attacker` is the piece left on the square, `gain` what the move wins at once.
    let (from, to, attacker, gain) = match *m {
        Move::Normal {
            role,
            from,
            to,
            capture,
            promotion,
        } if capture.is_some() || promotion.is_some() => {
            let captured = capture.map_or(0, piece_value);
            let promoted = promotion.map_or(0, |new| piece_value(new) - piece_value(Role::Pawn));
            (from, to, promotion.unwrap_or(role), captured + promoted)
        }
        Move::EnPassant { from, to } => (from, to, Role::Pawn, piece_value(Role::Pawn)),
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
    let mut balance = gain - threshold;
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
            // The king can only capture if nobody defends the square any more, counting the
            // sliders its own departure uncovers.
            occupied.discard(first);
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

    #[test]
    fn see_judges_promotions_by_the_new_piece() {
        // Queening into the rook's rank: eight gained, nine lost.
        let guarded = "r6k/4P3/8/8/8/8/8/4K3 w - - 0 1";
        assert!(!see(guarded, "e7e8q", 0));
        assert!(see(guarded, "e7e8q", -1));
        // A free queen is worth the eight pawns it adds.
        let free = "7k/4P3/8/8/8/8/8/4K3 w - - 0 1";
        assert!(see(free, "e7e8q", 8));
        assert!(!see(free, "e7e8q", 9));
        // With a rook behind the pawn, queen for rook still wins four.
        let backed = "r6k/4P3/8/8/8/8/8/4RK2 w - - 0 1";
        assert!(see(backed, "e7e8q", 4));
        assert!(!see(backed, "e7e8q", 5));
    }

    #[test]
    fn see_sees_the_slider_behind_a_capturing_king() {
        // Rxd5 Qxd5 and the king cannot take back: the d1 rook is behind it. A king can only
        // screen a slider when it is already in check, so the move is not legal and is built here.
        let pos = position("k2q4/8/8/3n3R/3K4/8/8/3r4 w - - 0 1");
        let m = Move::Normal {
            role: Role::Rook,
            from: Square::H5,
            capture: Some(Role::Knight),
            to: Square::D5,
            promotion: None,
        };
        assert!(!see_ge(&pos, &m, 0));
    }
}
