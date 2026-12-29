//! Static exchange evaluation: whether a capture wins material once both sides have traded.

use crate::board::{least_valuable_attacker, piece_value, Move, Position, Role};

/// Static exchange evaluation: whether the capture `m` wins at least `threshold` pawns once both
/// sides have traded on its target square, each always with its least valuable attacker and free to
/// stop. Moves that neither capture nor promote count as winning. A promotion by `m` counts its
/// gain and leaves the new piece on the square.
pub fn see_ge(pos: &Position, m: Move, threshold: i32) -> bool {
    if !m.is_noisy() {
        return true;
    }
    let from = m.from();
    let to = m.to();
    let captured = pos.captured_role(m).map_or(0, piece_value);
    let promoted = m
        .promotion()
        .map_or(0, |new| piece_value(new) - piece_value(Role::Pawn));
    let attacker = m.promotion().unwrap_or_else(|| pos.mover_role(m));
    let gain = captured + promoted;

    let mut occupied = pos.occupied();
    occupied.discard(from);
    if m.is_en_passant() {
        occupied.discard(m.ep_captured_square());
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
        let Some((role, first)) = least_valuable_attacker(pos, to, side, occupied) else {
            return result;
        };
        result = !result;
        if role == Role::King {
            // The king can only capture if nobody defends the square any more, counting the
            // sliders its own departure uncovers.
            occupied.discard(first);
            let defended = least_valuable_attacker(pos, to, !side, occupied).is_some();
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
    use crate::board::{legal_moves, uci_string, Square};
    use crate::search::ordering::test_support::position;

    fn see(fen: &str, uci: &str, threshold: i32) -> bool {
        let pos = position(fen);
        let m = legal_moves(&pos)
            .into_iter()
            .find(|m| uci_string(*m) == uci)
            .unwrap();
        see_ge(&pos, m, threshold)
    }

    #[test]
    fn see_tells_winning_from_losing_captures() {
        assert!(see("4k3/8/8/3p4/8/8/3R4/4K3 w - - 0 1", "d2d5", 1));
        assert!(!see("4k3/8/2p5/3p4/8/8/3R4/4K3 w - - 0 1", "d2d5", 0));
        assert!(see("4k3/8/2p5/3p4/4P3/8/8/4K3 w - - 0 1", "e4d5", 0));
        assert!(!see("4k3/8/2p5/3p4/8/4N3/8/4K3 w - - 0 1", "e3d5", 0));
        assert!(see("3rk3/8/8/3r4/8/8/3R4/3RK3 w - - 0 1", "d2d5", 0));
        assert!(!see("3rk3/8/8/3r4/8/8/3R4/4K3 w - - 0 1", "d2d5", 1));
    }

    #[test]
    fn see_judges_promotions_by_the_new_piece() {
        let guarded = "r6k/4P3/8/8/8/8/8/4K3 w - - 0 1";
        assert!(!see(guarded, "e7e8q", 0));
        assert!(see(guarded, "e7e8q", -1));
        let free = "7k/4P3/8/8/8/8/8/4K3 w - - 0 1";
        assert!(see(free, "e7e8q", 8));
        assert!(!see(free, "e7e8q", 9));
        let backed = "r6k/4P3/8/8/8/8/8/4RK2 w - - 0 1";
        assert!(see(backed, "e7e8q", 4));
        assert!(!see(backed, "e7e8q", 5));
    }

    #[test]
    fn see_sees_the_slider_behind_a_capturing_king() {
        let pos = position("k2q4/8/8/3n3R/3K4/8/8/3r4 w - - 0 1");
        let m = Move::capture(Square::H5, Square::D5);
        assert!(!see_ge(&pos, m, 0));
    }
}
