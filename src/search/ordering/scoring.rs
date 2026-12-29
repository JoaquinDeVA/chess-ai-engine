//! MVV-LVA score of captures and promotions, for the main and the quiescence search.

use crate::board::{Move, Position, Role};

fn piece_order(role: Role) -> i32 {
    role.index() as i32 + 1
}

/// Most-Valuable-Victim / Least-Valuable-Attacker score of a capture or promotion (0 for quiet
/// moves): ten times what it wins (the victim plus what a pawn gains by promoting) minus the
/// attacker. Queening without capture is `10 * (5 - 1) - 1 = 39`, between `NxR` (38) and `PxQ`
/// (49). The score only ranks gains: the move picker defers the underpromotions without capture to
/// its last stage whatever they score.
pub fn mvv_lva_score(pos: &Position, m: Move) -> i32 {
    if !m.is_noisy() {
        return 0;
    }
    let victim = pos.captured_role(m).map_or(0, piece_order);
    let promotion = m
        .promotion()
        .map_or(0, |role| piece_order(role) - piece_order(Role::Pawn));
    10 * (victim + promotion) - piece_order(pos.mover_role(m))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::{legal_moves, uci_string};
    use crate::search::ordering::test_support::position;

    #[test]
    fn mvv_lva_scores_promotions_captures_and_quiet_moves() {
        let pos = position("1r2k3/P7/8/8/8/8/8/4K3 w - - 0 1");
        let score_of = |uci: &str| {
            let m = legal_moves(&pos)
                .into_iter()
                .find(|m| uci_string(*m) == uci)
                .unwrap();
            mvv_lva_score(&pos, m)
        };
        assert_eq!(score_of("a7a8q"), 39);
        assert_eq!(score_of("a7b8q"), 79);
        assert_eq!(score_of("e1e2"), 0);
    }
}
