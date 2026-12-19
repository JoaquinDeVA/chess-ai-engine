//! MVV-LVA score of captures and promotions, for the main and the quiescence search.

use shakmaty::{Move, Role};

use crate::board::is_noisy;

fn piece_order(role: Role) -> i32 {
    role as i32
}

/// Most-Valuable-Victim / Least-Valuable-Attacker score of a capture or promotion (0 for quiet
/// moves): ten times what it wins (the victim plus what a pawn gains by promoting) minus the
/// attacker. Queening without capture is `10 * (5 - 1) - 1 = 39`, between `NxR` (38) and `PxQ`
/// (49). The score only ranks gains: the move picker defers the underpromotions without capture to
/// its last stage whatever they score.
pub fn mvv_lva_score(m: &Move) -> i32 {
    if !is_noisy(m) {
        return 0;
    }
    let victim = match *m {
        Move::Normal {
            capture: Some(role),
            ..
        } => piece_order(role),
        Move::EnPassant { .. } => piece_order(Role::Pawn),
        _ => 0,
    };
    let promotion = m
        .promotion()
        .map_or(0, |role| piece_order(role) - piece_order(Role::Pawn));
    10 * (victim + promotion) - piece_order(m.role())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::ordering::test_support::position;
    use shakmaty::{CastlingMode, Position};

    #[test]
    fn mvv_lva_scores_promotions_captures_and_quiet_moves() {
        let pos = position("1r2k3/P7/8/8/8/8/8/4K3 w - - 0 1");
        let score_of = |uci: &str| {
            let m = pos
                .legal_moves()
                .into_iter()
                .find(|m| m.to_uci(CastlingMode::Standard).to_string() == uci)
                .unwrap();
            mvv_lva_score(&m)
        };
        assert_eq!(score_of("a7a8q"), 39);
        assert_eq!(score_of("a7b8q"), 79);
        assert_eq!(score_of("e1e2"), 0);
    }
}
