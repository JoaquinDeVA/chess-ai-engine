//! Techniques that skip work: reverse futility, null move and futility pruning.

use shakmaty::{Chess, Color, Move, Position};

use super::reductions::null_move_reduction;
use super::{NodeContext, NodeResult, Search, Window, NULL_WINDOW_WIDTH};
use crate::board::gives_check;
use crate::eval::EVAL_LIMIT;
use crate::search::params;

impl Search<'_, '_> {
    /// Reverse futility: a static value far beyond the bound, in a window of no width and not in
    /// check, is taken as the value of the node.
    pub(super) fn reverse_futility_value(
        &mut self,
        context: &mut NodeContext,
        depth_remaining: i32,
        window: Window,
    ) -> Option<i32> {
        if context.ply > 0
            && depth_remaining <= params::rfp_up_to_depth()
            && !context.in_check
            && window.is_null()
            && window.is_eval()
        {
            let value = self.cached_static_value(context);
            let margin = params::rfp_margin_per_ply() * depth_remaining;
            if value - window.beta >= margin {
                return Some(value);
            }
        }
        None
    }

    /// Null move: it needs a pass to be safe (not in check, not at the root, not twice in a
    /// row) and pieces on the board, or zugzwang makes passing the best move. Only tried when
    /// the static value already beats the bound, so the reduced search rarely wastes time.
    /// Returns the bound when passing the turn already cuts.
    pub(super) fn null_move_cut(
        &mut self,
        context: &mut NodeContext,
        depth_remaining: i32,
        beta: i32,
    ) -> Option<NodeResult> {
        if !(context.allow_null
            && context.ply > 0
            && depth_remaining >= params::null_move_from_depth()
            && !context.in_check
            && beta > -EVAL_LIMIT
            && beta < EVAL_LIMIT
            && has_pieces(self.position.pos(), context.mover))
        {
            return None;
        }
        let value = self.cached_static_value(context);
        if value < beta {
            return None;
        }
        // If passing the turn already cuts, playing a move will too: prune.
        let reduction = null_move_reduction(depth_remaining);
        let undo = self.position.apply_null();
        let just_below_beta = Window {
            alpha: beta - NULL_WINDOW_WIDTH,
            beta,
        };
        let passed = context.after_null(&self.position);
        let (reply, _) = self.node(
            just_below_beta.child(),
            depth_remaining - 1 - reduction,
            passed,
        );
        self.position.undo(undo);
        if !self.budget.truncated && -reply >= beta {
            return Some((beta, None));
        }
        None
    }

    /// Whether quiet moves in this node may be futility-pruned (the static value itself is
    /// evaluated lazily only after the first move fails to cut).
    pub(super) fn can_futility(
        &self,
        context: &NodeContext,
        depth_remaining: i32,
        window: Window,
    ) -> bool {
        !context.in_check && depth_remaining <= params::shallow_up_to_depth() && window.is_eval()
    }

    /// Whether the quiet move `m` is skipped: the static value is so far from the (current)
    /// window that a move cannot bring it back, and the move gives no check.
    pub(super) fn is_futile(
        &self,
        m: &Move,
        static_value: i32,
        depth_remaining: i32,
        alpha: i32,
    ) -> bool {
        let margin = params::futility_margin_per_ply() * depth_remaining;
        if alpha - static_value < margin {
            return false;
        }
        // A move that gives check is never skipped.
        !gives_check(self.position.pos(), m)
    }
}

/// Whether `color` has a piece other than pawns and the king in `pos` (otherwise passing the turn
/// can be the worst thing to do, and a null move is not tried).
fn has_pieces(pos: &Chess, color: Color) -> bool {
    let board = pos.board();
    (board.by_color(color) & !(board.pawns() | board.kings())).any()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::position_from_fen;
    use crate::board::START_FEN;
    use crate::eval::NetState;
    use crate::search::alpha_beta::{Budget, EvaluatedPosition};
    use crate::search::tests::helpers::{limits, material, no_time, state};
    use crate::search::{Control, Memory, Options};

    #[test]
    fn the_null_move_is_not_tried_with_only_pawns_and_the_king() {
        // Lasker's zugzwang position: passing the turn would look winning, but nobody may pass.
        let lasker = position_from_fen("8/k7/3p4/p2P1p2/P2P1P2/8/8/K7 w - - 0 1").unwrap();
        assert!(!has_pieces(&lasker, Color::White));
        assert!(!has_pieces(&lasker, Color::Black));
        let start = position_from_fen(START_FEN).unwrap();
        assert!(has_pieces(&start, Color::White));
    }

    #[test]
    fn the_null_move_does_not_cut_in_a_mate_range() {
        let net = material();
        // White is a queen up: passing the turn cuts any ordinary bound.
        let mut game = state("4k3/8/8/8/8/8/8/Q3K3 w - - 0 1");
        let mut net_state = NetState::for_search(net, game.pos());
        let mut memory = Memory::new(1);
        let options = Options::default();
        let time = limits(f64::INFINITY);
        let control = Control::new(&time, &no_time);
        let mut ply_pool = Vec::new();
        let mut q_pool = Vec::new();
        let root_turn = game.turn();
        let mut search = Search {
            position: EvaluatedPosition::from_net_state(&mut game, &mut net_state),
            memory: &mut memory,
            options: &options,
            budget: Budget {
                control: &control,
                nodes: 0,
                truncated: false,
                next_clock_check: 0,
            },
            root_turn,
            root_rotation: 0,
            seldepth: 0,
            root_nodes: None,
            pv: None,
            ply_pool: &mut ply_pool,
            q_pool: &mut q_pool,
        };
        let depth = params::null_move_from_depth();
        let mut cut = |beta| {
            let mut context = NodeContext::new(&search.position, 1, false);
            search.null_move_cut(&mut context, depth, beta)
        };
        for beta in [-EVAL_LIMIT - 1, -EVAL_LIMIT, EVAL_LIMIT, EVAL_LIMIT + 1] {
            assert!(cut(beta).is_none(), "{beta}");
        }
        assert_eq!(cut(0), Some((0, None)));
    }
}
