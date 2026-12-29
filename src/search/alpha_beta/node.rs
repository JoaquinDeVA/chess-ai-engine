//! The search of one node: the stages in the order they run. Each stage lives in its own file.

use super::principal_variation::MAX_PLY;
use super::reductions::internal_iterative_reduction;
use super::{NodeContext, NodeResult, PlyScratch, Search, Window, NULL_WINDOW_WIDTH};
use crate::board::{legal_moves, MoveList, Outcome, FIFTY_MOVE_HALFMOVES};

impl Search<'_, '_> {
    /// Value of the node, searching `depth_remaining` more plies inside `window`.
    ///
    /// The order of the checks matters: the table first (it can end the node for free), then game
    /// end and horizon, then the clock, and only then the techniques that cost a search.
    pub(super) fn node(
        &mut self,
        window: Window,
        depth_remaining: i32,
        mut context: NodeContext,
    ) -> NodeResult {
        let (ply, in_check) = (context.ply, context.in_check);
        // The window as it came in: the table flag is decided against it, not against the one
        // narrowed below by the table and by the moves.
        let original_window = window;
        self.budget.nodes += 1;
        self.seldepth = self.seldepth.max(ply as usize);
        if let Some(pv) = self.pv.as_mut() {
            pv.clear(ply);
        }
        if ply as usize >= MAX_PLY {
            return (self.static_value(), None);
        }

        let depth_remaining = if in_check && depth_remaining > 0 {
            depth_remaining + 1
        } else {
            depth_remaining
        };
        let probe = self.probe_table(depth_remaining, ply, window);
        if let Some(cut) = probe.cut {
            return cut;
        }
        context.table_move = probe.table_move;
        context.static_value = probe.static_eval;
        let repetitions_before = self.memory.diagnostics.repetition_draws;
        // Inner nodes out of check with no repetition: settle draws, budget, RFP and NMP before
        // borrowing a `PlyScratch`, so early cutoffs and horizon nodes never touch the pool.
        let deferred = depth_remaining > 0 && ply > 0 && !in_check && !self.position.has_repeated();
        if deferred {
            let pos = self.position.pos();
            if pos.is_insufficient_material() || pos.halfmoves() >= FIFTY_MOVE_HALFMOVES {
                return (self.terminal_value(Outcome::Drawn, ply), None);
            }
            if self.budget.out_of_budget() {
                self.budget.truncated = true;
                return (self.static_value(), None);
            }
            if let Some(value) = self.reverse_futility_value(&mut context, depth_remaining, window)
            {
                return (value, None);
            }
            if let Some(cut) = self.null_move_cut(&mut context, depth_remaining, window.beta) {
                self.store_null_move_cut(
                    cut,
                    depth_remaining,
                    window.beta,
                    ply,
                    probe.fifty_move_safe,
                    repetitions_before,
                    context.static_value,
                );
                return cut;
            }
        } else if depth_remaining <= 0 && self.options.quiescence_plies > 0 {
            return (
                self.quiescence(window, self.options.quiescence_plies, &context),
                None,
            );
        }

        let mut buf = self.ply_pool.pop().unwrap_or_else(PlyScratch::new_boxed);
        buf.clear();
        let result = self.node_with_scratch(
            window,
            original_window,
            depth_remaining,
            context,
            deferred,
            probe.fifty_move_safe,
            repetitions_before,
            &mut buf,
        );
        self.ply_pool.push(buf);
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn store_null_move_cut(
        &mut self,
        cut: NodeResult,
        depth_remaining: i32,
        beta: i32,
        ply: i32,
        fifty_move_safe: bool,
        repetitions_before: u64,
        static_value: Option<i32>,
    ) {
        if !self.budget.truncated && fifty_move_safe && !self.is_restricted_root(ply) {
            self.store_result(
                cut,
                depth_remaining,
                Window {
                    alpha: beta - NULL_WINDOW_WIDTH,
                    beta,
                },
                ply,
                repetitions_before,
                static_value,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn node_with_scratch(
        &mut self,
        window: Window,
        original_window: Window,
        depth_remaining: i32,
        mut context: NodeContext,
        deferred: bool,
        fifty_move_safe: bool,
        repetitions_before: u64,
        buf: &mut PlyScratch,
    ) -> NodeResult {
        let ply = context.ply;
        if !deferred {
            if depth_remaining <= 0 {
                // Only reached when `quiescence_plies == 0`.
                let moves = legal_moves(self.position.pos());
                if let Some(value) = self.finished_game_value(&moves, ply) {
                    return (value, None);
                }
                return (self.static_value(), None);
            }
            if self.position.drawn_by_rule() {
                // Checkmate takes precedence over 50-move/repetition draws when in check.
                if context.in_check && legal_moves(self.position.pos()).is_empty() {
                    return (self.terminal_value(Outcome::Won(!context.mover), ply), None);
                }
                self.count_repetition_draw();
                return (self.terminal_value(Outcome::Drawn, ply), None);
            }
            // Checked after the horizon and rule-draw tests so a cut never hides a terminal value,
            // and before any move is searched so a cut node stores nothing in the table.
            if self.budget.out_of_budget() {
                self.budget.truncated = true;
                return (self.static_value(), None);
            }
            if let Some(value) = self.reverse_futility_value(&mut context, depth_remaining, window)
            {
                return (value, None);
            }
            if let Some(cut) = self.null_move_cut(&mut context, depth_remaining, window.beta) {
                self.store_null_move_cut(
                    cut,
                    depth_remaining,
                    window.beta,
                    ply,
                    fifty_move_safe,
                    repetitions_before,
                    context.static_value,
                );
                return cut;
            }
        }
        // Staged generation: TT move and killers are validated via `is_legal`, noisy and quiet
        // moves are generated and scored only if earlier stages fail to cut, and mate/stalemate
        // are settled when `tried == 0`.
        self.node_moves(&context, &mut buf.node_moves);
        let depth_remaining =
            internal_iterative_reduction(depth_remaining, ply, context.table_move);
        let allow_futility = self.can_futility(&context, depth_remaining, window);
        let result = self.search_moves(&mut context, buf, window, depth_remaining, allow_futility);
        // A cut search has partial values, so it must not be stored as if it were exact; nor
        // does a restricted root, whose value is that of a subset of the moves.
        if !self.budget.truncated && fifty_move_safe && !self.is_restricted_root(ply) {
            self.store_result(
                result,
                depth_remaining,
                original_window,
                ply,
                repetitions_before,
                context.static_value,
            );
        }
        result
    }

    /// Value of a node whose game is over (mate, stalemate, draw), `None` if it goes on.
    pub(super) fn finished_game_value(&mut self, moves: &MoveList, ply: i32) -> Option<i32> {
        let outcome = self.position.outcome(moves)?;
        if outcome == Outcome::Drawn && !moves.is_empty() {
            self.count_repetition_draw();
        }
        Some(self.terminal_value(outcome, ply))
    }

    /// Count (for the diagnostics) a draw of a side with moves that only the repetition explains.
    pub(super) fn count_repetition_draw(&mut self) {
        let pos = self.position.pos();
        if !pos.is_insufficient_material() && pos.halfmoves() < FIFTY_MOVE_HALFMOVES {
            self.memory.diagnostics.repetition_draw();
        }
    }
}
