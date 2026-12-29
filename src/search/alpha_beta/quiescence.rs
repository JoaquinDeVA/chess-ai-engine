//! The quiescence search: at the horizon, only captures and promotions that do not lose material.

use super::principal_variation::MAX_PLY;
use super::{NodeContext, Search, Window};
#[cfg(feature = "search-diagnostics")]
use crate::board::has_legal_move;
use crate::board::{legal_moves_into, noisy_moves, Move};
use crate::search::ordering::{see_ge, NoisyPicker};
use crate::search::scores::INFINITE;

impl Search<'_, '_> {
    /// Value of a position at or past the horizon: the end of the game, or else forced evasions
    /// in check, otherwise captures and promotions. Out of check the moves are listed only when
    /// they are going to be searched.
    pub(super) fn quiescence(
        &mut self,
        window: Window,
        plies_left: u32,
        context: &NodeContext,
    ) -> i32 {
        self.seldepth = self.seldepth.max(context.ply as usize);
        if context.ply as usize >= MAX_PLY {
            return self.static_value();
        }
        if self.budget.out_of_budget() {
            self.budget.truncated = true;
            return self.static_value();
        }
        if context.in_check {
            let mut evasions = self.q_pool.pop().unwrap_or_default();
            evasions.clear();
            legal_moves_into(self.position.pos(), &mut evasions);
            let result = if let Some(value) = self.finished_game_value(&evasions, context.ply) {
                value
            } else {
                // Captures and promotions first; the quiet evasions keep their order.
                let mut ordered = NoisyPicker::unscored(&mut evasions);
                ordered.score(self.position.pos());
                self.search_horizon(window, plies_left, context, &mut ordered, -INFINITE)
            };
            self.q_pool.push(evasions);
            return result;
        }
        if self.position.is_drawn_out_of_check() {
            #[cfg(feature = "search-diagnostics")]
            if has_legal_move(self.position.pos()) {
                self.count_repetition_draw();
            }
            return self.draw_value();
        }
        let mut window = window;
        let value = self.static_value();
        if plies_left == 0 || window.raise(value) {
            return value;
        }
        let mut moves = self.q_pool.pop().unwrap_or_default();
        moves.clear();
        noisy_moves(self.position.pos(), &mut moves);
        let mut noisy = NoisyPicker::unscored(&mut moves);
        noisy.score(self.position.pos());
        let result = self.search_horizon(window, plies_left, context, &mut noisy, value);
        self.q_pool.push(moves);
        result
    }

    /// The best of `best_value` and the values of the `candidates`. They come by reference so a
    /// picker (a few KB) stays in the caller's frame instead of being copied into this call.
    fn search_horizon(
        &mut self,
        mut window: Window,
        plies_left: u32,
        context: &NodeContext,
        candidates: &mut impl Iterator<Item = Move>,
        mut best_value: i32,
    ) -> i32 {
        for m in candidates {
            if !context.in_check && !see_ge(self.position.pos(), m, 0) {
                continue;
            }
            let undo = self.position.apply(m);
            self.budget.nodes += 1;
            self.memory.diagnostics.quiescence_node();
            let in_check = self.position.pos().is_check();
            let child = NodeContext::new(&self.position, context.ply + 1, in_check);
            let value = -self.quiescence(window.child(), plies_left.saturating_sub(1), &child);
            self.position.undo(undo);
            if self.budget.truncated {
                return best_value;
            }
            best_value = best_value.max(value);
            if window.raise(best_value) {
                break;
            }
        }
        best_value
    }
}
