//! The quiescence search: at the horizon, only captures and promotions that do not lose material.

use shakmaty::{Move, MoveList, Position};

use super::{Search, Window};
use crate::board::{has_legal_move, legal_moves, noisy_moves};
use crate::search::ordering::{see_ge, NoisyPicker};
use crate::search::scores::INFINITE;

impl Search<'_> {
    /// Value of a position at or past the horizon: the end of the game, or else forced evasions
    /// in check, otherwise captures and promotions. Out of check the moves are listed only when
    /// they are going to be searched.
    pub(super) fn quiescence(
        &mut self,
        window: Window,
        plies_left: u32,
        ply: i32,
        in_check: bool,
    ) -> i32 {
        if in_check {
            let evasions = legal_moves(self.state.pos());
            if let Some(value) = self.finished_game_value(&evasions, ply) {
                return value;
            }
            return self.search_horizon(
                window,
                plies_left,
                ply,
                &mut evasions.iter().copied(),
                true,
                -INFINITE,
            );
        }
        if self.state.is_drawn_out_of_check() {
            if has_legal_move(self.state.pos()) {
                self.count_repetition_draw();
            }
            return 0;
        }
        let mut window = window;
        let value = self.static_value();
        if plies_left == 0 || window.raise(value) {
            return value;
        }
        let mut moves = MoveList::new();
        noisy_moves(self.state.pos(), &mut moves);
        let mut noisy = NoisyPicker::unscored(&mut moves);
        noisy.score();
        self.search_horizon(window, plies_left, ply, &mut noisy, false, value)
    }

    /// The best of `best_value` and the values of the `candidates`. They come by reference so a
    /// picker (a few KB) stays in the caller's frame instead of being copied into this call.
    fn search_horizon(
        &mut self,
        mut window: Window,
        plies_left: u32,
        ply: i32,
        candidates: &mut impl Iterator<Item = Move>,
        in_check: bool,
        mut best_value: i32,
    ) -> i32 {
        for m in candidates {
            if !in_check && !see_ge(self.state.pos(), &m, 0) {
                continue;
            }
            self.apply(m);
            self.nodes += 1;
            self.memory.diagnostics.quiescence_node();
            let child_in_check = self.state.pos().is_check();
            let value = -self.quiescence(
                window.child(),
                plies_left.saturating_sub(1),
                ply + 1,
                child_in_check,
            );
            self.undo();
            best_value = best_value.max(value);
            if window.raise(best_value) {
                break;
            }
        }
        best_value
    }
}
