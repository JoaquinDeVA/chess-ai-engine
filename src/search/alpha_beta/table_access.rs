//! The transposition table at a node: what an entry can answer, and what the node stores.

use shakmaty::Position;

use super::{NodeResult, Search, Window};
use crate::board::{MoveId, FIFTY_MOVE_HALFMOVES};
use crate::search::scores::{at_ply, for_table};
use crate::search::transposition_table::Bound;

/// What the table said about a node.
pub(super) struct TableProbe {
    /// The best move the entry remembers, to be tried first.
    pub(super) table_move: Option<MoveId>,
    /// Whether a value searched this deep cannot depend on the fifty-move clock.
    pub(super) fifty_move_safe: bool,
    /// The value that ends the node, when the entry is deep enough and exact for the window.
    pub(super) cut: Option<NodeResult>,
    /// The static evaluation the entry remembers.
    pub(super) static_eval: Option<i32>,
}

impl Search<'_, '_> {
    /// Ask the table about the node without mutating `window`: cutting only when the stored bound
    /// already proves a cutoff keeps `original_window` valid for classifying stored bounds.
    pub(super) fn probe_table(
        &mut self,
        depth_remaining: i32,
        ply: i32,
        window: Window,
    ) -> TableProbe {
        // A value searched `depth_remaining` plies deep can depend on the fifty-move clock only if
        // the clock can reach 100 inside that search; then the entry gives its move and nothing
        // else. The same under a repetition in the history: the value of an entry was found with
        // another history, where the draw by repetition may not have existed, so it gives its
        // move to order the node but does not cut it.
        let fifty_move_safe =
            self.position.pos().halfmoves() as i32 + depth_remaining < FIFTY_MOVE_HALFMOVES as i32;
        let value_usable = fifty_move_safe && !self.position.has_repeated();
        let entry = self.memory.table.probe(&self.position.key());
        let table_move = entry.and_then(|e| e.best);
        self.memory.diagnostics.table_probe();
        let mut cut = None;
        if let Some(entry) = entry {
            self.memory.diagnostics.table_hit();
            // A restricted root is never cut by the table: its move may be one the list excludes.
            let restricted_root = self.is_restricted_root(ply);
            if value_usable && entry.depth >= depth_remaining && !restricted_root {
                let value = at_ply(entry.value, ply);
                match entry.flag {
                    Bound::Exact => {
                        self.memory.diagnostics.table_cut();
                        cut = Some((value, entry.best));
                    }
                    Bound::Lower if value >= window.beta => {
                        self.memory.diagnostics.table_cut();
                        cut = Some((value, entry.best));
                    }
                    Bound::Upper if value <= window.alpha => {
                        self.memory.diagnostics.table_cut();
                        cut = Some((value, entry.best));
                    }
                    _ => {}
                }
            }
        }
        TableProbe {
            table_move,
            fifty_move_safe,
            cut,
            static_eval: entry.and_then(|e| e.static_eval),
        }
    }

    /// Store the result of a node searched in the window it came in with.
    pub(super) fn store_result(
        &mut self,
        (value, best): NodeResult,
        depth_remaining: i32,
        original_window: Window,
        ply: i32,
        repetitions_before: u64,
        static_eval: Option<i32>,
    ) {
        // Mates are stored by their distance from this node, not from the root.
        let evicted = self.memory.table.store(
            self.position.key(),
            for_table(value, ply),
            best,
            depth_remaining,
            (
                for_table(original_window.alpha, ply),
                for_table(original_window.beta, ply),
            ),
            static_eval,
        );
        let over_repetition = self.memory.diagnostics.repetition_draws > repetitions_before;
        self.memory
            .diagnostics
            .store(over_repetition, evicted, depth_remaining);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::NetState;
    use crate::search::alpha_beta::{Budget, EvaluatedPosition};
    use crate::search::tests::helpers::{limits, material, no_time, state};
    use crate::search::{Control, Memory, Options};

    #[test]
    fn non_cutting_upper_bound_does_not_cut_or_narrow_non_null_window() {
        let mut game = state("4k3/8/8/8/8/8/8/R3K3 w - - 0 1");
        let net = material();
        let mut net_state = NetState::new(net, game.pos());
        let mut memory = Memory::new(1);
        // Store Upper=80 using a window with alpha=80 so Bound::classify yields Upper.
        memory.table.store(game.key(), 80, None, 6, (80, 120), None);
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
        let window = Window {
            alpha: 50,
            beta: 100,
        };
        let probe = search.probe_table(4, 1, window);
        assert!(probe.cut.is_none());
        assert_eq!((window.alpha, window.beta), (50, 100));
        // At alpha >= 80, Upper=80 does cut.
        let cut_window = Window {
            alpha: 80,
            beta: 100,
        };
        let cut_probe = search.probe_table(4, 1, cut_window);
        assert_eq!(cut_probe.cut, Some((80, None)));
    }
}
