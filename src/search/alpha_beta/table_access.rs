//! The transposition table at a node: what an entry can answer, and what the node stores.

use shakmaty::Position;

use super::{NodeResult, Search, Window};
use crate::board::{MoveId, FIFTY_MOVE_HALFMOVES};
use crate::search::scores::{at_ply, for_table, MATE_BOUND, TB_BOUND};
use crate::search::transposition_table::Bound;

/// What the table said about a node.
pub(super) struct TableProbe {
    /// The best move the entry remembers, to be tried first.
    pub(super) table_move: Option<MoveId>,
    /// Whether a value searched this deep cannot depend on the fifty-move clock.
    pub(super) fifty_move_safe: bool,
    /// The value that ends the node, when the entry is deep enough and exact for the window.
    pub(super) cut: Option<NodeResult>,
}

impl Search<'_> {
    /// Ask the table about the node, narrowing `window` with a bound it gives.
    pub(super) fn probe_table(
        &mut self,
        depth_remaining: i32,
        ply: i32,
        window: &mut Window,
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
            // And when inner-node tablebase probing is disabled (root already filtered by TB),
            // ignore stale TB entries left in the table from previous moves.
            let restricted_root = self.is_restricted_root(ply);
            let stale_tb = !self.options.probe_tablebase
                && entry.value.abs() >= TB_BOUND
                && entry.value.abs() < MATE_BOUND;
            if value_usable && entry.depth >= depth_remaining && !restricted_root && !stale_tb {
                let value = at_ply(entry.value, ply);
                match entry.flag {
                    Bound::Exact => {
                        self.memory.diagnostics.table_cut();
                        cut = Some((value, entry.best));
                    }
                    Bound::Lower => window.alpha = window.alpha.max(value),
                    Bound::Upper => window.beta = window.beta.min(value),
                }
                if cut.is_none() && window.alpha >= window.beta {
                    self.memory.diagnostics.table_cut();
                    cut = Some((value, entry.best));
                }
            }
        }
        TableProbe {
            table_move,
            fifty_move_safe,
            cut,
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
        );
        let over_repetition = self.memory.diagnostics.repetition_draws > repetitions_before;
        self.memory
            .diagnostics
            .store(over_repetition, evicted, depth_remaining);
    }
}
