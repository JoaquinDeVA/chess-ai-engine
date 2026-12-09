//! The transposition table at a node: what an entry can answer, and what the node stores.

use shakmaty::Position;

use super::{NodeResult, Search, Window};
use crate::board::MoveId;
use crate::search::scores::{at_ply, for_table, INFINITE, TB_WIN};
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
        key: u64,
        depth_remaining: i32,
        ply: i32,
        window: &mut Window,
    ) -> TableProbe {
        // A value searched `depth_remaining` plies deep can depend on the fifty-move clock only if
        // the clock can reach 100 inside that search; then the entry gives its move and nothing
        // else. The same under a repetition in the history: the value of an entry was found with
        // another history, where the draw by repetition may not have existed, so it gives its
        // move to order the node but does not cut it.
        let fifty_move_safe = self.state.pos().halfmoves() as i32 + depth_remaining < 100;
        let value_usable = fifty_move_safe && !self.state.has_repeated();
        let entry = self.memory.table.probe(&key);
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

    /// The value the endgame tables give the node, for the side to move: a win is `TB_WIN`, a loss
    /// its negative and a draw 0, none of them depending on the depth. Only inner nodes of a
    /// position the tables cover with a zero counter of moves without a capture or a pawn move
    /// (the root is left to its list of moves). The answer is stored as exact, so the next visit
    /// does not probe again.
    pub(super) fn tablebase_value(
        &mut self,
        key: u64,
        depth_remaining: i32,
        ply: i32,
    ) -> Option<i32> {
        if ply == 0 {
            return None;
        }
        let result = self.memory.tablebase.as_ref()?.wdl(self.state.pos())?;
        self.tablebase_hits += 1;
        let value = result * TB_WIN;
        self.memory
            .table
            .store(key, value, None, depth_remaining, (-INFINITE, INFINITE));
        Some(value)
    }

    /// Store the result of a node searched in the window it came in with.
    pub(super) fn store_result(
        &mut self,
        key: u64,
        (value, best): NodeResult,
        depth_remaining: i32,
        original_window: Window,
        ply: i32,
        repetitions_before: u64,
    ) {
        // Mates are stored by their distance from this node, not from the root.
        let evicted = self.memory.table.store(
            key,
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
