//! The endgame tables at a node.

use shakmaty::Position;

use super::Search;
use crate::search::scores::{INFINITE, TB_WIN};

impl Search<'_> {
    /// The value the endgame tables give the node, for the side to move: a win is `TB_WIN - ply`,
    /// a loss `ply - TB_WIN` and a draw 0. Only inner nodes of a position the tables cover with a
    /// zero counter of moves without a capture or a pawn move (skipped when the root is already
    /// filtered by the tables so the search keeps material and finds mates), and not a checkmate.
    /// The answer is stored as exact, relative to the node (`result * TB_WIN`).
    pub(super) fn tablebase_value(&mut self, depth_remaining: i32, ply: i32) -> Option<i32> {
        if ply == 0 || !self.options.probe_tablebase {
            return None;
        }
        let result = self.memory.tablebase.as_ref()?.wdl(self.position.pos())?;
        // A mate on the board is worth its distance from the root, which the search gives it.
        // `is_checkmate` lists the moves only when the side to move is in check.
        if result < 0 && self.position.pos().is_checkmate() {
            return None;
        }
        self.tablebase_hits += 1;
        let value = match result {
            1 => TB_WIN - ply,
            -1 => ply - TB_WIN,
            _ => 0,
        };
        self.memory.table.store(
            self.position.key(),
            result * TB_WIN,
            None,
            depth_remaining,
            (-INFINITE, INFINITE),
        );
        Some(value)
    }
}
