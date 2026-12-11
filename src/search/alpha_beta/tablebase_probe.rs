//! The endgame tables at a node.

use shakmaty::Position;

use super::Search;
use crate::search::scores::{INFINITE, TB_WIN};

impl Search<'_> {
    /// The value the endgame tables give the node, for the side to move: a win is `TB_WIN`, a loss
    /// its negative and a draw 0, none of them depending on the depth. Only inner nodes of a
    /// position the tables cover with a zero counter of moves without a capture or a pawn move
    /// (the root is left to its list of moves), and not a checkmate. The answer is stored as
    /// exact, so the next visit does not probe again.
    pub(super) fn tablebase_value(&mut self, depth_remaining: i32, ply: i32) -> Option<i32> {
        if ply == 0 {
            return None;
        }
        let result = self.memory.tablebase.as_ref()?.wdl(self.position.pos())?;
        // A mate on the board is worth its distance from the root, which the search gives it.
        // `is_checkmate` lists the moves only when the side to move is in check.
        if result < 0 && self.position.pos().is_checkmate() {
            return None;
        }
        self.tablebase_hits += 1;
        let value = result * TB_WIN;
        self.memory.table.store(
            self.position.key(),
            value,
            None,
            depth_remaining,
            (-INFINITE, INFINITE),
        );
        Some(value)
    }
}
