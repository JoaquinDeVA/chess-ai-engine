//! What a game keeps between searches.

use std::sync::Arc;

use shakmaty::Move;

use super::diagnostics::SearchDiagnostics;
use super::options::DEFAULT_HASH_MB;
use super::ordering::{ContinuationHistory, History, Killers};
use super::transposition_table::Table;
use crate::board::{legal_moves, move_id, GameState};

/// What a game keeps between two moves: the transposition table, the killer moves, the history
/// and continuation history, and how many threads search.
pub struct Memory {
    /// Shared by every thread of a search.
    pub(super) table: Arc<Table>,
    pub(super) killers: Killers,
    pub(super) history: History,
    pub(super) continuation_history: ContinuationHistory,
    pub(super) threads: usize,
    pub diagnostics: SearchDiagnostics,
}

impl Memory {
    /// A memory for `threads` threads (at least 1) with a table of about `hash_megabytes` MB.
    pub fn new(threads: usize, hash_megabytes: usize) -> Memory {
        Memory {
            table: Arc::new(Table::with_megabytes(hash_megabytes)),
            killers: Killers::default(),
            history: History::default(),
            continuation_history: ContinuationHistory::default(),
            threads: threads.max(1),
            diagnostics: SearchDiagnostics::default(),
        }
    }

    pub fn clear(&mut self) {
        self.table.clear();
        self.killers.clear();
        self.history.clear();
        self.continuation_history.clear();
    }

    /// The memory of a helper thread: the same table and histories, its own killers and counters.
    pub(super) fn for_helper(&self) -> Memory {
        Memory {
            table: self.table.clone(),
            killers: Killers::default(),
            history: self.history.clone(),
            continuation_history: self.continuation_history.clone(),
            threads: 1,
            diagnostics: SearchDiagnostics::default(),
        }
    }

    /// The reply the table keeps for the position after `m`, if it is legal there.
    pub fn reply_to(&self, state: &mut GameState, m: Move) -> Option<Move> {
        state.apply(m);
        let reply = self
            .table
            .probe(&state.key())
            .and_then(|entry| entry.best)
            .and_then(|id| {
                legal_moves(state.pos())
                    .into_iter()
                    .find(|reply| move_id(reply) == id)
            });
        state.undo();
        reply
    }
}

impl Default for Memory {
    fn default() -> Memory {
        Memory::new(1, DEFAULT_HASH_MB)
    }
}
