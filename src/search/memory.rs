//! What a game keeps between searches.

use std::sync::Arc;

use shakmaty::Move;

use super::diagnostics::SearchDiagnostics;
use super::options::DEFAULT_HASH_MB;
use super::ordering::{ContinuationHistory, History, Killers};
use super::transposition_table::Table;
use crate::board::{legal_moves, move_id, GameState};
use crate::knowledge::tablebase::EndgameTablebase;

/// What a game keeps between two moves: the transposition table, the killer moves, the history
/// and continuation history.
pub struct Memory {
    /// Shared by every thread of a search.
    pub(super) table: Arc<Table>,
    pub(super) killers: Killers,
    pub(super) history: History,
    pub(super) continuation_history: ContinuationHistory,
    pub(super) diagnostics: SearchDiagnostics,
    /// The endgame tables the search probes inside the tree, if any.
    pub(super) tablebase: Option<Arc<EndgameTablebase>>,
}

impl Memory {
    /// A memory with a table of about `hash_megabytes` MB.
    pub fn new(hash_megabytes: usize) -> Memory {
        Memory {
            table: Arc::new(Table::with_megabytes(hash_megabytes)),
            killers: Killers::default(),
            history: History::default(),
            continuation_history: ContinuationHistory::default(),
            diagnostics: SearchDiagnostics::default(),
            tablebase: None,
        }
    }

    /// The endgame tables to probe in the next searches (`None`: none). A change empties the
    /// transposition table, whose values were found with the tables before.
    pub fn set_tablebase(&mut self, tablebase: Option<Arc<EndgameTablebase>>) {
        let same = match (&self.tablebase, &tablebase) {
            (Some(old), Some(new)) => Arc::ptr_eq(old, new),
            (None, None) => true,
            _ => false,
        };
        if !same {
            self.table.clear();
        }
        self.tablebase = tablebase;
    }

    /// The counters of the searches (zero without `search-diagnostics`).
    pub fn diagnostics(&self) -> SearchDiagnostics {
        self.diagnostics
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
            diagnostics: SearchDiagnostics::default(),
            tablebase: self.tablebase.clone(),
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
        Memory::new(DEFAULT_HASH_MB)
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;

    #[test]
    fn only_a_change_of_tablebase_empties_the_table() {
        let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/data/syzygy");
        let open = || Arc::new(EndgameTablebase::open(&folder).unwrap());
        let (first, second) = (open(), open());
        let mut memory = Memory::new(1);
        // From none to some, to other tables and back to none; each time then the same again.
        for tablebase in [Some(first), Some(second), None] {
            memory.table.store(1, 0, None, 1, (-1, 1));
            memory.set_tablebase(tablebase.clone());
            assert!(memory.table.is_empty());
            memory.table.store(1, 0, None, 1, (-1, 1));
            memory.set_tablebase(tablebase);
            assert!(!memory.table.is_empty());
        }
    }
}
