//! What a game keeps between searches.

use std::sync::Arc;

use shakmaty::Move;

use super::diagnostics::SearchDiagnostics;
use super::options::DEFAULT_HASH_MB;
use super::ordering::{ContinuationHistory, History, Killers};
use super::transposition_table::Table;
use crate::board::{legal_moves, move_id, GameState};

/// Per-thread heuristic state persisted across searches of the same game without holding an
/// `Arc<Table>` clone (so `Memory::clear` always uses `Table::clear_mut`).
pub(super) struct WorkerMemory {
    pub(super) killers: Killers,
    pub(super) history: History,
    pub(super) continuation_history: ContinuationHistory,
    pub(super) diagnostics: SearchDiagnostics,
}

impl WorkerMemory {
    fn from_history(history: History) -> WorkerMemory {
        WorkerMemory {
            killers: Killers::default(),
            history,
            continuation_history: ContinuationHistory::default(),
            diagnostics: SearchDiagnostics::default(),
        }
    }

    fn clear(&mut self) {
        self.killers.clear();
        self.history.clear();
        self.continuation_history.clear();
    }

    /// Build a temporary `Memory` sharing `table` for the duration of a single helper search,
    /// moving this worker's heuristics in without cloning.
    pub(super) fn enter(&mut self, table: Arc<Table>) -> Memory {
        Memory {
            table,
            killers: std::mem::take(&mut self.killers),
            history: std::mem::take(&mut self.history),
            continuation_history: std::mem::take(&mut self.continuation_history),
            diagnostics: std::mem::take(&mut self.diagnostics),
            helpers: Vec::new(),
        }
    }

    /// Move heuristics back from `memory` after a helper search finishes.
    pub(super) fn leave(&mut self, memory: Memory) {
        self.killers = memory.killers;
        self.history = memory.history;
        self.continuation_history = memory.continuation_history;
        self.diagnostics = memory.diagnostics;
    }
}

/// What a game keeps between two moves: the transposition table, the killer moves, the history
/// and continuation history.
pub struct Memory {
    /// Shared by every thread of a search.
    pub(super) table: Arc<Table>,
    pub(super) killers: Killers,
    pub(super) history: History,
    pub(super) continuation_history: ContinuationHistory,
    pub(super) diagnostics: SearchDiagnostics,
    /// Persistent heuristics of helper threads, kept flat without holding `Arc<Table>` clones.
    helpers: Vec<WorkerMemory>,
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
            helpers: Vec::new(),
        }
    }

    /// The counters of the searches (zero without `search-diagnostics`).
    pub fn diagnostics(&self) -> SearchDiagnostics {
        self.diagnostics
    }

    pub fn clear(&mut self) {
        if let Some(table) = Arc::get_mut(&mut self.table) {
            table.clear_mut();
        } else {
            self.table.clear();
        }
        self.killers.clear();
        self.history.clear();
        self.continuation_history.clear();
        for helper in &mut self.helpers {
            helper.clear();
        }
    }

    /// Takes `count` helper heuristic stores, keeping reused helpers' heuristics warm.
    pub(super) fn take_helpers(&mut self, count: usize) -> Vec<WorkerMemory> {
        let mut helpers = std::mem::take(&mut self.helpers);
        helpers.truncate(count);
        helpers.resize_with(count, || WorkerMemory::from_history(self.history.clone()));
        helpers
    }

    /// Stores helper heuristic stores for reuse on subsequent searches of the same game.
    pub(super) fn restore_helpers(&mut self, helpers: Vec<WorkerMemory>) {
        self.helpers = helpers;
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
    use super::*;
    use crate::search::ordering::piece_to;
    use shakmaty::{Color, Role, Square};

    #[test]
    fn helpers_share_table_persist_across_searches_and_clear_with_memory() {
        let quiet = Move::Normal {
            role: Role::Knight,
            from: Square::G1,
            capture: None,
            to: Square::F3,
            promotion: None,
        };
        let previous = piece_to(&Move::Normal {
            role: Role::Knight,
            from: Square::B8,
            capture: None,
            to: Square::C6,
            promotion: None,
        });
        let id = move_id(&quiet);

        let mut memory = Memory::new(1);
        let mut helpers = memory.take_helpers(3);
        assert_eq!(helpers.len(), 3);
        assert_eq!(Arc::strong_count(&memory.table), 1);

        helpers[1].history.reward(Color::White, &quiet, 4);
        helpers[1]
            .continuation_history
            .reward(Color::White, previous, &quiet, 3);
        helpers[1].killers.record(2, quiet);
        let saved_history = helpers[1].history.score(Color::White, id);
        let saved_cont = helpers[1]
            .continuation_history
            .score(Color::White, previous, &quiet);
        assert!(saved_history > 0);
        assert!(saved_cont > 0);
        assert_eq!(helpers[1].killers.get(2), &[id]);

        // Enter/leave round-trip shares the table while active and drops the clone on exit.
        let entered = helpers[1].enter(Arc::clone(&memory.table));
        assert!(Arc::ptr_eq(&entered.table, &memory.table));
        assert_eq!(Arc::strong_count(&memory.table), 2);
        helpers[1].leave(entered);
        assert_eq!(Arc::strong_count(&memory.table), 1);

        memory.restore_helpers(helpers);

        let helpers = memory.take_helpers(3);
        assert_eq!(helpers[1].history.score(Color::White, id), saved_history);
        assert_eq!(
            helpers[1]
                .continuation_history
                .score(Color::White, previous, &quiet),
            saved_cont
        );
        assert_eq!(helpers[1].killers.get(2), &[id]);

        memory.restore_helpers(helpers);
        assert_eq!(Arc::strong_count(&memory.table), 1);
        memory.clear();

        let helpers = memory.take_helpers(3);
        assert_eq!(helpers.len(), 3);
        for helper in &helpers {
            assert_eq!(helper.history.score(Color::White, id), 0);
            assert_eq!(
                helper
                    .continuation_history
                    .score(Color::White, previous, &quiet),
                0
            );
            assert!(helper.killers.get(2).is_empty());
        }
    }
}
