//! What a game keeps between searches.

use std::sync::Arc;

use shakmaty::Move;

use super::diagnostics::SearchDiagnostics;
use super::options::DEFAULT_HASH_MB;
use super::ordering::{ContinuationHistory, History, Killers};
use super::transposition_table::Table;
use crate::board::{legal_moves, move_id, GameState};

/// What a game keeps between two moves: the transposition table, the killer moves, the history
/// and continuation history.
pub struct Memory {
    /// Shared by every thread of a search.
    pub(super) table: Arc<Table>,
    pub(super) killers: Killers,
    pub(super) history: History,
    pub(super) continuation_history: ContinuationHistory,
    pub(super) diagnostics: SearchDiagnostics,
    /// Persistent memories of helper threads, kept flat and reused across searches.
    helpers: Vec<Memory>,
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
            helper.killers.clear();
            helper.history.clear();
            helper.continuation_history.clear();
        }
    }

    /// The memory of a helper thread: the same table, a private copy of the history and fresh
    /// continuation history, killers and counters (zero cross-core write contention on cutoffs).
    pub(super) fn for_helper(&self) -> Memory {
        Memory {
            table: self.table.clone(),
            killers: Killers::default(),
            history: self.history.clone(),
            continuation_history: ContinuationHistory::default(),
            diagnostics: SearchDiagnostics::default(),
            helpers: Vec::new(),
        }
    }

    /// Takes `count` helper memories sharing `self.table`, keeping reused helpers' heuristics warm.
    pub(super) fn take_helpers(&mut self, count: usize) -> Vec<Memory> {
        let mut helpers = std::mem::take(&mut self.helpers);
        helpers.retain(|helper| Arc::ptr_eq(&helper.table, &self.table));
        helpers.truncate(count);
        helpers.resize_with(count, || self.for_helper());
        helpers
    }

    /// Stores helper memories for reuse on subsequent searches of the same game.
    pub(super) fn restore_helpers(&mut self, helpers: Vec<Memory>) {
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
        for helper in &helpers {
            assert!(Arc::ptr_eq(&helper.table, &memory.table));
            assert!(helper.helpers.is_empty());
        }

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
        memory.clear();

        let helpers = memory.take_helpers(3);
        assert_eq!(helpers.len(), 3);
        for helper in &helpers {
            assert!(Arc::ptr_eq(&helper.table, &memory.table));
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
