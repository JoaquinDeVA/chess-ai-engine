//! The position of a search together with the evaluation that follows it, so that the two cannot
//! drift apart: every move goes through here and reaches both.

use shakmaty::{Chess, Color, Move, Position};

use crate::board::{zobrist_after_move, GameState, Key, Outcome};
use crate::eval::NetState;
use crate::search::transposition_table::Table;

pub(super) struct EvaluatedPosition<'a, 'b> {
    state: &'a mut GameState,
    net: &'a mut NetState<'b>,
}

/// Proof that a move was played and has to be taken back with [`EvaluatedPosition::undo`]. Moves
/// are taken back in the reverse order they were played.
#[must_use = "a move played is taken back with EvaluatedPosition::undo"]
pub(super) struct Undo(());

impl<'a, 'b> EvaluatedPosition<'a, 'b> {
    pub(super) fn from_net_state(
        state: &'a mut GameState,
        net: &'a mut NetState<'b>,
    ) -> EvaluatedPosition<'a, 'b> {
        EvaluatedPosition { state, net }
    }

    /// Play `m` in the game state and in the incremental evaluation without prefetching the TT
    /// (for quiescence search, which never probes the table).
    pub(super) fn apply(&mut self, m: Move) -> Undo {
        let (child_key, had_legal_ep, preplayed) =
            zobrist_after_move(self.state.pos(), self.state.key(), &m);
        let mover = self.state.turn();
        self.state
            .apply_precomputed(m, child_key, had_legal_ep, preplayed);
        self.net.apply(mover, &m, self.state.pos().board());
        Undo(())
    }

    /// Play `m` in the game state and in the incremental evaluation. The order matters: the child
    /// key reads the position before the move, so it goes before `state.apply_precomputed`, and the
    /// accumulator update reads the board after it (the king squares of both views). The slot of
    /// the child in `table` is prefetched on the way.
    pub(super) fn apply_and_prefetch(&mut self, m: Move, table: &Table) -> Undo {
        let (child_key, had_legal_ep, preplayed) =
            zobrist_after_move(self.state.pos(), self.state.key(), &m);
        table.prefetch(&child_key);
        let mover = self.state.turn();
        self.state
            .apply_precomputed(m, child_key, had_legal_ep, preplayed);
        self.net.apply(mover, &m, self.state.pos().board());
        Undo(())
    }

    /// Pass the turn in the game state and in the incremental evaluation.
    pub(super) fn apply_null(&mut self) -> Undo {
        self.net.apply_null();
        self.state.apply_null();
        Undo(())
    }

    /// Take back the last move played with [`EvaluatedPosition::apply`] or
    /// [`EvaluatedPosition::apply_null`].
    pub(super) fn undo(&mut self, _undo: Undo) {
        self.state.undo();
        self.net.undo();
    }

    /// Static value of the position for the side to move.
    pub(super) fn score(&mut self) -> i32 {
        self.net.score(self.state.pos())
    }

    pub(super) fn pos(&self) -> &Chess {
        self.state.pos()
    }

    pub(super) fn turn(&self) -> Color {
        self.state.turn()
    }

    pub(super) fn key(&self) -> Key {
        self.state.key()
    }

    pub(super) fn has_repeated(&self) -> bool {
        self.state.has_repeated()
    }

    pub(super) fn is_drawn_out_of_check(&self) -> bool {
        self.state.is_drawn_out_of_check()
    }

    pub(super) fn outcome(&self, moves: &[Move]) -> Option<Outcome> {
        self.state.outcome(moves)
    }
}
