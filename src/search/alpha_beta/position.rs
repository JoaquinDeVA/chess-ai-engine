//! The position of a search together with the evaluation that follows it, so that the two cannot
//! drift apart: every move goes through here and reaches both.

use crate::board::{Color, GameState, Key, Move, Outcome, Position};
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
    #[inline(always)]
    pub(super) fn apply(&mut self, m: Move) -> Undo {
        let mover = self.state.turn();
        let moved_role = self.state.pos().mover_role(m);
        let captured = self.state.pos().captured_role(m);
        self.state.apply(m);
        self.net
            .apply(mover, m, moved_role, captured, self.state.pos());
        Undo(())
    }

    /// Play `m` in the game state and in the incremental evaluation, prefetching the child TT
    /// slot right after `state.apply(m)` computes the new key and before updating the accumulator.
    #[inline(always)]
    pub(super) fn apply_and_prefetch(&mut self, m: Move, table: &Table) -> Undo {
        let mover = self.state.turn();
        let moved_role = self.state.pos().mover_role(m);
        let captured = self.state.pos().captured_role(m);
        self.state.apply(m);
        table.prefetch(&self.state.key());
        self.net
            .apply(mover, m, moved_role, captured, self.state.pos());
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
    #[inline(always)]
    pub(super) fn undo(&mut self, _undo: Undo) {
        self.state.undo();
        self.net.undo();
    }

    /// Static value of the position for the side to move.
    pub(super) fn score(&mut self) -> i32 {
        self.net.score(self.state.pos())
    }

    #[inline(always)]
    pub(super) fn pos(&self) -> &Position {
        self.state.pos()
    }

    #[inline(always)]
    pub(super) fn turn(&self) -> Color {
        self.state.turn()
    }

    #[inline(always)]
    pub(super) fn key(&self) -> Key {
        self.state.key()
    }

    #[inline(always)]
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
