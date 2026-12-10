//! The search of one node: the stages in the order they run. Each stage lives in its own file.

use shakmaty::{MoveList, Position};

use super::move_list::NodeMoves;
use super::reductions::internal_iterative_reduction;
use super::{Arrival, NodeContext, NodeResult, Search, Window};
use crate::board::{legal_moves, noisy_moves, Outcome};

impl Search<'_> {
    /// Value of the node, searching `depth_remaining` more plies inside `window`.
    ///
    /// The order of the checks matters: the table first (it can end the node for free), then game
    /// end and horizon, then the clock, and only then the techniques that cost a search.
    pub(super) fn node(
        &mut self,
        mut window: Window,
        depth_remaining: i32,
        ply: i32,
        arrival: Arrival,
    ) -> NodeResult {
        let in_check = arrival.in_check;
        // The window as it came in: the table flag is decided against it, not against the one
        // narrowed below by the table and by the moves.
        let original_window = window;
        self.nodes += 1;
        self.pv.clear(ply);

        let depth_remaining = if in_check && depth_remaining > 0 {
            depth_remaining + 1
        } else {
            depth_remaining
        };
        let key = self.state.key();
        let probe = self.probe_table(key, depth_remaining, ply, &mut window);
        if let Some(cut) = probe.cut {
            return cut;
        }
        if let Some(value) = self.tablebase_value(key, depth_remaining, ply) {
            return (value, None);
        }
        let repetitions_before = self.memory.diagnostics.repetition_draws;

        // Inner nodes out of check with no repetition: the draws that need no moves now, the
        // legal moves (and stalemate) only after reverse futility and the null move.
        let deferred = depth_remaining > 0 && ply > 0 && !in_check && !self.state.has_repeated();
        let mut moves = MoveList::new();
        if let Some(value) =
            self.value_before_moves(deferred, window, depth_remaining, ply, in_check, &mut moves)
        {
            return (value, None);
        }

        let mut context = self.node_context(ply, arrival);
        if let Some(cut) = self.pruned_value(&mut context, depth_remaining, window) {
            return cut;
        }
        // One ply from the horizon most nodes cut on a capture, so the captures are listed
        // alone and the quiet moves only if none cuts. Only there: the children are quiescence
        // searches, which leave the history as it is, so the quiet moves get the same order.
        let captures_first = deferred && depth_remaining == 1 && probe.table_move.is_none() && {
            noisy_moves(self.state.pos(), &mut moves);
            !moves.is_empty()
        };
        if deferred && !captures_first {
            moves = legal_moves(self.state.pos());
            if moves.is_empty() {
                return (self.terminal_value(Outcome::Drawn, ply), None);
            }
        }
        let mut node_moves = NodeMoves::empty();
        self.node_moves(&context, &moves, probe.table_move, &mut node_moves);
        if captures_first {
            node_moves.picker.expect_quiets();
        }
        let depth_remaining = internal_iterative_reduction(depth_remaining, ply, probe.table_move);
        let futility_value = self.futility_value(&mut context, depth_remaining, window);
        let result = self.search_moves(
            &context,
            &mut node_moves,
            window,
            depth_remaining,
            probe.table_move,
            futility_value,
        );
        // A cut search has partial values, so it must not be stored as if it were exact; nor
        // does a restricted root, whose value is that of a subset of the moves.
        if !self.truncated && probe.fifty_move_safe && !self.is_restricted_root(ply) {
            self.store_result(
                key,
                result,
                depth_remaining,
                original_window,
                ply,
                repetitions_before,
            );
        }
        result
    }

    /// The value of a node that ends before its moves are searched: a finished game, the horizon,
    /// or the clock. Unless `deferred`, an inner node that goes on has its legal moves in `moves`.
    fn value_before_moves(
        &mut self,
        deferred: bool,
        window: Window,
        depth_remaining: i32,
        ply: i32,
        in_check: bool,
        moves: &mut MoveList,
    ) -> Option<i32> {
        if deferred {
            let pos = self.state.pos();
            if pos.is_insufficient_material() || pos.halfmoves() >= 100 {
                return Some(self.terminal_value(Outcome::Drawn, ply));
            }
        } else if depth_remaining <= 0 && self.options.quiescence_plies > 0 {
            let plies = self.options.quiescence_plies;
            return Some(self.quiescence(window, plies, ply, in_check));
        } else {
            *moves = legal_moves(self.state.pos());
            if let Some(value) = self.finished_game_value(moves, ply) {
                return Some(value);
            }
            if depth_remaining <= 0 {
                return Some(self.static_value());
            }
        }
        // Checked after the horizon test so a cut never hides a quiescence value, and before any
        // move is searched so a cut node stores nothing in the table.
        if self.out_of_budget() {
            self.truncated = true;
            return Some(self.static_value());
        }
        None
    }

    /// The value of a node that the techniques before the moves prune: reverse futility, then
    /// the null move.
    fn pruned_value(
        &mut self,
        context: &mut NodeContext,
        depth_remaining: i32,
        window: Window,
    ) -> Option<NodeResult> {
        if let Some(value) = self.reverse_futility_value(context, depth_remaining, window) {
            return Some((value, None));
        }
        self.null_move_cut(context, depth_remaining, window.beta)
    }

    /// Value of a node whose game is over (mate, stalemate, draw), `None` if it goes on.
    pub(super) fn finished_game_value(&mut self, moves: &MoveList, ply: i32) -> Option<i32> {
        let outcome = self.state.outcome(moves)?;
        if outcome == Outcome::Drawn && !moves.is_empty() {
            self.count_repetition_draw();
        }
        Some(self.terminal_value(outcome, ply))
    }

    /// Count (for the diagnostics) a draw of a side with moves that only the repetition explains.
    pub(super) fn count_repetition_draw(&mut self) {
        let pos = self.state.pos();
        if !pos.is_insufficient_material() && pos.halfmoves() < 100 {
            self.memory.diagnostics.repetition_draw();
        }
    }

    fn node_context(&self, ply: i32, arrival: Arrival) -> NodeContext {
        NodeContext {
            ply,
            in_check: arrival.in_check,
            mover: self.state.turn(),
            previous_piece_to: arrival.previous,
            allow_null: arrival.allow_null,
            static_value: None,
        }
    }
}
