//! The search of one node: the stages in the order they run. Each stage lives in its own file.

use shakmaty::{MoveList, Position};

use super::reductions::internal_iterative_reduction;
use super::{NodeContext, NodeResult, Search, Window};
use crate::board::legal_moves;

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
        allow_null: bool,
        in_check: bool,
    ) -> NodeResult {
        // The window as it came in: the table flag is decided against it, not against the one
        // narrowed below by the table and by the moves.
        let original_window = window;
        self.nodes += 1;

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

        let context = self.node_context(ply, in_check);
        let mut static_cache: Option<i32> = None;
        if let Some(cut) = self.pruned_value(
            &context,
            depth_remaining,
            window,
            allow_null,
            &mut static_cache,
        ) {
            return cut;
        }
        if deferred {
            moves = legal_moves(self.state.pos());
            if moves.is_empty() {
                return (self.terminal_value(None, ply), None);
            }
        }
        let node_moves = self.node_moves(&context, &moves, depth_remaining, probe.table_move);
        let depth_remaining = internal_iterative_reduction(depth_remaining, ply, probe.table_move);
        let futility_value =
            self.futility_value(&context, depth_remaining, window, &mut static_cache);
        let result = self.search_moves(
            &context,
            node_moves,
            window,
            depth_remaining,
            probe.table_move,
            futility_value,
        );
        // A cut search has partial values, so it must not be stored as if it were exact.
        if !self.truncated && probe.fifty_move_safe {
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
                return Some(self.terminal_value(None, ply));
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
        context: &NodeContext,
        depth_remaining: i32,
        window: Window,
        allow_null: bool,
        static_cache: &mut Option<i32>,
    ) -> Option<NodeResult> {
        if let Some(value) =
            self.reverse_futility_value(context, depth_remaining, window, static_cache)
        {
            return Some((value, None));
        }
        self.null_move_cut(
            context,
            depth_remaining,
            window.beta,
            allow_null,
            static_cache,
        )
    }

    /// Value of a node whose game is over (mate, stalemate, draw), `None` if it goes on.
    pub(super) fn finished_game_value(&mut self, moves: &MoveList, ply: i32) -> Option<i32> {
        let winner = self.state.outcome(moves)?;
        if winner.is_none() && !moves.is_empty() {
            self.count_repetition_draw();
        }
        Some(self.terminal_value(winner, ply))
    }

    /// Count (for the diagnostics) a draw of a side with moves that only the repetition explains.
    pub(super) fn count_repetition_draw(&mut self) {
        let pos = self.state.pos();
        if !pos.is_insufficient_material() && pos.halfmoves() < 100 {
            self.memory.diagnostics.repetition_draw();
        }
    }

    fn node_context(&self, ply: i32, in_check: bool) -> NodeContext {
        let mover = self.state.turn();
        let previous_piece_to = self
            .played
            .last()
            .copied()
            .flatten()
            .map(|(_, piece_to)| piece_to);
        NodeContext {
            ply,
            in_check,
            mover,
            previous_piece_to,
        }
    }
}
