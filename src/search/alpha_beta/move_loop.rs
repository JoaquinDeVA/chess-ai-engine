//! The moves of a node: try each in order, keep the best, and reward the move that cuts.

use shakmaty::{Move, MoveList};

use super::child_search::Reducible;
use super::move_list::NodeMoves;
use super::{NodeContext, NodeResult, Search, Window};
use crate::board::{gives_check, is_noisy, move_id};
use crate::eval::EVAL_LIMIT;
use crate::search::ordering::piece_to;
use crate::search::params;
use crate::search::scores::INFINITE;

impl Search<'_> {
    /// Search the moves of the node inside `window` and return the best value and move.
    /// `futility_value` is the static value for pruning quiet moves, `None` if none is skipped.
    pub(super) fn search_moves(
        &mut self,
        context: &NodeContext,
        node_moves: &mut NodeMoves,
        mut window: Window,
        depth_remaining: i32,
        futility_value: Option<i32>,
    ) -> NodeResult {
        let (ply, mover) = (context.ply, context.mover);
        let mut best_value = -INFINITE;
        let mut best_move = None;
        // Quiet moves searched without a cut, to be penalized when a later move cuts.
        let mut failed = MoveList::new();
        let mut tried = 0;
        loop {
            let Some(m) = node_moves.picker.next(self.position.pos()) else {
                if !node_moves.picker.awaits_quiets() {
                    break;
                }
                self.add_quiet_moves(context, node_moves);
                continue;
            };
            // Bound by reference: the picker (a few KB) stays in the caller's frame.
            let NodeMoves { picker, killers } = &mut *node_moves;
            let index = tried;
            tried += 1;
            let id = move_id(&m);
            let quiet = !is_noisy(&m);
            let ordinary = quiet && !killers.contains(&id);
            // Reducible: a quiet move, not a killer, in a node that is not in check; it carries
            // whether the history says the move has cut before. The late move reduction reads
            // the shared history live: it sees what the subtrees of the earlier siblings (and
            // the other threads) have written since the moves of this node were ordered.
            let reducible = if !context.in_check && ordinary {
                Reducible::Yes {
                    favorable_history: self.memory.history.score(mover, id)
                        > params::lmr_history_threshold(),
                }
            } else {
                Reducible::No
            };
            // Never while every move searched so far is mated (or lost in the tables): skipping
            // the rest would return that loss as the value of the node.
            if index > 0 && ordinary && best_value >= -EVAL_LIMIT {
                if let Some(value) = futility_value {
                    if self.is_futile(&m, value, depth_remaining, window.alpha) {
                        // Alpha only rises, so the quiet moves left are futile too unless they
                        // check: the others need no ordering. This lowers the `index` of the
                        // moves that follow, which changes nothing: a check is never reduced,
                        // nor is a capture.
                        let pos = self.position.pos();
                        picker.retain_quiets(|m| gives_check(pos, m));
                        continue;
                    }
                }
            }
            let nodes_before = self.budget.nodes;
            let piece_to = piece_to(&m);
            let undo = self.position.apply(m, &self.memory.table);
            let next = context.child(&self.position, piece_to);
            let child = self.search_child(next, index, window, depth_remaining, reducible);
            self.position.undo(undo);
            // A cut child returns a static value, not a search: it neither improves the best nor
            // rewards a cut (killers, history and continuation stay clean), nor are the siblings tried.
            if self.budget.truncated {
                return (best_value, best_move);
            }
            if ply == 0 {
                self.root_nodes.push((id, self.budget.nodes - nodes_before));
            }
            if child > best_value {
                best_value = child;
                best_move = Some(id);
                // Only a move that improves on `alpha` in a full window is part of the line: the
                // null windows ask a question, they do not find a line.
                if child > window.alpha && !window.is_null() {
                    self.pv.set(ply, id);
                }
            }
            if window.raise(best_value) {
                self.memory
                    .diagnostics
                    .cutoff(index == 0, &m, context.table_move, killers);
                self.reward_cutoff(context, &m, depth_remaining, &failed);
                break;
            }
            if quiet {
                failed.push(m);
            }
        }
        (best_value, best_move)
    }

    /// A move cut: quiet moves that cut are remembered (killers, history,
    /// continuation_history) to be tried earlier in sibling nodes, and the quiet moves tried before it
    /// are penalized; captures are already ordered first.
    fn reward_cutoff(
        &mut self,
        context: &NodeContext,
        m: &Move,
        depth_remaining: i32,
        failed: &MoveList,
    ) {
        let (ply, mover) = (context.ply, context.mover);
        if !is_noisy(m) {
            self.memory.killers.record(ply, *m);
            self.memory.history.reward(mover, m, depth_remaining);
            for tried in failed {
                self.memory.history.penalize(mover, tried, depth_remaining);
            }
            if let Some(previous) = context.previous_piece_to {
                self.memory
                    .continuation_history
                    .reward(mover, previous, m, depth_remaining);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::principal_variation::PrincipalVariation;
    use super::super::{Budget, EvaluatedPosition};
    use super::*;
    use crate::board::{legal_moves, uci_string, GameState};
    use crate::search::scores::MATE_BOUND;
    use crate::search::tests::helpers::{limits, material, no_time, state};
    use crate::search::{Control, Memory, Options};

    #[test]
    fn futility_does_not_skip_quiet_moves_while_every_searched_move_is_mated() {
        // Rxa2 allows Re1 mate; the quiet moves that avoid it must still be searched.
        let mut state = state("4r1k1/8/8/8/8/8/p4PPP/R5K1 w - - 0 1");
        let net = material();
        let mut memory = Memory::default();
        let options = Options {
            quiescence_plies: 0,
            ..Options::default()
        };
        let time = limits(f64::INFINITY);
        let control = Control::new(&time, &no_time);
        // The table suggests the mating reply, so it is the first one tried after Rxa2.
        let find = |state: &GameState, name: &str| {
            let moves = legal_moves(state.pos());
            *moves.iter().find(|m| uci_string(m) == name).unwrap()
        };
        state.apply(find(&state, "a1a2"));
        let mate = move_id(&find(&state, "e8e1"));
        memory
            .table
            .store(state.key(), 0, Some(mate), 0, (-INFINITE, INFINITE));
        state.undo();

        let mut search = Search {
            position: EvaluatedPosition::new(&mut state, &net),
            memory: &mut memory,
            options: &options,
            budget: Budget {
                control: &control,
                nodes: 0,
                truncated: false,
                next_clock_check: 0,
            },
            root_rotation: 0,
            tablebase_hits: 0,
            seldepth: 0,
            root_nodes: Vec::new(),
            pv: PrincipalVariation::new(),
        };
        // A window far above any material value: every quiet move looks futile.
        let window = Window {
            alpha: 500,
            beta: 600,
        };
        let context = NodeContext {
            allow_null: false,
            ..NodeContext::new(&search.position, 1, false)
        };
        let (value, _) = search.node(window, 2, context);
        assert!(value > -MATE_BOUND, "false mate: {value}");
    }
}
