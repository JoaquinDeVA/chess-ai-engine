//! The moves of a node: try each in order, keep the best, and reward the move that cuts.

use super::child_search::Reducible;
use super::{NodeContext, NodeResult, PlyScratch, Search, Window};
use crate::board::{is_noisy, Move, MoveList, Outcome};
use crate::eval::EVAL_LIMIT;
use crate::search::ordering::piece_to;
use crate::search::params;
use crate::search::scores::INFINITE;

impl Search<'_, '_> {
    /// Search the moves of the node inside `window` and return the best value and move.
    /// `allow_futility` says whether quiet moves may be pruned using the lazily evaluated static score.
    pub(super) fn search_moves(
        &mut self,
        context: &mut NodeContext,
        buf: &mut PlyScratch,
        mut window: Window,
        depth_remaining: i32,
        allow_futility: bool,
    ) -> NodeResult {
        let PlyScratch { node_moves, failed } = buf;
        let (ply, mover) = (context.ply, context.mover);
        let mut best_value = -INFINITE;
        let mut best_move = None;
        let mut tried = 0;
        loop {
            let cont = context
                .previous_piece_to
                .map(|previous| (&self.memory.continuation_history, previous));
            let Some(m) =
                node_moves
                    .picker
                    .next(self.position.pos(), (&self.memory.history, mover), cont)
            else {
                break;
            };
            let killers = &node_moves.killers;
            let index = tried;
            tried += 1;
            let quiet = !is_noisy(m);
            let ordinary = quiet && !killers.contains(&m);
            // Reducible: a quiet move, not a killer, in a node that is not in check; it carries
            // whether the history says the move has cut before. The late move reduction reads
            // this thread's private history live: it sees what the subtrees of the earlier
            // siblings have written since the moves of this node were ordered.
            let reducible = if !context.in_check && ordinary {
                Reducible::Yes {
                    favorable_history: self.memory.history.score(mover, m)
                        > params::lmr_history_threshold(),
                }
            } else {
                Reducible::No
            };
            // Never while every move searched so far is mated: skipping the rest would return
            // that loss as the value of the node.
            if allow_futility && index > 0 && ordinary && best_value >= -EVAL_LIMIT {
                let value = self.cached_static_value(context);
                if self.is_futile(m, value, depth_remaining, window.alpha) {
                    // Alpha only rises, so the quiet moves left are futile too unless they
                    // check: the others need no ordering. This lowers the `index` of the
                    // moves that follow, which changes nothing: a check is never reduced,
                    // nor is a capture.
                    let pos = self.position.pos();
                    node_moves.picker.skip_non_check_quiets(pos);
                    continue;
                }
            }
            let nodes_before = self.budget.nodes;
            let piece_to = piece_to(self.position.pos(), m);
            let undo = self.position.apply_and_prefetch(m, &self.memory.table);
            let next = context.child(&self.position, piece_to);
            let child = self.search_child(next, index, window, depth_remaining, reducible);
            self.position.undo(undo);
            // A cut child returns a static value, not a search: it neither improves the best nor
            // rewards a cut (killers, history and continuation stay clean), nor are the siblings tried.
            if self.budget.truncated {
                return (best_value, best_move);
            }
            if ply == 0 {
                if let Some(root_nodes) = self.root_nodes.as_mut() {
                    root_nodes.push((m, self.budget.nodes - nodes_before));
                }
            }
            if child > best_value {
                best_value = child;
                best_move = Some(m);
                // Only a move that improves on `alpha` in a full window is part of the line: the
                // null windows ask a question, they do not find a line.
                if child > window.alpha && !window.is_null() {
                    if let Some(pv) = self.pv.as_mut() {
                        pv.set(ply, m);
                    }
                }
            }
            if window.raise(best_value) {
                self.memory.diagnostics.cutoff(
                    index == 0,
                    m,
                    context.table_move,
                    &node_moves.killers,
                );
                self.reward_cutoff(context, m, piece_to, depth_remaining, failed);
                break;
            }
            if quiet {
                failed.push(m);
            }
        }
        if tried == 0 && !self.budget.truncated {
            let outcome = if context.in_check {
                Outcome::Won(!mover)
            } else {
                Outcome::Drawn
            };
            return (self.terminal_value(outcome, ply), None);
        }
        (best_value, best_move)
    }

    /// A move cut: quiet moves that cut are remembered (killers, history,
    /// continuation_history) to be tried earlier in sibling nodes, and the quiet moves tried before it
    /// are penalized; captures are already ordered first.
    fn reward_cutoff(
        &mut self,
        context: &NodeContext,
        m: Move,
        pt: usize,
        depth_remaining: i32,
        failed: &MoveList,
    ) {
        let (ply, mover) = (context.ply, context.mover);
        if !is_noisy(m) {
            self.memory.killers.record(ply, m);
            self.memory.history.reward(mover, m, depth_remaining);
            if let Some(previous) = context.previous_piece_to {
                self.memory
                    .continuation_history
                    .reward(mover, previous, pt, depth_remaining);
                for &tried in failed {
                    let tried_pt = piece_to(self.position.pos(), tried);
                    self.memory.history.penalize(mover, tried, depth_remaining);
                    self.memory.continuation_history.penalize(
                        mover,
                        previous,
                        tried_pt,
                        depth_remaining,
                    );
                }
            } else {
                for &tried in failed {
                    self.memory.history.penalize(mover, tried, depth_remaining);
                }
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
        let mut memory = Memory::new(1);
        let options = Options {
            quiescence_plies: 0,
            ..Options::default()
        };
        let time = limits(f64::INFINITY);
        let control = Control::new(&time, &no_time);
        // The table suggests the mating reply, so it is the first one tried after Rxa2.
        let find = |state: &GameState, name: &str| {
            let moves = legal_moves(state.pos());
            *moves.iter().find(|&&m| uci_string(m) == name).unwrap()
        };
        state.apply(find(&state, "a1a2"));
        let mate = find(&state, "e8e1");
        memory
            .table
            .store(state.key(), 0, Some(mate), 0, (-INFINITE, INFINITE), None);
        state.undo();

        let mut net_state = crate::eval::NetState::new(net, state.pos());
        let mut pv = PrincipalVariation::new();
        let mut ply_pool = Vec::new();
        let mut q_pool = Vec::new();
        let root_turn = state.turn();
        let mut search = Search {
            position: EvaluatedPosition::from_net_state(&mut state, &mut net_state),
            memory: &mut memory,
            options: &options,
            budget: Budget {
                control: &control,
                nodes: 0,
                truncated: false,
                next_clock_check: 0,
            },
            root_turn,
            root_rotation: 0,
            seldepth: 0,
            root_nodes: None,
            pv: Some(&mut pv),
            ply_pool: &mut ply_pool,
            q_pool: &mut q_pool,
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
