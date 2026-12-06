//! The search of one child: principal variation search with late move reductions.

use shakmaty::Position;

use super::reductions::late_move_reduction;
use super::{Arrival, NodeContext, Search, Window};

/// Whether the move of a child may be searched shallower first.
#[derive(Clone, Copy)]
pub(super) enum Reducible {
    /// A noisy move, a killer, or a node in check: always searched to the full depth.
    No,
    /// A late quiet move; `favorable_history` says whether the history has seen it cut before.
    Yes { favorable_history: bool },
}

impl Search<'_> {
    /// Value of the child just played (the `index`-th move of the node).
    ///
    /// The first move gets the full window; the others a null window that only asks whether they
    /// improve on the best so far, and the full window again only if they do.
    pub(super) fn search_child(
        &mut self,
        context: &NodeContext,
        index: usize,
        window: Window,
        depth_remaining: i32,
        reducible: Reducible,
        piece_to: usize,
    ) -> i32 {
        let ply = context.ply;
        let null_window = window.null();
        let arrival = Arrival {
            in_check: self.state.pos().is_check(),
            allow_null: true,
            previous: Some(piece_to),
        };
        let check = arrival.in_check;
        if index > 0 && depth_remaining >= 2 {
            // A late quiet move that gives no check is searched shallower first; if even so it
            // improves on the best move, it is searched again to the full depth.
            let reduction_plies = match reducible {
                Reducible::Yes { favorable_history } if !check => {
                    late_move_reduction(depth_remaining, index, favorable_history)
                }
                _ => 0,
            };
            if reduction_plies > 0 {
                let reduced = depth_remaining - 1 - reduction_plies;
                let shallow = self.child_value(null_window, reduced, ply + 1, arrival);
                if shallow <= window.alpha {
                    return shallow;
                }
            }
            let scout = self.child_value(null_window, depth_remaining - 1, ply + 1, arrival);
            if scout > window.alpha && scout < window.beta && !self.truncated && !window.is_null() {
                return self.child_value(window, depth_remaining - 1, ply + 1, arrival);
            }
            return scout;
        }
        self.child_value(window, depth_remaining - 1, ply + 1, arrival)
    }

    /// Value of the child just played for the side that played it, inside that side's window.
    fn child_value(
        &mut self,
        window: Window,
        depth_remaining: i32,
        ply: i32,
        arrival: Arrival,
    ) -> i32 {
        -self.node(window.child(), depth_remaining, ply, arrival).0
    }
}
