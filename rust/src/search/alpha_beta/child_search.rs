//! The search of one child: principal variation search with late move reductions.

use shakmaty::Position;

use super::reductions::late_move_reduction;
use super::{NodeContext, Search, Window};

impl Search<'_> {
    /// Value of the child just played (the `index`-th move of the node).
    ///
    /// The first move gets the full window; the others a null window that only asks whether they
    /// improve on the best so far, and the full window again only if they do. `late_quiet` is
    /// `Some` for a move that may be reduced, and carries whether the history favors it.
    pub(super) fn search_child(
        &mut self,
        context: &NodeContext,
        index: usize,
        window: Window,
        depth_remaining: i32,
        late_quiet: Option<bool>,
    ) -> i32 {
        let ply = context.ply;
        let null_window = window.null();
        let check = self.state.pos().is_check();
        if index > 0 && depth_remaining >= 2 {
            // A late quiet move that gives no check is searched shallower first; if even so it
            // improves on the best move, it is searched again to the full depth.
            let reduction_plies = match late_quiet {
                Some(favorable_history) if !check => {
                    late_move_reduction(depth_remaining, index, favorable_history)
                }
                _ => 0,
            };
            if reduction_plies > 0 {
                let reduced = depth_remaining - 1 - reduction_plies;
                let shallow = self.child_value(null_window, reduced, ply + 1, check);
                if shallow <= window.alpha {
                    return shallow;
                }
            }
            let scout = self.child_value(null_window, depth_remaining - 1, ply + 1, check);
            if scout > window.alpha && scout < window.beta && !self.truncated && !window.is_null() {
                return self.child_value(window, depth_remaining - 1, ply + 1, check);
            }
            return scout;
        }
        self.child_value(window, depth_remaining - 1, ply + 1, check)
    }

    /// Value of the child just played for the side that played it, inside that side's window.
    fn child_value(
        &mut self,
        window: Window,
        depth_remaining: i32,
        ply: i32,
        in_check: bool,
    ) -> i32 {
        -self
            .node(window.child(), depth_remaining, ply, true, in_check)
            .0
    }
}
