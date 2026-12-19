//! The moves of a node in the order they are tried.

use arrayvec::ArrayVec;
use shakmaty::MoveList;

use super::{NodeContext, Search};
use crate::board::{move_id, quiet_moves, MoveId};
use crate::search::ordering::{move_to_front, MovePicker, MAX_KILLERS_PER_PLY};

/// The moves of a node, handed out in the order they are tried, and the killers of its ply (they
/// are not reduced or pruned).
pub(super) struct NodeMoves {
    pub(super) picker: MovePicker,
    pub(super) killers: ArrayVec<MoveId, MAX_KILLERS_PER_PLY>,
}

impl NodeMoves {
    /// No moves yet, for [`Search::node_moves`] to fill.
    #[inline]
    pub(super) fn empty() -> NodeMoves {
        NodeMoves {
            picker: MovePicker::empty(),
            killers: ArrayVec::new(),
        }
    }

    /// Clear moves and killers so this buffer can be reused by another node.
    #[inline]
    pub(super) fn clear(&mut self) {
        self.picker.clear();
        self.killers.clear();
    }
}

impl Search<'_, '_> {
    /// Put in `node_moves` the legal `moves` in the order they are tried: table move, captures
    /// that do not lose material, killers, quiet moves by history, and the losing captures. The
    /// root keeps only the moves it is allowed; helper threads rotate the root instead of putting
    /// the table move first.
    pub(super) fn node_moves(
        &self,
        context: &NodeContext,
        moves: &MoveList,
        node_moves: &mut NodeMoves,
    ) {
        let table_move = context.table_move;
        let NodeMoves { picker, killers } = node_moves;
        killers
            .try_extend_from_slice(self.memory.killers.get(context.ply))
            .expect("a ply keeps at most MAX_KILLERS_PER_PLY killers");
        let restricted = self.is_restricted_root(context.ply);
        let helper_root = context.ply == 0 && self.root_rotation > 0;
        let listed = restricted || helper_root;
        picker.fill(
            moves,
            killers,
            if listed { None } else { table_move },
            (&self.memory.history, context.mover),
            context
                .previous_piece_to
                .map(|previous| (&self.memory.continuation_history, previous)),
        );
        if listed {
            self.apply_listed_root(picker, restricted, helper_root, table_move);
        }
    }

    /// Filter or rotate root moves out-of-line so its temporary `MoveList`s stay off `Search::node`'s stack.
    #[cold]
    #[inline(never)]
    fn apply_listed_root(
        &self,
        picker: &mut MovePicker,
        restricted: bool,
        helper_root: bool,
        table_move: Option<MoveId>,
    ) {
        let pos = self.position.pos();
        let mut ordered: MoveList = std::iter::from_fn(|| picker.next(pos)).collect();
        if let Some(allowed) = self.options.root_moves.as_ref().filter(|_| restricted) {
            let kept: MoveList = ordered
                .iter()
                .filter(|m| allowed.contains(&move_id(m)))
                .copied()
                .collect();
            // A list that matches no legal move is a mistake of the caller: search everything.
            if !kept.is_empty() {
                ordered = kept;
            }
        }
        // Helper threads rotate the root moves so they do not all search the same subtree;
        // the table move is not put first there for the same reason.
        if helper_root {
            let shift = self.root_rotation % ordered.len();
            ordered.rotate_left(shift);
        } else {
            move_to_front(&mut ordered, table_move);
        }
        picker.replace_with(ordered);
    }

    /// Complete the moves of a node that listed its captures alone.
    #[inline(never)]
    pub(super) fn add_quiet_moves(&self, context: &NodeContext, node_moves: &mut NodeMoves) {
        let mut quiets = MoveList::new();
        quiet_moves(self.position.pos(), &mut quiets);
        node_moves.picker.add_quiets(
            &quiets,
            &node_moves.killers,
            (&self.memory.history, context.mover),
            context
                .previous_piece_to
                .map(|previous| (&self.memory.continuation_history, previous)),
        );
    }
}
