//! The moves of a node, handed out lazily by the staged picker, and the killers of its ply
//! (kept oldest-first for diagnostics and non-reduction checks).

use arrayvec::ArrayVec;

use super::{NodeContext, Search};
use crate::board::{Move, MoveList};
use crate::search::ordering::{move_to_front, MovePicker, MAX_KILLERS_PER_PLY};

/// The moves of a node, handed out in the order they are tried, and the killers of its ply (they
/// are not reduced or pruned).
pub(super) struct NodeMoves {
    pub(super) picker: MovePicker,
    pub(super) killers: ArrayVec<Move, MAX_KILLERS_PER_PLY>,
}

impl NodeMoves {
    /// No moves yet, for [`Search::node_moves`] to initialize.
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
    /// Initialize `node_moves` for staged generation without touching movegen or history tables.
    /// Restricted or helper-rotated roots fall back to building their ordered root list up front.
    pub(super) fn node_moves(&self, context: &NodeContext, node_moves: &mut NodeMoves) {
        let table_move = context.table_move;
        let NodeMoves { picker, killers } = node_moves;
        killers
            .try_extend_from_slice(self.memory.killers.get(context.ply))
            .expect("a ply keeps at most MAX_KILLERS_PER_PLY killers");
        let restricted = self.is_restricted_root(context.ply);
        let helper_root = context.ply == 0 && self.root_rotation > 0;
        if restricted || helper_root {
            picker.init(None, killers, context.in_check);
            self.apply_listed_root(context, picker, restricted, helper_root, table_move);
        } else {
            picker.init(table_move, killers, context.in_check);
        }
    }

    /// Filter or rotate root moves out-of-line so its temporary `MoveList`s stay off `Search::node`'s stack.
    #[cold]
    #[inline(never)]
    fn apply_listed_root(
        &self,
        context: &NodeContext,
        picker: &mut MovePicker,
        restricted: bool,
        helper_root: bool,
        table_move: Option<Move>,
    ) {
        let pos = self.position.pos();
        let cont = context
            .previous_piece_to
            .map(|previous| (&self.memory.continuation_history, previous));
        let mut ordered: MoveList =
            std::iter::from_fn(|| picker.next(pos, (&self.memory.history, context.mover), cont))
                .collect();
        if let Some(allowed) = self.options.root_moves.as_ref().filter(|_| restricted) {
            let kept: MoveList = ordered
                .iter()
                .filter(|&&m| allowed.contains(&m))
                .copied()
                .collect();
            // A list that matches no legal move is a mistake of the caller: search everything.
            if !kept.is_empty() {
                ordered = kept;
            }
        }
        move_to_front(&mut ordered, table_move);
        // Helper threads keep the first move (the table move when known) and rotate the rest so
        // they diversify without searching bad moves ahead of the best candidate.
        if helper_root && ordered.len() > 2 {
            let shift = self.root_rotation % (ordered.len() - 1);
            ordered[1..].rotate_left(shift);
        }
        picker.replace_with(ordered);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::{legal_moves, GameState};
    use crate::eval::NetState;
    use crate::search::alpha_beta::{Budget, EvaluatedPosition};
    use crate::search::tests::helpers::{limits, material, no_time, state};
    use crate::search::{Control, Memory, Options};

    fn collect_listed(
        game: &mut GameState,
        picker: &mut MovePicker,
        root_rotation: usize,
        helper_root: bool,
        table_move: Option<Move>,
    ) -> MoveList {
        let mut net_state = NetState::new(material(), game.pos());
        let mut memory = Memory::new(1);
        let options = Options::default();
        let time = limits(f64::INFINITY);
        let control = Control::new(&time, &no_time);
        let mut ply_pool = Vec::new();
        let mut q_pool = Vec::new();
        let root_turn = game.turn();
        let search = Search {
            position: EvaluatedPosition::from_net_state(game, &mut net_state),
            memory: &mut memory,
            options: &options,
            budget: Budget {
                control: &control,
                nodes: 0,
                truncated: false,
                next_clock_check: 0,
            },
            root_turn,
            root_rotation,
            seldepth: 0,
            root_nodes: None,
            pv: None,
            ply_pool: &mut ply_pool,
            q_pool: &mut q_pool,
        };
        let context = NodeContext::new(&search.position, 0, search.position.pos().is_check());
        search.apply_listed_root(&context, picker, false, helper_root, table_move);
        let pos = search.position.pos();
        std::iter::from_fn(|| picker.next(pos, (&search.memory.history, context.mover), None))
            .collect()
    }

    fn base_picker(game: &GameState) -> (MovePicker, MoveList) {
        let pos = game.pos();
        let memory = Memory::new(1);
        let mut picker = MovePicker::empty();
        picker.init(None, &[], pos.is_check());
        let baseline: MoveList =
            std::iter::from_fn(|| picker.next(pos, (&memory.history, game.turn()), None)).collect();
        picker.clear();
        picker.init(None, &[], pos.is_check());
        (picker, baseline)
    }

    #[test]
    fn helper_root_keeps_table_move_first_and_rotates_rest() {
        let mut game = state("4k3/8/8/8/8/8/8/R3K3 w - - 0 1");
        let (mut picker, baseline) = base_picker(&game);
        assert!(baseline.len() > 4);
        let table_move = baseline[3];

        let mut expected = baseline.clone();
        move_to_front(&mut expected, Some(table_move));
        let shift = 2 % (expected.len() - 1);
        expected[1..].rotate_left(shift);

        let result = collect_listed(&mut game, &mut picker, 2, true, Some(table_move));
        assert_eq!(result[0], table_move);
        assert_eq!(result, expected);
    }

    #[test]
    fn helper_root_without_table_move_keeps_first_and_rotates_rest() {
        let mut game = state("4k3/8/8/8/8/8/8/R3K3 w - - 0 1");
        let (mut picker, baseline) = base_picker(&game);
        assert!(baseline.len() > 4);

        let mut expected = baseline.clone();
        let shift = 1 % (expected.len() - 1);
        expected[1..].rotate_left(shift);

        let result = collect_listed(&mut game, &mut picker, 1, true, None);
        assert_eq!(result[0], baseline[0]);
        assert_eq!(result, expected);
    }

    #[test]
    fn helper_root_handles_two_or_fewer_moves_without_panic() {
        // Two legal moves: a2 and b1.
        let mut two_moves = state("8/8/8/8/8/2k5/8/K7 w - - 0 1");
        let (mut picker, baseline) = base_picker(&two_moves);
        assert_eq!(baseline.len(), 2);
        let second = baseline[1];
        let result = collect_listed(&mut two_moves, &mut picker, 3, true, Some(second));
        assert_eq!(result.as_slice(), &[second, baseline[0]]);

        let (mut picker, _) = base_picker(&two_moves);
        let result = collect_listed(&mut two_moves, &mut picker, 3, true, None);
        assert_eq!(result, baseline);

        // One legal move: b1.
        let mut one_move = state("8/8/8/8/8/1k6/8/K7 w - - 0 1");
        let (mut picker, baseline) = base_picker(&one_move);
        assert_eq!(baseline.len(), 1);
        let result = collect_listed(&mut one_move, &mut picker, 5, true, None);
        assert_eq!(result, baseline);

        // Zero legal moves (stalemate position).
        let mut zero_moves = state("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1");
        assert!(legal_moves(zero_moves.pos()).is_empty());
        let mut empty_picker = MovePicker::empty();
        empty_picker.init(None, &[], false);
        let result = collect_listed(&mut zero_moves, &mut empty_picker, 5, true, None);
        assert!(result.is_empty());
    }
}
