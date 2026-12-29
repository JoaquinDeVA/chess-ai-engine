//! The moves of a node in the order they are tried.

use arrayvec::ArrayVec;

use super::{NodeContext, Search};
use crate::board::{move_id, quiet_moves, MoveId, MoveList};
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
    /// root keeps only the moves it is allowed; helper threads keep the first move and rotate the
    /// remaining root moves.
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
            self.position.pos(),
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
                .filter(|&&m| allowed.contains(&move_id(m)))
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

    /// Complete the moves of a node that listed its captures alone, reusing `quiets`.
    #[inline(never)]
    pub(super) fn add_quiet_moves(
        &self,
        context: &NodeContext,
        node_moves: &mut NodeMoves,
        quiets: &mut MoveList,
    ) {
        quiets.clear();
        quiet_moves(self.position.pos(), quiets);
        node_moves.picker.add_quiets(
            self.position.pos(),
            quiets,
            &node_moves.killers,
            (&self.memory.history, context.mover),
            context
                .previous_piece_to
                .map(|previous| (&self.memory.continuation_history, previous)),
        );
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
        table_move: Option<MoveId>,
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
        search.apply_listed_root(picker, false, helper_root, table_move);
        let pos = search.position.pos();
        std::iter::from_fn(|| picker.next(pos)).collect()
    }

    fn base_picker(game: &GameState) -> (MovePicker, MoveList) {
        let pos = game.pos();
        let moves = legal_moves(pos);
        let memory = Memory::new(1);
        let mut picker = MovePicker::empty();
        picker.fill(pos, &moves, &[], None, (&memory.history, game.turn()), None);
        let baseline: MoveList = std::iter::from_fn(|| picker.next(pos)).collect();
        picker.clear();
        picker.fill(pos, &moves, &[], None, (&memory.history, game.turn()), None);
        (picker, baseline)
    }

    #[test]
    fn helper_root_keeps_table_move_first_and_rotates_rest() {
        let mut game = state("4k3/8/8/8/8/8/8/R3K3 w - - 0 1");
        let (mut picker, baseline) = base_picker(&game);
        assert!(baseline.len() > 4);
        let table_move = baseline[3];

        let mut expected = baseline.clone();
        move_to_front(&mut expected, Some(move_id(table_move)));
        let shift = 2 % (expected.len() - 1);
        expected[1..].rotate_left(shift);

        let result = collect_listed(&mut game, &mut picker, 2, true, Some(move_id(table_move)));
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
        let result = collect_listed(&mut two_moves, &mut picker, 3, true, Some(move_id(second)));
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

        // Zero moves in picker.
        let mut empty_picker = MovePicker::empty();
        let result = collect_listed(&mut one_move, &mut empty_picker, 5, true, None);
        assert!(result.is_empty());
    }
}
