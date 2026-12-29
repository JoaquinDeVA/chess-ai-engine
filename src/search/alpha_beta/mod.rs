//! Alpha-beta search of a position to a fixed depth.
//!
//! The search is a negamax: every value and window is that of the side to move at the node, so a
//! parent searches a child inside `(-beta, -alpha)` and negates what it returns.
//!
//! `Search` holds the state of one search, with the position and its evaluation in `position.rs`;
//! the stages of a node live in one file each: `node.rs` (the order of the stages),
//! `table_access.rs`, `move_list.rs`, `pruning.rs` and `reductions.rs` (the
//! techniques), `move_loop.rs` and `child_search.rs` (the moves of the node), and `quiescence.rs`
//! (the horizon).

mod child_search;
mod move_list;
mod move_loop;
mod node;
mod position;
mod principal_variation;
mod pruning;
mod quiescence;
mod reductions;
mod table_access;

use arrayvec::ArrayVec;
use std::sync::atomic::Ordering::Relaxed;

use super::control::Control;
use super::memory::Memory;
use super::options::Options;
#[cfg(test)]
use super::scores::INFINITE;
use super::scores::MATE;
use crate::board::{Color, GameState, Move, MoveList, Outcome, Position, MAX_MOVES};
use crate::eval::{Net, NetState, EVAL_LIMIT};
use move_list::NodeMoves;
use position::EvaluatedPosition;
use principal_variation::PrincipalVariation;

/// Width of the null window used by principal variation search: one unit of the score.
const NULL_WINDOW_WIDTH: i32 = 1;

/// The clock is read once every this many nodes: reading it costs about as much as a node.
const CLOCK_EVERY_NODES: u64 = 2048;

/// The bounds of a node for the side to move: a value at or below `alpha` fails low (the side has
/// better elsewhere), one at or above `beta` fails high (the opponent will not allow it).
#[derive(Clone, Copy)]
struct Window {
    alpha: i32,
    beta: i32,
}

impl Window {
    /// The window of the child, for the side that moves there.
    fn child(self) -> Window {
        Window {
            alpha: -self.beta,
            beta: -self.alpha,
        }
    }

    /// The null window just above `alpha`: it only asks whether a move improves on it.
    fn null(self) -> Window {
        Window {
            alpha: self.alpha,
            beta: self.alpha + NULL_WINDOW_WIDTH,
        }
    }

    fn is_null(self) -> bool {
        self.beta - self.alpha <= NULL_WINDOW_WIDTH
    }

    /// Whether both bounds are evaluations: a bound in the range of the mates is not one a static
    /// value can judge.
    fn is_eval(self) -> bool {
        self.alpha > -EVAL_LIMIT && self.beta < EVAL_LIMIT
    }

    /// Raise `alpha` to `value` (if it is higher) and tell whether the node now fails high.
    fn raise(&mut self, value: i32) -> bool {
        self.alpha = self.alpha.max(value);
        self.alpha >= self.beta
    }
}

/// A value and the best move found for it (`None` when the node has none to give).
type NodeResult = (i32, Option<Move>);

/// What the stages of one node need to know about how it was reached and who moves.
#[derive(Clone, Copy)]
struct NodeContext {
    ply: i32,
    /// Whether the side to move at the node is in check.
    in_check: bool,
    mover: Color,
    /// Piece-and-target of the move that led here (`None` at the root, after a pass and in the
    /// quiescence search).
    previous_piece_to: Option<usize>,
    /// Whether the node may try the null move (not twice in a row).
    allow_null: bool,
    /// The move the transposition table remembers for the node, once it has been asked.
    table_move: Option<Move>,
    /// The static value of the node, evaluated at most once for all the techniques that ask for it.
    static_value: Option<i32>,
}

impl NodeContext {
    /// The context of the node at `position`, with no previous move.
    fn new(position: &EvaluatedPosition, ply: i32, in_check: bool) -> NodeContext {
        NodeContext {
            ply,
            in_check,
            mover: position.turn(),
            previous_piece_to: None,
            allow_null: true,
            table_move: None,
            static_value: None,
        }
    }

    /// The context of the child just played in `position` with the move `piece_to`.
    fn child(&self, position: &EvaluatedPosition, piece_to: usize) -> NodeContext {
        let in_check = position.pos().is_check();
        NodeContext {
            previous_piece_to: Some(piece_to),
            ..NodeContext::new(position, self.ply + 1, in_check)
        }
    }

    /// The context of the child reached by passing the turn.
    fn after_null(&self, position: &EvaluatedPosition) -> NodeContext {
        NodeContext {
            allow_null: false,
            // The side that passed was not in check, so nothing attacks the other king either.
            ..NodeContext::new(position, self.ply + 1, false)
        }
    }
}

/// What a search has spent, and when it must stop: the stop flag, the node limit and the hard
/// time limit.
struct Budget<'a> {
    control: &'a Control<'a>,
    nodes: u64,
    /// Whether the search was cut.
    truncated: bool,
    /// Node count from which the clock is read again (it is read every `CLOCK_EVERY_NODES`).
    next_clock_check: u64,
}

impl Budget<'_> {
    /// Whether the search is out of budget (and stays so: a cut search is flagged `truncated`).
    ///
    /// All three limits are looked at on every call, so the clock schedule does not depend on
    /// which of them cuts.
    fn out_of_budget(&mut self) -> bool {
        let stopped = self.control.stop.is_some_and(|flag| flag.load(Relaxed));
        let out_of_nodes = self
            .control
            .node_limit
            .is_some_and(|limit| self.nodes >= limit);
        let out_of_time = self.nodes >= self.next_clock_check && {
            self.next_clock_check = self.nodes + CLOCK_EVERY_NODES;
            (self.control.clock)() >= self.control.limits.hard()
        };
        stopped || out_of_nodes || out_of_time || self.truncated
    }
}

struct Search<'a, 'b> {
    /// The position of the node being searched and the evaluation that follows its moves.
    position: EvaluatedPosition<'a, 'b>,
    memory: &'a mut Memory,
    options: &'a Options,
    budget: Budget<'a>,
    /// Side to move at the root of the search (used to orient zero-sum `contempt`).
    root_turn: Color,
    /// How many places a helper thread of Lazy SMP turns the moves of the root (0: the main thread).
    root_rotation: usize,
    /// Deepest ply reached in this search (including quiescence).
    seldepth: usize,
    /// Nodes spent under each root move (`None` for helper threads).
    root_nodes: Option<&'a mut Vec<(Move, u64)>>,
    /// The line each node found best, the one of the root being the answer (`None` for helpers).
    pv: Option<&'a mut PrincipalVariation>,
    /// Reusable off-stack per-ply move and picker buffers (boxed for cheap 8-byte pop/push).
    #[allow(clippy::vec_box)]
    ply_pool: &'a mut Vec<Box<PlyScratch>>,
    /// Reusable off-stack move and score buffers for quiescence nodes.
    #[allow(clippy::vec_box)]
    q_pool: &'a mut Vec<Box<QScratch>>,
}

impl Search<'_, '_> {
    /// Zero-sum value of a draw for the side to move: `-contempt` for the root side,
    /// `+contempt` for the opponent.
    fn draw_value(&self) -> i32 {
        if self.position.turn() == self.root_turn {
            -self.options.contempt
        } else {
            self.options.contempt
        }
    }

    /// Value of a finished game for the side to move: a mate counts the plies to it, so that
    /// quicker wins and slower losses are preferred.
    fn terminal_value(&self, outcome: Outcome, ply: i32) -> i32 {
        match outcome {
            Outcome::Won(color) if color == self.position.turn() => MATE - ply,
            Outcome::Won(_) => ply - MATE,
            Outcome::Drawn => self.draw_value(),
        }
    }

    /// Whether `ply` is the root and the caller listed the moves it may play.
    fn is_restricted_root(&self, ply: i32) -> bool {
        ply == 0 && self.options.root_moves.is_some()
    }

    /// Static value of the position for the side to move.
    fn static_value(&mut self) -> i32 {
        if cfg!(feature = "search-diagnostics") {
            let in_table = self.memory.table.probe(&self.position.key()).is_some();
            self.memory.diagnostics.evaluation(in_table);
        }
        self.position.score()
    }

    /// The static value of the node, evaluated once for all the techniques that ask for it.
    fn cached_static_value(&mut self, context: &mut NodeContext) -> i32 {
        *context
            .static_value
            .get_or_insert_with(|| self.static_value())
    }
}

/// What one alpha-beta search found.
#[derive(Clone, Debug)]
pub struct SearchResult {
    /// Value of the root for the player to move there: an evaluation within `±EVAL_LIMIT`, or a
    /// mate beyond `±MATE_BOUND`.
    pub value: i32,
    /// Best move of the root, `None` if the root itself was cut.
    pub best: Option<Move>,
    pub nodes: u64,
    /// Deepest ply reached in this search (including quiescence).
    pub seldepth: usize,
    /// Whether the clock or the stop flag cut the search.
    pub truncated: bool,
    /// Share of the nodes spent under the best move of the root (0 without one).
    pub best_share: f64,
    /// The line the search expects from the root, starting with `best` (it ends where the table
    /// answered for a node instead of the search).
    pub pv: Vec<Move>,
}

/// Off-stack reusable move and score buffers borrowed by a single quiescence node.
pub(super) struct QScratch {
    pub(in crate::search::alpha_beta) moves: MoveList,
    pub(in crate::search::alpha_beta) scores: ArrayVec<i16, MAX_MOVES>,
}

impl QScratch {
    #[cold]
    #[inline(never)]
    pub(in crate::search::alpha_beta) fn new_boxed() -> Box<QScratch> {
        Box::new(QScratch {
            moves: MoveList::new(),
            scores: ArrayVec::new(),
        })
    }

    #[inline]
    pub(super) fn clear(&mut self) {
        self.moves.clear();
        self.scores.clear();
    }
}

/// Off-stack reusable picker and failed-quiet buffers borrowed by a single active ply.
pub(super) struct PlyScratch {
    pub(in crate::search::alpha_beta) node_moves: NodeMoves,
    pub(in crate::search::alpha_beta) failed: MoveList,
}

impl PlyScratch {
    #[cold]
    #[inline(never)]
    pub(in crate::search::alpha_beta) fn new_boxed() -> Box<PlyScratch> {
        Box::new(PlyScratch {
            node_moves: NodeMoves::empty(),
            failed: MoveList::new(),
        })
    }

    #[inline]
    pub(super) fn clear(&mut self) {
        self.node_moves.clear();
        self.failed.clear();
    }
}

/// Reusable per-thread scratch storage kept across iterative-deepening iterations.
pub(in crate::search) struct SearchScratch<'a> {
    net: NetState<'a>,
    pv: Option<PrincipalVariation>,
    root_nodes: Option<Vec<(Move, u64)>>,
    #[allow(clippy::vec_box)]
    ply_pool: Vec<Box<PlyScratch>>,
    #[allow(clippy::vec_box)]
    q_pool: Vec<Box<QScratch>>,
}

impl<'a> SearchScratch<'a> {
    /// Scratch storage for the main thread (tracks PV and root node shares) or a helper thread.
    pub(in crate::search) fn new(
        net: &'a Net,
        pos: &Position,
        track_pv: bool,
    ) -> SearchScratch<'a> {
        SearchScratch {
            net: NetState::for_search(net, pos),
            pv: track_pv.then(PrincipalVariation::new),
            root_nodes: track_pv.then(Vec::new),
            ply_pool: (0..16).map(|_| PlyScratch::new_boxed()).collect(),
            q_pool: (0..8).map(|_| QScratch::new_boxed()).collect(),
        }
    }
}

/// One alpha-beta search of exactly `max_depth` plies.
///
/// The search is cut when the elapsed time passes the hard limit of `control` or `control.stop` is raised:
/// it is then flagged as truncated and stores nothing in the table from then on.
#[cfg(test)]
pub fn alpha_beta(
    state: &mut GameState,
    net: &Net,
    memory: &mut Memory,
    options: &Options,
    max_depth: i32,
    control: &Control,
) -> SearchResult {
    let mut scratch = SearchScratch::new(net, state.pos(), true);
    rotated_alpha_beta_with_scratch(
        state,
        &mut scratch,
        memory,
        options,
        max_depth,
        control,
        0,
        false,
        (-INFINITE, INFINITE),
    )
}

/// [`alpha_beta`] reusing `scratch` across iterative-deepening iterations.
#[allow(clippy::too_many_arguments)]
pub(in crate::search) fn rotated_alpha_beta_with_scratch(
    state: &mut GameState,
    scratch: &mut SearchScratch<'_>,
    memory: &mut Memory,
    options: &Options,
    max_depth: i32,
    control: &Control,
    rotation: usize,
    reset_net: bool,
    window: (i32, i32),
) -> SearchResult {
    let root: Position = state.pos().clone();
    if reset_net {
        scratch.net.reset(&root);
    }
    if let Some(pv) = scratch.pv.as_mut() {
        pv.reset();
    }
    if let Some(root_nodes) = scratch.root_nodes.as_mut() {
        root_nodes.clear();
    }
    let ((value, best), nodes, seldepth, truncated) = {
        let mut search = Search {
            position: EvaluatedPosition::from_net_state(state, &mut scratch.net),
            memory,
            options,
            budget: Budget {
                control,
                nodes: 0,
                truncated: false,
                next_clock_check: 0,
            },
            root_turn: root.turn(),
            root_rotation: rotation,
            seldepth: 0,
            root_nodes: scratch.root_nodes.as_mut(),
            pv: scratch.pv.as_mut(),
            ply_pool: &mut scratch.ply_pool,
            q_pool: &mut scratch.q_pool,
        };
        let context = NodeContext::new(&search.position, 0, root.is_check());
        let outcome = search.node(
            Window {
                alpha: window.0,
                beta: window.1,
            },
            max_depth,
            context,
        );
        (
            outcome,
            search.budget.nodes,
            search.seldepth,
            search.budget.truncated,
        )
    };

    let best_share = match scratch.root_nodes.as_deref() {
        Some(root_nodes) => {
            let best_nodes: u64 = root_nodes
                .iter()
                .filter(|&&(m, _)| Some(m) == best)
                .map(|&(_, n)| n)
                .sum();
            best_nodes as f64 / nodes.max(1) as f64
        }
        None => 0.0,
    };
    let pv = match scratch.pv.as_ref() {
        Some(pv_table) => {
            let mut line = pv_table.root_line().to_vec();
            if line.is_empty() {
                line.extend(best);
            }
            playable_line(&root, &line)
        }
        None => Vec::new(),
    };
    let best = best.filter(|&m| root.is_legal(m));
    SearchResult {
        value,
        best,
        nodes,
        seldepth,
        truncated,
        best_share,
        pv,
    }
}

/// The moves of `line` played from `root`, up to the first that is not legal there.
fn playable_line(root: &Position, line: &[Move]) -> Vec<Move> {
    let mut position = root.clone();
    let mut moves = Vec::with_capacity(line.len());
    for &m in line {
        if !position.is_legal(m) {
            break;
        }
        position.make_move(m);
        moves.push(m);
    }
    moves
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::tests::helpers::{limits, material, no_time, state};

    #[test]
    fn draw_value_is_zero_sum_from_root_perspective() {
        let net = material();
        let mut game = state("4k3/8/8/8/8/8/8/4K3 w - - 0 1");
        let time = limits(f64::INFINITY);
        let control = Control::new(&time, &no_time);

        for contempt in [0, 25, -15] {
            for max_depth in [0, 1] {
                let mut memory = Memory::new(1);
                let options = Options::default().with_contempt(contempt);
                let result = alpha_beta(&mut game, net, &mut memory, &options, max_depth, &control);
                assert_eq!(
                    result.value, -contempt,
                    "contempt={contempt}, max_depth={max_depth}"
                );
            }
        }

        let mut game_black = state("4k3/8/8/8/8/8/8/4K3 b - - 0 1");
        let mut net_state = NetState::new(net, game_black.pos());
        let mut memory = Memory::new(1);
        let options = Options::default().with_contempt(25);
        let mut ply_pool = Vec::new();
        let mut q_pool = Vec::new();
        let search = Search {
            position: EvaluatedPosition::from_net_state(&mut game_black, &mut net_state),
            memory: &mut memory,
            options: &options,
            budget: Budget {
                control: &control,
                nodes: 0,
                truncated: false,
                next_clock_check: 0,
            },
            root_turn: Color::White,
            root_rotation: 0,
            seldepth: 0,
            root_nodes: None,
            pv: None,
            ply_pool: &mut ply_pool,
            q_pool: &mut q_pool,
        };
        assert_eq!(search.draw_value(), 25);
    }
}
