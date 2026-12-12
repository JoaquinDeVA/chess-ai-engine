//! Alpha-beta search of a position to a fixed depth.
//!
//! The search is a negamax: every value and window is that of the side to move at the node, so a
//! parent searches a child inside `(-beta, -alpha)` and negates what it returns.
//!
//! `Search` holds the state of one search, with the position and its evaluation in `position.rs`;
//! the stages of a node live in one file each: `node.rs` (the order of the stages),
//! `table_access.rs`, `tablebase_probe.rs`, `move_list.rs`, `pruning.rs` and `reductions.rs` (the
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
mod tablebase_probe;

use std::sync::atomic::Ordering::Relaxed;

use shakmaty::{Chess, Color, Move, Position};

use super::control::Control;
use super::memory::Memory;
use super::options::Options;
use super::scores::{INFINITE, MATE};
use crate::board::{legal_moves, move_id, GameState, MoveId, Outcome};
use crate::eval::{Net, EVAL_LIMIT};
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
    const FULL: Window = Window {
        alpha: -INFINITE,
        beta: INFINITE,
    };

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
type NodeResult = (i32, Option<MoveId>);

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
    table_move: Option<MoveId>,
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

struct Search<'a> {
    /// The position of the node being searched and the evaluation that follows its moves.
    position: EvaluatedPosition<'a>,
    memory: &'a mut Memory,
    options: &'a Options,
    budget: Budget<'a>,
    /// How many places a helper thread of Lazy SMP turns the moves of the root (0: the main thread).
    root_rotation: usize,
    /// Nodes the endgame tables answered.
    tablebase_hits: u64,
    /// Deepest ply reached in this search (including quiescence).
    seldepth: usize,
    /// Nodes spent under each root move, by move id (the clock reads how settled the best one is).
    root_nodes: Vec<(MoveId, u64)>,
    /// The line each node found best, the one of the root being the answer.
    pv: PrincipalVariation,
}

impl Search<'_> {
    /// Value of a finished game for the side to move: a mate counts the plies to it, so that
    /// quicker wins and slower losses are preferred.
    fn terminal_value(&self, outcome: Outcome, ply: i32) -> i32 {
        match outcome {
            Outcome::Won(color) if color == self.position.turn() => MATE - ply,
            Outcome::Won(_) => ply - MATE,
            Outcome::Drawn => 0,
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
    /// Nodes of the search that the endgame tables answered.
    pub tablebase_hits: u64,
    /// Whether the clock or the stop flag cut the search.
    pub truncated: bool,
    /// Share of the nodes spent under the best move of the root (0 without one).
    pub best_share: f64,
    /// The line the search expects from the root, starting with `best` (it ends where the table
    /// answered for a node instead of the search).
    pub pv: Vec<Move>,
}

/// One alpha-beta search of exactly `max_depth` plies.
///
/// The search is cut when the elapsed time passes the hard limit of `control` or `control.stop` is raised:
/// it is then flagged as truncated and stores nothing in the table from then on.
pub fn alpha_beta(
    state: &mut GameState,
    net: &Net,
    memory: &mut Memory,
    options: &Options,
    max_depth: i32,
    control: &Control,
) -> SearchResult {
    rotated_alpha_beta(state, net, memory, options, max_depth, control, 0)
}

/// [`alpha_beta`] for a helper thread of Lazy SMP, which turns the moves of the root `rotation`
/// places so the helpers do not all search the same subtree.
pub(in crate::search) fn rotated_alpha_beta(
    state: &mut GameState,
    net: &Net,
    memory: &mut Memory,
    options: &Options,
    max_depth: i32,
    control: &Control,
    rotation: usize,
) -> SearchResult {
    let root: Chess = state.pos().clone();
    let mut search = Search {
        position: EvaluatedPosition::new(state, net),
        memory,
        options,
        budget: Budget {
            control,
            nodes: 0,
            truncated: false,
            next_clock_check: 0,
        },
        root_rotation: rotation,
        tablebase_hits: 0,
        seldepth: 0,
        root_nodes: Vec::new(),
        pv: PrincipalVariation::new(),
    };
    let context = NodeContext::new(&search.position, 0, root.is_check());
    let (value, best) = search.node(Window::FULL, max_depth, context);
    let best_nodes: u64 = search
        .root_nodes
        .iter()
        .filter(|&&(id, _)| Some(id) == best)
        .map(|&(_, nodes)| nodes)
        .sum();
    let best_share = best_nodes as f64 / search.budget.nodes.max(1) as f64;
    let mut line = search.pv.root_line().to_vec();
    if line.is_empty() {
        line.extend(best);
    }
    let pv = playable_line(&root, &line);
    let best = best.and_then(|id| legal_moves(&root).into_iter().find(|m| move_id(m) == id));
    SearchResult {
        value,
        best,
        nodes: search.budget.nodes,
        seldepth: search.seldepth,
        tablebase_hits: search.tablebase_hits,
        truncated: search.budget.truncated,
        best_share,
        pv,
    }
}

/// The moves of `line` played from `root`, up to the first that is not legal there.
fn playable_line(root: &Chess, line: &[MoveId]) -> Vec<Move> {
    let mut position = root.clone();
    let mut moves = Vec::with_capacity(line.len());
    for &id in line {
        let Some(m) = legal_moves(&position)
            .into_iter()
            .find(|m| move_id(m) == id)
        else {
            break;
        };
        position.play_unchecked(m);
        moves.push(m);
    }
    moves
}
