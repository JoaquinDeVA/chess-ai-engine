//! Alpha-beta search of a position to a fixed depth.
//!
//! The search is a negamax: every value and window is that of the side to move at the node, so a
//! parent searches a child inside `(-beta, -alpha)` and negates what it returns.
//!
//! `Search` holds the state of one search; the stages of a node live in one file each:
//! `node.rs` (the order of the stages), `table_access.rs`, `budget.rs`, `move_list.rs`,
//! `pruning.rs` and `reductions.rs` (the techniques), `move_loop.rs` and `child_search.rs`
//! (the moves of the node), and `quiescence.rs` (the horizon).

mod budget;
mod child_search;
mod move_list;
mod move_loop;
mod node;
mod principal_variation;
mod pruning;
mod quiescence;
mod reductions;
mod table_access;

use shakmaty::{Chess, Color, Move, Position};

use super::control::Control;
use super::memory::Memory;
use super::options::Options;
use super::scores::{INFINITE, MATE};
use crate::board::{legal_moves, move_id, GameState, MoveId, Outcome};
use crate::eval::{Net, NetState, EVAL_LIMIT};
use principal_variation::PrincipalVariation;

/// Width of the null window used by principal variation search: one unit of the score.
const NULL_WINDOW_WIDTH: i32 = 1;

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

/// How a node was reached, as its parent knows it.
#[derive(Clone, Copy)]
struct Arrival {
    /// Whether the side to move at the node is in check.
    in_check: bool,
    /// Whether the node may try the null move (not twice in a row).
    allow_null: bool,
    /// Piece-and-target of the move that led here (`None` at the root and after a pass).
    previous: Option<usize>,
}

impl Arrival {
    const NULL_MOVE: Arrival = Arrival {
        // The side that passed was not in check, so nothing attacks the other king either.
        in_check: false,
        allow_null: false,
        previous: None,
    };
}

/// What the stages of one node need to know about who moves and what was just played.
struct NodeContext {
    ply: i32,
    in_check: bool,
    mover: Color,
    /// Piece-and-target of the move that led here (`None` at the root and after a pass).
    previous_piece_to: Option<usize>,
    /// Whether the node may try the null move.
    allow_null: bool,
    /// The static value of the node, evaluated at most once for all the techniques that ask for it.
    static_value: Option<i32>,
}

struct Search<'a> {
    state: &'a mut GameState,
    memory: &'a mut Memory,
    options: &'a Options,
    control: &'a Control<'a>,
    /// How many places a helper thread of Lazy SMP turns the moves of the root (0: the main thread).
    root_rotation: usize,
    nodes: u64,
    /// Nodes the endgame tables answered.
    tablebase_hits: u64,
    truncated: bool,
    /// Node count from which the clock is read again (it is read every `CLOCK_EVERY_NODES`).
    next_clock_check: u64,
    /// Evaluation that follows the moves of the search.
    net_state: NetState<'a>,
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
            Outcome::Won(color) if color == self.state.turn() => MATE - ply,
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
            let in_table = self.memory.table.probe(&self.state.key()).is_some();
            self.memory.diagnostics.evaluation(in_table);
        }
        self.net_state.score(self.state.pos())
    }

    /// The static value of the node, evaluated once for all the techniques that ask for it.
    fn cached_static_value(&mut self, context: &mut NodeContext) -> i32 {
        *context
            .static_value
            .get_or_insert_with(|| self.static_value())
    }

    /// Play `m` in the game state and in the incremental evaluation. The order matters: the child
    /// key and the accumulator update read the position before the move, so both go before
    /// `state.apply_keyed`.
    fn apply(&mut self, m: Move) {
        let child_key = crate::board::zobrist_after(self.state.pos(), self.state.key(), &m);
        self.memory.table.prefetch(&child_key);
        self.net_state.apply(self.state.pos(), &m);
        self.state.apply_keyed(m, child_key);
    }

    /// Pass the turn in the game state and in the incremental evaluation.
    fn apply_null(&mut self) {
        self.net_state.apply_null();
        self.state.apply_null();
    }

    /// Take back the last move played with [`Search::apply`] or [`Search::apply_null`].
    fn undo(&mut self) {
        self.state.undo();
        self.net_state.undo();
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
    let root = state.pos().clone();
    let mut search = Search {
        state,
        memory,
        options,
        control,
        root_rotation: rotation,
        nodes: 0,
        tablebase_hits: 0,
        truncated: false,
        next_clock_check: 0,
        net_state: NetState::new(net, &root),
        root_nodes: Vec::new(),
        pv: PrincipalVariation::new(),
    };
    let arrival = Arrival {
        in_check: root.is_check(),
        allow_null: true,
        previous: None,
    };
    let (value, best) = search.node(Window::FULL, max_depth, 0, arrival);
    let best_nodes: u64 = search
        .root_nodes
        .iter()
        .filter(|&&(id, _)| Some(id) == best)
        .map(|&(_, nodes)| nodes)
        .sum();
    let best_share = best_nodes as f64 / search.nodes.max(1) as f64;
    let mut line = search.pv.root_line().to_vec();
    if line.is_empty() {
        line.extend(best);
    }
    let pv = playable_line(&root, &line);
    let best = best.and_then(|id| legal_moves(&root).into_iter().find(|m| move_id(m) == id));
    SearchResult {
        value,
        best,
        nodes: search.nodes,
        tablebase_hits: search.tablebase_hits,
        truncated: search.truncated,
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
