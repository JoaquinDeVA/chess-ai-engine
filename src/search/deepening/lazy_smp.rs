//! Lazy SMP: the helper threads that fill the shared table and vote on the main thread's move.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

use shakmaty::Move;

use crate::board::GameState;
use crate::eval::Net;
use crate::search::alpha_beta::{rotated_alpha_beta_with_scratch, SearchScratch};
use crate::search::control::Control;
use crate::search::memory::Memory;
use crate::search::options::*;
use crate::search::scores::INFINITE;

/// How many consecutive depths a helper skips and searches in turn, and where its pattern starts
/// (the twenty rows of Stockfish's tables), so that the helpers do not all search the same
/// depths.
const SKIP_SIZE: [usize; 20] = [1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4];
const SKIP_PHASE: [usize; 20] = [0, 1, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5];

/// A finished iteration of a thread: depth, value and best move of the root.
pub(super) type Report = (usize, i32, Move);

/// What sets a helper thread apart from the main one.
pub(super) struct Helper<'a> {
    /// Its number, from 1: how many places it turns the moves of the root, and its skip pattern.
    pub(super) number: usize,
    /// The depth the main thread is searching.
    pub(super) main_depth: &'a AtomicUsize,
    /// Where the helpers add their nodes as each iteration ends, for the progress reports.
    pub(super) helper_nodes: Option<&'a AtomicU64>,
}

/// The work of a helper thread: its own iterative deepening on its own copy of the position,
/// sharing the transposition table while keeping its own persistent `history`,
/// `continuation_history`, and `killers` across moves of a game. It never searches shallower than the main thread is, skips
/// some depths by its number, which also turns the moves of the root, and stops when the flag of
/// `control` is raised. Returns the nodes it visited and its last finished iteration, for the vote.
pub(super) fn helper(
    state: &mut GameState,
    net: &Net,
    memory: &mut Memory,
    options: &Options,
    control: &Control,
    role: &Helper,
) -> (u64, Option<Report>) {
    let index = role.number - 1;
    let (size, phase) = (
        SKIP_SIZE[index % SKIP_SIZE.len()],
        SKIP_PHASE[index % SKIP_PHASE.len()],
    );
    let (mut nodes, mut depth, mut last) = (0, 1, None);
    let mut scratch = SearchScratch::new(net, state.pos(), false);
    let mut first = true;
    while !control.stop.is_some_and(|flag| flag.load(Relaxed)) {
        depth = depth.max(role.main_depth.load(Relaxed));
        if depth > control.max_depth {
            break;
        }
        if (depth + phase) / size % 2 == 1 {
            depth += 1;
            continue;
        }
        let result = rotated_alpha_beta_with_scratch(
            state,
            &mut scratch,
            memory,
            options,
            depth as i32,
            control,
            role.number,
            !first,
            (-INFINITE, INFINITE),
        );
        first = false;
        nodes += result.nodes;
        if let Some(shared) = role.helper_nodes {
            shared.fetch_add(result.nodes, Relaxed);
        }
        if result.truncated {
            break;
        }
        if let Some(best) = result.best {
            last = Some((depth, result.value, best));
        }
        depth += 1;
    }
    (nodes, last)
}
