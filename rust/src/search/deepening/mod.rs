//! Iterative deepening: helper threads and the clock policy.

mod clock_policy;
mod iteration;
mod lazy_smp;
mod voting;

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::Mutex;

use shakmaty::Move;

use super::control::Control;
use super::memory::Memory;
use super::options::*;
use super::stats::*;
use crate::board::GameState;
use crate::eval::Net;
use iteration::deepen;
use lazy_smp::{helper, Helper, Report};
use voting::vote;

/// Iterative deepening over [`alpha_beta`]: depth 1, 2, ... `max_depth`, returning the move of the
/// deepest **completed** iteration.
///
/// After each completed iteration the loop stops if the elapsed time passes the soft limit of
/// `control` scaled by [`soft_scale`]: more time when the best move has just changed or shares the nodes
/// with others, less when it holds and takes most of them. The soft limit is ignored until
/// `min_depth` iterations are complete; the hard limit cuts the tree at any time. An iteration cut by the hard limit is discarded unless it is the very first.
///
/// With `memory.threads > 1` the other threads search the same position and share the table (Lazy
/// SMP); the move is always the one of the main thread. `control.stop` is that of the main thread
/// and is not used by the helpers' copies.
pub fn iterative_deepening(
    state: &mut GameState,
    net: &Net,
    memory: &mut Memory,
    options: &Options,
    max_depth: usize,
    control: &Control,
) -> (Option<Move>, Stats) {
    memory.table.new_search();
    if memory.threads <= 1 {
        let (best, stats, _) = deepen(state, net, memory, options, max_depth, control, None);
        return (best, stats);
    }
    // Helpers only fill the shared table; the main thread alone decides the move, so the result
    // does not depend on how the threads interleave. They stop when the main thread is done.
    let stop = AtomicBool::new(false);
    let helper_nodes = AtomicU64::new(0);
    let main_depth = AtomicUsize::new(0);
    let reports: Vec<Report> = (1..memory.threads).map(|_| Mutex::new(None)).collect();
    let (best, mut stats, value) = std::thread::scope(|scope| {
        for (index, report) in reports.iter().enumerate() {
            let (mut copy, mut own_memory) = (state.clone(), memory.for_helper());
            let helper_control = Control {
                stop: Some(&stop),
                ..*control
            };
            let role = Helper {
                number: index + 1,
                main_depth: &main_depth,
                report,
            };
            let nodes = &helper_nodes;
            scope.spawn(move || {
                let visited = helper(
                    &mut copy,
                    net,
                    &mut own_memory,
                    options,
                    max_depth,
                    &helper_control,
                    &role,
                );
                nodes.fetch_add(visited, Relaxed);
            });
        }
        let result = deepen(
            state,
            net,
            memory,
            options,
            max_depth,
            control,
            Some(&main_depth),
        );
        stop.store(true, Relaxed);
        result
    });
    stats.nodes_visited += helper_nodes.load(Relaxed);
    let best = match value {
        Some(value) => vote((stats.completed_depth, value, best), &reports),
        None => best,
    };
    (best, stats)
}
