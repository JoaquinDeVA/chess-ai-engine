//! Iterative deepening: helper threads and the clock policy.

mod clock_policy;
mod iteration;
mod lazy_smp;
mod voting;

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};

use shakmaty::Move;

use super::control::Control;
use super::memory::Memory;
use super::options::*;
use super::stats::*;
use crate::board::GameState;
use crate::eval::Net;
use iteration::deepen;
use lazy_smp::{helper, Helper};
use voting::vote;

/// Iterative deepening over [`alpha_beta`]: depth 1, 2, ... `control.max_depth`, returning the move of the
/// deepest **completed** iteration.
///
/// After each completed iteration the loop stops if the elapsed time passes the soft limit of
/// `control` scaled by [`soft_scale`]: more time when the best move has just changed or shares the
/// nodes with others, less when it holds and takes most of them. The soft limit is ignored until
/// the first iteration is complete; the hard limit cuts the tree at any time. An
/// iteration cut by the hard limit is discarded unless it is the very first.
///
/// With `control.threads > 1` the other threads search the same position and share the table (Lazy
/// SMP); the main thread's move is the candidate and the helpers vote on it (see [`vote`]).
/// `control.stop` is that of the main thread and is not used by the helpers' copies.
pub fn iterative_deepening(
    state: &mut GameState,
    net: &Net,
    memory: &mut Memory,
    options: &Options,
    control: &Control,
) -> (Option<Move>, Stats) {
    memory.table.new_search();
    if control.threads <= 1 {
        return deepen(state, net, memory, options, control, None, None);
    }
    // Helpers fill the shared table and vote on the main thread's move at the end, so the result
    // can depend on how the threads interleave. They stop when the main thread is done, also if it
    // panics; a helper that panics only loses its vote and its nodes.
    let stop = AtomicBool::new(false);
    let main_depth = AtomicUsize::new(0);
    // Running count of the helpers' nodes, only for the progress reports.
    let helper_nodes = AtomicU64::new(0);
    let (best, mut stats, helped) = std::thread::scope(|scope| {
        let helpers: Vec<_> = (1..control.threads)
            .map(|number| {
                let (mut copy, mut own_memory) = (state.clone(), memory.for_helper());
                let helper_control = Control {
                    stop: Some(&stop),
                    report: None,
                    ..*control
                };
                let role = Helper {
                    number,
                    main_depth: &main_depth,
                    helper_nodes: Some(&helper_nodes),
                };
                scope.spawn(move || {
                    helper(
                        &mut copy,
                        net,
                        &mut own_memory,
                        options,
                        &helper_control,
                        &role,
                    )
                })
            })
            .collect();
        let raise_stop = StopOnDrop(&stop);
        let (best, stats) = deepen(
            state,
            net,
            memory,
            options,
            control,
            Some(&main_depth),
            Some(&helper_nodes),
        );
        drop(raise_stop);
        let helped: Vec<_> = helpers
            .into_iter()
            .filter_map(|thread| thread.join().ok())
            .collect();
        (best, stats, helped)
    });
    stats.nodes_visited += helped.iter().map(|(nodes, _)| nodes).sum::<u64>();
    let reports: Vec<_> = helped
        .into_iter()
        .filter_map(|(_, report)| report)
        .collect();
    let elected = stats
        .value
        .and_then(|value| vote((stats.completed_depth, value, best), &reports));
    match elected {
        Some((voted, depth, value)) if Some(voted) != best => {
            stats.outvoted = true;
            stats.completed_depth = depth;
            stats.value = Some(value);
            (Some(voted), stats)
        }
        _ => (best, stats),
    }
}

/// Raises the flag of the helpers when it goes out of scope, which also happens if the main thread
/// unwinds: without it the helpers would search on, and the scope would wait for them.
struct StopOnDrop<'a>(&'a AtomicBool);

impl Drop for StopOnDrop<'_> {
    fn drop(&mut self) {
        self.0.store(true, Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_flag_of_the_helpers_is_raised_even_if_the_main_thread_panics() {
        let stop = AtomicBool::new(false);
        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _raise = StopOnDrop(&stop);
            panic!("the main thread fails");
        }));
        assert!(unwound.is_err() && stop.load(Relaxed));
    }
}
