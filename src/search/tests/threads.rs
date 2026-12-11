//! Lazy SMP: several threads search one position.

use crate::board::uci_string;
use crate::search::*;

use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::time::{Duration, Instant};

use super::helpers::*;

#[test]
fn several_threads_return_a_legal_move_and_visit_nodes() {
    let positions = [
        START,
        "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
        "r3k2r/pp3ppp/2n1bn2/q1pp4/3P4/2N1PN2/PP2BPPP/R2QK2R w KQkq - 0 1",
        "8/2k5/8/3Pp3/8/8/8/4K3 w - e6 0 1",
    ];
    for fen in positions {
        let options = Options::default();
        let mut memory = Memory::new(1);
        let mut game = state(fen);
        let (best, stats) = iterative_deepening(
            &mut game,
            &material(),
            &mut memory,
            &options,
            &Control {
                max_depth: 4,
                threads: 4,
                ..Control::new(&limits(1e9), &no_time)
            },
        );
        let legal = crate::board::legal_moves(game.pos());
        assert!(
            legal
                .iter()
                .any(|m| Some(uci_string(m)) == best.as_ref().map(uci_string)),
            "{fen}"
        );
        assert!(stats.nodes_visited > 0);
    }
}

#[test]
fn the_helpers_respect_the_moves_allowed_at_the_root() {
    let allowed = ids(HANGING_QUEEN, &["e1f1"]);
    for _ in 0..10 {
        let options = Options {
            root_moves: Some(allowed.clone()),
            ..Options::default()
        };
        let (best, _) = iterative_deepening(
            &mut state(HANGING_QUEEN),
            &material(),
            &mut Memory::new(1),
            &options,
            &Control {
                max_depth: 6,
                threads: 4,
                ..Control::new(&limits(1e9), &no_time)
            },
        );
        assert_eq!(best.as_ref().map(uci_string).as_deref(), Some("e1f1"));
    }
}

#[test]
fn a_stop_from_another_thread_ends_every_thread() {
    let stop = AtomicBool::new(false);
    let started = Instant::now();
    let (best, stats) = std::thread::scope(|scope| {
        scope.spawn(|| {
            std::thread::sleep(Duration::from_millis(300));
            stop.store(true, Relaxed);
        });
        iterative_deepening(
            &mut state(START),
            &material(),
            &mut Memory::new(1),
            &Options::default(),
            &Control {
                stop: Some(&stop),
                threads: 4,
                ..Control::new(&limits(1e9), &no_time)
            },
        )
    });
    assert!(started.elapsed() < Duration::from_secs(5));
    assert!(best.is_some() && stats.nodes_visited > 0);
}
