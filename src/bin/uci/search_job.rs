//! One search running on its own thread: the signals the UCI thread sends it (`stop`, `ponderhit`,
//! the budget) and the `bestmove` it prints when it ends.

use std::io::Write;
use std::panic::AssertUnwindSafe;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::JoinHandle;
use std::time::Instant;

use chess_core::board::{legal_moves, move_id, uci_string, MoveId};
use chess_core::eval::Net;
use chess_core::search::{
    self, Control, Memory, Options, Progress, Stats, StopReason, TimeLimits, MATE, MATE_BOUND,
};

use crate::limits::SearchLimits;
use crate::position::UciPosition;

/// Prints one line (or several) to `stdout` ignoring a closed pipe: a GUI that died must not turn
/// into a panic of the engine, which `println!` would be.
pub(crate) fn emit(text: &str) {
    let _ = writeln!(std::io::stdout().lock(), "{text}");
}

/// What the UCI thread and the search thread share.
struct Signals {
    stop: AtomicBool,
    /// Set by the first `ponderhit` to the seconds pondered until then; a pondering search holds
    /// its `bestmove` until it or `stop`.
    ponder_hit: OnceLock<f64>,
    /// Wakes a finished `go infinite` / `go ponder` thread waiting for `stop` or `ponderhit`.
    release_lock: Mutex<bool>,
    release_cv: Condvar,
    /// Seconds since `origin`; a pondering search has none until its `ponderhit`.
    limits: TimeLimits,
    origin: Instant,
}

impl Signals {
    fn notify_release(&self) {
        let mut released = self
            .release_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *released = true;
        self.release_cv.notify_all();
    }

    fn wait_for_release(&self) {
        let mut released = self
            .release_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while !*released && !self.stop.load(Relaxed) && self.ponder_hit.get().is_none() {
            released = self
                .release_cv
                .wait(released)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }
}

/// Per-search UCI settings passed from `UciEngine` to `RunningSearch`.
pub struct SearchConfig {
    pub threads: usize,
    pub root_moves: Option<Vec<MoveId>>,
    pub show_wdl: bool,
    pub contempt: i32,
}

struct SearchJob {
    position: UciPosition,
    limits: SearchLimits,
    config: SearchConfig,
    signals: Arc<Signals>,
}

struct BestMove {
    best: String,
    ponder: Option<String>,
    stats: Stats,
}

/// A search in progress: the thread and what is needed to steer it from the UCI thread.
pub struct RunningSearch {
    handle: JoinHandle<Memory>,
    signals: Arc<Signals>,
    ponder: bool,
    /// Whether some limit ends the search once it is not pondering.
    bounded: bool,
    /// What the `ponderhit` gives the search: soft and hard limit, in seconds.
    budget: (f64, f64),
}

impl RunningSearch {
    pub fn start(
        memory: Memory,
        net: Arc<Net>,
        position: UciPosition,
        limits: SearchLimits,
        config: SearchConfig,
        origin: Instant,
    ) -> Self {
        let (ponder, bounded) = (limits.ponder, limits.bounded());
        let budget = (limits.time.soft(), limits.time.hard());
        let time = match ponder {
            true => TimeLimits::new(f64::INFINITY, f64::INFINITY),
            false => TimeLimits::new(budget.0, budget.1),
        };
        let signals = Arc::new(Signals {
            stop: AtomicBool::new(false),
            ponder_hit: OnceLock::new(),
            release_lock: Mutex::new(false),
            release_cv: Condvar::new(),
            limits: time,
            origin,
        });
        let job = SearchJob {
            position,
            limits,
            config,
            signals: signals.clone(),
        };
        Self {
            handle: std::thread::spawn(move || search_job(memory, net, job)),
            signals,
            ponder,
            bounded,
            budget,
        }
    }

    pub fn stop(&self) {
        self.signals.stop.store(true, Relaxed);
        self.signals.notify_release();
    }

    /// The pondered move was played: the time budget of the move applies from now, in the same
    /// search.
    pub fn ponder_hit(&self) {
        // Only the first `ponderhit` counts: a repeated one must not extend the budget.
        let thought = self.signals.origin.elapsed().as_secs_f64();
        if self.ponder && self.signals.ponder_hit.set(thought).is_ok() {
            let (soft, hard) = self.budget;
            // Already thought all the move is worth: play the last completed iteration now.
            if self.signals.limits.ponder_hit(thought, soft, hard) {
                self.stop();
            } else {
                self.signals.notify_release();
            }
        }
    }

    /// Stops the search and waits for the thread, which prints its `bestmove`: for the orders
    /// (`go`, `ucinewgame`, `setoption`) that must not wait for a bounded search to end.
    pub fn abandon(self) -> Memory {
        self.stop();
        self.handle.join().expect("search thread panicked")
    }

    /// Waits for the thread and returns the memory of the game. A search that would not end by
    /// itself (no limits, or pondering without its `ponderhit`) is stopped first: whoever waits
    /// here no longer reads the orders that could stop it. A bounded one is waited to its end:
    /// this is for the end of the input, which no order follows.
    pub fn finish(self) -> Memory {
        if !self.bounded || (self.ponder && self.signals.ponder_hit.get().is_none()) {
            self.stop();
        }
        self.handle.join().expect("search thread panicked")
    }
}

fn search_job(mut memory: Memory, net: Arc<Net>, job: SearchJob) -> Memory {
    // `go infinite` (even with `depth`, `nodes` or `movetime`) holds its `bestmove` until `stop`.
    let (ponder, infinite) = (job.limits.ponder, job.limits.infinite);
    let (soft, hard) = (job.limits.time.soft(), job.limits.time.hard());
    let signals = job.signals.clone();
    // A panic of the search must not leave the GUI without its `bestmove` or lose the table.
    let outcome = std::panic::catch_unwind(AssertUnwindSafe(|| run_search(&mut memory, &net, job)))
        .unwrap_or_else(|_| Err("the search failed".to_string()));
    // UCI: a search started with `go ponder` or `go infinite` must not print `bestmove` before
    // `ponderhit` (only a ponder) or `stop`, even if it ended by itself (maximum depth, node limit,
    // forced mate). Only a ponder can get a `ponderhit`.
    if ponder || infinite {
        signals.wait_for_release();
    }
    match outcome {
        Ok(result) => {
            // Only a search on a game clock has a soft limit to explain.
            if soft.is_finite() {
                let time = signals.origin.elapsed().as_secs_f64();
                let pondered = signals.ponder_hit.get().copied();
                emit(&clock_line(&result.stats, (soft, hard), pondered, time));
            }
            match result.ponder {
                Some(ponder) => emit(&format!("bestmove {} ponder {ponder}", result.best)),
                None => emit(&format!("bestmove {}", result.best)),
            }
        }
        Err(error) => emit(&format!("info string {error}\nbestmove 0000")),
    }
    memory
}

/// The `score` field of an `info` line, from the point of view of the side to move: centipawns,
/// or the moves to the mate (negative when the engine is the one mated).
fn uci_score(value: i32) -> String {
    match value {
        v if v >= MATE_BOUND => format!(" score mate {}", (MATE - v + 1) / 2),
        v if v <= -MATE_BOUND => {
            let moves = if v == -MATE { 0 } else { -(MATE + v + 1) / 2 };
            format!(" score mate {moves}")
        }
        v => format!(" score cp {v}"),
    }
}

/// Expected `(win, draw, loss)` probabilities in permille (`w + d + l == 1000`) for `value`
/// from the side to move's perspective, calibrated to the Lichess logistic scale (`1 logit ≈ 272 cp`).
pub(crate) fn wdl_permille(value: i32) -> (u32, u32, u32) {
    if value >= MATE_BOUND {
        return (1000, 0, 0);
    }
    if value <= -MATE_BOUND {
        return (0, 0, 1000);
    }
    const WDL_CENTER_CP: f64 = 272.0;
    const WDL_SPREAD_CP: f64 = 100.0;
    let win_prob = |cp: f64| 1.0 / (1.0 + (-(cp - WDL_CENTER_CP) / WDL_SPREAD_CP).exp());
    let w = (win_prob(f64::from(value)) * 1000.0).round() as u32;
    let l = (win_prob(f64::from(-value)) * 1000.0).round() as u32;
    let d = 1000u32.saturating_sub(w + l);
    (w, d, l)
}

/// The `score` (and optional `wdl`) fields of an `info` line.
fn format_score_and_wdl(value: i32, show_wdl: bool) -> String {
    let score = uci_score(value);
    if show_wdl {
        let (w, d, l) = wdl_permille(value);
        format!("{score} wdl {w} {d} {l}")
    } else {
        score
    }
}

/// The `info` line of a completed iteration: depth, seldepth, score, optional wdl, nodes, speed,
/// table use, time and the line.
fn info_line(progress: &Progress, show_wdl: bool) -> String {
    let milliseconds = (progress.seconds * 1000.0) as u64;
    let nps = (progress.nodes as f64 / progress.seconds.max(0.001)) as u64;
    let base = format!(
        "info depth {} seldepth {}{} nodes {} nps {nps} hashfull {} time {milliseconds}",
        progress.depth,
        progress.seldepth.max(progress.depth),
        format_score_and_wdl(progress.value, show_wdl),
        progress.nodes,
        progress.hashfull,
    );
    if progress.pv.is_empty() {
        return base;
    }
    let line: Vec<String> = progress.pv.iter().map(uci_string).collect();
    format!("{base} pv {}", line.join(" "))
}

/// How a search used the clock, in seconds since its `go`: the time it took, how much of it was
/// pondering, the soft budget, the soft budget as the last iteration scaled it (`target`), the
/// hard one, and why it ended (`ponderhit`: it had already pondered all the move was worth).
fn clock_line(stats: &Stats, budget: (f64, f64), pondered: Option<f64>, time: f64) -> String {
    let (soft, hard) = budget;
    let stop = match stats.stop_reason {
        StopReason::Truncated
            if pondered.is_some_and(|seconds| seconds >= soft * stats.soft_scale.max(1.0)) =>
        {
            "ponderhit"
        }
        StopReason::Truncated => "cut",
        StopReason::Budget => "budget",
        StopReason::MaxDepth => "maxdepth",
    };
    format!(
        "info string clock time {time:.2} pondered {:.2} soft {soft:.2} target {:.2} hard {hard:.2} depth {} stable {} stop {stop} outvoted {}",
        pondered.unwrap_or(0.0),
        soft * stats.soft_scale,
        stats.completed_depth,
        stats.stable_iterations,
        u8::from(stats.outvoted),
    )
}

fn run_search(memory: &mut Memory, net: &Net, job: SearchJob) -> Result<BestMove, String> {
    let mut state = job.position.state()?.clone();
    let signals = &job.signals;
    let first_allowed = job
        .config
        .root_moves
        .as_ref()
        .and_then(|ids| ids.first().copied());
    let show_wdl = job.config.show_wdl;
    // During `go ponder` the root is the opponent's turn; negate contempt so the engine's side
    // keeps the same sign across searches and stays consistent with the transposition table.
    let contempt = if job.limits.ponder {
        -job.config.contempt
    } else {
        job.config.contempt
    };
    let options = Options::default()
        .with_root_moves(job.config.root_moves)
        .with_contempt(contempt);
    let clock = || signals.origin.elapsed().as_secs_f64();
    let report = |progress: &Progress| emit(&info_line(progress, show_wdl));
    let control = Control::new(&signals.limits, &clock)
        .with_stop(&signals.stop)
        .with_max_depth(job.limits.max_depth)
        .with_node_limit(job.limits.node_limit)
        .with_threads(job.config.threads)
        .with_report(&report);
    let (best, stats) = search::iterative_deepening(&mut state, net, memory, &options, &control);
    // A root that is already drawn gives no move: the first one allowed, else the first legal.
    let best_name = best.as_ref().map(uci_string).unwrap_or_else(|| {
        let moves = legal_moves(state.pos());
        first_allowed
            .and_then(|id| moves.iter().find(|m| move_id(m) == id))
            .or_else(|| moves.first())
            .map_or("0000".to_string(), uci_string)
    });
    // The ponder move is the reply the table keeps for the position after the best one.
    let ponder = best
        .and_then(|m| memory.reply_to(&mut state, m))
        .map(|reply| uci_string(&reply));
    Ok(BestMove {
        best: best_name,
        ponder,
        stats,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::load_embedded_model;
    use crate::limits::parse_go;
    use crate::position;
    use chess_core::board::START_FEN;

    use std::time::Duration;

    fn start(go: &[&str]) -> RunningSearch {
        RunningSearch::start(
            Memory::new(1),
            Arc::new(load_embedded_model().unwrap()),
            position::parse(START_FEN.into(), &[], None),
            parse_go(go, true, 1).unwrap(),
            SearchConfig {
                threads: 1,
                root_moves: None,
                show_wdl: false,
                contempt: 0,
            },
            Instant::now(),
        )
    }

    #[test]
    fn wdl_is_symmetric_monotone_and_sums_to_1000() {
        for value in [
            -31_000, -20_000, -600, -272, -100, 0, 100, 272, 600, 20_000, 31_000,
        ] {
            let (w, d, l) = wdl_permille(value);
            assert_eq!(w + d + l, 1000, "{value}: ({w}, {d}, {l})");
            let (lw, ld, ll) = wdl_permille(-value);
            assert_eq!((w, d, l), (ll, ld, lw), "{value}");
        }
        assert_eq!(wdl_permille(20_000), (1000, 0, 0));
        assert_eq!(wdl_permille(-20_000), (0, 0, 1000));
        let (w0, d0, l0) = wdl_permille(0);
        assert_eq!(w0, l0);
        assert!(d0 > 800);
    }

    #[test]
    fn the_score_counts_mates_in_moves_from_the_side_to_move() {
        assert_eq!(uci_score(-35), " score cp -35");
        assert_eq!(uci_score(MATE - 1), " score mate 1");
        assert_eq!(uci_score(MATE - 3), " score mate 2");
        assert_eq!(uci_score(2 - MATE), " score mate -1");
        assert_eq!(uci_score(1 - MATE), " score mate -1");
        assert_eq!(uci_score(-MATE), " score mate 0");
    }

    #[test]
    fn info_line_omits_pv_when_empty() {
        let progress = Progress {
            depth: 1,
            seldepth: 1,
            value: 0,
            nodes: 1,
            seconds: 0.0,
            hashfull: 0,
            pv: Vec::new(),
        };
        let line = info_line(&progress, false);
        assert!(!line.contains(" pv"), "{line:?}");
        assert!(!line.ends_with(' '), "{line:?}");
    }

    /// A pondering search that ends by itself holds its `bestmove` until `ponderhit` or `stop`.
    #[test]
    fn a_finished_ponder_search_waits_for_its_release() {
        for release in ["ponderhit", "stop"] {
            let search = start(&["ponder", "depth", "1"]);
            std::thread::sleep(Duration::from_millis(300));
            assert!(
                !search.handle.is_finished(),
                "{release}: bestmove came out early"
            );
            match release {
                "ponderhit" => search.ponder_hit(),
                _ => search.stop(),
            }
            search.finish();
        }
    }

    /// A long ponder followed by `ponderhit` ends at once: the time was already spent.
    #[test]
    fn a_ponderhit_after_a_long_ponder_ends_the_search_at_once() {
        let search = start(&["ponder", "wtime", "200", "btime", "200"]);
        std::thread::sleep(Duration::from_millis(400));
        let begun = Instant::now();
        search.ponder_hit();
        search.finish();
        assert!(begun.elapsed() < Duration::from_millis(300));
    }

    /// Only the first `ponderhit` sets the budget; a second one leaves it as it was.
    #[test]
    fn a_second_ponderhit_does_not_move_the_limits() {
        let search = start(&["ponder", "wtime", "5000", "btime", "5000"]);
        let limits = || (search.signals.limits.soft(), search.signals.limits.hard());
        assert!(limits().0.is_infinite());
        search.ponder_hit();
        let first = limits();
        assert!(first.0.is_finite());
        std::thread::sleep(Duration::from_millis(20));
        search.ponder_hit();
        assert_eq!(first, limits());
        search.stop();
        search.finish();
    }
}
