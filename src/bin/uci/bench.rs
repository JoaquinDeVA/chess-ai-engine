//! `uci bench` and `uci ttd`: the fixed node count of the search and the time to reach a depth.

use std::time::Instant;

use chess_core::board::{uci_string, GameState, START_FEN};
use chess_core::eval::Net;
use chess_core::search::{
    self, Control, Memory, Options, SearchDiagnostics, Stats, TimeLimits, DEFAULT_HASH_MB,
};

/// Positions of `bench`: a fixed set, so that the node counts are a fingerprint of the search.
const BENCH_FENS: [&str; 9] = [
    START_FEN,
    "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    // Black to move: the same values must come out from either side.
    "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 b - - 0 1",
];
const BENCH_DEPTH: usize = 6;

/// Runs `bench_once` `repetitions` times: the node counts (stdout) come from the first run, the
/// times and the nodes per second (stderr) from all of them, with their median.
pub fn bench(net: &Net, repetitions: usize) {
    let mut elapsed_seconds: Vec<f64> = Vec::new();
    let mut total_nodes = 0u64;
    let mut memory = Memory::new(DEFAULT_HASH_MB);
    for run in 0..repetitions {
        let (nodes, elapsed) = bench_once(net, &mut memory, run == 0);
        total_nodes = nodes; // Every run searches the same nodes; only the time varies
        elapsed_seconds.push(elapsed);
    }
    elapsed_seconds.sort_by(f64::total_cmp);
    let median = elapsed_seconds[elapsed_seconds.len() / 2];
    eprintln!(
        "runs {repetitions} min {:.3} s median {median:.3} s nps(median) {:.0}",
        elapsed_seconds[0],
        total_nodes as f64 / median
    );
}

/// Searches the fixed positions one by one with cleared memory and a fixed depth. When
/// `print_positions` is set, the node counts go to stdout (the same on every run). Returns the
/// total nodes and the time of the searches: the table is cleared outside the clock, as a game does
/// it once and not per move (clearing also brings its pages into memory, which a fresh table would
/// do mid-search).
fn bench_once(net: &Net, memory: &mut Memory, print_positions: bool) -> (u64, f64) {
    let search_options = Options::default();
    let limits = TimeLimits::new(f64::INFINITY, f64::INFINITY);
    let unlimited_clock = || 0.0;
    let search_control = Control::new(&limits, &unlimited_clock).with_max_depth(BENCH_DEPTH);
    let mut elapsed_seconds = 0.0;
    let mut total_nodes = 0u64;
    let mut nodes_by_depth = [0u64; BENCH_DEPTH + 1];

    for position_fen in BENCH_FENS {
        memory.clear();
        let mut game_state =
            GameState::from_moves(position_fen, &[]).expect("bench position is valid");

        let search_started = Instant::now();
        let (best_move, stats) = search::iterative_deepening(
            &mut game_state,
            net,
            memory,
            &search_options,
            &search_control,
        );

        elapsed_seconds += search_started.elapsed().as_secs_f64();
        let best_move_uci = best_move.as_ref().map_or("0000".to_string(), uci_string);
        if print_positions {
            println!(
                "{position_fen} nodes {} bestmove {best_move_uci}",
                stats.nodes_visited
            );
        }
        total_nodes += stats.nodes_visited;
        for depth_stats in &stats.iterations {
            nodes_by_depth[depth_stats.depth] += depth_stats.nodes;
        }
    }

    if print_positions {
        println!("total nodes {total_nodes}");
        for (depth, nodes) in nodes_by_depth.iter().enumerate().skip(1) {
            println!("depth {depth} nodes {nodes}");
        }
    }
    (total_nodes, elapsed_seconds)
}

/// `uci ttd <depth> <positions> [limit_s] [model.json]`: searches every position of the file (one FEN per line,
/// `#` starts a comment) to `depth` with fresh memory and one thread, and prints the time and the
/// nodes of each and what the search counted over all of them. A position that does not finish
/// within the limit counts as the limit in the median.
pub fn time_to_depth(net: &Net, depth: usize, path: &str, limit: f64) -> Result<(), String> {
    let fens = read_positions(path)?;
    let mut totals = Totals {
        depth,
        seconds: Vec::new(),
        nodes: 0,
        search_seconds: 0.0,
        finished: 0,
        nodes_by_depth: vec![0; depth + 1],
        diagnostics: SearchDiagnostics::default(),
    };
    // One table for all positions, cleared outside the clock (see `bench_once`).
    let mut memory = Memory::new(DEFAULT_HASH_MB);
    for (number, fen) in fens.iter().enumerate() {
        memory.clear();
        let mut state = GameState::from_moves(fen, &[])?;
        let origin = Instant::now();
        let clock = || origin.elapsed().as_secs_f64();
        let limits = TimeLimits::new(f64::INFINITY, limit);
        let (_, stats) = search::iterative_deepening(
            &mut state,
            net,
            &mut memory,
            &Options::default(),
            &Control::new(&limits, &clock).with_max_depth(depth),
        );
        let elapsed = clock();
        totals.diagnostics = memory.diagnostics();
        totals.add(&stats, elapsed, limit);
        let by_iteration: Vec<String> = stats
            .iterations
            .iter()
            .map(|iteration| format!("{}:{}", iteration.depth, iteration.nodes))
            .collect();
        println!(
            "{:2} depth {} nodes {} seconds {elapsed:.2} iterations {}",
            number + 1,
            stats.completed_depth,
            stats.nodes_visited,
            by_iteration.join(" ")
        );
    }
    totals.print();
    print_counters(&totals.diagnostics, totals.nodes);
    Ok(())
}

/// The positions of a file: the first six fields of every line that is not empty or a comment.
fn read_positions(path: &str) -> Result<Vec<String>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let fens: Vec<String> = text
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .map(|line| {
            line.split_whitespace()
                .take(6)
                .collect::<Vec<_>>()
                .join(" ")
        })
        .collect();
    if fens.is_empty() {
        return Err(format!("{path}: no positions"));
    }
    Ok(fens)
}

/// What `ttd` adds up over its positions.
struct Totals {
    depth: usize,
    /// Seconds of each position (the limit for one that did not finish).
    seconds: Vec<f64>,
    nodes: u64,
    search_seconds: f64,
    finished: usize,
    /// Nodes of each iteration, over the finished positions.
    nodes_by_depth: Vec<u64>,
    diagnostics: SearchDiagnostics,
}

impl Totals {
    fn add(&mut self, stats: &Stats, elapsed: f64, limit: f64) {
        let done = stats.completed_depth >= self.depth;
        if done {
            self.finished += 1;
            for iteration in &stats.iterations {
                self.nodes_by_depth[iteration.depth] += iteration.nodes;
            }
        }
        self.nodes += stats.nodes_visited;
        self.search_seconds += elapsed;
        self.seconds.push(if done { elapsed } else { limit });
    }

    fn print(&mut self) {
        let depth = self.depth;
        self.seconds.sort_by(f64::total_cmp);
        println!(
            "positions {} finished {} depth {depth}",
            self.seconds.len(),
            self.finished
        );
        println!("median seconds {:.2}", self.seconds[self.seconds.len() / 2]);
        println!(
            "nodes {} nodes/s {:.0}",
            self.nodes,
            self.nodes as f64 / self.search_seconds
        );
        if depth >= 3 && self.nodes_by_depth[depth - 2] > 0 {
            // Over two plies, so that the odd and even iterations do not alternate.
            let growth = self.nodes_by_depth[depth] as f64 / self.nodes_by_depth[depth - 2] as f64;
            println!(
                "branching factor {:.2} (depth {} to {depth}, per ply, finished positions)",
                growth.sqrt(),
                depth - 2
            );
        }
    }
}

/// The counters of the search over `total_nodes` nodes (disabled without `search-diagnostics`).
fn print_counters(c: &SearchDiagnostics, total_nodes: u64) {
    if !cfg!(feature = "search-diagnostics") {
        println!("diagnostics disabled (build with --features search-diagnostics)");
        return;
    }
    let percent = |part: u64, whole: u64| 100.0 * part as f64 / whole.max(1) as f64;
    println!(
        "quiescence nodes {:.1} %",
        percent(c.quiescence_nodes, total_nodes)
    );
    println!(
        "first-move cuts {:.1} % of {} cuts",
        percent(c.first_move_cuts, c.cuts),
        c.cuts
    );
    println!(
        "killer cuts {:.1} % of cuts, by slot (oldest first) {}",
        percent(c.killer_cuts.iter().sum(), c.cuts),
        c.killer_cuts
            .iter()
            .map(|&cuts| format!("{:.1} %", percent(cuts, c.cuts)))
            .collect::<Vec<_>>()
            .join(" ")
    );
    println!(
        "table hits {:.1} % of {} probes, ending the node {:.1} %",
        percent(c.table_hits, c.table_probes),
        c.table_probes,
        percent(c.table_cuts, c.table_probes)
    );
    println!(
        "table stores {} dropping another position {:.1} %, a deeper one {:.1} %",
        c.stores,
        percent(c.evictions, c.stores),
        percent(c.deeper_evictions, c.stores)
    );
    println!(
        "evaluations {} of positions already in the table {:.1} %",
        c.evaluations,
        percent(c.evaluations_in_table, c.evaluations)
    );
    println!(
        "repetition draws {} stores over a repetition {} ({:.3} % of stores)",
        c.repetition_draws,
        c.stores_over_repetition,
        percent(c.stores_over_repetition, c.stores)
    );
}
