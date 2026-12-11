//! The UCI binary as a process: it never waits for an order that cannot come, and pondering keeps
//! the endgame tables.

use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::time::{Duration, Instant};

const WAIT: Duration = Duration::from_secs(20);

struct Engine {
    child: Child,
    input: Option<ChildStdin>,
    lines: Receiver<String>,
}

impl Engine {
    fn start() -> Self {
        let mut child = Command::new(env!("CARGO_BIN_EXE_uci"))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let output = BufReader::new(child.stdout.take().unwrap());
        let (sender, lines) = mpsc::channel();
        std::thread::spawn(move || {
            for line in output.lines().map_while(Result::ok) {
                if sender.send(line).is_err() {
                    break;
                }
            }
        });
        let input = child.stdin.take();
        Self {
            child,
            input,
            lines,
        }
    }

    fn send(&mut self, line: &str) {
        writeln!(self.input.as_mut().unwrap(), "{line}").unwrap();
    }

    /// The next line that starts with `prefix`.
    fn wait_for(&self, prefix: &str) -> String {
        loop {
            let line = self
                .lines
                .recv_timeout(WAIT)
                .unwrap_or_else(|_| panic!("no {prefix:?} line"));
            if line.starts_with(prefix) {
                return line;
            }
        }
    }

    /// Closes the input, as a GUI that died would, and waits for the process to end.
    fn close_input(&mut self) {
        self.input = None;
        let start = Instant::now();
        while self.child.try_wait().unwrap().is_none() {
            assert!(start.elapsed() < WAIT, "the engine did not exit");
            std::thread::sleep(Duration::from_millis(10));
        }
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn the_end_of_the_input_ends_a_search_that_would_not_end_by_itself() {
    for go in ["go ponder movetime 100", "go infinite", "go"] {
        let mut engine = Engine::start();
        engine.send("position startpos");
        engine.send(go);
        engine.close_input();
        engine.wait_for("bestmove");
    }
}

#[test]
fn infinite_with_a_depth_holds_its_bestmove_until_the_stop() {
    let mut engine = Engine::start();
    engine.send("position startpos");
    engine.send("go infinite depth 2");
    engine.wait_for("info depth 2 ");
    std::thread::sleep(Duration::from_millis(300));
    assert!(
        engine
            .lines
            .try_iter()
            .all(|line| !line.starts_with("bestmove")),
        "bestmove before stop"
    );
    let stopped = Instant::now();
    engine.send("stop");
    engine.wait_for("bestmove");
    assert!(stopped.elapsed() < Duration::from_secs(2));
}

#[test]
fn a_new_order_does_not_block_behind_an_infinite_search() {
    let mut engine = Engine::start();
    engine.send("position startpos");
    for order in ["ucinewgame", "setoption name Hash value 8", "go depth 1"] {
        engine.send("go infinite");
        engine.send(order);
        engine.send("isready");
        engine.wait_for("readyok");
    }
}

#[test]
fn a_bounded_search_still_finishes_after_the_end_of_the_input() {
    let mut engine = Engine::start();
    engine.send("position startpos");
    engine.send("go depth 4");
    engine.close_input();
    engine.wait_for("info depth 4 ");
}

#[test]
fn pondering_keeps_the_moves_of_the_endgame_tables() {
    let tables = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../tests/data/syzygy");
    let mut engine = Engine::start();
    engine.send(&format!(
        "setoption name Tablebase value {}",
        tables.display()
    ));
    engine.send("position fen 7k/8/8/8/8/8/R7/K7 w - - 0 1");
    engine.send("go movetime 100");
    let direct = engine.wait_for("bestmove");
    engine.send("go ponder movetime 300");
    engine.send("ponderhit");
    let pondered = engine.wait_for("bestmove");
    assert_eq!(
        pondered.split_whitespace().nth(1),
        direct.split_whitespace().nth(1)
    );
}

/// `stop` reaches every thread of a search with helper threads, and the `bestmove` comes at once.
#[test]
fn a_stop_ends_a_search_with_four_threads_at_once() {
    let mut engine = Engine::start();
    engine.send("setoption name Threads value 4");
    engine.send("position startpos");
    engine.send("go movetime 10000");
    std::thread::sleep(Duration::from_millis(300));
    let begun = Instant::now();
    engine.send("stop");
    engine.wait_for("bestmove");
    assert!(begun.elapsed() < Duration::from_secs(1));
}

/// Orders that change the state do not wait for a bounded search to end.
#[test]
fn a_new_game_does_not_wait_for_a_bounded_search() {
    let mut engine = Engine::start();
    engine.send("position startpos");
    engine.send("go movetime 3000");
    std::thread::sleep(Duration::from_millis(300));
    let begun = Instant::now();
    engine.send("ucinewgame");
    engine.send("isready");
    engine.wait_for("readyok");
    assert!(begun.elapsed() < Duration::from_secs(1));
}

#[test]
fn searchmoves_keeps_the_search_to_the_moves_it_names() {
    let mut engine = Engine::start();
    engine.send("position startpos");
    engine.send("go searchmoves a2a3 h2h3 depth 3");
    let reply = engine.wait_for("bestmove");
    let played = reply.split_whitespace().nth(1).unwrap();
    assert!(["a2a3", "h2h3"].contains(&played), "{reply}");
}

/// A root drawn by the 50-move rule or by repetition has no best move to search for, and the
/// answer is still one of the moves asked.
#[test]
fn searchmoves_holds_in_a_drawn_root() {
    let shuffle = "g1f3 g8f6 f3g1 f6g8";
    for position in [
        "position fen rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 100 80".to_string(),
        format!("position startpos moves {shuffle} {shuffle}"),
    ] {
        let mut engine = Engine::start();
        engine.send(&position);
        engine.send("go searchmoves h2h3 depth 3");
        let reply = engine.wait_for("bestmove");
        assert_eq!(reply.split_whitespace().nth(1), Some("h2h3"), "{position}");
    }
}

#[test]
fn an_empty_value_turns_the_tables_and_the_book_off() {
    let tables = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../tests/data/syzygy");
    let book = TempFile::new(
        "book_off.json",
        r#"{"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -": "a2a3"}"#,
    );
    let mut engine = Engine::start();
    engine.send(&format!(
        "setoption name Tablebase value {}",
        tables.display()
    ));
    engine.send(&format!("setoption name Book value {}", book.path()));
    // With and without the space after `value`.
    engine.send("setoption name Tablebase value ");
    engine.send("setoption name Book value");
    engine.send("isready");
    assert_eq!(engine.wait_for(""), "readyok");
    for (position, source) in [
        ("position startpos", "info string book"),
        (
            "position fen 7k/8/6K1/8/8/8/Q7/8 w - - 0 1",
            "info string tablebase",
        ),
    ] {
        engine.send(position);
        engine.send("go depth 1");
        loop {
            let line = engine.wait_for("");
            assert_ne!(line, source);
            if line.starts_with("bestmove") {
                break;
            }
        }
    }
}

#[test]
fn a_go_that_cannot_be_read_still_gets_its_bestmove() {
    let mut engine = Engine::start();
    engine.send("position startpos");
    engine.send("go depth many");
    engine.wait_for("info string go: ");
    assert_eq!(engine.wait_for("bestmove"), "bestmove 0000");
}

#[test]
fn a_position_that_cannot_be_read_does_not_leave_the_one_before() {
    let mut engine = Engine::start();
    engine.send("position startpos moves e2e4");
    engine.send("position fen 8/8/8 w");
    engine.send("go depth 2");
    assert_eq!(engine.wait_for("bestmove"), "bestmove 0000");
}

#[test]
fn the_tables_do_not_answer_an_infinite_search_before_the_stop() {
    let tables = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../tests/data/syzygy");
    let mut engine = Engine::start();
    engine.send(&format!(
        "setoption name Tablebase value {}",
        tables.display()
    ));
    engine.send("position fen 7k/8/8/8/8/8/R7/K7 w - - 0 1");
    engine.send("go infinite");
    std::thread::sleep(Duration::from_millis(300));
    assert!(
        engine
            .lines
            .try_iter()
            .all(|line| !line.starts_with("bestmove")),
        "bestmove before stop"
    );
    engine.send("stop");
    engine.wait_for("bestmove");
}

/// A pondering search names its own reply as the `ponder` move, like any other search, so the GUI
/// can keep pondering after the `ponderhit`.
#[test]
fn a_pondered_bestmove_carries_its_ponder_move() {
    let mut engine = Engine::start();
    engine.send("position startpos");
    engine.send("go ponder depth 6");
    engine.send("ponderhit");
    let reply = engine.wait_for("bestmove");
    assert!(reply.contains(" ponder "), "{reply}");
}

/// Each completed iteration reports its line: legal from the start position, and the last one
/// begins with the move the engine plays.
#[test]
fn every_iteration_reports_a_legal_line_that_ends_in_the_best_move() {
    use shakmaty::uci::UciMove;
    use shakmaty::{Chess, Position};

    let mut engine = Engine::start();
    engine.send("position startpos");
    engine.send("go depth 4");
    let mut reports = Vec::new();
    let best = loop {
        let line = engine.wait_for("");
        if line.starts_with("info depth") {
            reports.push(line);
        } else if let Some(best) = line.strip_prefix("bestmove ") {
            break best.split_whitespace().next().unwrap().to_string();
        }
    };
    assert_eq!(reports.len(), 4, "{reports:?}");
    for (index, report) in reports.iter().enumerate() {
        let words: Vec<&str> = report.split_whitespace().collect();
        assert_eq!(words[2], (index + 1).to_string());
        for field in ["score", "nodes", "nps", "hashfull", "time", "pv"] {
            assert!(words.contains(&field), "{report}");
        }
        let line = &words[words.iter().position(|w| *w == "pv").unwrap() + 1..];
        assert!(!line.is_empty(), "{report}");
        let mut position = Chess::default();
        for text in line {
            let m = text
                .parse::<UciMove>()
                .unwrap()
                .to_move(&position)
                .unwrap_or_else(|_| panic!("illegal {text} in {report}"));
            position.play_unchecked(m);
        }
        if index == 3 {
            assert_eq!(line[0], best);
        }
    }
}

/// A temporary file that is removed when it goes out of scope.
struct TempFile(PathBuf);

impl TempFile {
    fn new(name: &str, content: &str) -> Self {
        let path = std::env::temp_dir().join(format!("uci_test_{}_{name}", std::process::id()));
        std::fs::write(&path, content).unwrap();
        Self(path)
    }

    fn path(&self) -> &str {
        self.0.to_str().unwrap()
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Runs the binary with `args` and no input, killing it if it waits for `stdin`.
fn run_with_args(args: &[&str]) -> (Option<i32>, String) {
    let mut child = Command::new(env!("CARGO_BIN_EXE_uci"))
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    // `stdin` stays open: a binary that started the UCI loop would block here.
    let _input = child.stdin.take();
    let start = Instant::now();
    while child.try_wait().unwrap().is_none() {
        if start.elapsed() > WAIT {
            let _ = child.kill();
            let _ = child.wait();
            panic!("{args:?}: the binary waits for input");
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    let output = child.wait_with_output().unwrap();
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    (output.status.code(), text)
}

#[test]
fn the_uci_handshake_names_the_engine_and_lists_its_options() {
    let mut engine = Engine::start();
    engine.send("uci");
    let mut lines = Vec::new();
    loop {
        let line = engine.wait_for("");
        let done = line == "uciok";
        lines.push(line);
        if done {
            break;
        }
    }
    assert!(lines.iter().any(|l| l.starts_with("id name ")));
    for option in ["Hash", "Threads", "Ponder", "Book", "Tablebase", "Model"] {
        let prefix = format!("option name {option} type ");
        assert!(lines.iter().any(|l| l.starts_with(&prefix)), "{option}");
    }
}

#[test]
fn a_bad_setoption_does_not_bring_the_engine_down() {
    let mut engine = Engine::start();
    for order in [
        "setoption name NoSuchOption value 1",
        "setoption name Hash value abc",
        "setoption name Hash value 0",
        "setoption name Hash value 99999999",
        "setoption name Threads value -3",
        "setoption name Threads value 1000",
        "setoption name Ponder value maybe",
        "setoption name Hash",
        "setoption",
    ] {
        engine.send(order);
        engine.send("isready");
        engine.wait_for("readyok");
    }
    engine.send("position startpos");
    engine.send("go depth 1");
    engine.wait_for("bestmove");
}

#[test]
fn setoption_book_plays_the_book_move_of_a_valid_file() {
    let book = TempFile::new(
        "book.json",
        r#"{"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -": "a2a3"}"#,
    );
    let mut engine = Engine::start();
    engine.send(&format!("setoption name Book value {}", book.path()));
    engine.send("position startpos");
    engine.send("go depth 1");
    assert!(engine.wait_for("bestmove").starts_with("bestmove a2a3"));
}

#[test]
fn setoption_book_with_an_invalid_or_missing_file_reports_and_keeps_running() {
    let corrupt = TempFile::new("corrupt.json", "{ not json");
    for path in [corrupt.path(), "/nonexistent/dir/book.json"] {
        let mut engine = Engine::start();
        engine.send(&format!("setoption name Book value {path}"));
        engine.send("isready");
        let info = engine.wait_for("info string");
        assert!(!info.is_empty());
        engine.wait_for("readyok");
        engine.send("position startpos");
        engine.send("go depth 1");
        engine.wait_for("bestmove");
    }
}

#[test]
fn an_unknown_command_line_argument_exits_with_an_error_instead_of_waiting() {
    let (code, text) = run_with_args(&["--unknown-flag"]);
    assert_eq!(code, Some(1), "{text}");
    assert!(text.contains("unknown argument"), "{text}");
}

#[test]
fn help_prints_the_usage_and_exits_successfully() {
    for arg in ["--help", "-h"] {
        let (code, text) = run_with_args(&[arg]);
        assert_eq!(code, Some(0), "{arg}: {text}");
        assert!(text.contains("usage: uci"), "{arg}: {text}");
    }
}

#[cfg(not(feature = "tune"))]
#[test]
fn spsa_without_the_tune_feature_says_it_needs_it() {
    let (code, text) = run_with_args(&["spsa"]);
    assert_eq!(code, Some(1));
    assert!(text.contains("--features tune"), "{text}");
}

#[test]
fn bench_with_a_missing_model_exits_cleanly() {
    let (code, text) = run_with_args(&["bench", "1", "/nonexistent/model.json"]);
    assert_eq!(code, Some(1), "{text}");
    assert!(text.contains("bench model"), "{text}");
    assert!(!text.contains("panicked"), "{text}");
}

#[test]
fn bench_visits_the_same_nodes_on_every_run() {
    let total = || {
        let (code, text) = run_with_args(&["bench", "1"]);
        assert_eq!(code, Some(0), "{text}");
        text.lines()
            .find(|line| line.starts_with("total nodes "))
            .unwrap_or_else(|| panic!("no total nodes line in {text}"))
            .to_string()
    };
    assert_eq!(total(), total());
}
