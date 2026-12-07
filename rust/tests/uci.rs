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
