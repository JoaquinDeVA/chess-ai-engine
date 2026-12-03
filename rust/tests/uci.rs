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
