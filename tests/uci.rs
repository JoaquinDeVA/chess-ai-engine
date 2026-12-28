//! The UCI binary as a process: it never waits for an order that cannot come.

use std::io::{BufRead, BufReader, Read, Write};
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

    /// Waits until the engine has read every order sent so far.
    fn ready(&mut self) {
        self.send("isready");
        self.wait_for("readyok");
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
    engine.ready();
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
    engine.ready();
    for order in ["ucinewgame", "setoption name Hash value 8", "go depth 1"] {
        engine.send("go infinite");
        engine.send(order);
        engine.ready();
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

/// `stop` reaches every thread of a search with helper threads, and the `bestmove` comes at once.
#[test]
fn a_stop_ends_a_search_with_four_threads_at_once() {
    let mut engine = Engine::start();
    engine.send("setoption name Threads value 4");
    engine.send("position startpos");
    engine.ready();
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
    engine.ready();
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
fn an_empty_value_turns_the_book_off() {
    let book = TempFile::new(
        "book_off.json",
        r#"{"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -": "a2a3"}"#,
    );
    let mut engine = Engine::start();
    engine.send(&format!("setoption name Book value {}", book.path()));
    engine.send("setoption name Book value");
    engine.send("isready");
    assert_eq!(engine.wait_for(""), "readyok");
    engine.send("position startpos");
    engine.send("go depth 1");
    loop {
        let line = engine.wait_for("");
        assert_ne!(line, "info string book");
        if line.starts_with("bestmove") {
            break;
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
        for field in [
            "seldepth", "score", "nodes", "nps", "hashfull", "time", "pv",
        ] {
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
    assert!(lines.iter().any(|l| l.starts_with("id author ")));
    for option in [
        "Hash",
        "Threads",
        "Ponder",
        "Move Overhead",
        "Contempt",
        "Clear Hash",
        "UCI_ShowWDL",
        "OwnBook",
        "Book",
        "Model",
    ] {
        let prefix = format!("option name {option} type ");
        assert!(lines.iter().any(|l| l.starts_with(&prefix)), "{option}");
    }
}

#[test]
fn standard_uci_options_and_wdl_info_work() {
    let book = TempFile::new(
        "ownbook_off.json",
        r#"{"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -": "a2a3"}"#,
    );
    let mut engine = Engine::start();
    engine.send("debug on");
    assert_eq!(engine.wait_for("info string"), "info string debug on");
    engine.send("debug off");
    engine.send("setoption name Move Overhead value 100");
    engine.send("setoption name Clear Hash");
    engine.send("setoption name UCI_ShowWDL value true");
    engine.send(&format!("setoption name Book value {}", book.path()));
    engine.send("setoption name OwnBook value false");
    engine.send("position startpos");
    engine.send("go depth 2");
    let info = engine.wait_for("info depth 2 ");
    let words: Vec<&str> = info.split_whitespace().collect();
    let wdl_pos = words
        .iter()
        .position(|w| *w == "wdl")
        .unwrap_or_else(|| panic!("missing wdl in {info}"));
    let w: u32 = words[wdl_pos + 1].parse().unwrap();
    let d: u32 = words[wdl_pos + 2].parse().unwrap();
    let l: u32 = words[wdl_pos + 3].parse().unwrap();
    assert_eq!(w + d + l, 1000, "{info}");
    let best = engine.wait_for("bestmove");
    assert!(!best.starts_with("bestmove a2a3"), "OwnBook=false ignored");

    // A mate shows its score and a certain win.
    engine.send("position fen 7k/8/6K1/8/8/8/Q7/8 w - - 0 1");
    engine.send("go depth 3");
    let mate_info = engine.wait_for("info depth 3 ");
    assert!(mate_info.contains("score mate 1"), "{mate_info}");
    assert!(mate_info.contains("wdl 1000 0 0"), "{mate_info}");
    assert_eq!(engine.wait_for("bestmove"), "bestmove a2a8");
}

#[test]
fn contempt_option_shifts_draw_scores_and_rejects_out_of_range() {
    let mut engine = Engine::start();
    engine.send("setoption name Contempt value 150");
    let err = engine.wait_for("info string");
    assert!(err.contains("Contempt"), "{err}");

    for (contempt, expected) in [
        (20, "score cp -20"),
        (-15, "score cp 15"),
        (0, "score cp 0"),
    ] {
        engine.send(&format!("setoption name Contempt value {contempt}"));
        engine.send("position fen 4k3/8/8/8/8/8/8/4K3 w - - 0 1");
        engine.send("go depth 1");
        let info = engine.wait_for("info depth 1 ");
        assert!(info.contains(expected), "contempt={contempt}: {info}");
        engine.wait_for("bestmove");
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
        "setoption name Contempt value 101",
        "setoption name Contempt value -101",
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

#[cfg(feature = "tune")]
#[test]
fn spsa_with_the_tune_feature_lists_the_clock_parameters() {
    let (code, text) = run_with_args(&["spsa"]);
    assert_eq!(code, Some(0), "{text}");
    let tm_names: Vec<&str> = text
        .lines()
        .filter_map(|line| line.split(',').next())
        .filter(|name| name.starts_with("tm_"))
        .collect();
    assert_eq!(tm_names.len(), 16, "{tm_names:?}");
}

#[test]
fn bench_with_a_missing_model_exits_cleanly() {
    let (code, text) = run_with_args(&["bench", "1", "/nonexistent/model.json"]);
    assert_eq!(code, Some(1), "{text}");
    assert!(text.contains("bench model"), "{text}");
    assert!(!text.contains("panicked"), "{text}");
}

/// A temporary directory that is removed with its content when it goes out of scope.
struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("uci_test_{}_{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Runs the binary with `args`, feeds `input` to its `stdin` and returns its output.
fn run_with_input(args: &[&str], input: &[u8]) -> std::process::Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_uci"))
        .args(args)
        .env(
            "CHESS_MODELS_DIR",
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models"),
        )
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(input).unwrap();
    child.wait_with_output().unwrap()
}

#[test]
fn schema_prints_expected_contract() {
    let (code, text) = run_with_args(&["schema"]);
    assert_eq!(code, Some(0), "{text}");
    let schema: serde_json::Value = serde_json::from_str(text.trim()).unwrap();
    assert_eq!(schema["core_version"], "7.0.0");
    assert_eq!(schema["schema"], 4);
    assert_eq!(schema["features"], "pst_threats_kb8");
    assert_eq!(schema["king_buckets"], 8);
    assert_eq!(schema["activations"], serde_json::json!(["screlu"]));
    assert_eq!(schema["perspectives"], serde_json::json!(["both"]));
    assert_eq!(schema["width_multiple"], 16);
    assert_eq!(schema["max_output_buckets"], 32);
    assert_eq!(schema["piece_inputs"], 6144);
    let set = &schema["feature_sets"]["pst_threats_kb8"];
    assert_eq!(set["inputs"], 6149);
    assert_eq!(set["piece_inputs"], 6144);
    assert_eq!(set["dense_inputs"], 5);
    assert_eq!(set["max_entries"], 32);
    assert_eq!(set["king_buckets"], 8);
}

#[test]
fn model_loads_schema_4_from_directory_and_models_dir() {
    let root = TempDir::new("models");
    let folder = root.0.join("dummy");
    std::fs::create_dir_all(&folder).unwrap();
    let layer = |fan_in: usize, fan_out: usize, weight: f32, bias: f32| {
        serde_json::json!({
            "fan_in": fan_in,
            "fan_out": fan_out,
            "weights": vec![weight; fan_in * fan_out],
            "bias": vec![bias; fan_out],
        })
    };
    let model = serde_json::json!({
        "schema": 4,
        "name": "dummy",
        "features": "pst_threats_kb8",
        "activation": "screlu",
        "perspective": "both",
        "width": 16,
        "output_buckets": 2,
        "layers": [layer(6149, 16, 0.0, 0.5), layer(32, 2, 1.0, 0.0)],
    });
    std::fs::write(folder.join("model.json"), model.to_string()).unwrap();

    // The line after an order that works is the evaluation, not an error.
    let evaluates = |engine: &mut Engine| {
        engine.send("position startpos");
        engine.send("eval");
        let info = engine.wait_for("info string");
        assert!(info.starts_with("info string eval "), "{info}");
    };

    let mut direct = Engine::start();
    direct.send(&format!("setoption name Model value {}", folder.display()));
    evaluates(&mut direct);

    let mut named = Engine::start();
    named.send(&format!(
        "setoption name ModelsDir value {}",
        root.0.display()
    ));
    named.send("setoption name Model value dummy");
    evaluates(&mut named);

    let mut handshake = Engine::start();
    handshake.send("uci");
    let mut announced = false;
    loop {
        let line = handshake.wait_for("");
        announced |= line.starts_with("option name ModelsDir type ");
        if line == "uciok" {
            break;
        }
    }
    assert!(announced, "no ModelsDir option");
}

#[test]
fn encode_oneshot_and_stream_match_expected_layout() {
    const START: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
    const OTHER: &str = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1";
    let u32_at =
        |bytes: &[u8], at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());

    let output = run_with_input(&["encode"], format!("{START}\n{OTHER}\n").as_bytes());
    assert_eq!(output.status.code(), Some(0));
    let bytes = output.stdout;
    assert_eq!(&bytes[..4], b"CENC");
    assert_eq!(u32_at(&bytes, 4), 2);
    assert_eq!(u64::from_le_bytes(bytes[8..16].try_into().unwrap()), 2);
    assert_eq!(u32_at(&bytes, 16), 32);
    assert_eq!(u32_at(&bytes, 20), 5);
    // per row: the mover's and the rival's 32 columns (u16) and 5 dense values (f32)
    assert_eq!(bytes.len(), 24 + 2 * (32 * 2 * 2 + 5 * 4));
    let u16_at = |at: usize| u16::from_le_bytes(bytes[at..at + 2].try_into().unwrap()) as usize;
    // White's king on e1 is mirrored to d1 (bucket 1) and the rival's h8 rook is seen on a8
    assert_eq!(u16_at(24), 768 + 384 + 3 * 64 + 56 + 1);
    // the rival block of the first row follows the mover block of both rows
    let rival = 24 + 2 * 32 * 2;
    assert!((1..=6144).contains(&u16_at(rival)));

    let mut child = Command::new(env!("CARGO_BIN_EXE_uci"))
        .args(["encode", "--stream"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = child.stdin.take().unwrap();
    let mut output = child.stdout.take().unwrap();
    let mut batch = |fens: &[&str]| {
        input.write_all(&(fens.len() as u32).to_le_bytes()).unwrap();
        for fen in fens {
            writeln!(input, "{fen}").unwrap();
        }
        input.flush().unwrap();
        let mut status = [0u8; 1];
        output.read_exact(&mut status).unwrap();
        let mut size = [0u8; 4];
        if status[0] == 0 {
            output.read_exact(&mut size).unwrap();
            assert_eq!(u32::from_le_bytes(size), 32);
            output.read_exact(&mut size).unwrap();
            assert_eq!(u32::from_le_bytes(size), 5);
            let mut rows = vec![0u8; fens.len() * (32 * 2 * 2 + 5 * 4)];
            output.read_exact(&mut rows).unwrap();
        } else {
            output.read_exact(&mut size).unwrap();
            let mut message = vec![0u8; u32::from_le_bytes(size) as usize];
            output.read_exact(&mut message).unwrap();
        }
        status[0]
    };
    assert_eq!(batch(&[START, OTHER]), 0);
    assert_eq!(batch(&[START, "not a fen"]), 1);
    assert_eq!(batch(&[OTHER]), 0);
    input.write_all(&0u32.to_le_bytes()).unwrap();
    drop(input);
    assert_eq!(child.wait().unwrap().code(), Some(0));
}

#[test]
fn eval_batch_text_and_binary_respect_perspective() {
    const MODEL: &str = "net_pst_threats_kb8_w256_ob8_both@e100";
    const FEN: &str = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1";
    let input = format!("{FEN}\tw\n{FEN}\tb\n");

    let text = run_with_input(&["eval-batch", MODEL, "--format", "text"], input.as_bytes());
    assert_eq!(
        text.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&text.stderr)
    );
    let scores: Vec<f64> = String::from_utf8(text.stdout.clone())
        .unwrap()
        .lines()
        .map(|line| line.parse().unwrap())
        .collect();

    let binary = run_with_input(&["eval-batch", MODEL, "--format", "bin"], input.as_bytes());
    assert_eq!(binary.status.code(), Some(0));
    assert_eq!(binary.stdout.len(), 16);
    let packed: Vec<f64> = binary
        .stdout
        .chunks(8)
        .map(|b| f64::from_le_bytes(b.try_into().unwrap()))
        .collect();

    for (scores, run) in [(scores, &text), (packed, &binary)] {
        assert_eq!(scores.len(), 2);
        let (white, black) = (scores[0], scores[1]);
        assert!((white + black - 1.0).abs() < 1e-6, "{white} + {black}");
        for score in [white, black] {
            assert!((0.01..=0.99).contains(&score), "{score}");
        }
        let report: serde_json::Value =
            serde_json::from_str(String::from_utf8_lossy(&run.stderr).trim()).unwrap();
        assert_eq!(report["rows"], 2);
        assert!(report["median_us"].is_number());
    }
}

#[test]
fn bench_1_has_exact_expected_node_count() {
    let (code, text) = run_with_args(&["bench", "1"]);
    assert_eq!(code, Some(0), "{text}");
    assert!(text.contains("total nodes 51021"), "{text}");
}

#[test]
fn book_still_hits_after_an_out_of_book_position() {
    let book = TempFile::new(
        "book_latch.json",
        r#"{"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -": "a2a3"}"#,
    );
    let mut engine = Engine::start();
    engine.send(&format!("setoption name Book value {}", book.path()));
    engine.send("position fen 4k3/8/8/8/8/8/8/4K2R w - - 0 1");
    engine.send("go depth 1");
    engine.wait_for("bestmove");
    engine.send("position startpos");
    engine.send("go depth 1");
    assert_eq!(engine.wait_for("bestmove"), "bestmove a2a3");
}

#[test]
fn node_limit_stops_tactical_quiescence_overshoot() {
    let mut engine = Engine::start();
    engine
        .send("position fen r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");
    engine.send("go nodes 1000");
    let mut last_nodes = 0u64;
    loop {
        let line = engine.wait_for("");
        if let Some(rest) = line.strip_prefix("info depth ") {
            let words: Vec<&str> = rest.split_whitespace().collect();
            if let Some(idx) = words.iter().position(|w| *w == "nodes") {
                last_nodes = words[idx + 1].parse().unwrap();
            }
        }
        if line.starts_with("bestmove") {
            break;
        }
    }
    assert!(last_nodes <= 1050, "last_nodes={last_nodes}");
}
