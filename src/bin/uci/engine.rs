use std::io::{self, BufRead};
use std::ops::RangeInclusive;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use chess_core::board::{legal_moves, move_id, uci_string, MoveId, START_FEN};
use chess_core::eval::{resolve_model_path, Net, NetState};
use chess_core::knowledge::book::OpeningBook;
use chess_core::search::{Memory, DEFAULT_HASH_MB};
use shakmaty::Color;

use crate::limits::parse_go_with_overhead;
use crate::position::{self, UciPosition};
use crate::search_job::{emit, RunningSearch, SearchConfig};

/// The network compiled in: `models/<name>/model.json`.
macro_rules! model_name {
    () => {
        "net_pst_threats_kb8_w256_ob8_both@e100"
    };
}
pub const MODEL_NAME: &str = model_name!();
const MODEL_JSON: &str = include_str!(concat!("../../../models/", model_name!(), "/model.json"));
/// The values numeric UCI options accept; `uci` announces them too.
const HASH_MB: RangeInclusive<usize> = 1..=65536;
const THREADS: RangeInclusive<usize> = 1..=64;
const MOVE_OVERHEAD_MS: RangeInclusive<usize> = 0..=5000;
const DEFAULT_MOVE_OVERHEAD_MS: usize = 50;
const CONTEMPT: RangeInclusive<i32> = -100..=100;
const DEFAULT_CONTEMPT: i32 = 0;

/// The number of an option that takes one, within its range.
fn in_range(name: &str, range: &RangeInclusive<usize>, value: &str) -> Result<usize, String> {
    match value.parse::<usize>() {
        Ok(number) if range.contains(&number) => Ok(number),
        _ => Err(format!(
            "{name} needs a number from {} to {}",
            range.start(),
            range.end()
        )),
    }
}

/// The signed number of an option that takes one, within its range.
fn in_i32_range(name: &str, range: &RangeInclusive<i32>, value: &str) -> Result<i32, String> {
    match value.parse::<i32>() {
        Ok(number) if range.contains(&number) => Ok(number),
        _ => Err(format!(
            "{name} needs a number from {} to {}",
            range.start(),
            range.end()
        )),
    }
}

/// Settings changed with `setoption`.
struct EngineSettings {
    hash_mb: usize,
    threads: usize,
    /// The `Ponder` option: the client will ponder, so each move may take longer.
    ponder: bool,
    /// Milliseconds kept back on every clock move (`Move Overhead`).
    move_overhead_ms: usize,
    /// Draw penalty in centipawns for the engine's side (`Contempt`).
    contempt: i32,
    /// Whether `info` lines include the `wdl` field (`UCI_ShowWDL`).
    show_wdl: bool,
    /// Whether `debug on` was requested.
    debug: bool,
    /// Whether the engine may play from its loaded opening book (`OwnBook`).
    own_book: bool,
    /// Where `Model` names are resolved: the `ModelsDir` option or `CHESS_MODELS_DIR`.
    models_dir: Option<PathBuf>,
    net: Arc<Net>,
    /// The compiled-in network, to go back to it without parsing it again.
    embedded: Arc<Net>,
    book: Option<OpeningBook>,
}

pub fn load_embedded_model() -> Result<Net, String> {
    Net::from_json(MODEL_JSON)
}

pub struct UciEngine {
    settings: EngineSettings,
    /// The table and histories of the game: `Some` exactly when no search is running (`running`
    /// is `None`); the search thread holds them meanwhile and gives them back when it ends.
    memory: Option<Memory>,
    position: UciPosition,
    running: Option<RunningSearch>,
}

impl UciEngine {
    pub fn new(net: Arc<Net>) -> Self {
        let settings = EngineSettings {
            hash_mb: DEFAULT_HASH_MB,
            threads: 1,
            ponder: false,
            move_overhead_ms: DEFAULT_MOVE_OVERHEAD_MS,
            contempt: DEFAULT_CONTEMPT,
            show_wdl: false,
            debug: false,
            own_book: true,
            models_dir: std::env::var_os("CHESS_MODELS_DIR")
                .filter(|v| !v.is_empty())
                .map(PathBuf::from),
            embedded: net.clone(),
            net,
            book: None,
        };
        Self {
            settings,
            memory: Some(Memory::new(DEFAULT_HASH_MB)),
            position: position::parse(START_FEN.into(), &[], None),
            running: None,
        }
    }

    pub fn run(mut self) {
        // A line that is not UTF-8 is read with replacement characters: it is one more unknown
        // command, not the end of the engine. A stdin that cannot be read ends the session.
        for line in io::stdin().lock().split(b'\n') {
            let Ok(line) = line else { break };
            let line = String::from_utf8_lossy(&line);
            let words: Vec<&str> = line.split_whitespace().collect();
            let Some((&command, args)) = words.split_first() else {
                continue;
            };
            if self.handle_command(command, args) {
                return;
            }
        }
        self.finish_search();
    }

    fn handle_command(&mut self, command: &str, args: &[&str]) -> bool {
        match command {
            "uci" => self.identify(),
            "debug" => self.set_debug(args),
            "isready" => emit("readyok"),
            "ucinewgame" => self.new_game(),
            "setoption" => self.set_option(args),
            "eval" => self.print_evaluation(),
            "position" => self.set_position(args),
            "go" => self.start_search(args),
            "stop" => self.stop_search(),
            "ponderhit" => self.ponder_hit(),
            "quit" => {
                self.stop_search();
                self.finish_search();
                return true;
            }
            _ => {}
        }
        false
    }

    fn identify(&self) {
        emit("id name chess_core");
        emit("id author JoaquinDeVA");
        emit(&format!(
            "option name Hash type spin default {DEFAULT_HASH_MB} min {} max {}",
            HASH_MB.start(),
            HASH_MB.end()
        ));
        emit(&format!(
            "option name Threads type spin default 1 min {} max {}",
            THREADS.start(),
            THREADS.end()
        ));
        emit("option name Ponder type check default false");
        emit(&format!(
            "option name Move Overhead type spin default {DEFAULT_MOVE_OVERHEAD_MS} min {} max {}",
            MOVE_OVERHEAD_MS.start(),
            MOVE_OVERHEAD_MS.end()
        ));
        emit(&format!(
            "option name Contempt type spin default {DEFAULT_CONTEMPT} min {} max {}",
            CONTEMPT.start(),
            CONTEMPT.end()
        ));
        emit("option name Clear Hash type button");
        emit("option name UCI_ShowWDL type check default false");
        emit("option name OwnBook type check default true");
        emit("option name Book type string default");
        emit("option name ModelsDir type string default");
        emit(&format!(
            "option name Model type string default {MODEL_NAME}"
        ));
        #[cfg(feature = "tune")]
        for p in chess_core::search::PARAMS {
            emit(&format!(
                "option name {} type spin default {} min {} max {}",
                p.name, p.default, p.min, p.max
            ));
        }
        emit("uciok");
    }

    fn set_debug(&mut self, args: &[&str]) {
        match args.first().copied() {
            Some("on") => {
                self.settings.debug = true;
                emit("info string debug on");
            }
            Some("off") => self.settings.debug = false,
            _ => {}
        }
    }

    fn new_game(&mut self) {
        self.abandon_search();
        if let Some(memory) = self.memory.as_mut() {
            memory.clear();
        }
    }

    fn set_option(&mut self, args: &[&str]) {
        self.abandon_search();
        if let Err(error) = self.apply_option(args) {
            emit(&format!("info string {error}"));
        }
    }

    fn apply_option(&mut self, args: &[&str]) -> Result<(), String> {
        let text = args.join(" ");
        let (name, value) = match text.split_once(" value ") {
            Some((name, value)) => (name, value.trim()),
            // An empty value: the line ends at `value`.
            None => (text.strip_suffix(" value").unwrap_or(&text), ""),
        };
        let name = name.strip_prefix("name ").unwrap_or(name).trim();
        // The names of the options do not distinguish upper and lower case (UCI).
        match name.to_ascii_lowercase().as_str() {
            // Reuse the existing allocation when the size is unchanged.
            "hash" => {
                let mb = in_range("Hash", &HASH_MB, value)?;
                if mb == self.settings.hash_mb {
                    if let Some(memory) = self.memory.as_mut() {
                        memory.clear();
                    }
                } else {
                    self.memory = Some(Memory::new(mb));
                    self.settings.hash_mb = mb;
                }
            }
            "clear hash" => {
                if let Some(memory) = self.memory.as_mut() {
                    memory.clear();
                }
            }
            "threads" => self.settings.threads = in_range("Threads", &THREADS, value)?,
            "ponder" => {
                self.settings.ponder = value
                    .parse::<bool>()
                    .map_err(|_| "Ponder needs true or false")?;
            }
            "move overhead" => {
                self.settings.move_overhead_ms =
                    in_range("Move Overhead", &MOVE_OVERHEAD_MS, value)?;
            }
            "contempt" => {
                let contempt = in_i32_range("Contempt", &CONTEMPT, value)?;
                if contempt != self.settings.contempt {
                    self.settings.contempt = contempt;
                    // Cached entries store draw scores computed with the previous contempt.
                    if let Some(memory) = self.memory.as_mut() {
                        memory.clear();
                    }
                }
            }
            "uci_showwdl" => {
                self.settings.show_wdl = value
                    .parse::<bool>()
                    .map_err(|_| "UCI_ShowWDL needs true or false")?;
            }
            "ownbook" => {
                self.settings.own_book = value
                    .parse::<bool>()
                    .map_err(|_| "OwnBook needs true or false")?;
            }
            "modelsdir" => {
                self.settings.models_dir = match value {
                    "" | "<empty>" => None,
                    path => Some(PathBuf::from(path)),
                };
            }
            "model" => {
                self.settings.net = if value == MODEL_NAME {
                    self.settings.embedded.clone()
                } else {
                    let path = resolve_model_path(value, self.settings.models_dir.as_deref())?;
                    Arc::new(Net::from_path(&path)?)
                };
                // The table holds values of the network before.
                if let Some(memory) = self.memory.as_mut() {
                    memory.clear();
                }
            }
            "book" => {
                self.settings.book = match value {
                    "" | "<empty>" => None,
                    path => Some(OpeningBook::load(Path::new(path))?),
                };
            }
            #[cfg(feature = "tune")]
            _ => chess_core::search::set_param(name, value)?,
            #[cfg(not(feature = "tune"))]
            _ => return Err(format!("unknown option {name:?}")),
        }
        Ok(())
    }

    fn print_evaluation(&self) {
        match self.position.state() {
            Ok(state) => emit(&format!(
                "info string eval {:.6}",
                NetState::new(&self.settings.net, state.pos()).evaluate(state.pos(), Color::White)
            )),
            Err(error) => emit(&format!("info string {error}")),
        }
    }

    fn set_position(&mut self, args: &[&str]) {
        match args.first() {
            Some(&"startpos") => {
                self.position = position::parse(START_FEN.into(), &args[1..], Some(&self.position));
            }
            Some(&"fen") if args.len() >= 7 => {
                self.position =
                    position::parse(args[1..7].join(" "), &args[7..], Some(&self.position));
            }
            _ => {
                let error = "position needs startpos or a fen of six fields";
                emit(&format!("info string {error}"));
                // The next `go` must not search the position before this one.
                self.position = UciPosition::invalid(error);
            }
        }
    }

    fn start_search(&mut self, args: &[&str]) {
        self.abandon_search();
        // The clock of the search starts here, before the book and the copies.
        let origin = Instant::now();
        let white_to_move = self
            .position
            .state()
            .map_or(true, |state| state.turn() == Color::White);
        let mut limits = match parse_go_with_overhead(
            args,
            white_to_move,
            self.position.move_number(),
            self.settings.move_overhead_ms as f64 / 1000.0,
        ) {
            Ok(limits) => limits,
            Err(error) => return Self::refuse_go(&error),
        };
        if self.settings.ponder {
            limits.time = limits.time.with_ponder_bonus();
        }
        // Every `go` has its `bestmove`; the book answers at once only when the search would end
        // by itself and nothing restricts its moves. A pondering or unbounded search skips it and
        // waits for `ponderhit` or `stop`.
        let restricted = !limits.search_moves.is_empty();
        let direct = !limits.ponder && limits.bounded() && !restricted;
        if direct {
            if let Some(best) = self.book_move() {
                emit(&format!("info string book\nbestmove {best}"));
                return;
            }
        }
        let asked = match self.moves_asked(&limits.search_moves) {
            Ok(asked) => asked,
            Err(error) => return Self::refuse_go(&error),
        };
        let memory = self.memory.take().expect("memory is back after abandon");
        let config = SearchConfig {
            threads: self.settings.threads,
            root_moves: asked,
            show_wdl: self.settings.show_wdl,
            contempt: self.settings.contempt,
        };
        self.running = Some(RunningSearch::start(
            memory,
            self.settings.net.clone(),
            self.position.clone(),
            limits,
            config,
            origin,
        ));
    }

    /// A `go` that cannot be searched still gets its `bestmove`, so a client that waits for it
    /// does not wait for ever.
    fn refuse_go(error: &str) {
        emit(&format!("info string {error}\nbestmove 0000"));
    }

    /// The legal moves `searchmoves` names; `None` if it names none or the position is invalid
    /// (the search then answers with its own error).
    fn moves_asked(&self, names: &[String]) -> Result<Option<Vec<MoveId>>, String> {
        let Ok(state) = self.position.state() else {
            return Ok(None);
        };
        if names.is_empty() {
            return Ok(None);
        }
        let ids: Vec<MoveId> = legal_moves(state.pos())
            .iter()
            .filter(|m| names.contains(&uci_string(m)))
            .map(move_id)
            .collect();
        if ids.is_empty() {
            return Err(format!(
                "go searchmoves names no legal move: {}",
                names.join(" ")
            ));
        }
        Ok(Some(ids))
    }

    fn stop_search(&self) {
        if let Some(search) = &self.running {
            search.stop();
        }
    }

    fn ponder_hit(&self) {
        if let Some(search) = &self.running {
            search.ponder_hit();
        }
    }

    /// Stops the search that runs and takes its memory back (its `bestmove` comes out).
    fn abandon_search(&mut self) {
        if let Some(search) = self.running.take() {
            self.memory = Some(search.abandon());
        }
    }

    /// At the end of the input or `quit`: a bounded search is waited to its end.
    fn finish_search(&mut self) {
        if let Some(search) = self.running.take() {
            self.memory = Some(search.finish());
        }
    }

    fn book_move(&self) -> Option<String> {
        if !self.settings.own_book {
            return None;
        }
        let state = self.position.state().ok()?;
        self.settings
            .book
            .as_ref()
            .and_then(|book| book.lookup(state.pos()))
            .map(|m| uci_string(&m))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_number_outside_the_announced_range_is_an_error() {
        assert_eq!(in_range("Hash", &HASH_MB, "16"), Ok(16));
        assert!(in_range("Hash", &HASH_MB, "0").is_err());
        assert!(in_range("Threads", &THREADS, "65").is_err());
        assert!(in_range("Threads", &THREADS, "many").is_err());
    }
}
