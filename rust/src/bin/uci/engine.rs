use std::io::{self, BufRead};
use std::ops::RangeInclusive;
use std::path::Path;
use std::sync::Arc;

use _core::board::{move_id, uci_string, MoveId};
use _core::eval::{Net, NetState};
use _core::knowledge::book::OpeningBook;
use _core::knowledge::tablebase::EndgameTablebase;
use _core::search::{Memory, DEFAULT_HASH_MB};
use shakmaty::Color;

use crate::limits::parse_go;
use crate::position::{self, UciPosition};
use crate::search_job::RunningSearch;

/// The network compiled in: `rust/models/<name>.json`.
macro_rules! model_name {
    () => {
        "net_pst_threats_w128_ob8_both@e100-lr1e-3"
    };
}
pub const MODEL_NAME: &str = model_name!();
const MODEL_JSON: &str = include_str!(concat!("../../../models/", model_name!(), ".json"));
/// The values the `Hash` (megabytes) and `Threads` options accept; `uci` announces them too.
const HASH_MB: RangeInclusive<usize> = 1..=65536;
const THREADS: RangeInclusive<usize> = 1..=64;
pub(crate) const START_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

/// What an option leaves to do besides being stored.
enum Applied {
    /// The table is built again (its size or the number of threads changed).
    NewMemory,
    Same,
}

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

/// Settings changed with `setoption`.
struct EngineSettings {
    threads: usize,
    hash_mb: usize,
    net: Arc<Net>,
    /// The compiled-in network, to go back to it without parsing it again.
    embedded: Arc<Net>,
    book: Option<OpeningBook>,
    in_book: bool,
    tablebase: Option<EndgameTablebase>,
}

pub fn load_embedded_model() -> Result<Net, String> {
    Net::from_json(MODEL_JSON)
}

pub struct UciEngine {
    settings: EngineSettings,
    memory: Option<Memory>,
    position: UciPosition,
    running: Option<RunningSearch>,
}

impl UciEngine {
    pub fn new(net: Arc<Net>) -> Self {
        let settings = EngineSettings {
            threads: 1,
            hash_mb: DEFAULT_HASH_MB,
            embedded: net.clone(),
            net,
            book: None,
            in_book: false,
            tablebase: None,
        };
        let memory = Some(Memory::new(settings.hash_mb));
        Self {
            settings,
            memory,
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
            "isready" => println!("readyok"),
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
        println!("id name chess_core");
        println!(
            "option name Hash type spin default {DEFAULT_HASH_MB} min {} max {}",
            HASH_MB.start(),
            HASH_MB.end()
        );
        println!(
            "option name Threads type spin default 1 min {} max {}",
            THREADS.start(),
            THREADS.end()
        );
        println!("option name Ponder type check default false");
        println!("option name Book type string default");
        println!("option name Tablebase type string default");
        println!("option name Model type string default {MODEL_NAME}");
        #[cfg(feature = "tune")]
        for p in _core::search::PARAMS {
            println!(
                "option name {} type spin default {} min {} max {}",
                p.name, p.default, p.min, p.max
            );
        }
        println!("uciok");
    }

    fn new_game(&mut self) {
        self.finish_search();
        self.settings.in_book = self.settings.book.is_some();
        if let Some(memory) = self.memory.as_mut() {
            memory.clear();
        }
    }

    fn set_option(&mut self, args: &[&str]) {
        self.finish_search();
        match self.apply_option(args) {
            Ok(Applied::NewMemory) => {
                self.memory = Some(Memory::new(self.settings.hash_mb));
            }
            Ok(Applied::Same) => {}
            Err(error) => println!("info string {error}"),
        }
    }

    fn apply_option(&mut self, args: &[&str]) -> Result<Applied, String> {
        let text = args.join(" ");
        let (name, value) = match text.split_once(" value ") {
            Some((name, value)) => (name, value.trim()),
            None => (text.as_str(), ""),
        };
        let name = name.strip_prefix("name ").unwrap_or(name).trim();
        // The names of the options do not distinguish upper and lower case (UCI).
        match name.to_ascii_lowercase().as_str() {
            "hash" => self.settings.hash_mb = in_range("Hash", &HASH_MB, value)?,
            "threads" => self.settings.threads = in_range("Threads", &THREADS, value)?,
            "ponder" => {
                value
                    .parse::<bool>()
                    .map_err(|_| "Ponder needs true or false")?;
            }
            "model" if value == MODEL_NAME => self.settings.net = self.settings.embedded.clone(),
            "model" => {
                let text = std::fs::read_to_string(value)
                    .map_err(|e| format!("Model is {MODEL_NAME} or a JSON file: {value}: {e}"))?;
                self.settings.net = Arc::new(Net::from_json(&text)?);
            }
            "book" => {
                self.settings.book = match value {
                    "" => None,
                    path => Some(OpeningBook::load(Path::new(path))?),
                };
                self.settings.in_book = self.settings.book.is_some();
            }
            "tablebase" => {
                self.settings.tablebase = match value {
                    "" => None,
                    path => Some(EndgameTablebase::open(Path::new(path))?),
                };
            }
            #[cfg(feature = "tune")]
            _ => _core::search::set_param(name, value)?,
            #[cfg(not(feature = "tune"))]
            _ => return Err(format!("unknown option {name:?}")),
        }
        Ok(
            if matches!(name.to_ascii_lowercase().as_str(), "hash" | "threads") {
                Applied::NewMemory
            } else {
                Applied::Same
            },
        )
    }

    fn print_evaluation(&self) {
        match self.position.state() {
            Ok(state) => println!(
                "info string eval {:.6}",
                NetState::new(&self.settings.net, state.pos()).evaluate(state.pos(), Color::White)
            ),
            Err(error) => println!("info string {error}"),
        }
    }

    fn set_position(&mut self, args: &[&str]) {
        match args.first() {
            Some(&"startpos") => {
                self.position = position::parse(START_FEN.into(), &args[1..], Some(&self.position))
            }
            Some(&"fen") if args.len() >= 7 => {
                self.position =
                    position::parse(args[1..7].join(" "), &args[7..], Some(&self.position))
            }
            _ => println!("info string position needs startpos or fen"),
        }
    }

    fn start_search(&mut self, args: &[&str]) {
        self.finish_search();
        let white_to_move = self
            .position
            .state()
            .map_or(true, |state| state.turn() == Color::White);
        let limits = match parse_go(args, white_to_move, self.position.move_number()) {
            Ok(limits) => limits,
            Err(error) => {
                println!("info string {error}");
                return;
            }
        };
        if !limits.ponder {
            if let Some(best) = self.book_move() {
                println!("info string book\nbestmove {best}");
                return;
            }
        }
        // A pondering search keeps the table moves too (`ponderhit` plays its result), but cannot
        // answer at once.
        let root_moves = match self.tablebase_root_moves() {
            Some((names, _)) if names.len() == 1 && !limits.ponder => {
                println!("info string tablebase\nbestmove {}", names[0]);
                return;
            }
            found => found.map(|(_, ids)| ids),
        };
        let memory = self.memory.take().expect("memory is back after finish");
        self.running = Some(RunningSearch::start(
            memory,
            self.settings.net.clone(),
            self.position.clone(),
            limits,
            self.settings.threads,
            root_moves,
        ));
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

    fn finish_search(&mut self) {
        if let Some(search) = self.running.take() {
            self.memory = Some(search.finish());
        }
    }

    fn book_move(&mut self) -> Option<String> {
        let state = self.position.state().ok()?;
        if self.settings.in_book {
            match self
                .settings
                .book
                .as_ref()
                .and_then(|book| book.lookup(state.pos()))
            {
                Some(m) => return Some(uci_string(&m)),
                None => self.settings.in_book = false,
            }
        }
        None
    }

    fn tablebase_root_moves(&self) -> Option<(Vec<String>, Vec<MoveId>)> {
        let state = self.position.state().ok()?;
        let moves = self.settings.tablebase.as_ref()?.root_moves(state.pos())?;
        Some((
            moves.iter().map(uci_string).collect(),
            moves.iter().map(move_id).collect(),
        ))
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
