//! Opening book: a map from positions to the move to play in them.

use std::collections::HashMap;
use std::path::Path;

use shakmaty::{Chess, Move};

use crate::board::{fen_of, parse_move};

/// The first four fields of a FEN (placement, side to move, castling, en passant): the key of the
/// book, which lets transpositions hit the same entry.
pub fn fen_key(fen: &str) -> String {
    fen.split_whitespace().take(4).collect::<Vec<_>>().join(" ")
}

/// Whether `fen` is already its own [`fen_key`].
fn is_key(fen: &str) -> bool {
    fen.split(' ').count() == 4 && fen.split(' ').all(|field| !field.is_empty())
}

/// Read-only opening book. If a position appears more than once the first entry wins.
#[derive(Default)]
pub struct OpeningBook {
    moves: HashMap<String, String>,
}

impl OpeningBook {
    /// A book from `(fen, uci)` pairs.
    pub fn from_entries<I: IntoIterator<Item = (String, String)>>(entries: I) -> OpeningBook {
        let mut moves = HashMap::new();
        for (fen, uci) in entries {
            moves.entry(fen_key(&fen)).or_insert(uci);
        }
        OpeningBook { moves }
    }

    /// Load a book from a JSON file `{fen: uci}`.
    pub fn load(path: &Path) -> Result<OpeningBook, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        OpeningBook::from_json(&text)
    }

    /// A book from the text of a JSON object `{fen: uci}`.
    pub fn from_json(text: &str) -> Result<OpeningBook, String> {
        let moves: HashMap<String, String> =
            serde_json::from_str(text).map_err(|e| format!("invalid opening book: {e}"))?;
        // The book the project builds already has its keys trimmed to four fields.
        if moves.keys().all(|fen| is_key(fen)) {
            return Ok(OpeningBook { moves });
        }
        // In key order, so that which of two entries of a position wins does not depend on hashing.
        let mut entries: Vec<(String, String)> = moves.into_iter().collect();
        entries.sort_unstable();
        Ok(OpeningBook::from_entries(entries))
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.moves.len()
    }

    /// The book move for `pos` if there is one and it is legal.
    pub fn lookup(&self, pos: &Chess) -> Option<Move> {
        let uci = self.moves.get(&fen_key(&fen_of(pos)))?;
        parse_move(pos, uci).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::{position_from_fen, uci_string};

    const START: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

    #[test]
    fn the_key_ignores_the_move_counters() {
        assert_eq!(
            fen_key(START),
            fen_key("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 5 9")
        );
    }

    #[test]
    fn lookup_returns_the_move_only_if_it_is_legal() {
        let book = OpeningBook::from_entries([
            (START.to_string(), "e2e4".to_string()),
            (
                "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1".to_string(),
                "e2e4".to_string(),
            ),
        ]);
        let pos = position_from_fen(START).unwrap();
        assert_eq!(uci_string(&book.lookup(&pos).unwrap()), "e2e4");
        let after =
            position_from_fen("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1")
                .unwrap();
        assert!(
            book.lookup(&after).is_none(),
            "an illegal book move is ignored"
        );
        let unknown = position_from_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1").unwrap();
        assert!(book.lookup(&unknown).is_none());
    }

    #[test]
    fn the_first_entry_of_a_repeated_position_wins() {
        let book = OpeningBook::from_entries([
            (START.to_string(), "d2d4".to_string()),
            (
                format!("{} 3 3", &START[..START.len() - 4]),
                "e2e4".to_string(),
            ),
        ]);
        assert_eq!(book.len(), 1);
        assert_eq!(
            uci_string(&book.lookup(&position_from_fen(START).unwrap()).unwrap()),
            "d2d4"
        );
    }
}
