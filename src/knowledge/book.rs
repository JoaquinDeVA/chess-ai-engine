//! Opening book: a map from positions to the move to play in them.

use std::collections::HashMap;
use std::path::Path;

use shakmaty::{Chess, Move};

use crate::board::{fen_of, parse_move};

/// The first four fields of a FEN (placement, side to move, castling, en passant): the key of the
/// book, which lets transpositions hit the same entry.
fn fen_key(fen: &str) -> String {
    let mut fields = fen.split_whitespace();
    let mut out = String::with_capacity(fen.len().min(64));
    for i in 0..4 {
        let Some(field) = fields.next() else {
            break;
        };
        if i > 0 {
            out.push(' ');
        }
        out.push_str(field);
    }
    out
}

/// Whether `fen` is already its own [`fen_key`].
fn is_key(fen: &str) -> bool {
    let mut count = 0usize;
    for field in fen.split(' ') {
        if field.is_empty() {
            return false;
        }
        count += 1;
        if count > 4 {
            return false;
        }
    }
    count == 4
}

/// Read-only opening book. If a position appears more than once the first entry wins.
#[derive(Default)]
pub struct OpeningBook {
    moves: HashMap<String, String>,
}

impl OpeningBook {
    /// A book from `(fen, uci)` pairs.
    fn from_entries<I: IntoIterator<Item = (String, String)>>(entries: I) -> OpeningBook {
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
    fn from_json(text: &str) -> Result<OpeningBook, String> {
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
        let mut fen = fen_of(pos);
        if let Some((idx, _)) = fen.match_indices(' ').nth(3) {
            fen.truncate(idx);
        }
        let uci = self.moves.get(&fen)?;
        parse_move(pos, uci).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::START_FEN;
    use crate::board::{position_from_fen, uci_string};

    const START: &str = START_FEN;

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

    const START_KEY: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -";

    #[test]
    fn from_json_reads_a_valid_book_with_trimmed_or_full_fens() {
        let book = OpeningBook::from_json(&format!("{{\"{START_KEY}\": \"e2e4\"}}")).unwrap();
        assert_eq!(book.len(), 1);
        let full = OpeningBook::from_json(&format!("{{\"{START}\": \"d2d4\"}}")).unwrap();
        let pos = position_from_fen(START).unwrap();
        assert_eq!(uci_string(&full.lookup(&pos).unwrap()), "d2d4");
        assert_eq!(uci_string(&book.lookup(&pos).unwrap()), "e2e4");
    }

    #[test]
    fn from_json_rejects_corrupt_or_wrongly_shaped_json() {
        for text in [
            "",
            "{",
            "not json",
            "[]",
            "{\"a b c d\": 3}",
            "{\"a\": null}",
        ] {
            let error = OpeningBook::from_json(text).err().expect(text);
            assert!(error.starts_with("invalid opening book"), "{error}");
        }
    }

    #[test]
    fn from_json_accepts_an_empty_book_and_ignores_malformed_entries_when_looking_up() {
        let empty = OpeningBook::from_json("{}").unwrap();
        assert_eq!(empty.len(), 0);
        assert!(empty.lookup(&position_from_fen(START).unwrap()).is_none());
        let junk =
            OpeningBook::from_json(&format!("{{\"{START_KEY}\": \"zzzz\", \"\": \"e2e4\"}}"))
                .unwrap();
        assert!(junk.lookup(&position_from_fen(START).unwrap()).is_none());
    }

    #[test]
    fn load_fails_for_a_missing_file_and_reads_a_valid_one() {
        /// Removes the directory when the test ends, even if an assertion fails.
        struct TempDir(std::path::PathBuf);
        impl Drop for TempDir {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        let dir = std::env::temp_dir().join(format!("book_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let _guard = TempDir(dir.clone());
        let missing = dir.join("missing.json");
        let error = OpeningBook::load(&missing).err().expect("missing file");
        assert!(error.contains("missing.json"), "{error}");

        let valid = dir.join("book.json");
        std::fs::write(&valid, format!("{{\"{START_KEY}\": \"e2e4\"}}")).unwrap();
        let book = OpeningBook::load(&valid).unwrap();
        assert_eq!(book.len(), 1);

        let corrupt = dir.join("corrupt.json");
        std::fs::write(&corrupt, "{").unwrap();
        assert!(OpeningBook::load(&corrupt).is_err());
    }
}
