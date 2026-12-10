//! Syzygy endgame tables: `root_moves` and `root_filter` serve the root of the search, `wdl` the
//! tree.

use std::path::Path;

use shakmaty::{Chess, Move, Position, Role};
use shakmaty_syzygy::{Tablebase, Wdl};

use crate::board::{legal_moves, move_id, MoveId};

/// Positions with more pieces than this are not probed.
const MAX_PIECES: usize = 5;

/// The tables of a folder.
pub struct EndgameTablebase {
    tables: Tablebase<Chess>,
}

impl EndgameTablebase {
    /// Open the tables in `directory`.
    pub fn open(directory: &Path) -> Result<EndgameTablebase, String> {
        if !directory.is_dir() {
            return Err(format!(
                "tablebase directory not found: {}",
                directory.display()
            ));
        }
        let mut tables = Tablebase::new();
        let loaded = tables
            .add_directory(directory)
            .map_err(|e| format!("{}: {e}", directory.display()))?;
        if loaded == 0 {
            return Err(format!(
                "no Syzygy tables in the directory: {}",
                directory.display()
            ));
        }
        Ok(EndgameTablebase { tables })
    }

    /// Whether the position can be probed: at most five pieces and no castling rights.
    fn covers(&self, pos: &Chess) -> bool {
        pos.board().occupied().count() <= MAX_PIECES && pos.castles().castling_rights().is_empty()
    }

    /// What the tables say of a position for its side to move: 1 a win, 0 a draw (a win or a loss
    /// that the 50-move rule spoils is one), -1 a loss. Only for a covered position whose
    /// counter of moves without a capture or a pawn move is zero, where the tables are exact;
    /// `None` otherwise or if a table is missing.
    pub(crate) fn wdl(&self, pos: &Chess) -> Option<i32> {
        if pos.halfmoves() != 0 || !self.covers(pos) {
            return None;
        }
        if pos.is_checkmate() {
            return Some(-1);
        }
        if pos.is_stalemate() || pos.is_insufficient_material() {
            return Some(0);
        }
        match self.tables.probe_wdl_after_zeroing(pos).ok()? {
            Wdl::Win => Some(1),
            Wdl::Loss => Some(-1),
            _ => Some(0),
        }
    }

    /// Result of a position reached by our move, for the side that moved (3 mate, 2 win, 1 win that
    /// the 50-move rule spoils, 0 draw, -1 loss that the rule saves, -2 loss), and, for a win, the
    /// plies to the next zeroing move: 0 when our move itself zeroes the counter. `None` if a table
    /// is missing.
    fn result_after(&self, after: &Chess, zeroing: bool) -> Option<(i32, i32)> {
        if after.is_checkmate() {
            return Some((3, 0));
        }
        if after.is_stalemate() || after.is_insufficient_material() {
            return Some((0, 0));
        }
        let result = -(self.tables.probe_wdl_after_zeroing(after).ok()? as i32);
        if result < 1 {
            return Some((result, 0));
        }
        let dtz = if zeroing && result == 2 {
            0
        } else {
            self.tables.probe_dtz(after).ok()?.ignore_rounding().0.abs()
        };
        Some((result, dtz))
    }

    /// The moves that keep the best result the tables give (in the order of `result_after`: a mate,
    /// a win, a spoiled win, a draw, a saved loss, a loss) and, in a win, are the fastest to the
    /// next zeroing move, in the order of `legal_moves`. The search chooses among them. Any slower
    /// move lets it shuffle: with 4 plies of slack a quarter of the won games ended in repetition.
    /// Short of a win, all the moves with the best result tie, whatever their distance: a lost
    /// position is not ordered by how long it resists. `None` when the position is not covered,
    /// has no legal move, has insufficient material or 150 halfmoves, or a needed table is missing.
    pub fn root_moves(&self, pos: &Chess) -> Option<Vec<Move>> {
        if !self.covers(pos) {
            return None;
        }
        let moves = legal_moves(pos);
        if moves.is_empty() || pos.is_insufficient_material() || pos.halfmoves() >= 150 {
            return None;
        }
        let mut ranks = Vec::with_capacity(moves.len());
        for m in &moves {
            let mut after = pos.clone();
            after.play_unchecked(*m);
            let zeroing = m.role() == Role::Pawn || m.is_capture();
            ranks.push(self.result_after(&after, zeroing)?);
        }
        let best = ranks.iter().map(|k| k.0).max()?;
        let fastest = ranks.iter().filter(|k| k.0 == best).map(|k| k.1).min()?;
        Some(
            moves
                .into_iter()
                .zip(ranks)
                .filter(|&(_, (result, dtz))| result == best && dtz == fastest)
                .map(|(m, _)| m)
                .collect(),
        )
    }

    /// The moves the search of the root is left with, given the ones `asked` for (`None`: all).
    /// They are the asked ones among `root_moves`; if there is none, or the tables say nothing of
    /// the position, the asked ones.
    pub fn root_filter(&self, pos: &Chess, asked: Option<&[MoveId]>) -> Option<Vec<MoveId>> {
        let Some(moves) = self.root_moves(pos) else {
            return asked.map(<[MoveId]>::to_vec);
        };
        let allowed: Vec<MoveId> = moves.iter().map(move_id).collect();
        let Some(asked) = asked else {
            return Some(allowed);
        };
        let both: Vec<MoveId> = asked
            .iter()
            .copied()
            .filter(|id| allowed.contains(id))
            .collect();
        Some(if both.is_empty() {
            asked.to_vec()
        } else {
            both
        })
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;
    use crate::board::{position_from_fen, uci_string, START_FEN};

    /// The three-piece tables of the repository.
    fn tables() -> EndgameTablebase {
        let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/data/syzygy");
        EndgameTablebase::open(&folder).unwrap()
    }

    /// The moves the tables leave to the search, in UCI.
    fn root_moves(fen: &str) -> Option<Vec<String>> {
        let pos = position_from_fen(fen).unwrap();
        let moves = tables().root_moves(&pos)?;
        Some(moves.iter().map(uci_string).collect())
    }

    #[test]
    fn the_three_piece_tables_keep_only_the_moves_that_hold_the_result() {
        // The rook wins; Rb2 hands it to the king (a draw); only the fastest win is left.
        let moves = root_moves("8/8/8/8/8/2k5/R7/4K3 w - - 0 1").unwrap();
        assert!(moves.contains(&"a2a4".to_string()), "{moves:?}");
        assert!(!moves.contains(&"a2b2".to_string()), "{moves:?}");
        // Lost for black: no move changes it, none is stalemate, and the king can walk away.
        let moves = root_moves("8/k7/8/8/8/8/3KQ3/8 b - - 0 1").unwrap();
        assert!(moves.contains(&"a7b6".to_string()), "{moves:?}");
    }

    #[test]
    fn a_mate_in_one_is_the_only_move_left() {
        let moves = root_moves("7k/8/6K1/8/8/8/Q7/8 w - - 0 1").unwrap();
        assert_eq!(moves, ["a2a8"]);
    }

    #[test]
    fn positions_the_tables_do_not_cover_give_no_moves() {
        assert!(root_moves(START_FEN).is_none());
    }

    #[test]
    fn a_winning_capture_stays_among_the_moves_and_a_draw_does_not() {
        // Game FHRCwTDL, move 69: Qxa2 wins and zeroes the counter; Qb8 draws.
        let moves = root_moves("8/8/8/2k5/8/8/pQ5K/8 w - - 2 69").unwrap();
        assert!(moves.contains(&"b2a2".to_string()), "{moves:?}");
        assert!(!moves.contains(&"b2b8".to_string()), "{moves:?}");
    }

    #[test]
    fn a_winning_move_that_throws_a_queen_away_is_not_among_the_fastest() {
        // Game FHRCwTDL, move 65: Qxa3+ and Qc7+ both win, but Qc7+ Kxc7 throws a queen away and
        // counts as progress only because the capture zeroes the counter. Qxa3+ is the one left.
        let moves = root_moves("6Q1/8/3k4/8/8/p7/7K/2Q5 w - - 3 65").unwrap();
        assert_eq!(moves, ["c1a3"]);
    }

    #[test]
    fn the_filter_keeps_the_asked_moves_the_tables_allow_or_else_all_the_asked() {
        let tables = tables();
        let pos = position_from_fen("7k/8/6K1/8/8/8/Q7/8 w - - 0 1").unwrap();
        let id = |name: &str| {
            let moves = legal_moves(&pos);
            move_id(moves.iter().find(|m| uci_string(m) == name).unwrap())
        };
        let (mate, other, third) = (id("a2a8"), id("a2a3"), id("a2a4"));
        assert_eq!(tables.root_filter(&pos, None), Some(vec![mate]));
        assert_eq!(
            tables.root_filter(&pos, Some(&[other, mate])),
            Some(vec![mate])
        );
        assert_eq!(
            tables.root_filter(&pos, Some(&[other, third])),
            Some(vec![other, third])
        );
        // A position the tables do not cover.
        let start = position_from_fen(START_FEN).unwrap();
        let asked = [move_id(&legal_moves(&start)[0])];
        assert_eq!(tables.root_filter(&start, None), None);
        assert_eq!(
            tables.root_filter(&start, Some(&asked)),
            Some(asked.to_vec())
        );
    }

    #[test]
    fn the_tables_say_win_draw_or_loss_only_where_they_are_exact() {
        let tables = tables();
        let wdl = |fen: &str| tables.wdl(&position_from_fen(fen).unwrap());
        assert_eq!(wdl("4k3/8/8/8/8/8/8/3QK3 w - - 0 1"), Some(1));
        assert_eq!(wdl("4k3/8/8/8/8/8/8/3QK3 b - - 0 1"), Some(-1));
        assert_eq!(wdl("4k3/8/8/8/8/8/8/3RK3 w - - 0 1"), Some(1));
        // Mate, stalemate and a bare minor piece need no table.
        assert_eq!(wdl("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1"), Some(-1));
        assert_eq!(wdl("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"), Some(0));
        assert_eq!(wdl("4k3/8/8/8/8/8/8/3BK3 w - - 0 1"), Some(0));
        // A counter above zero, or more than five pieces: the tables are not asked.
        assert_eq!(wdl("4k3/8/8/8/8/8/8/3QK3 w - - 1 1"), None);
        assert_eq!(wdl("4k3/pppp4/8/8/8/8/8/3QK3 w - - 0 1"), None);
    }

    /// A temporary directory that is removed when it goes out of scope, even if the test fails.
    struct TempDir(PathBuf);

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn a_folder_without_tables_or_missing_is_an_error() {
        let empty = TempDir(std::env::temp_dir().join(format!("tb_empty_{}", std::process::id())));
        std::fs::create_dir_all(&empty.0).unwrap();
        std::fs::write(empty.0.join("notes.txt"), "not a table").unwrap();
        assert!(EndgameTablebase::open(&empty.0).is_err());
        std::fs::remove_file(empty.0.join("notes.txt")).unwrap();
        assert!(EndgameTablebase::open(&empty.0).is_err());
        assert!(EndgameTablebase::open(&empty.0.join("missing")).is_err());
    }
}
