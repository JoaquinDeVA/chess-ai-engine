//! Syzygy endgame tables: `root_moves` and `root_filter` serve the root of the search, `wdl` the
//! tree.

use std::path::Path;

use shakmaty::{Chess, Move, Position, Role};
use shakmaty_syzygy::{Dtz, MaybeRounded, Tablebase, Wdl};

use crate::board::{legal_moves, move_id, MoveId, FIFTY_MOVE_HALFMOVES};

/// Positions with more pieces than this are not probed.
const MAX_PIECES: usize = 5;
/// Halfmove clock from which a winning root tightens to minimum DTZ as a safety net against the
/// 50-move draw (below this, every winning move that stays inside the 50-move rule is left to the
/// search so it keeps material and finds the fastest mate).
const TIGHTEN_DTZ_HALFMOVES: u32 = 80;

/// What the tables say about the root position: the moves that keep the best theoretical result
/// under the 50-move rule, and that result for the side to move (`3` mate in 1, `2` win, `1` win
/// spoiled by the 50-move rule, `0` draw, `-1` loss saved by the rule, `-2` loss).
#[derive(Clone, Debug)]
pub struct RootProbe {
    pub moves: Vec<Move>,
    pub rank: i32,
}

/// Upper bound on the absolute DTZ (in plies) accounting for Syzygy rounding.
fn dtz_upper(dtz: MaybeRounded<Dtz>) -> i32 {
    match dtz {
        MaybeRounded::Precise(d) => d.0.abs(),
        MaybeRounded::Rounded(d) => d.0.abs() + 1,
    }
}

/// Lower bound on the absolute DTZ (in plies) accounting for Syzygy rounding.
fn dtz_lower(dtz: MaybeRounded<Dtz>) -> i32 {
    match dtz {
        MaybeRounded::Precise(d) => d.0.abs(),
        MaybeRounded::Rounded(d) => (d.0.abs() - 1).max(0),
    }
}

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

    /// Result of a position reached by our move, for the side that moved (3 mate, 2 win within the
    /// 50-move rule, 1 win that the 50-move rule spoils, 0 draw, -1 loss that the rule saves,
    /// -2 loss), and, for a win, an upper bound on the plies to the next zeroing move (0 when our
    /// move itself zeroes the counter). `None` if a table is missing.
    fn result_after(&self, after: &Chess, zeroing: bool) -> Option<(i32, i32)> {
        if after.is_checkmate() {
            return Some((3, 0));
        }
        if after.is_stalemate() || after.is_insufficient_material() {
            return Some((0, 0));
        }
        if !zeroing && after.halfmoves() >= FIFTY_MOVE_HALFMOVES {
            return Some((0, 0));
        }
        let wdl = -(self.tables.probe_wdl_after_zeroing(after).ok()? as i32);
        if zeroing {
            return Some((wdl, 0));
        }
        let halfmoves = after.halfmoves() as i32;
        let limit = FIFTY_MOVE_HALFMOVES as i32;
        match wdl {
            2 => {
                let dtz = dtz_upper(self.tables.probe_dtz(after).ok()?);
                if halfmoves + dtz <= limit {
                    Some((2, dtz))
                } else {
                    Some((1, dtz))
                }
            }
            -2 => {
                let dtz = dtz_lower(self.tables.probe_dtz(after).ok()?);
                if halfmoves + dtz > limit {
                    Some((-1, 0))
                } else {
                    Some((-2, 0))
                }
            }
            other => Some((other, 0)),
        }
    }

    /// Probes the root position and returns the moves that keep the best theoretical result under
    /// the 50-move rule, together with that rank.
    ///
    /// Unlike strict DTZ minimisation (which prefers pushing or sacrificing a pawn/piece to zero
    /// the clock over saving material), all moves achieving the best 50-move-aware rank are kept
    /// so the search (with inner-node TB probing disabled) preserves material and mates quickly.
    /// Once `halfmoves >= TIGHTEN_DTZ_HALFMOVES` in a win, the set tightens to minimum DTZ as a
    /// safety net against the 50-move draw. `None` when the position is not covered, has no legal
    /// move, has insufficient material or 150 halfmoves, or a needed table is missing.
    pub fn root_probe(&self, pos: &Chess) -> Option<RootProbe> {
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
        let tighten_dtz = best == 2 && pos.halfmoves() >= TIGHTEN_DTZ_HALFMOVES;
        let fastest = tighten_dtz
            .then(|| ranks.iter().filter(|k| k.0 == best).map(|k| k.1).min())
            .flatten();
        let kept = moves
            .into_iter()
            .zip(ranks)
            .filter(|&(_, (result, dtz))| {
                result == best && fastest.is_none_or(|min_dtz| dtz == min_dtz)
            })
            .map(|(m, _)| m)
            .collect();
        Some(RootProbe {
            moves: kept,
            rank: best,
        })
    }

    /// The moves that keep the best result the tables give under the 50-move rule, in the order of
    /// `legal_moves`.
    pub fn root_moves(&self, pos: &Chess) -> Option<Vec<Move>> {
        self.root_probe(pos).map(|probe| probe.moves)
    }

    /// The moves the search of the root is left with, given the ones `asked` for (`None`: all),
    /// plus the tablebase rank of the root when the tables covered it.
    pub fn root_filter_with_rank(
        &self,
        pos: &Chess,
        asked: Option<&[MoveId]>,
    ) -> (Option<Vec<MoveId>>, Option<i32>) {
        let Some(probe) = self.root_probe(pos) else {
            return (asked.map(<[MoveId]>::to_vec), None);
        };
        let allowed: Vec<MoveId> = probe.moves.iter().map(move_id).collect();
        let Some(asked) = asked else {
            return (Some(allowed), Some(probe.rank));
        };
        let both: Vec<MoveId> = asked
            .iter()
            .copied()
            .filter(|id| allowed.contains(id))
            .collect();
        let filtered = if both.is_empty() {
            asked.to_vec()
        } else {
            both
        };
        (Some(filtered), Some(probe.rank))
    }

    /// The moves the search of the root is left with, given the ones `asked` for (`None`: all).
    /// They are the asked ones among `root_moves`; if there is none, or the tables say nothing of
    /// the position, the asked ones.
    pub fn root_filter(&self, pos: &Chess, asked: Option<&[MoveId]>) -> Option<Vec<MoveId>> {
        self.root_filter_with_rank(pos, asked).0
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;
    use crate::board::{position_from_fen, uci_string, START_FEN};

    /// The three-piece tables of the repository.
    fn tables() -> EndgameTablebase {
        let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/syzygy");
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
    fn a_winning_capture_stays_among_the_moves_and_a_draw_does_not() {
        // Game FHRCwTDL, move 69: Qxa2 wins and zeroes the counter; Qb8 draws.
        let moves = root_moves("8/8/8/2k5/8/8/pQ5K/8 w - - 2 69").unwrap();
        assert!(moves.contains(&"b2a2".to_string()), "{moves:?}");
        assert!(!moves.contains(&"b2b8".to_string()), "{moves:?}");
    }

    #[test]
    fn a_winning_position_keeps_all_winning_moves_so_search_preserves_material() {
        // Game FHRCwTDL, move 65: both zeroing (`c1a3`) and non-zeroing winning moves stay allowed
        // so the search (with inner TB probing off) keeps both queens and mates quickly instead of
        // being forced into zeroing sacrifices.
        let moves = root_moves("6Q1/8/3k4/8/8/p7/7K/2Q5 w - - 3 65").unwrap();
        assert!(moves.contains(&"c1a3".to_string()), "{moves:?}");
        assert!(moves.contains(&"g8d8".to_string()), "{moves:?}");
        assert!(moves.len() > 1, "{moves:?}");
    }

    #[test]
    fn fifty_move_clock_degrades_late_wins_and_tightens_dtz_above_threshold() {
        // KRvK at 96 halfmoves cannot force mate inside the 50-move rule: rank drops from 2 to 1.
        let pos = position_from_fen("8/8/8/8/8/2k5/R7/4K3 w - - 96 1").unwrap();
        let probe = tables().root_probe(&pos).unwrap();
        assert_eq!(probe.rank, 1);

        // At 0 halfmoves, KRvK is a clean win (rank 2) and keeps non-blundering moves.
        let fresh = position_from_fen("8/8/8/8/8/2k5/R7/4K3 w - - 0 1").unwrap();
        let fresh_probe = tables().root_probe(&fresh).unwrap();
        assert_eq!(fresh_probe.rank, 2);
        assert!(fresh_probe.moves.len() > 1);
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
