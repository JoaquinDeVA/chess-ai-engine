//! Rules of the game for the search: a position with the history that repetitions need.
//!
//! The terminal test: checkmate, stalemate, insufficient material, a hundred halfmoves without a
//! capture or pawn move, and a position that has occurred three times. A move that would reach a
//! third occurrence ends nothing by itself: it is optional, and the search values it as any other.
//! Legal moves are listed in the order shakmaty generates them; among moves of equal value the
//! search plays the first.

use shakmaty::attacks::{king_attacks, knight_attacks, pawn_attacks, queen_attacks};
use shakmaty::fen::Fen;
use shakmaty::uci::UciMove;
use shakmaty::zobrist::{Zobrist64, ZobristValue};
use shakmaty::{
    Bitboard, CastlingMode, CastlingSide, Chess, Color, EnPassantMode, File, Move, MoveList,
    Position, Rank, Role, Square,
};

mod noisy;
mod tactics;

pub use noisy::noisy_moves;
pub use tactics::{gives_check, is_noisy, least_valuable_attacker, piece_value};

/// The FEN of the starting position.
pub const START_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

/// Key of a position in the transposition table: its Zobrist hash (placement, side to move,
/// castling rights, legal en passant square). The move counters are not part of it, so the same
/// position reached by two move orders shares its entry; the search guards the fifty-move clock.
pub type Key = u64;

/// The result of a finished game.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    Won(Color),
    Drawn,
}

/// Zobrist hash of the position (no counters), counting an en passant square only if it is legal.
pub fn zobrist(pos: &Chess) -> Key {
    pos.zobrist_hash::<Zobrist64>(EnPassantMode::Legal).0
}

/// Zobrist hash of the position after the legal move `m`, from the hash `current` of `pos`: the
/// terms the move changes are toggled. The board is only copied after a double pawn push next to
/// an enemy pawn, to ask whether capturing en passant is legal.
pub fn zobrist_after(pos: &Chess, current: Key, m: &Move) -> Key {
    let turn = pos.turn();
    let piece = |square, role: Role, color| Zobrist64::zobrist_for_piece(square, role.of(color)).0;
    let mut key = current ^ Zobrist64::zobrist_for_white_turn().0;
    if let Some(square) = pos.legal_ep_square() {
        key ^= Zobrist64::zobrist_for_en_passant_file(square.file()).0;
    }
    // The squares whose castling rook loses its right, and whether the king moves.
    let (touched, king_moves) = match *m {
        Move::Normal {
            role,
            from,
            capture,
            to,
            promotion,
        } => {
            key ^= piece(from, role, turn) ^ piece(to, promotion.unwrap_or(role), turn);
            if let Some(capture) = capture {
                key ^= piece(to, capture, !turn);
            }
            if role == Role::Pawn && Square::abs_diff(from, to) == 16 {
                let skipped = Square::from_coords(
                    from.file(),
                    Rank::new((from.rank() as u32 + to.rank() as u32) / 2),
                );
                let board = pos.board();
                if (pawn_attacks(turn, skipped) & board.pawns() & board.by_color(!turn)).any() {
                    let mut child = pos.clone();
                    child.play_unchecked(*m);
                    if let Some(square) = child.legal_ep_square() {
                        key ^= Zobrist64::zobrist_for_en_passant_file(square.file()).0;
                    }
                }
            }
            (
                Bitboard::from(from) | Bitboard::from(to),
                role == Role::King,
            )
        }
        Move::EnPassant { from, to } => {
            let captured = Square::from_coords(to.file(), from.rank());
            key ^= piece(from, Role::Pawn, turn)
                ^ piece(to, Role::Pawn, turn)
                ^ piece(captured, Role::Pawn, !turn);
            (Bitboard::EMPTY, false)
        }
        Move::Castle { king, rook } => {
            let side = CastlingSide::from_king_side(rook.file() > king.file());
            key ^= piece(king, Role::King, turn)
                ^ piece(side.king_to(turn), Role::King, turn)
                ^ piece(rook, Role::Rook, turn)
                ^ piece(side.rook_to(turn), Role::Rook, turn);
            (Bitboard::EMPTY, true)
        }
        Move::Put { .. } => unreachable!("standard chess has no drops"),
    };
    let castles = pos.castles();
    if castles.castling_rights().any() {
        for color in Color::ALL {
            for side in CastlingSide::ALL {
                let lost = castles
                    .rook(color, side)
                    .is_some_and(|rook| touched.contains(rook) || (king_moves && color == turn));
                if lost {
                    key ^= Zobrist64::zobrist_for_castling_right(color, side).0;
                }
            }
        }
    }
    key
}

/// Identity of a move by its squares and promotion (as `chess.Move` compares moves), a number
/// that orders like the UCI string (`e2e4` < `e7e8q`). Captured pieces do not count. It is
/// `(from · 64 + to) · 8 + promotion`: 15 bits, so it fits in a `u16`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MoveId(u16);

impl MoveId {
    /// Above every id a move can have (the largest is `h8h8` with the last promotion code, 32765).
    pub const MAX: MoveId = MoveId(64 * 64 * 8 - 1);

    /// The id as the number it is made of, to pack it.
    pub const fn bits(self) -> u16 {
        self.0
    }

    /// The id that `bits` came from.
    pub const fn from_bits(bits: u16) -> MoveId {
        MoveId(bits)
    }

    /// Index of the pair `(from, to)` in `0..4096`: the id without the promotion.
    pub const fn square_pair(self) -> usize {
        (self.0 >> PROMOTION_BITS) as usize
    }
}

/// Bits of a `MoveId` that hold the promotion, below the pair of squares.
const PROMOTION_BITS: u32 = 3;

pub fn move_id(m: &Move) -> MoveId {
    let (from, to, promotion) = match *m {
        Move::Normal {
            from,
            to,
            promotion,
            ..
        } => (from, to, promotion),
        Move::EnPassant { from, to } => (from, to, None),
        Move::Castle { king, rook } => {
            let file = if rook.file() > king.file() { 6 } else { 2 };
            let to = Square::from_coords(File::new(file), king.rank());
            (king, to, None)
        }
        Move::Put { to, .. } => (to, to, None),
    };
    let promo = match promotion {
        None => 0,
        Some(Role::Bishop) => 1,
        Some(Role::Knight) => 2,
        Some(Role::Queen) => 3,
        Some(Role::Rook) => 4,
        Some(_) => 5,
    };
    let square = |s: Square| (s.file() as u16) * 8 + s.rank() as u16;
    MoveId((((square(from) * 64) + square(to)) << PROMOTION_BITS) + promo)
}

/// UCI string of a move (castling as the king's two-square move).
pub fn uci_string(m: &Move) -> String {
    UciMove::from_move(*m, CastlingMode::Standard).to_string()
}

/// Legal moves of a position in the order shakmaty generates them: en passant, pawns, knights,
/// bishops, rooks, queens, king and castling, each from the lowest square to the highest.
/// Among moves of equal value the search plays the first.
pub fn legal_moves(pos: &Chess) -> MoveList {
    pos.legal_moves()
}

/// Whether the side to move, which must not be in check, has some legal move. Most positions are
/// settled by a pawn push, a knight move or a king step, without generating the moves.
pub fn has_legal_move(pos: &Chess) -> bool {
    let board = pos.board();
    let us = pos.turn();
    let ours = board.by_color(us);
    let occupied = board.occupied();
    let king = board
        .king_of(us)
        .expect("a position has a king of each side");
    // A pinned piece is the first one on a line from its king, so the others are free to move.
    let free = ours & !queen_attacks(king, occupied) & !Bitboard::from_square(king);
    let pawns = free & board.pawns();
    let pushed = match us {
        Color::White => Bitboard(pawns.0 << 8),
        Color::Black => Bitboard(pawns.0 >> 8),
    };
    if (pushed & !occupied).any() {
        return true;
    }
    if (free & board.knights())
        .into_iter()
        .any(|from| (knight_attacks(from) & !ours).any())
    {
        return true;
    }
    let without_king = occupied ^ Bitboard::from_square(king);
    (king_attacks(king) & !ours)
        .into_iter()
        .any(|to| board.attacks_to(to, !us, without_king).is_empty())
        || !pos.legal_moves().is_empty()
}

/// Position of a FEN string.
pub fn position_from_fen(fen: &str) -> Result<Chess, String> {
    let parsed: Fen = fen
        .parse()
        .map_err(|e| format!("invalid FEN {fen:?}: {e}"))?;
    parsed
        .into_position(CastlingMode::Standard)
        .or_else(shakmaty::PositionError::ignore_too_much_material)
        .or_else(|e: shakmaty::PositionError<Chess>| e.ignore_impossible_check())
        .map_err(|e| format!("illegal position {fen:?}: {e}"))
}

/// The move with the given UCI string, if it is legal in `pos`.
pub fn parse_move(pos: &Chess, uci: &str) -> Result<Move, String> {
    let parsed: UciMove = uci
        .parse()
        .map_err(|e| format!("invalid UCI move {uci:?}: {e}"))?;
    parsed
        .to_move(pos)
        .map_err(|_| format!("illegal move {uci} in {}", fen_of(pos)))
}

/// FEN of a position.
pub fn fen_of(pos: &Chess) -> String {
    Fen::from_position(pos, EnPassantMode::Legal).to_string()
}

/// A position together with the keys of the positions since the last irreversible move.
#[derive(Clone)]
pub struct GameState {
    pos: Chess,
    keys: Vec<Key>,
    irreversible_from: usize,
    has_repeated: bool,
    undo_stack: Vec<Undo>,
}

#[derive(Clone)]
struct Undo {
    pos: Chess,
    irreversible_from: usize,
    has_repeated: bool,
}

impl GameState {
    /// A state whose history is just the position itself.
    pub fn new(pos: Chess) -> GameState {
        GameState {
            keys: vec![zobrist(&pos)],
            pos,
            irreversible_from: 0,
            has_repeated: false,
            undo_stack: Vec::new(),
        }
    }

    /// The state reached from `root_fen` by playing `moves` (UCI), with the history of the game.
    pub fn from_moves(root_fen: &str, moves: &[String]) -> Result<GameState, String> {
        let mut state = GameState::new(position_from_fen(root_fen)?);
        state.play_moves(moves)?;
        Ok(state)
    }

    /// Play `moves` (UCI) as moves of the game: part of its history, not to be taken back.
    pub fn play_moves(&mut self, moves: &[String]) -> Result<(), String> {
        for uci in moves {
            let m = parse_move(&self.pos, uci)?;
            self.apply(m);
        }
        self.undo_stack.clear();
        Ok(())
    }

    /// The position.
    pub fn pos(&self) -> &Chess {
        &self.pos
    }

    /// Side to move.
    pub fn turn(&self) -> Color {
        self.pos.turn()
    }

    /// Key for the transposition table.
    pub fn key(&self) -> Key {
        *self.keys.last().expect("the history is never empty")
    }

    /// Whether some position of the history since the last irreversible move occurred twice.
    pub fn has_repeated(&self) -> bool {
        self.has_repeated
    }

    /// Play a legal move, extending the history.
    pub fn apply(&mut self, m: Move) {
        let key = zobrist_after(&self.pos, self.keys[self.keys.len() - 1], &m);
        self.apply_keyed(m, key);
    }

    /// Like apply, with the key after the move already computed (`key` must be that of the
    /// position after `m`; debug builds check it).
    pub fn apply_keyed(&mut self, m: Move, key: Key) {
        let rights = self.pos.castles().castling_rights();
        let had_legal_ep = self.pos.legal_ep_square().is_some();
        let previous = self.pos.clone();
        let zeroing = m.role() == Role::Pawn || m.is_capture();
        self.pos.play_unchecked(m);
        debug_assert_eq!(
            key,
            zobrist(&self.pos),
            "the key is not that of the position"
        );
        let irreversible =
            zeroing || had_legal_ep || self.pos.castles().castling_rights() != rights;
        self.push(previous, key, irreversible);
    }

    /// Pass the turn (a null move): the same position with the other side to move and no en passant
    /// square. It extends the history like a reversible move. Must not be used when the side to
    /// move is in check.
    pub fn apply_null(&mut self) {
        // The side to move changes and the en passant square, hashed only if legal, goes.
        let mut key = self.key() ^ Zobrist64::zobrist_for_white_turn().0;
        if let Some(square) = self.pos.legal_ep_square() {
            key ^= Zobrist64::zobrist_for_en_passant_file(square.file()).0;
        }
        let passed = self
            .pos
            .clone()
            .swap_turn()
            .or_else(shakmaty::PositionError::ignore_too_much_material)
            .expect("a null move is only played when the side to move is not in check");
        let previous = std::mem::replace(&mut self.pos, passed);
        self.push(previous, key, false);
    }

    /// Extend the history with `key`, the position after a move from `previous`; an irreversible
    /// move starts the history over.
    fn push(&mut self, previous: Chess, key: Key, irreversible: bool) {
        self.undo_stack.push(Undo {
            pos: previous,
            irreversible_from: self.irreversible_from,
            has_repeated: self.has_repeated,
        });
        if irreversible {
            self.irreversible_from = self.keys.len();
            self.has_repeated = false;
        } else {
            self.has_repeated = self.has_repeated || self.occurred_before(key);
        }
        self.keys.push(key);
    }

    /// Whether `key`, the position about to follow the last of the history, is already in it. Every
    /// ply changes the side to move, which the key includes, so only every second position back
    /// can match.
    fn occurred_before(&self, key: Key) -> bool {
        self.keys[self.irreversible_from..]
            .iter()
            .rev()
            .skip(1)
            .step_by(2)
            .any(|&k| k == key)
    }

    /// Take back the last move played with [`GameState::apply`] or [`GameState::apply_null`].
    pub fn undo(&mut self) {
        self.keys.pop();
        let previous = self.undo_stack.pop().expect("undo without a move");
        self.pos = previous.pos;
        self.irreversible_from = previous.irreversible_from;
        self.has_repeated = previous.has_repeated;
    }

    /// Whether the game is over and who won, given the legal moves of the position.
    ///
    /// `None`: not over.
    pub fn outcome(&self, moves: &[Move]) -> Option<Outcome> {
        if moves.is_empty() {
            return Some(if self.pos.is_check() {
                Outcome::Won(!self.pos.turn())
            } else {
                Outcome::Drawn
            });
        }
        self.drawn_by_rule().then_some(Outcome::Drawn)
    }

    /// Like [`GameState::outcome`] for a side to move that is not in check, which can only draw,
    /// without listing its moves.
    pub fn is_drawn_out_of_check(&self) -> bool {
        !has_legal_move(&self.pos) || self.drawn_by_rule()
    }

    /// Draws that do not depend on the legal moves.
    fn drawn_by_rule(&self) -> bool {
        self.pos.is_insufficient_material()
            || self.pos.halfmoves() >= 100
            || self.occurred_three_times()
    }

    /// Whether the current position has occurred three times.
    fn occurred_three_times(&self) -> bool {
        // Without a repeated position nothing can occur three times.
        if !self.has_repeated {
            return false;
        }
        let current = self.key();
        let history = &self.keys[self.irreversible_from..];
        history.iter().filter(|&&k| k == current).count() >= 3
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state(fen: &str) -> GameState {
        GameState::new(position_from_fen(fen).unwrap())
    }

    fn outcome_of(s: &GameState) -> Option<Outcome> {
        s.outcome(&legal_moves(s.pos()))
    }

    #[test]
    fn a_null_move_works_with_more_material_than_a_game_allows() {
        let mut s = state("4k3/8/8/8/8/8/PPPPPPPP/QQQQKQQQ w - - 0 1");
        let before = s.key();
        s.apply_null();
        assert_eq!(s.turn(), Color::Black);
        assert_eq!(s.key(), zobrist(s.pos()));
        s.undo();
        assert_eq!(s.key(), before);
    }

    #[test]
    fn the_key_that_follows_the_moves_is_the_one_computed_from_scratch() {
        // Playouts that take the move at a fixed stride, with a null move now and then.
        let fens = [
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            START_FEN,
        ];
        let mut checked = 0;
        // Every move of every position met: castlings, en passant captures and promotions seen.
        let mut seen = [0usize; 3];
        for fen in fens {
            for stride in 1..8 {
                let mut s = GameState::new(position_from_fen(fen).unwrap());
                for ply in 0..80 {
                    let moves = legal_moves(s.pos());
                    if moves.is_empty() {
                        break;
                    }
                    for m in &moves {
                        let mut child = s.pos().clone();
                        child.play_unchecked(*m);
                        let after = zobrist_after(s.pos(), s.key(), m);
                        assert_eq!(
                            after,
                            zobrist(&child),
                            "{fen} stride {stride} ply {ply} {m}"
                        );
                        seen[0] += usize::from(m.is_castle());
                        seen[1] += usize::from(m.is_en_passant());
                        seen[2] += usize::from(m.is_promotion());
                    }
                    if ply % 11 == 10 && !s.pos().is_check() {
                        s.apply_null();
                    } else {
                        s.apply(moves[(ply * stride + stride) % moves.len()]);
                    }
                    let key = s.key();
                    assert_eq!(key, zobrist(s.pos()), "{fen} stride {stride} ply {ply}");
                    checked += 1;
                }
            }
        }
        assert!(checked > 1000);
        assert!(seen.iter().all(|&count| count > 0), "{seen:?}");
    }

    #[test]
    fn the_short_tests_agree_with_the_moves_and_with_playing_them() {
        // Playouts as above, plus stalemates and discovered checks to start from.
        let fens = [
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1",
            "k7/P7/1K6/8/8/8/8/8 b - - 0 1",
            "4k3/8/8/8/4N3/8/8/4R1K1 w - - 0 1",
            "7k/8/8/4P3/3P4/8/1B6/K7 w - - 0 1",
        ];
        let (mut checks, mut stalemates) = (0, 0);
        for fen in fens {
            for stride in 1..24 {
                let mut s = state(fen);
                for ply in 0..80 {
                    let moves = legal_moves(s.pos());
                    if !s.pos().is_check() {
                        assert_eq!(has_legal_move(s.pos()), !moves.is_empty(), "{fen}");
                        stalemates += usize::from(moves.is_empty());
                    }
                    for m in &moves {
                        let mut after = s.pos().clone();
                        after.play_unchecked(*m);
                        assert_eq!(gives_check(s.pos(), m), after.is_check(), "{fen} {m:?}");
                        checks += usize::from(after.is_check());
                    }
                    if moves.is_empty() {
                        break;
                    }
                    s.apply(moves[(ply * stride + stride) % moves.len()]);
                }
            }
        }
        assert!(checks > 100 && stalemates > 0, "{checks} {stalemates}");
    }

    #[test]
    fn mate_stalemate_and_insufficient_material() {
        assert_eq!(
            outcome_of(&state("R5k1/5ppp/8/8/8/8/5PPP/6K1 b - - 0 1")),
            Some(Outcome::Won(Color::White))
        );
        assert_eq!(
            outcome_of(&state("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")),
            Some(Outcome::Drawn)
        );
        assert_eq!(
            outcome_of(&state("7k/8/6K1/8/8/8/8/N7 w - - 0 1")),
            Some(Outcome::Drawn)
        );
        assert_eq!(outcome_of(&state("7k/8/6K1/8/8/8/8/R7 w - - 0 1")), None);
    }

    #[test]
    fn the_fifty_move_claim_needs_a_hundred_halfmoves_and_a_legal_move() {
        assert_eq!(outcome_of(&state("7k/8/6K1/8/8/8/8/R7 w - - 99 80")), None);
        assert_eq!(
            outcome_of(&state("7k/8/6K1/8/8/8/8/R7 w - - 100 80")),
            Some(Outcome::Drawn)
        );
        // checkmate wins over the clock
        assert_eq!(
            outcome_of(&state("R5k1/5ppp/8/8/8/8/5PPP/6K1 b - - 100 80")),
            Some(Outcome::Won(Color::White))
        );
    }

    #[test]
    fn threefold_repetition_ends_the_game_at_the_third_occurrence() {
        let shuffle: Vec<String> = "g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1 f6g8"
            .split(' ')
            .map(String::from)
            .collect();
        let start = START_FEN;
        let after_seven = GameState::from_moves(start, &shuffle[..7]).unwrap();
        // f6g8 would reach the start a third time, but until it is played the game goes on
        assert_eq!(outcome_of(&after_seven), None);
        let after_eight = GameState::from_moves(start, &shuffle).unwrap();
        assert_eq!(outcome_of(&after_eight), Some(Outcome::Drawn));
        let after_four = GameState::from_moves(start, &shuffle[..4]).unwrap();
        assert_eq!(outcome_of(&after_four), None);
    }

    #[test]
    fn a_null_move_extends_the_history_like_a_reversible_move() {
        let mut s = state(START_FEN);
        let before = s.key();
        s.apply_null();
        assert_eq!(s.turn(), Color::Black);
        assert_ne!(s.key(), before);
        // passing twice in a row repeats the first position
        s.apply_null();
        assert_eq!(s.key(), before);
        let moves = legal_moves(s.pos());
        assert!(
            s.outcome(&moves).is_none(),
            "two occurrences are not yet a draw"
        );
        s.undo();
        s.undo();
        assert_eq!(s.key(), before);
    }

    #[test]
    fn a_null_move_does_not_advance_the_fifty_move_clock() {
        let mut s = state("4k3/8/8/8/8/8/8/R3K3 w - - 40 60");
        s.apply_null();
        assert_eq!(s.pos().halfmoves(), 40);
    }

    #[test]
    fn apply_and_undo_restore_the_history() {
        let mut s = state(START_FEN);
        let before = s.key();
        let m = parse_move(s.pos(), "g1f3").unwrap();
        s.apply(m);
        assert_ne!(s.key(), before);
        s.undo();
        assert_eq!(s.key(), before);
    }
}
