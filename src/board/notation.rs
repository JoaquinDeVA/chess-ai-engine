//! Standard chess FEN and UCI notation parsing and formatting.

use super::movegen::legal_moves;
use super::mv::Move;
use super::position::Position;
use super::types::{CastlingRights, CastlingSide, Color, File, Piece, Rank, Role, Square};

/// FEN of the standard starting position.
pub const START_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

/// Parse a 4- or 6-field standard chess FEN into a [`Position`].
///
/// Accepts extra material (>32 pieces) and impossible checks (e.g., side not to move already in
/// check) to match existing test positions.
pub fn position_from_fen(fen: &str) -> Result<Position, String> {
    let err = |msg: &str| format!("invalid FEN {fen:?}: {msg}");
    let fields: Vec<&str> = fen.split_whitespace().collect();
    if fields.len() != 4 && fields.len() != 6 {
        return Err(err("expected 4 or 6 fields"));
    }

    // 1. Piece placement.
    let mut mailbox = [None; 64];
    let mut rank_idx = 7i32;
    let mut white_kings = 0usize;
    let mut black_kings = 0usize;
    for rank_str in fields[0].split('/') {
        if rank_idx < 0 {
            return Err(err("too many ranks"));
        }
        let mut file_idx = 0usize;
        for ch in rank_str.chars() {
            if let Some(skip) = ch.to_digit(10) {
                if skip == 0 || skip > 8 {
                    return Err(err("invalid empty count"));
                }
                file_idx += skip as usize;
            } else if let Some(piece) = Piece::from_char(ch) {
                if file_idx >= 8 {
                    return Err(err("rank overflow"));
                }
                match piece {
                    Piece::WhiteKing => white_kings += 1,
                    Piece::BlackKing => black_kings += 1,
                    _ => {}
                }
                mailbox[rank_idx as usize * 8 + file_idx] = Some(piece);
                file_idx += 1;
            } else {
                return Err(err("invalid piece character"));
            }
        }
        if file_idx != 8 {
            return Err(err("rank does not have 8 files"));
        }
        rank_idx -= 1;
    }
    if rank_idx != -1 {
        return Err(err("expected 8 ranks"));
    }
    if white_kings != 1 || black_kings != 1 {
        return Err(format!("illegal position {fen:?}: missing or extra king"));
    }

    // 2. Side to move.
    let turn = match fields[1] {
        "w" => Color::White,
        "b" => Color::Black,
        _ => return Err(err("invalid side to move")),
    };

    // 3. Castling rights (standard chess: ignore rights without matching king/rook).
    let mut castling = CastlingRights::EMPTY;
    if fields[2] != "-" {
        for ch in fields[2].chars() {
            let (color, side) = match ch {
                'K' => (Color::White, CastlingSide::KingSide),
                'Q' => (Color::White, CastlingSide::QueenSide),
                'k' => (Color::Black, CastlingSide::KingSide),
                'q' => (Color::Black, CastlingSide::QueenSide),
                _ => return Err(err("invalid castling rights")),
            };
            let expected_king = match color {
                Color::White => Square::E1,
                Color::Black => Square::E8,
            };
            if mailbox[expected_king.index()] == Some(Piece::new(color, Role::King))
                && mailbox[side.rook_from(color).index()] == Some(Piece::new(color, Role::Rook))
            {
                castling = castling.with(color, side);
            }
        }
    }

    // 4. En passant square.
    let ep_square = if fields[3] == "-" {
        None
    } else {
        let sq: Square = fields[3].parse().map_err(|()| err("invalid ep square"))?;
        let expected_rank = match turn {
            Color::White => Rank::Sixth,
            Color::Black => Rank::Third,
        };
        if sq.rank() != expected_rank {
            return Err(err("en passant square on wrong rank"));
        }
        Some(sq)
    };

    // 5..6. Halfmove clock & fullmove number.
    let (halfmoves, fullmoves) = if fields.len() == 6 {
        let hm = fields[4]
            .parse::<u32>()
            .map_err(|_| err("invalid halfmove clock"))?;
        let fm = fields[5]
            .parse::<u32>()
            .map_err(|_| err("invalid fullmove number"))?;
        (hm, fm.max(1))
    } else {
        (0, 1)
    };

    Ok(Position::from_parts(
        mailbox, turn, castling, ep_square, halfmoves, fullmoves,
    ))
}

/// First four FEN fields (`placement turn castling legal_ep`), used for opening book lookup.
pub fn fen_key_of(pos: &Position) -> String {
    let mut out = String::with_capacity(64);
    for rank in (0..8).rev() {
        if rank < 7 {
            out.push('/');
        }
        let mut empty = 0u8;
        for file in 0..8 {
            let sq = Square::ALL[rank * 8 + file];
            match pos.piece_at(sq) {
                Some(piece) => {
                    if empty > 0 {
                        out.push((b'0' + empty) as char);
                        empty = 0;
                    }
                    out.push(piece.to_char());
                }
                None => empty += 1,
            }
        }
        if empty > 0 {
            out.push((b'0' + empty) as char);
        }
    }
    out.push(' ');
    out.push(match pos.turn() {
        Color::White => 'w',
        Color::Black => 'b',
    });
    out.push(' ');
    let rights = pos.castling();
    if rights.is_empty() {
        out.push('-');
    } else {
        if rights.has(Color::White, CastlingSide::KingSide) {
            out.push('K');
        }
        if rights.has(Color::White, CastlingSide::QueenSide) {
            out.push('Q');
        }
        if rights.has(Color::Black, CastlingSide::KingSide) {
            out.push('k');
        }
        if rights.has(Color::Black, CastlingSide::QueenSide) {
            out.push('q');
        }
    }
    out.push(' ');
    match pos.legal_ep_square() {
        Some(sq) => {
            out.push(sq.file().to_char());
            out.push(sq.rank().to_char());
        }
        None => out.push('-'),
    }
    out
}

/// Full 6-field FEN of `pos`, emitting the en passant square only when capture is legal.
pub fn fen_of(pos: &Position) -> String {
    let mut out = fen_key_of(pos);
    out.push(' ');
    out.push_str(&pos.halfmoves().to_string());
    out.push(' ');
    out.push_str(&pos.fullmoves().to_string());
    out
}

/// UCI string of `m` (e.g. `e2e4`, `e7e8q`, `e1g1`).
pub fn uci_string(m: Move) -> String {
    let mut out = String::with_capacity(5);
    let from = m.from();
    let to = m.to();
    out.push(from.file().to_char());
    out.push(from.rank().to_char());
    out.push(to.file().to_char());
    out.push(to.rank().to_char());
    if let Some(promo) = m.promotion() {
        out.push(promo.to_char());
    }
    out
}

/// Parse a UCI move string and return the matching legal move in `pos`.
pub fn parse_move(pos: &Position, uci: &str) -> Result<Move, String> {
    let bytes = uci.as_bytes();
    if bytes.len() != 4 && bytes.len() != 5 {
        return Err(format!("invalid UCI move {uci:?}"));
    }
    let from_f =
        File::from_char(bytes[0] as char).ok_or_else(|| format!("invalid UCI move {uci:?}"))?;
    let from_r =
        Rank::from_char(bytes[1] as char).ok_or_else(|| format!("invalid UCI move {uci:?}"))?;
    let to_f =
        File::from_char(bytes[2] as char).ok_or_else(|| format!("invalid UCI move {uci:?}"))?;
    let to_r =
        Rank::from_char(bytes[3] as char).ok_or_else(|| format!("invalid UCI move {uci:?}"))?;
    let promo = if bytes.len() == 5 {
        let role = match bytes[4] as char {
            'n' => Role::Knight,
            'b' => Role::Bishop,
            'r' => Role::Rook,
            'q' => Role::Queen,
            _ => return Err(format!("invalid UCI move {uci:?}")),
        };
        Some(role)
    } else {
        None
    };
    let from = Square::from_coords(from_f, from_r);
    let to = Square::from_coords(to_f, to_r);
    legal_moves(pos)
        .into_iter()
        .find(|m| m.from() == from && m.to() == to && m.promotion() == promo)
        .ok_or_else(|| format!("illegal move {uci} in {}", fen_of(pos)))
}
