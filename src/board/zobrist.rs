//! Deterministic compile-time Zobrist hashing keys for standard chess.
//!
//! Generated with SplitMix64 from a fixed seed, giving zero runtime initialization cost and
//! full independence from external crates.

use super::types::{CastlingRights, Color, File, Role, Square};

/// 64-bit Zobrist hash key of a position.
pub type Key = u64;

const fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

struct ZobristKeys {
    pieces: [[[u64; 64]; 6]; 2],
    castling: [u64; 16],
    ep_file: [u64; 8],
    white_turn: u64,
}

const KEYS: ZobristKeys = {
    let mut seed = 0xC4E5_5A1E_463B_9618u64;
    let mut pieces = [[[0u64; 64]; 6]; 2];
    let mut c = 0;
    while c < 2 {
        let mut r = 0;
        while r < 6 {
            let mut sq = 0;
            while sq < 64 {
                pieces[c][r][sq] = splitmix64(&mut seed);
                sq += 1;
            }
            r += 1;
        }
        c += 1;
    }
    let mut castling_bits = [0u64; 4];
    let mut i = 0;
    while i < 4 {
        castling_bits[i] = splitmix64(&mut seed);
        i += 1;
    }
    let mut castling = [0u64; 16];
    let mut mask = 0usize;
    while mask < 16 {
        let mut k = 0u64;
        if mask & CastlingRights::WK as usize != 0 {
            k ^= castling_bits[0];
        }
        if mask & CastlingRights::WQ as usize != 0 {
            k ^= castling_bits[1];
        }
        if mask & CastlingRights::BK as usize != 0 {
            k ^= castling_bits[2];
        }
        if mask & CastlingRights::BQ as usize != 0 {
            k ^= castling_bits[3];
        }
        castling[mask] = k;
        mask += 1;
    }
    let mut ep_file = [0u64; 8];
    let mut f = 0;
    while f < 8 {
        ep_file[f] = splitmix64(&mut seed);
        f += 1;
    }
    let white_turn = splitmix64(&mut seed);
    ZobristKeys {
        pieces,
        castling,
        ep_file,
        white_turn,
    }
};

#[inline(always)]
pub const fn piece_key(color: Color, role: Role, sq: Square) -> u64 {
    KEYS.pieces[color.index()][role.index()][sq.index()]
}

#[inline(always)]
pub const fn castling_key(rights: CastlingRights) -> u64 {
    KEYS.castling[(rights.bits() & 0x0F) as usize]
}

#[inline(always)]
pub const fn ep_file_key(file: File) -> u64 {
    KEYS.ep_file[file.index()]
}

#[inline(always)]
pub const fn turn_key() -> u64 {
    KEYS.white_turn
}
