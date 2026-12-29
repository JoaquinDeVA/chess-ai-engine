//! Precomputed attack tables and ray helpers for standard chess.
//!
//! Pawn, knight, king, `between`, and `line` tables are computed at compile time. Sliding piece
//! attacks use hardware BMI2 `_pext_u64` on `x86_64` targets with `bmi2` enabled (including the
//! default `x86-64-v3` profile), and portable magic bitboards on all other targets.

use std::sync::LazyLock;

use super::types::{Bitboard, Color, Square};

const fn compute_pawn_attacks(color: Color) -> [Bitboard; 64] {
    let mut table = [Bitboard::EMPTY; 64];
    let mut sq = 0usize;
    while sq < 64 {
        let rank = (sq / 8) as i32;
        let file = (sq % 8) as i32;
        let dr = match color {
            Color::White => 1,
            Color::Black => -1,
        };
        let nr = rank + dr;
        let mut mask = 0u64;
        if nr >= 0 && nr < 8 {
            if file > 0 {
                mask |= 1u64 << (nr * 8 + file - 1);
            }
            if file < 7 {
                mask |= 1u64 << (nr * 8 + file + 1);
            }
        }
        table[sq] = Bitboard(mask);
        sq += 1;
    }
    table
}

const fn compute_knight_attacks() -> [Bitboard; 64] {
    const DELTAS: [(i32, i32); 8] = [
        (-2, -1),
        (-2, 1),
        (-1, -2),
        (-1, 2),
        (1, -2),
        (1, 2),
        (2, -1),
        (2, 1),
    ];
    let mut table = [Bitboard::EMPTY; 64];
    let mut sq = 0usize;
    while sq < 64 {
        let rank = (sq / 8) as i32;
        let file = (sq % 8) as i32;
        let mut mask = 0u64;
        let mut i = 0;
        while i < DELTAS.len() {
            let nr = rank + DELTAS[i].0;
            let nf = file + DELTAS[i].1;
            if nr >= 0 && nr < 8 && nf >= 0 && nf < 8 {
                mask |= 1u64 << (nr * 8 + nf);
            }
            i += 1;
        }
        table[sq] = Bitboard(mask);
        sq += 1;
    }
    table
}

const fn compute_king_attacks() -> [Bitboard; 64] {
    let mut table = [Bitboard::EMPTY; 64];
    let mut sq = 0usize;
    while sq < 64 {
        let rank = (sq / 8) as i32;
        let file = (sq % 8) as i32;
        let mut mask = 0u64;
        let mut dr = -1;
        while dr <= 1 {
            let mut df = -1;
            while df <= 1 {
                if dr != 0 || df != 0 {
                    let nr = rank + dr;
                    let nf = file + df;
                    if nr >= 0 && nr < 8 && nf >= 0 && nf < 8 {
                        mask |= 1u64 << (nr * 8 + nf);
                    }
                }
                df += 1;
            }
            dr += 1;
        }
        table[sq] = Bitboard(mask);
        sq += 1;
    }
    table
}

const fn step_sign(d: i32) -> i32 {
    if d > 0 {
        1
    } else if d < 0 {
        -1
    } else {
        0
    }
}

const fn compute_between() -> [[Bitboard; 64]; 64] {
    let mut table = [[Bitboard::EMPTY; 64]; 64];
    let mut a = 0usize;
    while a < 64 {
        let ar = (a / 8) as i32;
        let af = (a % 8) as i32;
        let mut b = 0usize;
        while b < 64 {
            let br = (b / 8) as i32;
            let bf = (b % 8) as i32;
            let dr = br - ar;
            let df = bf - af;
            let aligned = dr == 0 || df == 0 || dr.abs() == df.abs();
            if a != b && aligned {
                let sr = step_sign(dr);
                let sf = step_sign(df);
                let mut r = ar + sr;
                let mut f = af + sf;
                let mut mask = 0u64;
                while r != br || f != bf {
                    mask |= 1u64 << (r * 8 + f);
                    r += sr;
                    f += sf;
                }
                table[a][b] = Bitboard(mask);
            }
            b += 1;
        }
        a += 1;
    }
    table
}

const fn compute_line() -> [[Bitboard; 64]; 64] {
    let mut table = [[Bitboard::EMPTY; 64]; 64];
    let mut a = 0usize;
    while a < 64 {
        let ar = (a / 8) as i32;
        let af = (a % 8) as i32;
        let mut b = 0usize;
        while b < 64 {
            let br = (b / 8) as i32;
            let bf = (b % 8) as i32;
            let dr = br - ar;
            let df = bf - af;
            let aligned = dr == 0 || df == 0 || dr.abs() == df.abs();
            if a != b && aligned {
                let sr = step_sign(dr);
                let sf = step_sign(df);
                let mut mask = 0u64;
                let mut r = ar;
                let mut f = af;
                while r >= 0 && r < 8 && f >= 0 && f < 8 {
                    mask |= 1u64 << (r * 8 + f);
                    r += sr;
                    f += sf;
                }
                r = ar - sr;
                f = af - sf;
                while r >= 0 && r < 8 && f >= 0 && f < 8 {
                    mask |= 1u64 << (r * 8 + f);
                    r -= sr;
                    f -= sf;
                }
                table[a][b] = Bitboard(mask);
            }
            b += 1;
        }
        a += 1;
    }
    table
}

const PAWN_ATTACKS: [[Bitboard; 64]; 2] = [
    compute_pawn_attacks(Color::White),
    compute_pawn_attacks(Color::Black),
];
const KNIGHT_ATTACKS: [Bitboard; 64] = compute_knight_attacks();
const KING_ATTACKS: [Bitboard; 64] = compute_king_attacks();
static BETWEEN: [[Bitboard; 64]; 64] = compute_between();
static LINE: [[Bitboard; 64]; 64] = compute_line();

const ROOK_DIRS: [(i32, i32); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
const BISHOP_DIRS: [(i32, i32); 4] = [(-1, -1), (-1, 1), (1, -1), (1, 1)];

const fn compute_rays(dirs: [(i32, i32); 4]) -> [Bitboard; 64] {
    let mut table = [Bitboard::EMPTY; 64];
    let mut sq = 0usize;
    while sq < 64 {
        let rank = (sq / 8) as i32;
        let file = (sq % 8) as i32;
        let mut mask = 0u64;
        let mut i = 0;
        while i < 4 {
            let (dr, df) = dirs[i];
            let mut r = rank + dr;
            let mut f = file + df;
            while r >= 0 && r < 8 && f >= 0 && f < 8 {
                mask |= 1u64 << (r * 8 + f);
                r += dr;
                f += df;
            }
            i += 1;
        }
        table[sq] = Bitboard(mask);
        sq += 1;
    }
    table
}

static ROOK_RAYS: [Bitboard; 64] = compute_rays(ROOK_DIRS);
static BISHOP_RAYS: [Bitboard; 64] = compute_rays(BISHOP_DIRS);

fn relevant_mask(sq: usize, dirs: &[(i32, i32); 4]) -> u64 {
    let rank = (sq / 8) as i32;
    let file = (sq % 8) as i32;
    let mut mask = 0u64;
    for &(dr, df) in dirs {
        let mut r = rank + dr;
        let mut f = file + df;
        while (0..8).contains(&r) && (0..8).contains(&f) {
            let nr = r + dr;
            let nf = f + df;
            if (0..8).contains(&nr) && (0..8).contains(&nf) {
                mask |= 1u64 << (r * 8 + f);
            }
            r = nr;
            f = nf;
        }
    }
    mask
}

fn slider_attacks_slow(sq: usize, occ: u64, dirs: &[(i32, i32); 4]) -> Bitboard {
    let rank = (sq / 8) as i32;
    let file = (sq % 8) as i32;
    let mut mask = 0u64;
    for &(dr, df) in dirs {
        let mut r = rank + dr;
        let mut f = file + df;
        while (0..8).contains(&r) && (0..8).contains(&f) {
            let bit = 1u64 << (r * 8 + f);
            mask |= bit;
            if occ & bit != 0 {
                break;
            }
            r += dr;
            f += df;
        }
    }
    Bitboard(mask)
}

#[cfg(test)]
#[inline(always)]
fn rook_mask(sq: usize) -> u64 {
    relevant_mask(sq, &ROOK_DIRS)
}

#[cfg(test)]
#[inline(always)]
fn bishop_mask(sq: usize) -> u64 {
    relevant_mask(sq, &BISHOP_DIRS)
}

#[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
mod sliders {
    use super::*;
    use std::mem::MaybeUninit;
    use std::ptr::addr_of_mut;

    const TOTAL_ATTACKS: usize = 102_400 + 5_248;

    #[derive(Clone, Copy)]
    struct Entry {
        mask: u64,
        offset: u32,
    }

    struct Tables {
        rook: [Entry; 64],
        bishop: [Entry; 64],
        attacks: [Bitboard; TOTAL_ATTACKS],
    }

    fn init_group(
        entries: &mut [Entry; 64],
        attacks: &mut [MaybeUninit<Bitboard>; TOTAL_ATTACKS],
        cursor: &mut usize,
        dirs: &[(i32, i32); 4],
    ) {
        for (sq, entry) in entries.iter_mut().enumerate() {
            let mask = relevant_mask(sq, dirs);
            let offset = *cursor as u32;
            let count = 1usize << mask.count_ones();
            assert!(*cursor + count <= TOTAL_ATTACKS);
            // Enumerate all subsets of `mask` in exact `_pext_u64` index order.
            for idx in 0..count {
                let mut occ = 0u64;
                let mut m = mask;
                let mut bit_idx = 0usize;
                while m != 0 {
                    let lsb = m.isolate_lowest_one();
                    if (idx >> bit_idx) & 1 != 0 {
                        occ |= lsb;
                    }
                    m ^= lsb;
                    bit_idx += 1;
                }
                attacks[*cursor + idx].write(slider_attacks_slow(sq, occ, dirs));
            }
            *cursor += count;
            *entry = Entry { mask, offset };
        }
    }

    static TABLES: LazyLock<Box<Tables>> = LazyLock::new(|| {
        let mut boxed: Box<MaybeUninit<Tables>> = Box::new_uninit();
        let ptr = boxed.as_mut_ptr();
        let mut cursor = 0usize;
        // SAFETY: we initialize `rook`, `bishop`, and every element of `attacks` before calling
        // `assume_init`, and `init_group` asserts `cursor <= TOTAL_ATTACKS`.
        unsafe {
            let rook = &mut *addr_of_mut!((*ptr).rook);
            let bishop = &mut *addr_of_mut!((*ptr).bishop);
            let attacks =
                &mut *addr_of_mut!((*ptr).attacks).cast::<[MaybeUninit<Bitboard>; TOTAL_ATTACKS]>();
            init_group(rook, attacks, &mut cursor, &ROOK_DIRS);
            init_group(bishop, attacks, &mut cursor, &BISHOP_DIRS);
            assert_eq!(cursor, TOTAL_ATTACKS);
            boxed.assume_init()
        }
    });

    #[inline(always)]
    pub(super) fn bishop(sq: Square, occ: Bitboard) -> Bitboard {
        let t = &**TABLES;
        // SAFETY: `sq.index() < 64` and `idx < offset + (1 << mask.count_ones()) <= TOTAL_ATTACKS`.
        unsafe {
            let e = *t.bishop.get_unchecked(sq.index());
            let idx = e.offset as usize + std::arch::x86_64::_pext_u64(occ.0, e.mask) as usize;
            debug_assert!(idx < TOTAL_ATTACKS);
            *t.attacks.get_unchecked(idx)
        }
    }

    #[inline(always)]
    pub(super) fn rook(sq: Square, occ: Bitboard) -> Bitboard {
        let t = &**TABLES;
        // SAFETY: `sq.index() < 64` and `idx < offset + (1 << mask.count_ones()) <= TOTAL_ATTACKS`.
        unsafe {
            let e = *t.rook.get_unchecked(sq.index());
            let idx = e.offset as usize + std::arch::x86_64::_pext_u64(occ.0, e.mask) as usize;
            debug_assert!(idx < TOTAL_ATTACKS);
            *t.attacks.get_unchecked(idx)
        }
    }
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
mod sliders {
    use super::*;

    #[derive(Clone, Copy)]
    struct Magic {
        mask: u64,
        magic: u64,
        offset: u32,
        shift: u8,
    }

    struct Tables {
        rook: [Magic; 64],
        bishop: [Magic; 64],
        attacks: Box<[Bitboard]>,
    }

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }

        fn sparse(&mut self) -> u64 {
            self.next() & self.next() & self.next()
        }
    }

    fn init_group(
        entries: &mut [Magic; 64],
        attacks: &mut Vec<Bitboard>,
        dirs: &[(i32, i32); 4],
        seed: u64,
    ) {
        let mut rng = Rng(seed);
        let mut occs = Vec::new();
        let mut ref_att = Vec::new();
        let mut used = Vec::new();
        let mut seen = Vec::new();

        for (sq, entry) in entries.iter_mut().enumerate() {
            let mask = relevant_mask(sq, dirs);
            let bits = mask.count_ones();
            let size = 1usize << bits;
            let shift = (64 - bits) as u8;

            occs.clear();
            ref_att.clear();
            let mut sub = 0u64;
            loop {
                occs.push(sub);
                ref_att.push(slider_attacks_slow(sq, sub, dirs));
                sub = sub.wrapping_sub(mask) & mask;
                if sub == 0 {
                    break;
                }
            }

            used.clear();
            used.resize(size, Bitboard::EMPTY);
            seen.clear();
            seen.resize(size, 0u32);
            let mut epoch = 0u32;

            let magic = loop {
                let candidate = rng.sparse();
                if (mask.wrapping_mul(candidate) & 0xFF00_0000_0000_0000).count_ones() < 6 {
                    continue;
                }
                epoch = epoch.wrapping_add(1);
                if epoch == 0 {
                    seen.fill(0);
                    epoch = 1;
                }
                let mut ok = true;
                for (&occ, &att) in occs.iter().zip(&ref_att) {
                    let idx = (occ.wrapping_mul(candidate) >> shift) as usize;
                    if seen[idx] != epoch {
                        seen[idx] = epoch;
                        used[idx] = att;
                    } else if used[idx] != att {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    break candidate;
                }
            };

            let offset = attacks.len() as u32;
            attacks.extend_from_slice(&used);
            *entry = Magic {
                mask,
                magic,
                offset,
                shift,
            };
        }
    }

    static TABLES: LazyLock<Tables> = LazyLock::new(|| {
        let mut rook = [Magic {
            mask: 0,
            magic: 0,
            offset: 0,
            shift: 0,
        }; 64];
        let mut bishop = [Magic {
            mask: 0,
            magic: 0,
            offset: 0,
            shift: 0,
        }; 64];
        let mut attacks = Vec::with_capacity(102_400 + 5_248);
        init_group(&mut rook, &mut attacks, &ROOK_DIRS, 0x9E37_79B9_7F4A_7C15);
        init_group(
            &mut bishop,
            &mut attacks,
            &BISHOP_DIRS,
            0xD1B5_4A32_D192_ED03,
        );
        Tables {
            rook,
            bishop,
            attacks: attacks.into_boxed_slice(),
        }
    });

    #[inline(always)]
    pub(super) fn bishop(sq: Square, occ: Bitboard) -> Bitboard {
        let t = &*TABLES;
        let m = t.bishop[sq.index()];
        let idx =
            m.offset as usize + (((occ.0 & m.mask).wrapping_mul(m.magic)) >> m.shift) as usize;
        debug_assert!(idx < t.attacks.len());
        // SAFETY: `m.offset + (1 << (64 - m.shift)) <= t.attacks.len()`.
        unsafe { *t.attacks.get_unchecked(idx) }
    }

    #[inline(always)]
    pub(super) fn rook(sq: Square, occ: Bitboard) -> Bitboard {
        let t = &*TABLES;
        let m = t.rook[sq.index()];
        let idx =
            m.offset as usize + (((occ.0 & m.mask).wrapping_mul(m.magic)) >> m.shift) as usize;
        debug_assert!(idx < t.attacks.len());
        // SAFETY: `m.offset + (1 << (64 - m.shift)) <= t.attacks.len()`.
        unsafe { *t.attacks.get_unchecked(idx) }
    }
}

/// Squares attacked by a pawn of `color` standing on `sq`.
#[inline(always)]
pub fn pawn_attacks(color: Color, sq: Square) -> Bitboard {
    PAWN_ATTACKS[color.index()][sq.index()]
}

/// Squares attacked by a knight standing on `sq`.
#[inline(always)]
pub fn knight_attacks(sq: Square) -> Bitboard {
    KNIGHT_ATTACKS[sq.index()]
}

/// Squares attacked by a king standing on `sq`.
#[inline(always)]
pub fn king_attacks(sq: Square) -> Bitboard {
    KING_ATTACKS[sq.index()]
}

/// Squares attacked by a bishop on `sq` with occupancy `occ`.
#[inline(always)]
pub fn bishop_attacks(sq: Square, occ: Bitboard) -> Bitboard {
    sliders::bishop(sq, occ)
}

/// Squares attacked by a rook on `sq` with occupancy `occ`.
#[inline(always)]
pub fn rook_attacks(sq: Square, occ: Bitboard) -> Bitboard {
    sliders::rook(sq, occ)
}

/// Squares attacked by a queen on `sq` with occupancy `occ`.
#[inline(always)]
pub fn queen_attacks(sq: Square, occ: Bitboard) -> Bitboard {
    sliders::bishop(sq, occ) | sliders::rook(sq, occ)
}

/// Squares attacked by a rook on `sq` on an empty board.
#[inline(always)]
pub fn rook_rays(sq: Square) -> Bitboard {
    ROOK_RAYS[sq.index()]
}

/// Squares attacked by a bishop on `sq` on an empty board.
#[inline(always)]
pub fn bishop_rays(sq: Square) -> Bitboard {
    BISHOP_RAYS[sq.index()]
}

/// Squares strictly between `a` and `b` if they share a rank, file, or diagonal; empty otherwise.
#[inline(always)]
pub fn between(a: Square, b: Square) -> Bitboard {
    BETWEEN[a.index()][b.index()]
}

/// All squares on the rank, file, or diagonal through distinct squares `a` and `b`; empty if not
/// aligned or equal.
#[inline(always)]
pub fn line(a: Square, b: Square) -> Bitboard {
    LINE[a.index()][b.index()]
}

/// Whether squares `a`, `b`, and `c` all lie on the same rank, file, or diagonal.
#[inline(always)]
pub fn aligned(a: Square, b: Square, c: Square) -> bool {
    LINE[a.index()][b.index()].contains(c)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slider_attacks_match_ray_walk_on_all_squares() {
        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            seed
        };
        for sq in Square::ALL {
            let rm = rook_mask(sq.index());
            let bm = bishop_mask(sq.index());
            for occ in [
                0u64,
                !0u64,
                rm,
                bm,
                next(),
                next() & next(),
                next() | next(),
                (next() & rm) | (next() & bm),
            ] {
                assert_eq!(
                    rook_attacks(sq, Bitboard(occ)),
                    slider_attacks_slow(sq.index(), occ, &ROOK_DIRS),
                    "rook {sq} occ {occ:#x}"
                );
                assert_eq!(
                    bishop_attacks(sq, Bitboard(occ)),
                    slider_attacks_slow(sq.index(), occ, &BISHOP_DIRS),
                    "bishop {sq} occ {occ:#x}"
                );
                assert_eq!(
                    queen_attacks(sq, Bitboard(occ)),
                    rook_attacks(sq, Bitboard(occ)) | bishop_attacks(sq, Bitboard(occ)),
                    "queen {sq} occ {occ:#x}"
                );
            }
        }
    }

    #[test]
    fn between_and_aligned_work_on_ranks_files_and_diagonals() {
        assert_eq!(
            between(Square::A1, Square::D1),
            Bitboard::from_square(Square::B1) | Bitboard::from_square(Square::C1)
        );
        assert_eq!(
            between(Square::C2, Square::F5),
            Bitboard::from_square(Square::D3) | Bitboard::from_square(Square::E4)
        );
        assert_eq!(between(Square::A1, Square::B3), Bitboard::EMPTY);
        assert!(aligned(Square::A1, Square::D4, Square::H8));
        assert!(aligned(Square::E1, Square::E4, Square::E8));
        assert!(aligned(Square::A4, Square::D4, Square::H4));
        assert!(!aligned(Square::A1, Square::D4, Square::E4));
    }

    #[test]
    fn non_slider_attacks_match_expected_squares() {
        assert_eq!(
            pawn_attacks(Color::White, Square::E4),
            Bitboard::from_square(Square::D5) | Bitboard::from_square(Square::F5)
        );
        assert_eq!(
            pawn_attacks(Color::Black, Square::A7),
            Bitboard::from_square(Square::B6)
        );
        assert_eq!(knight_attacks(Square::A1).count(), 2);
        assert_eq!(knight_attacks(Square::E4).count(), 8);
        assert_eq!(king_attacks(Square::A1).count(), 3);
        assert_eq!(king_attacks(Square::E4).count(), 8);
    }
}
