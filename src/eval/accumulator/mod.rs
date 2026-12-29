//! The accumulator of the network followed move by move during the search. `mod.rs` keeps the
//! stack of accumulators and its update; [`changes`] says which pieces a move moves and [`logit`]
//! reads the output.

mod changes;
mod logit;

pub(crate) use logit::EVAL_LIMIT;

use crate::board::{Bitboard, Color, Move, Piece, Position, Role, Square};

use super::features::{king_view, piece_index, slot, KING_BUCKETS};
use super::net::{AlignedI16, Net, WIDTH_MULTIPLE};
use changes::{changes, MoveChanges};

/// Adds `row` to `acc`. The sums wrap, so that adding and taking off rows in any order gives the
/// same value.
#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
#[inline]
fn add_row(acc: &mut [i16], row: &[i16]) {
    debug_assert!(acc.len().is_multiple_of(WIDTH_MULTIPLE) && row.len() >= acc.len());
    for (a, w) in acc
        .as_chunks_mut::<WIDTH_MULTIPLE>()
        .0
        .iter_mut()
        .zip(row.as_chunks::<WIDTH_MULTIPLE>().0)
    {
        for i in 0..WIDTH_MULTIPLE {
            a[i] = a[i].wrapping_add(w[i]);
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline]
fn add_row(acc: &mut [i16], row: &[i16]) {
    use std::arch::x86_64::*;
    let len = acc.len();
    debug_assert!(len.is_multiple_of(WIDTH_MULTIPLE) && row.len() >= len);
    debug_assert_eq!(acc.as_ptr() as usize % 32, 0);
    debug_assert_eq!(row.as_ptr() as usize % 32, 0);
    // SAFETY: AVX2 is enabled, pointers are 32-byte aligned, and `len` is a multiple of 16 `i16`.
    unsafe {
        let a_ptr = acc.as_mut_ptr();
        let w_ptr = row.as_ptr();
        let mut i = 0;
        while i + 2 * WIDTH_MULTIPLE <= len {
            let va0 = _mm256_load_si256(a_ptr.add(i).cast());
            let vw0 = _mm256_load_si256(w_ptr.add(i).cast());
            _mm256_store_si256(a_ptr.add(i).cast(), _mm256_add_epi16(va0, vw0));
            let j = i + WIDTH_MULTIPLE;
            let va1 = _mm256_load_si256(a_ptr.add(j).cast());
            let vw1 = _mm256_load_si256(w_ptr.add(j).cast());
            _mm256_store_si256(a_ptr.add(j).cast(), _mm256_add_epi16(va1, vw1));
            i += 2 * WIDTH_MULTIPLE;
        }
        if i < len {
            let va = _mm256_load_si256(a_ptr.add(i).cast());
            let vw = _mm256_load_si256(w_ptr.add(i).cast());
            _mm256_store_si256(a_ptr.add(i).cast(), _mm256_add_epi16(va, vw));
        }
    }
}

/// Takes `row` off `acc`.
#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
#[inline]
fn sub_row(acc: &mut [i16], row: &[i16]) {
    debug_assert!(acc.len().is_multiple_of(WIDTH_MULTIPLE) && row.len() >= acc.len());
    for (a, w) in acc
        .as_chunks_mut::<WIDTH_MULTIPLE>()
        .0
        .iter_mut()
        .zip(row.as_chunks::<WIDTH_MULTIPLE>().0)
    {
        for i in 0..WIDTH_MULTIPLE {
            a[i] = a[i].wrapping_sub(w[i]);
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline]
fn sub_row(acc: &mut [i16], row: &[i16]) {
    use std::arch::x86_64::*;
    let len = acc.len();
    debug_assert!(len.is_multiple_of(WIDTH_MULTIPLE) && row.len() >= len);
    debug_assert_eq!(acc.as_ptr() as usize % 32, 0);
    debug_assert_eq!(row.as_ptr() as usize % 32, 0);
    // SAFETY: AVX2 is enabled, pointers are 32-byte aligned, and `len` is a multiple of 16 `i16`.
    unsafe {
        let a_ptr = acc.as_mut_ptr();
        let w_ptr = row.as_ptr();
        let mut i = 0;
        while i + 2 * WIDTH_MULTIPLE <= len {
            let va0 = _mm256_load_si256(a_ptr.add(i).cast());
            let vw0 = _mm256_load_si256(w_ptr.add(i).cast());
            _mm256_store_si256(a_ptr.add(i).cast(), _mm256_sub_epi16(va0, vw0));
            let j = i + WIDTH_MULTIPLE;
            let va1 = _mm256_load_si256(a_ptr.add(j).cast());
            let vw1 = _mm256_load_si256(w_ptr.add(j).cast());
            _mm256_store_si256(a_ptr.add(j).cast(), _mm256_sub_epi16(va1, vw1));
            i += 2 * WIDTH_MULTIPLE;
        }
        if i < len {
            let va = _mm256_load_si256(a_ptr.add(i).cast());
            let vw = _mm256_load_si256(w_ptr.add(i).cast());
            _mm256_store_si256(a_ptr.add(i).cast(), _mm256_sub_epi16(va, vw));
        }
    }
}

/// Sets `to` to `from - sub + add` in one pass.
#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
#[inline]
fn sub_add_from(to: &mut [i16], from: &[i16], sub: &[i16], add: &[i16]) {
    debug_assert!(
        to.len().is_multiple_of(WIDTH_MULTIPLE)
            && from.len() >= to.len()
            && sub.len() >= to.len()
            && add.len() >= to.len()
    );
    for (((t, f), s), a) in to
        .as_chunks_mut::<WIDTH_MULTIPLE>()
        .0
        .iter_mut()
        .zip(from.as_chunks::<WIDTH_MULTIPLE>().0)
        .zip(sub.as_chunks::<WIDTH_MULTIPLE>().0)
        .zip(add.as_chunks::<WIDTH_MULTIPLE>().0)
    {
        for i in 0..WIDTH_MULTIPLE {
            t[i] = f[i].wrapping_sub(s[i]).wrapping_add(a[i]);
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline]
fn sub_add_from(to: &mut [i16], from: &[i16], sub: &[i16], add: &[i16]) {
    use std::arch::x86_64::*;
    let len = to.len();
    debug_assert!(
        len.is_multiple_of(WIDTH_MULTIPLE)
            && from.len() >= len
            && sub.len() >= len
            && add.len() >= len
    );
    debug_assert_eq!(to.as_ptr() as usize % 32, 0);
    debug_assert_eq!(from.as_ptr() as usize % 32, 0);
    debug_assert_eq!(sub.as_ptr() as usize % 32, 0);
    debug_assert_eq!(add.as_ptr() as usize % 32, 0);
    // SAFETY: AVX2 is enabled, pointers are 32-byte aligned, and `len` is a multiple of 16 `i16`.
    unsafe {
        let t_ptr = to.as_mut_ptr();
        let f_ptr = from.as_ptr();
        let s_ptr = sub.as_ptr();
        let a_ptr = add.as_ptr();
        let mut i = 0;
        while i + 2 * WIDTH_MULTIPLE <= len {
            let f0 = _mm256_load_si256(f_ptr.add(i).cast());
            let s0 = _mm256_load_si256(s_ptr.add(i).cast());
            let a0 = _mm256_load_si256(a_ptr.add(i).cast());
            _mm256_store_si256(
                t_ptr.add(i).cast(),
                _mm256_add_epi16(_mm256_sub_epi16(f0, s0), a0),
            );
            let j = i + WIDTH_MULTIPLE;
            let f1 = _mm256_load_si256(f_ptr.add(j).cast());
            let s1 = _mm256_load_si256(s_ptr.add(j).cast());
            let a1 = _mm256_load_si256(a_ptr.add(j).cast());
            _mm256_store_si256(
                t_ptr.add(j).cast(),
                _mm256_add_epi16(_mm256_sub_epi16(f1, s1), a1),
            );
            i += 2 * WIDTH_MULTIPLE;
        }
        if i < len {
            let f = _mm256_load_si256(f_ptr.add(i).cast());
            let s = _mm256_load_si256(s_ptr.add(i).cast());
            let a = _mm256_load_si256(a_ptr.add(i).cast());
            _mm256_store_si256(
                t_ptr.add(i).cast(),
                _mm256_add_epi16(_mm256_sub_epi16(f, s), a),
            );
        }
    }
}

/// Sets `to` to `from - sub1 + add - sub2` in one pass.
#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
#[inline]
fn sub_add_sub_from(to: &mut [i16], from: &[i16], sub1: &[i16], add: &[i16], sub2: &[i16]) {
    debug_assert!(
        to.len().is_multiple_of(WIDTH_MULTIPLE)
            && from.len() >= to.len()
            && sub1.len() >= to.len()
            && add.len() >= to.len()
            && sub2.len() >= to.len()
    );
    for ((((t, f), s1), a), s2) in to
        .as_chunks_mut::<WIDTH_MULTIPLE>()
        .0
        .iter_mut()
        .zip(from.as_chunks::<WIDTH_MULTIPLE>().0)
        .zip(sub1.as_chunks::<WIDTH_MULTIPLE>().0)
        .zip(add.as_chunks::<WIDTH_MULTIPLE>().0)
        .zip(sub2.as_chunks::<WIDTH_MULTIPLE>().0)
    {
        for i in 0..WIDTH_MULTIPLE {
            t[i] = f[i]
                .wrapping_sub(s1[i])
                .wrapping_add(a[i])
                .wrapping_sub(s2[i]);
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline]
fn sub_add_sub_from(to: &mut [i16], from: &[i16], sub1: &[i16], add: &[i16], sub2: &[i16]) {
    use std::arch::x86_64::*;
    let len = to.len();
    debug_assert!(
        len.is_multiple_of(WIDTH_MULTIPLE)
            && from.len() >= len
            && sub1.len() >= len
            && add.len() >= len
            && sub2.len() >= len
    );
    debug_assert_eq!(to.as_ptr() as usize % 32, 0);
    debug_assert_eq!(from.as_ptr() as usize % 32, 0);
    debug_assert_eq!(sub1.as_ptr() as usize % 32, 0);
    debug_assert_eq!(add.as_ptr() as usize % 32, 0);
    debug_assert_eq!(sub2.as_ptr() as usize % 32, 0);
    // SAFETY: AVX2 is enabled, pointers are 32-byte aligned, and `len` is a multiple of 16 `i16`.
    unsafe {
        let t_ptr = to.as_mut_ptr();
        let f_ptr = from.as_ptr();
        let s1_ptr = sub1.as_ptr();
        let a_ptr = add.as_ptr();
        let s2_ptr = sub2.as_ptr();
        let mut i = 0;
        while i + 2 * WIDTH_MULTIPLE <= len {
            let f0 = _mm256_load_si256(f_ptr.add(i).cast());
            let s10 = _mm256_load_si256(s1_ptr.add(i).cast());
            let a0 = _mm256_load_si256(a_ptr.add(i).cast());
            let s20 = _mm256_load_si256(s2_ptr.add(i).cast());
            _mm256_store_si256(
                t_ptr.add(i).cast(),
                _mm256_sub_epi16(_mm256_add_epi16(_mm256_sub_epi16(f0, s10), a0), s20),
            );
            let j = i + WIDTH_MULTIPLE;
            let f1 = _mm256_load_si256(f_ptr.add(j).cast());
            let s11 = _mm256_load_si256(s1_ptr.add(j).cast());
            let a1 = _mm256_load_si256(a_ptr.add(j).cast());
            let s21 = _mm256_load_si256(s2_ptr.add(j).cast());
            _mm256_store_si256(
                t_ptr.add(j).cast(),
                _mm256_sub_epi16(_mm256_add_epi16(_mm256_sub_epi16(f1, s11), a1), s21),
            );
            i += 2 * WIDTH_MULTIPLE;
        }
        if i < len {
            let f = _mm256_load_si256(f_ptr.add(i).cast());
            let s1 = _mm256_load_si256(s1_ptr.add(i).cast());
            let a = _mm256_load_si256(a_ptr.add(i).cast());
            let s2 = _mm256_load_si256(s2_ptr.add(i).cast());
            _mm256_store_si256(
                t_ptr.add(i).cast(),
                _mm256_sub_epi16(_mm256_add_epi16(_mm256_sub_epi16(f, s1), a), s2),
            );
        }
    }
}

/// Sets `to` to `from - sub1 + add1 - sub2 + add2` in one pass (castling).
#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
#[inline]
fn sub_add_sub_add_from(
    to: &mut [i16],
    from: &[i16],
    sub1: &[i16],
    add1: &[i16],
    sub2: &[i16],
    add2: &[i16],
) {
    debug_assert!(
        to.len().is_multiple_of(WIDTH_MULTIPLE)
            && from.len() >= to.len()
            && sub1.len() >= to.len()
            && add1.len() >= to.len()
            && sub2.len() >= to.len()
            && add2.len() >= to.len()
    );
    let rows = from
        .as_chunks::<WIDTH_MULTIPLE>()
        .0
        .iter()
        .zip(sub1.as_chunks::<WIDTH_MULTIPLE>().0)
        .zip(add1.as_chunks::<WIDTH_MULTIPLE>().0)
        .zip(sub2.as_chunks::<WIDTH_MULTIPLE>().0)
        .zip(add2.as_chunks::<WIDTH_MULTIPLE>().0);
    for (t, ((((f, s1), a1), s2), a2)) in
        to.as_chunks_mut::<WIDTH_MULTIPLE>().0.iter_mut().zip(rows)
    {
        for i in 0..WIDTH_MULTIPLE {
            t[i] = f[i]
                .wrapping_sub(s1[i])
                .wrapping_add(a1[i])
                .wrapping_sub(s2[i])
                .wrapping_add(a2[i]);
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline]
fn sub_add_sub_add_from(
    to: &mut [i16],
    from: &[i16],
    sub1: &[i16],
    add1: &[i16],
    sub2: &[i16],
    add2: &[i16],
) {
    use std::arch::x86_64::*;
    let len = to.len();
    debug_assert!(
        len.is_multiple_of(WIDTH_MULTIPLE)
            && from.len() >= len
            && sub1.len() >= len
            && add1.len() >= len
            && sub2.len() >= len
            && add2.len() >= len
    );
    debug_assert_eq!(to.as_ptr() as usize % 32, 0);
    debug_assert_eq!(from.as_ptr() as usize % 32, 0);
    debug_assert_eq!(sub1.as_ptr() as usize % 32, 0);
    debug_assert_eq!(add1.as_ptr() as usize % 32, 0);
    debug_assert_eq!(sub2.as_ptr() as usize % 32, 0);
    debug_assert_eq!(add2.as_ptr() as usize % 32, 0);
    // SAFETY: AVX2 is enabled, pointers are 32-byte aligned, and `len` is a multiple of 16 `i16`.
    unsafe {
        let t_ptr = to.as_mut_ptr();
        let f_ptr = from.as_ptr();
        let s1_ptr = sub1.as_ptr();
        let a1_ptr = add1.as_ptr();
        let s2_ptr = sub2.as_ptr();
        let a2_ptr = add2.as_ptr();
        let mut i = 0;
        while i < len {
            let f = _mm256_load_si256(f_ptr.add(i).cast());
            let s1 = _mm256_load_si256(s1_ptr.add(i).cast());
            let a1 = _mm256_load_si256(a1_ptr.add(i).cast());
            let s2 = _mm256_load_si256(s2_ptr.add(i).cast());
            let a2 = _mm256_load_si256(a2_ptr.add(i).cast());
            let v = _mm256_add_epi16(
                _mm256_sub_epi16(_mm256_add_epi16(_mm256_sub_epi16(f, s1), a1), s2),
                a2,
            );
            _mm256_store_si256(t_ptr.add(i).cast(), v);
            i += WIDTH_MULTIPLE;
        }
    }
}

/// Frames the stack of accumulators starts with: enough to follow one move, so that a state built
/// for one evaluation allocates little. It doubles as the search goes deeper.
const FIRST_FRAMES: usize = 2;
/// Frames pre-allocated for a search `NetState`, avoiding repeated mid-search doublings.
const SEARCH_FRAMES: usize = 64;

/// Entries of a [`FinnyTable`]: per view, per mirror flag and king bucket.
const FINNY_ENTRIES: usize = 2 * 2 * KING_BUCKETS;

/// The "Finny table": for each view, mirror flag and king bucket, the accumulator of the last
/// board that was refreshed into it and the pieces that board had. Refreshing a view whose king
/// changed `(mirror, bucket)` then adds and removes only the pieces that differ from the cached
/// board, instead of every piece.
struct FinnyTable {
    /// `FINNY_ENTRIES` accumulators of `width` sums, starting at the first-layer bias.
    acc: AlignedI16,
    /// The pieces of each entry by color and role (pawn first).
    pieces: [[[Bitboard; 6]; 2]; FINNY_ENTRIES],
}

impl FinnyTable {
    #[cold]
    #[inline(never)]
    fn new(net: &Net) -> FinnyTable {
        FinnyTable {
            acc: AlignedI16::repeat_slice(net.first_bias(), FINNY_ENTRIES),
            pieces: [[[Bitboard::EMPTY; 6]; 2]; FINNY_ENTRIES],
        }
    }

    /// Writes into `out` the accumulator of `view`, for its precomputed `(mirror, bucket)`,
    /// for `board`, through the cached Finny entry.
    #[cold]
    #[inline(never)]
    fn refresh(
        &mut self,
        net: &Net,
        view: Color,
        (mirror, bucket): (bool, usize),
        pos: &Position,
        out: &mut [i16],
    ) {
        let width = out.len();
        let entry = (slot(view) * 2 + usize::from(mirror)) * KING_BUCKETS + bucket;
        let acc = &mut self.acc[entry * width..(entry + 1) * width];
        let cached = &mut self.pieces[entry];
        for color in [Color::White, Color::Black] {
            for role in Role::ALL {
                let held = &mut cached[slot(color)][role.index()];
                let now = pos.by_piece(Piece::new(color, role));
                for square in now & !*held {
                    add_row(
                        acc,
                        net.first_row(piece_index(view, mirror, bucket, color, role, square)),
                    );
                }
                for square in *held & !now {
                    sub_row(
                        acc,
                        net.first_row(piece_index(view, mirror, bucket, color, role, square)),
                    );
                }
                *held = now;
            }
        }
        out.copy_from_slice(acc);
    }
}

/// The accumulator of the first layer for both sides to move, updated eagerly on every move.
///
/// Playing a move updates both views immediately (overlapping cleanly with child TT prefetching).
/// Passing the turn (`apply_null`) aliases the parent slot index with zero memory copy.
/// When a king changes its mirror flag or bucket, its view is refreshed through a lazily allocated
/// [`FinnyTable`]. Results are bit-exact identical to full evaluation.
pub struct NetState<'a> {
    net: &'a Net,
    width: usize,
    /// One frame of `2 * width` sums per slot, the white mover's accumulator first.
    stack: AlignedI16,
    /// Number of allocated accumulator slots in `stack`.
    slots_cap: usize,
    /// Stack mapping each active search ply to its slot index (null moves alias the parent slot).
    ply_slots: Vec<u16>,
    /// Allocated at the first refresh through it, so that a state built for one evaluation stays
    /// light.
    finny: Option<Box<FinnyTable>>,
}

impl<'a> NetState<'a> {
    /// The accumulators of `pos`, built from the board.
    pub fn new(net: &'a Net, pos: &Position) -> NetState<'a> {
        NetState::with_frames(net, pos, FIRST_FRAMES)
    }

    /// A search-sized `NetState`, pre-allocating `SEARCH_FRAMES` frames up front.
    pub(crate) fn for_search(net: &'a Net, pos: &Position) -> NetState<'a> {
        NetState::with_frames(net, pos, SEARCH_FRAMES)
    }

    fn with_frames(net: &'a Net, pos: &Position, frames: usize) -> NetState<'a> {
        let width = net.width();
        let mut ply_slots = Vec::with_capacity(frames + 16);
        ply_slots.push(0);
        let mut state = NetState {
            net,
            width,
            stack: AlignedI16::zeros(2 * width * frames),
            slots_cap: frames,
            ply_slots,
            finny: None,
        };
        for view in [Color::White, Color::Black] {
            state.refresh(view, pos);
        }
        state
    }

    /// Reset to `pos` while keeping the grown stack and warmed Finny table.
    pub fn reset(&mut self, pos: &Position) {
        self.ply_slots.clear();
        self.ply_slots.push(0);
        for view in [Color::White, Color::Black] {
            self.refresh(view, pos);
        }
    }

    /// Slot index in `stack` for the current ply.
    #[inline(always)]
    pub(super) fn current_slot(&self) -> usize {
        *self.ply_slots.last().expect("root slot") as usize
    }

    /// The accumulator of `view` in slot 0 (used by initial refresh/reset).
    fn acc(&mut self, view: Color) -> &mut [i16] {
        let start = slot(view) * self.width;
        &mut self.stack[start..start + self.width]
    }

    /// Build the accumulator of `view` at slot 0 from the bias and the row of every piece of `pos`.
    fn refresh(&mut self, view: Color, pos: &Position) {
        let net = self.net;
        let king = pos.king_of(view).expect("a king per side");
        let (mirror, bucket) = king_view(view, king);
        let acc = self.acc(view);
        acc.copy_from_slice(net.first_bias());
        for square in pos.occupied() {
            let piece = pos.piece_at(square).expect("occupied");
            let row = piece_index(view, mirror, bucket, piece.color(), piece.role(), square);
            add_row(acc, net.first_row(row));
        }
    }

    #[cold]
    #[inline(never)]
    fn grow_stack(&mut self) {
        let new_cap = self.slots_cap * 2;
        assert!(new_cap <= u16::MAX as usize);
        self.stack.resize_zero(2 * self.width * new_cap);
        self.slots_cap = new_cap;
    }
}

impl NetState<'_> {
    /// `mover` has played `m`, and `after` is the position after it. Each view updates eagerly
    /// from the parent slot; the mover's view refreshes through the Finny table when its king
    /// changed mirror flag or bucket.
    pub(crate) fn apply(
        &mut self,
        mover: Color,
        m: Move,
        moved_role: Role,
        captured: Option<Role>,
        after: &Position,
    ) {
        let move_changes = changes(mover, m, moved_role, captured);
        let own_king = after.king_of(mover).expect("a king per side");
        let own_kv = king_view(mover, own_king);
        let rebuilt = moved_role == Role::King && king_view(mover, m.from()) != own_kv;
        if rebuilt && self.finny.is_none() {
            self.finny = Some(Box::new(FinnyTable::new(self.net)));
        }
        let parent_slot = self.current_slot();
        let next_slot = parent_slot + 1;
        if next_slot >= self.slots_cap {
            self.grow_stack();
        }
        self.ply_slots.push(next_slot as u16);
        let net = self.net;
        let width = self.width;
        let frame = 2 * width;
        let (below, above) = self.stack.split_at_mut(next_slot * frame);
        let (parent, child) = (&below[parent_slot * frame..], &mut above[..frame]);
        let finny = &mut self.finny;
        for view in [Color::White, Color::Black] {
            let range = slot(view) * width..(slot(view) + 1) * width;
            let (from, to) = (&parent[range.clone()], &mut child[range]);
            let (mirror, bucket) = if view == mover {
                own_kv
            } else {
                let king = after.king_of(view).expect("a king per side");
                king_view(view, king)
            };
            if rebuilt && view == mover {
                let table = finny.as_mut().expect("allocated above");
                table.refresh(net, view, (mirror, bucket), after, to);
                continue;
            }
            let row = |p: Piece, sq: Square| {
                net.first_row(piece_index(view, mirror, bucket, p.color(), p.role(), sq))
            };
            match move_changes {
                MoveChanges::Quiet([(p0, sq0), (p1, sq1)]) => {
                    sub_add_from(to, from, row(p0, sq0), row(p1, sq1));
                }
                MoveChanges::Capture([(p0, sq0), (p1, sq1), (p2, sq2)]) => {
                    sub_add_sub_from(to, from, row(p0, sq0), row(p1, sq1), row(p2, sq2));
                }
                MoveChanges::Castle([(p0, sq0), (p1, sq1), (p2, sq2), (p3, sq3)]) => {
                    sub_add_sub_add_from(
                        to,
                        from,
                        row(p0, sq0),
                        row(p1, sq1),
                        row(p2, sq2),
                        row(p3, sq3),
                    );
                }
            }
        }
    }

    /// Pass the turn (a null move): aliases the parent slot with zero memory copy.
    #[inline(always)]
    pub(crate) fn apply_null(&mut self) {
        let cur = *self.ply_slots.last().expect("root slot");
        self.ply_slots.push(cur);
    }

    /// Take back the last move played with `apply` or `apply_null`.
    #[inline(always)]
    pub(crate) fn undo(&mut self) {
        debug_assert!(self.ply_slots.len() > 1);
        self.ply_slots.pop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::START_FEN;
    use crate::board::{legal_moves, position_from_fen};
    use crate::eval::net::dummy::net;

    /// What the random games of `check_net` went through.
    #[derive(Default)]
    struct Seen {
        checked: usize,
        castles: usize,
        underpromotions: usize,
        en_passant: usize,
        captures: usize,
        /// Null moves played between the moves.
        null_moves: usize,
        /// Moves after which the mover's king had another mirror flag or bucket.
        king_refreshes: usize,
    }

    /// Whether the king of the side that moved from `before` to `after` changed its view.
    fn king_view_changed(before: &Position, after: &Position) -> bool {
        let mover = before.turn();
        let (from, to) = (
            before.king_of(mover).unwrap(),
            after.king_of(mover).unwrap(),
        );
        king_view(mover, from) != king_view(mover, to)
    }

    /// Plays random games with null moves in between, checking the incremental value against the
    /// full one after every move and again after taking every move back; returns what the games
    /// went through.
    fn check_net(net: &Net) -> Seen {
        let mut seed = 12345u64;
        let mut pick = |n: usize| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as usize % n
        };
        let starts = [
            START_FEN,
            "r3k2r/pppq1ppp/2npbn2/2b1p3/2B1P3/2NP1N2/PPPQ1PPP/R3K2R w KQkq - 0 1",
            "r3k2r/1P4P1/8/3pP3/8/8/1p4p1/R3K2R w KQkq d6 0 1",
            "4k3/pp3ppp/8/2pPp3/8/8/PPP2PPP/4K3 w - e6 0 1",
        ];
        let mut seen = Seen::default();
        for start in starts {
            for _ in 0..40 {
                let mut pos = position_from_fen(start).unwrap();
                let mut state = NetState::new(net, &pos);
                let mut expected_raw = state.raw_output(&pos);
                let mut trail = Vec::new();
                for ply in 0..80 {
                    if ply % 7 == 3 && !pos.is_check() {
                        state.apply_null();
                        trail.push((pos.clone(), expected_raw));
                        pos.make_null();
                        expected_raw = NetState::new(net, &pos).raw_output(&pos);
                        assert_eq!(
                            state.raw_output(&pos),
                            expected_raw,
                            "{}",
                            crate::board::fen_of(&pos)
                        );
                        seen.null_moves += 1;
                    }
                    let moves = legal_moves(&pos);
                    if moves.is_empty() {
                        break;
                    }
                    let m = moves[pick(moves.len())];
                    seen.castles += usize::from(m.is_castle());
                    seen.en_passant += usize::from(m.is_en_passant());
                    seen.underpromotions +=
                        usize::from(m.promotion().is_some_and(|role| role != Role::Queen));
                    seen.captures += usize::from(m.is_capture());
                    let mover = pos.turn();
                    let moved_role = pos.mover_role(m);
                    let captured = pos.captured_role(m);
                    trail.push((pos.clone(), expected_raw));
                    pos.make_move(m);
                    state.apply(mover, m, moved_role, captured, &pos);
                    seen.king_refreshes +=
                        usize::from(king_view_changed(&trail[trail.len() - 1].0, &pos));
                    expected_raw = NetState::new(net, &pos).raw_output(&pos);
                    assert_eq!(
                        state.raw_output(&pos),
                        expected_raw,
                        "{}",
                        crate::board::fen_of(&pos)
                    );
                    seen.checked += 1;
                }
                while let Some((before, expected)) = trail.pop() {
                    state.undo();
                    pos = before;
                    assert_eq!(state.raw_output(&pos), expected);
                }
            }
        }
        assert!(seen.checked > 5000, "{}", seen.checked);
        assert!(seen.castles > 0 && seen.captures > 0);
        assert!(seen.null_moves > 100, "{}", seen.null_moves);
        assert!(seen.king_refreshes > 100, "{}", seen.king_refreshes);
        seen
    }

    /// A king move that changes only the mirror flag, or the bucket, or neither, or both keeps the
    /// incremental sums equal to the full ones, and taking it back restores them.
    #[test]
    fn king_moves_that_change_the_view_keep_the_sums() {
        let net = net();
        let cases = [
            ("4k3/8/8/8/8/8/8/R3K3 w - - 0 1", "e1d1", true),
            ("4k3/8/8/8/8/8/8/R3K3 w - - 0 1", "e1f1", false),
            ("4k3/8/8/8/8/8/8/R3K3 w - - 0 1", "e1e2", true),
            ("r3k3/8/8/8/8/8/8/4K3 b - - 0 1", "e8d8", true),
            ("r3k3/8/8/8/8/8/8/4K3 b - - 0 1", "e8f8", false),
            ("4k3/8/8/8/8/8/8/R3K3 w Q - 0 1", "e1c1", true),
        ];
        for (fen, uci, changes) in cases {
            let pos = position_from_fen(fen).unwrap();
            let m = legal_moves(&pos)
                .into_iter()
                .find(|m| crate::board::uci_string(*m) == uci)
                .unwrap_or_else(|| panic!("{uci} is not legal in {fen}"));
            let moved_role = pos.mover_role(m);
            let captured = pos.captured_role(m);
            let mut after = pos.clone();
            after.make_move(m);
            assert_eq!(king_view_changed(&pos, &after), changes, "{uci}");
            let mut state = NetState::new(&net, &pos);
            let before = state.raw_output(&pos);
            state.apply(pos.turn(), m, moved_role, captured, &after);
            let full = NetState::new(&net, &after).raw_output(&after);
            assert_eq!(state.raw_output(&after), full, "{uci}");
            state.undo();
            assert_eq!(state.raw_output(&pos), before, "{uci}");
            assert_eq!(state.finny.is_some(), changes, "{uci}");
        }
        // the mirror changes while the bucket stays
        assert_eq!(king_view(Color::White, Square::E1), (true, 1));
        assert_eq!(king_view(Color::White, Square::D1), (false, 1));
    }

    /// `fen` with the colors swapped and the board flipped vertically: the same position seen from
    /// the other side.
    fn color_mirror(fen: &str) -> String {
        let swap = |c: char| {
            if c.is_ascii_uppercase() {
                c.to_ascii_lowercase()
            } else {
                c.to_ascii_uppercase()
            }
        };
        let parts: Vec<&str> = fen.split(' ').collect();
        let board: Vec<String> = parts[0]
            .split('/')
            .rev()
            .map(|rank| rank.chars().map(swap).collect())
            .collect();
        let turn = if parts[1] == "w" { "b" } else { "w" };
        let castling: String = if parts[2] == "-" {
            "-".into()
        } else {
            let mut flags: Vec<char> = parts[2].chars().map(swap).collect();
            flags.sort_by_key(|c| "KQkq".find(*c));
            flags.into_iter().collect()
        };
        let en_passant = match parts[3].as_bytes() {
            [file, b'3'] => format!("{}6", *file as char),
            [file, b'6'] => format!("{}3", *file as char),
            _ => "-".into(),
        };
        format!(
            "{} {turn} {castling} {en_passant} {} {}",
            board.join("/"),
            parts[4],
            parts[5]
        )
    }

    /// `fen`, without castling rights or en passant square, with the board mirrored left-right.
    fn file_mirror(fen: &str) -> String {
        let (board, rest) = fen.split_once(' ').unwrap();
        let board: Vec<String> = board
            .split('/')
            .map(|rank| rank.chars().rev().collect())
            .collect();
        format!("{} {rest}", board.join("/"))
    }

    /// The network sees the same position after swapping the colors, and after mirroring the board
    /// left-right when nobody can castle: the output for the side to move is the same.
    #[test]
    fn mirrored_positions_have_the_same_output() {
        let net = net();
        let output = |fen: &str| {
            let pos = position_from_fen(fen).unwrap();
            NetState::new(&net, &pos).raw_output(&pos)
        };
        for fen in [
            START_FEN,
            "r3k2r/pppq1ppp/2npbn2/2b1p3/2B1P3/2NP1N2/PPPQ1PPP/R3K2R w KQkq - 0 1",
            "4k3/pp3ppp/8/2pPp3/8/8/PPP2PPP/4K3 w - e6 0 1",
            "6k1/5ppp/8/8/3q4/8/5PPP/3R2K1 b - - 0 1",
        ] {
            assert_eq!(output(fen), output(&color_mirror(fen)), "{fen}");
        }
        // Kings on each side of the board, off the back ranks and in the middle files.
        for fen in [
            "6k1/5ppp/8/8/3q4/8/5PPP/3R2K1 b - - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "8/8/2k5/2n5/5B2/4K3/1P4p1/8 w - - 0 1",
        ] {
            assert_eq!(output(fen), output(&file_mirror(fen)), "{fen}");
        }
    }

    #[test]
    fn incremental_equals_full() {
        let seen = check_net(&net());
        assert!(seen.underpromotions > 0 && seen.en_passant > 0);
    }
}
