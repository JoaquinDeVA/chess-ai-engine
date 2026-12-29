//! The transposition table, shared without locks by every thread of a search.
//!
//! Each slot is two words: `check = key ^ data` and `data`, which packs the value, best move,
//! depth, bound, age, static evaluation and a validity bit. A reader accepts the slot only if the check matches, so a
//! slot torn by two writers at once is simply ignored (the usual XOR trick). The key is a 64-bit
//! Zobrist hash of the position (placement, side to move, castling rights and legal en
//! passant square; not the move counters, see `board::Key`), so two different positions can collide
//! with probability 2^-64 per pair.

use std::sync::atomic::{AtomicU64, AtomicU8, Ordering::Relaxed};

use super::scores::INFINITE;
use crate::board::{Key, Move};
use crate::eval::EVAL_LIMIT;

// The data word, from the low bit: the best move as raw 16-bit `Move` (`Move::NONE = 0` is "none"),
// the depth, the bound, the age, the value (a signed 16 bits), the static evaluation as
// `eval + EVAL_OFFSET` (0 is "none"), one unused bit and the validity bit.
const _: () = assert!(size_of::<Move>() == 2);
// Every score of the search is within `±INFINITE`.
const _: () = assert!(INFINITE <= i16::MAX as i32);
const BEST_BITS: u32 = 16;
const DEPTH_BITS: u32 = 8;
const BOUND_BITS: u32 = 2;
const AGE_BITS: u32 = 8;
const VALUE_BITS: u32 = 16;
const EVAL_BITS: u32 = 12;
const DEPTH_SHIFT: u32 = 16;
const BOUND_SHIFT: u32 = 24;
const AGE_SHIFT: u32 = 26;
const VALUE_SHIFT: u32 = 34;
const EVAL_SHIFT: u32 = 50;
const BEST_MASK: u64 = (1 << BEST_BITS) - 1;
const BYTE: u64 = 0xFF;
const EVAL_MASK: u64 = (1 << EVAL_BITS) - 1;
const EVAL_OFFSET: i32 = 2048;
// The fields are contiguous and stay below the validity bit.
const _: () = assert!(DEPTH_SHIFT == BEST_BITS);
const _: () = assert!(BOUND_SHIFT == DEPTH_SHIFT + DEPTH_BITS);
const _: () = assert!(AGE_SHIFT == BOUND_SHIFT + BOUND_BITS);
const _: () = assert!(VALUE_SHIFT == AGE_SHIFT + AGE_BITS);
const _: () = assert!(EVAL_SHIFT == VALUE_SHIFT + VALUE_BITS);
const _: () = assert!(EVAL_SHIFT + EVAL_BITS < VALID.trailing_zeros());
// An evaluation is never encoded as 0 and fits its field.
const _: () = assert!(EVAL_LIMIT < EVAL_OFFSET);
const _: () = assert!((EVAL_OFFSET + EVAL_LIMIT) as u64 <= EVAL_MASK);

const SLOT_BYTES: usize = size_of::<Slot>();
const _: () = assert!(SLOT_BYTES == 16);
const BUCKET_SLOTS: usize = 4;
const BUCKET_BYTES: usize = size_of::<Bucket>();
const _: () = assert!(BUCKET_BYTES == 64);
const VALID: u64 = 1 << 63;
/// Slots (32 MB) from which `clear` uses several threads; below, thread costs more than it saves.
const PARALLEL_CLEAR_SLOTS: usize = 1 << 21;

/// What an entry says about the value of the position.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum Bound {
    Exact = 0,
    Lower = 1,
    Upper = 2,
}

impl Bound {
    /// What a value found in the window `(alpha, beta)` says: at or below `alpha` it is only an
    /// upper bound, at or above `beta` only a lower one.
    fn classify(value: i32, (alpha, beta): (i32, i32)) -> Bound {
        if value <= alpha {
            Bound::Upper
        } else if value >= beta {
            Bound::Lower
        } else {
            Bound::Exact
        }
    }

    fn from_bits(bits: u64) -> Bound {
        match bits & 3 {
            0 => Bound::Exact,
            1 => Bound::Lower,
            _ => Bound::Upper,
        }
    }
}

/// One entry of the table.
#[derive(Clone, Copy, Debug)]
pub struct Entry {
    /// Value for the side to move of the position.
    pub value: i32,
    /// Best move encoded as a compact 16-bit [`Move`], if any.
    pub best: Option<Move>,
    pub depth: i32,
    pub flag: Bound,
    /// Static evaluation of the position, if it was computed.
    pub static_eval: Option<i32>,
}

/// The check and data words of a slot, aligned so that it never straddles two cache lines.
#[repr(C, align(16))]
struct Slot([AtomicU64; 2]);

/// Four slots sharing one 64-byte cache line for clustered probing and replacement.
#[repr(C, align(64))]
struct Bucket([Slot; BUCKET_SLOTS]);

/// Lock-free transposition table with four-slot buckets.
pub struct Table {
    buckets: Box<[Bucket]>,
    age: AtomicU8,
}

/// Hints Linux to back a large transposition table with 2 MiB transparent huge pages, reducing
/// TLB misses on random probes. Must run before the pages are faulted in by `clear`.
#[cfg(target_os = "linux")]
fn advise_hugepage(ptr: *const u8, len: usize) {
    const MADV_HUGEPAGE: i32 = 14;
    const HUGE_PAGE_MIN: usize = 2 * 1024 * 1024;
    const PAGE_SIZE: usize = 4096;
    if len < HUGE_PAGE_MIN {
        return;
    }
    extern "C" {
        fn madvise(addr: *mut std::ffi::c_void, length: usize, advice: i32) -> i32;
    }
    let addr = ptr as usize;
    let aligned = (addr + PAGE_SIZE - 1) & !(PAGE_SIZE - 1);
    let offset = aligned - addr;
    if len > offset {
        // SAFETY: `aligned..aligned + (len - offset)` lies strictly inside our owned allocation
        // and `aligned` is page-aligned; `madvise` is advisory and errors are harmless.
        unsafe {
            let _ = madvise(
                aligned as *mut std::ffi::c_void,
                len - offset,
                MADV_HUGEPAGE,
            );
        }
    }
}

impl Table {
    /// A table of about `megabytes` MB.
    pub fn with_megabytes(megabytes: usize) -> Table {
        Table::with_slots((megabytes.max(1) * 1024 * 1024) / SLOT_BYTES)
    }

    /// A table with at least `count` slots (at least 1024), rounded up to full 4-slot buckets.
    pub fn with_slots(count: usize) -> Table {
        let bucket_count = count.max(1024).div_ceil(BUCKET_SLOTS);
        // SAFETY: a bucket of zeros is four slots of two atomic words holding 0 (empty slots).
        let buckets = unsafe { Box::<[Bucket]>::new_zeroed_slice(bucket_count).assume_init() };
        #[cfg(target_os = "linux")]
        advise_hugepage(buckets.as_ptr().cast::<u8>(), bucket_count * BUCKET_BYTES);
        let mut table = Table {
            buckets,
            age: AtomicU8::new(0),
        };
        // The allocator may hand out zeroed pages that are not yet in memory: writing them here
        // keeps the page faults out of the first search.
        table.clear_mut();
        table
    }

    /// Mark the start of a new search: old entries become easier to replace.
    pub fn new_search(&self) {
        self.age.fetch_add(1, Relaxed);
    }

    /// Empty the table with exclusive access, using byte-slice fills so LLVM emits `memset`.
    pub fn clear_mut(&mut self) {
        *self.age.get_mut() = 0;
        let threads = clear_thread_count(self.buckets.len() * BUCKET_SLOTS);
        let len = self.buckets.len() * BUCKET_BYTES;
        // SAFETY: `Bucket` is `#[repr(C, align(64))]` wrapping four `Slot`s of `[AtomicU64; 2]`;
        // with `&mut self` no concurrent access can exist and all-zero bytes are valid empty slots.
        let bytes =
            unsafe { std::slice::from_raw_parts_mut(self.buckets.as_mut_ptr().cast::<u8>(), len) };
        if threads <= 1 {
            bytes.fill(0);
            return;
        }
        let chunk = bytes.len().div_ceil(threads);
        std::thread::scope(|scope| {
            for part in bytes.chunks_mut(chunk) {
                scope.spawn(move || part.fill(0));
            }
        });
    }

    /// Empty the table. A large one is zeroed by several threads, each on its own chunk.
    pub fn clear(&self) {
        self.age.store(0, Relaxed);
        fn zero(buckets: &[Bucket]) {
            for bucket in buckets {
                for slot in &bucket.0 {
                    for word in &slot.0 {
                        word.store(0, Relaxed);
                    }
                }
            }
        }
        let threads = clear_thread_count(self.buckets.len() * BUCKET_SLOTS);
        if threads <= 1 {
            zero(&self.buckets);
            return;
        }
        let chunk = self.buckets.len().div_ceil(threads);
        std::thread::scope(|scope| {
            for part in self.buckets.chunks(chunk) {
                scope.spawn(move || zero(part));
            }
        });
    }

    /// How many of the first 1000 slots hold an entry of the current search: the permille of the
    /// table in use (the slots are spread by the hash, so any thousand of them are a fair sample).
    pub fn hashfull(&self) -> usize {
        let age = self.age.load(Relaxed);
        let sample = 1000.min(self.buckets.len() * BUCKET_SLOTS);
        self.buckets
            .iter()
            .flat_map(|bucket| &bucket.0)
            .take(sample)
            .filter(|slot| matches!(read_any_slot(slot), Some((_, entry_age)) if entry_age == age))
            .count()
    }

    /// Whether nothing is stored.
    #[cfg(test)]
    pub fn is_empty(&self) -> bool {
        self.buckets
            .iter()
            .flat_map(|bucket| &bucket.0)
            .all(|s| s.0[1].load(Relaxed) & VALID == 0)
    }

    #[inline]
    fn bucket_index(&self, key: Key) -> usize {
        ((key as u128 * self.buckets.len() as u128) >> 64) as usize
    }

    /// Ask the cache for the bucket of `key` ahead of its probe, so the memory access overlaps other work.
    #[inline]
    pub fn prefetch(&self, key: &Key) {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: the index is inside the slice and a prefetch never faults or changes memory.
        unsafe {
            let bucket = self.buckets.as_ptr().add(self.bucket_index(*key)) as *const i8;
            std::arch::x86_64::_mm_prefetch(bucket, std::arch::x86_64::_MM_HINT_T0);
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = key;
    }

    pub fn probe(&self, key: &Key) -> Option<Entry> {
        let key = *key;
        let bucket = &self.buckets[self.bucket_index(key)].0;
        for slot in bucket {
            if let Some((entry, _)) = read_slot(slot, key) {
                return Some(entry);
            }
        }
        None
    }

    /// Store a result in the key's 4-slot bucket, classifying it against the original window of
    /// the search. On a same-key hit, a shallower non-exact entry of the current search is ignored
    /// and an existing best move or static evaluation is preserved when the new one is `None`. On a miss into a full bucket,
    /// the slot minimizing age- and exact-adjusted depth is evicted unless it is a deeper entry of
    /// the current search. Returns the depth of the evicted entry of another position, if any.
    pub fn store(
        &self,
        key: Key,
        value: i32,
        best: Option<Move>,
        depth: i32,
        original_window: (i32, i32),
        static_eval: Option<i32>,
    ) -> Option<i32> {
        let bucket = &self.buckets[self.bucket_index(key)].0;
        let age = self.age.load(Relaxed);
        let flag = Bound::classify(value, original_window);
        let mut empty_idx = None;
        let mut victim_idx = 0usize;
        let mut victim_score = i32::MAX;
        let mut victim_depth = 0i32;
        let mut victim_age = 0u8;

        for (idx, slot) in bucket.iter().enumerate() {
            match read_any_slot(slot) {
                None => {
                    if empty_idx.is_none() {
                        empty_idx = Some(idx);
                    }
                }
                Some(((old_key, old_entry), old_age)) if old_key == key => {
                    if old_age == age && old_entry.depth > depth && flag != Bound::Exact {
                        return None;
                    }
                    let preserved_best = best.or(old_entry.best);
                    let preserved_eval = static_eval.or(old_entry.static_eval);
                    write_slot(
                        slot,
                        key,
                        value,
                        preserved_best,
                        depth,
                        flag,
                        age,
                        preserved_eval,
                    );
                    return None;
                }
                Some(((_, old_entry), old_age)) => {
                    let score = old_entry.depth - 8 * i32::from(age.wrapping_sub(old_age))
                        + 2 * i32::from(old_entry.flag == Bound::Exact);
                    if score < victim_score {
                        victim_score = score;
                        victim_idx = idx;
                        victim_depth = old_entry.depth;
                        victim_age = old_age;
                    }
                }
            }
        }

        if let Some(idx) = empty_idx {
            write_slot(
                &bucket[idx],
                key,
                value,
                best,
                depth,
                flag,
                age,
                static_eval,
            );
            return None;
        }
        if victim_age == age && victim_depth > depth {
            return None;
        }
        write_slot(
            &bucket[victim_idx],
            key,
            value,
            best,
            depth,
            flag,
            age,
            static_eval,
        );
        Some(victim_depth)
    }
}

/// The two words of `slot`: check and data.
#[inline]
fn load_slot(slot: &Slot) -> (u64, u64) {
    (slot.0[0].load(Relaxed), slot.0[1].load(Relaxed))
}

#[inline]
fn read_slot(slot: &Slot, key: Key) -> Option<(Entry, u8)> {
    let (check, data) = load_slot(slot);
    if data & VALID == 0 || check ^ data != key {
        return None;
    }
    Some(decode(data))
}

/// The valid entry in `slot` whatever its key: `(key, entry)` and its age.
#[inline]
fn read_any_slot(slot: &Slot) -> Option<((u64, Entry), u8)> {
    let (check, data) = load_slot(slot);
    if data & VALID == 0 {
        return None;
    }
    let (entry, age) = decode(data);
    Some(((check ^ data, entry), age))
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn write_slot(
    slot: &Slot,
    key: Key,
    value: i32,
    best: Option<Move>,
    depth: i32,
    flag: Bound,
    age: u8,
    static_eval: Option<i32>,
) {
    debug_assert!(i16::try_from(value).is_ok(), "{value}");
    debug_assert!(best.is_none_or(|m| !m.is_none()));
    let data = VALID
        | best.map_or(0, |m| u64::from(m.raw()))
        | ((depth.clamp(0, BYTE as i32) as u64) << DEPTH_SHIFT)
        | ((flag as u64) << BOUND_SHIFT)
        | ((age as u64) << AGE_SHIFT)
        | (u64::from(value as u16) << VALUE_SHIFT)
        | (static_eval.map_or(0, |eval| {
            (eval.clamp(-EVAL_LIMIT, EVAL_LIMIT) + EVAL_OFFSET) as u64
        }) << EVAL_SHIFT);
    slot.0[1].store(data, Relaxed);
    slot.0[0].store(key ^ data, Relaxed);
}

/// The number of threads to use when zeroing `slot_count` slots.
fn clear_thread_count(slot_count: usize) -> usize {
    if slot_count >= PARALLEL_CLEAR_SLOTS {
        std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
            .min(8)
    } else {
        1
    }
}

/// The entry and the age that the data word of a valid slot holds.
fn decode(data: u64) -> (Entry, u8) {
    let best = (data & BEST_MASK) as u16;
    let eval = ((data >> EVAL_SHIFT) & EVAL_MASK) as i32;
    let entry = Entry {
        value: i32::from((data >> VALUE_SHIFT) as u16 as i16),
        best: if best == 0 {
            None
        } else {
            Some(Move::from_raw(best))
        },
        depth: ((data >> DEPTH_SHIFT) & BYTE) as i32,
        flag: Bound::from_bits(data >> BOUND_SHIFT),
        static_eval: (eval != 0).then(|| eval - EVAL_OFFSET),
    };
    (entry, ((data >> AGE_SHIFT) & BYTE) as u8)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::scores::MATE;

    fn key(n: u64) -> Key {
        n.wrapping_mul(0x9E37_79B9_7F4A_7C15)
    }

    #[test]
    fn an_entry_comes_back_as_it_was_stored() {
        let table = Table::with_slots(4096);
        table.store(
            key(1),
            -30_995,
            Some(Move::from_raw(1234)),
            5,
            (-32_000, 32_000),
            None,
        );
        let entry = table.probe(&key(1)).unwrap();
        assert_eq!(
            (entry.value, entry.best, entry.depth, entry.flag),
            (-30_995, Some(Move::from_raw(1234)), 5, Bound::Exact)
        );
        table.store(key(2), 90, None, 3, (-100, 50), None);
        let entry = table.probe(&key(2)).unwrap();
        assert_eq!((entry.best, entry.flag), (None, Bound::Lower));
        assert!(table.probe(&key(3)).is_none());
    }

    #[test]
    fn the_extreme_values_do_not_spill_into_the_other_fields() {
        let table = Table::with_slots(4096);
        for value in [-INFINITE, -MATE, -1, 0, MATE, INFINITE] {
            let best = Some(Move::from_raw(u16::MAX));
            let window = (-INFINITE - 1, INFINITE + 1);
            table.store(key(1), value, best, 255, window, None);
            let entry = table.probe(&key(1)).unwrap();
            assert_eq!(
                (entry.value, entry.best, entry.depth, entry.flag),
                (value, best, 255, Bound::Exact)
            );
        }
    }

    #[test]
    fn the_static_eval_round_trips_and_survives_an_overwrite_without_one() {
        let table = Table::with_slots(4096);
        let best = Some(Move::from_raw(u16::MAX));
        let window = (-INFINITE - 1, INFINITE + 1);
        let evals = [-EVAL_LIMIT, -1, 0, 1, EVAL_LIMIT].map(Some);
        for (n, eval) in std::iter::once(None).chain(evals).enumerate() {
            let k = key(n as u64 + 1);
            table.store(k, -1, best, 255, window, eval);
            let entry = table.probe(&k).unwrap();
            assert_eq!(
                (entry.value, entry.best, entry.depth, entry.flag),
                (-1, best, 255, Bound::Exact)
            );
            assert_eq!(entry.static_eval, eval);
            table.store(k, 2, None, 255, window, None);
            let entry = table.probe(&k).unwrap();
            assert_eq!((entry.value, entry.static_eval), (2, eval));
        }
    }

    #[test]
    fn the_table_in_use_counts_only_the_entries_of_the_current_search() {
        let table = Table::with_slots(1024);
        assert_eq!(table.hashfull(), 0);
        for n in 0..5000 {
            table.store(key(n), 0, None, 1, (-10, 10), None);
        }
        let full = table.hashfull();
        assert!((500..=1000).contains(&full), "{full}");
        table.new_search();
        assert_eq!(table.hashfull(), 0);
    }

    #[test]
    fn bounds_are_classified_against_the_original_window() {
        let table = Table::with_slots(4096);
        table.store(key(1), -80, None, 3, (-50, 200), None);
        table.store(key(2), 300, None, 3, (-50, 200), None);
        table.store(key(3), 10, None, 3, (-50, 200), None);
        assert_eq!(table.probe(&key(1)).unwrap().flag, Bound::Upper);
        assert_eq!(table.probe(&key(2)).unwrap().flag, Bound::Lower);
        assert_eq!(table.probe(&key(3)).unwrap().flag, Bound::Exact);
    }

    #[test]
    fn a_deeper_entry_of_the_same_search_is_not_replaced_by_a_shallower_one_of_another_position() {
        let table = Table::with_slots(1024);
        let bucket = table.bucket_index(key(1));
        let keys: Vec<Key> = (1..100_000u64)
            .map(key)
            .filter(|k| table.bucket_index(*k) == bucket)
            .take(5)
            .collect();
        for &k in &keys[..4] {
            table.store(k, 0, None, 6, (-100, 100), None);
        }
        let fifth = keys[4];
        table.store(fifth, 20, None, 2, (-100, 100), None);
        assert!(keys[..4].iter().all(|k| table.probe(k).is_some()));
        assert!(table.probe(&fifth).is_none());
        table.new_search();
        table.store(fifth, 20, None, 2, (-100, 100), None);
        assert!(
            table.probe(&fifth).is_some(),
            "an old entry yields to a new search"
        );
    }

    #[test]
    fn four_keys_coexist_in_one_bucket() {
        let table = Table::with_slots(1024);
        let bucket = table.bucket_index(key(1));
        let keys: Vec<Key> = (1..100_000u64)
            .map(key)
            .filter(|k| table.bucket_index(*k) == bucket)
            .take(4)
            .collect();
        for (i, &k) in keys.iter().enumerate() {
            table.store(k, i as i32 * 10, None, 4, (-100, 100), None);
        }
        for (i, &k) in keys.iter().enumerate() {
            assert_eq!(table.probe(&k).unwrap().value, i as i32 * 10);
        }
    }

    #[test]
    fn same_key_shallower_overwrite_blocked_unless_exact() {
        let table = Table::with_slots(1024);
        let k = key(42);
        table.store(k, 50, None, 6, (-100, 100), None);
        // Shallower lower bound in the same search is rejected.
        table.store(k, 80, None, 3, (0, 80), None);
        let entry = table.probe(&k).unwrap();
        assert_eq!(
            (entry.value, entry.depth, entry.flag),
            (50, 6, Bound::Exact)
        );
        // Shallower exact entry replaces it.
        table.store(k, 60, None, 3, (-100, 100), None);
        let entry = table.probe(&k).unwrap();
        assert_eq!(
            (entry.value, entry.depth, entry.flag),
            (60, 3, Bound::Exact)
        );
    }

    #[test]
    fn same_key_without_best_preserves_prior_best() {
        let table = Table::with_slots(1024);
        let k = key(99);
        let best = Some(Move::from_raw(77));
        table.store(k, 10, best, 4, (-100, 100), None);
        table.store(k, 25, None, 6, (-100, 100), None);
        let entry = table.probe(&k).unwrap();
        assert_eq!((entry.value, entry.depth, entry.best), (25, 6, best));
    }

    #[test]
    fn threads_writing_the_same_slots_never_produce_a_wrong_entry() {
        let table = Table::with_slots(1024);
        let expected = |n: u64| (n % 1000) as i32 - 500;
        std::thread::scope(|scope| {
            for thread in 0..8u64 {
                let table = &table;
                scope.spawn(move || {
                    for round in 0..20_000u64 {
                        let n = (round * 8 + thread) % 5000;
                        table.store(
                            key(n),
                            expected(n),
                            Some(Move::from_raw((n % 1000 + 1) as u16)),
                            (n % 30) as i32,
                            (-1000, 1000),
                            None,
                        );
                        let probe = (round * 31 + thread) % 5000;
                        if let Some(entry) = table.probe(&key(probe)) {
                            assert_eq!(entry.value, expected(probe));
                            assert_eq!(
                                entry.best,
                                Some(Move::from_raw((probe % 1000 + 1) as u16))
                            );
                        }
                    }
                });
            }
        });
    }
}
