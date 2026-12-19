//! The transposition table, shared without locks by every thread of a search.
//!
//! Each slot is two words: `check = key ^ data` and `data`, which packs the value, best move,
//! depth, bound, age and a validity bit. A reader accepts the slot only if the check matches, so a
//! slot torn by two writers at once is simply ignored (the usual XOR trick). The key is a 64-bit
//! Zobrist hash of the position (placement, side to move, castling rights and legal en
//! passant square; not the move counters, see `board::Key`), so two different positions can collide
//! with probability 2^-64 per pair.

use std::sync::atomic::{AtomicU64, AtomicU8, Ordering::Relaxed};

use super::scores::INFINITE;
use crate::board::{Key, MoveId};

// The data word: the best move as `id + 1` (0 is "none") in the low 16 bits, the depth, the bound,
// the age, the value (a signed 16 bits) and the validity bit at the shifts below.
const _: () = assert!(MoveId::MAX.bits() < u16::MAX);
// Every score of the search is within `±INFINITE`.
const _: () = assert!(INFINITE <= i16::MAX as i32);
const BEST_MASK: u64 = 0xFFFF;
const DEPTH_SHIFT: u32 = 16;
const BOUND_SHIFT: u32 = 24;
const AGE_SHIFT: u32 = 32;
const VALUE_SHIFT: u32 = 40;
const BYTE: u64 = 0xFF;

const SLOT_BYTES: usize = size_of::<Slot>();
const _: () = assert!(SLOT_BYTES == 16);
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
    /// Identity of the best move (see `board::MoveId`), if any.
    pub best: Option<MoveId>,
    pub depth: i32,
    pub flag: Bound,
}

/// The check and data words of a slot, aligned so that it never straddles two cache lines.
#[repr(C, align(16))]
struct Slot([AtomicU64; 2]);

/// Lock-free transposition table with one slot per index.
pub struct Table {
    slots: Box<[Slot]>,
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

    /// A table with `count` slots (at least 1024).
    pub fn with_slots(count: usize) -> Table {
        let count = count.max(1024);
        // SAFETY: a slot of zeros is two atomic words holding 0, a valid (empty) slot.
        let slots = unsafe { Box::<[Slot]>::new_zeroed_slice(count).assume_init() };
        #[cfg(target_os = "linux")]
        advise_hugepage(slots.as_ptr().cast::<u8>(), count * SLOT_BYTES);
        let mut table = Table {
            slots,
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
        let threads = clear_thread_count(self.slots.len());
        let len = self.slots.len() * SLOT_BYTES;
        // SAFETY: `Slot` is `#[repr(C, align(16))]` wrapping `[AtomicU64; 2]`; with `&mut self`
        // no concurrent access can exist and all-zero bytes are valid empty slots.
        let bytes =
            unsafe { std::slice::from_raw_parts_mut(self.slots.as_mut_ptr().cast::<u8>(), len) };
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
        fn zero(slots: &[Slot]) {
            for slot in slots {
                for word in &slot.0 {
                    word.store(0, Relaxed);
                }
            }
        }
        let threads = clear_thread_count(self.slots.len());
        if threads <= 1 {
            zero(&self.slots);
            return;
        }
        let chunk = self.slots.len().div_ceil(threads);
        std::thread::scope(|scope| {
            for part in self.slots.chunks(chunk) {
                scope.spawn(move || zero(part));
            }
        });
    }

    /// How many of the first 1000 slots hold an entry of the current search: the permille of the
    /// table in use (the slots are spread by the hash, so any thousand of them are a fair sample).
    pub fn hashfull(&self) -> usize {
        let age = self.age.load(Relaxed);
        (0..1000.min(self.slots.len()))
            .filter(
                |&index| matches!(self.read_any(index), Some((_, entry_age)) if entry_age == age),
            )
            .count()
    }

    /// Whether nothing is stored.
    #[cfg(test)]
    pub fn is_empty(&self) -> bool {
        self.slots.iter().all(|s| s.0[1].load(Relaxed) & VALID == 0)
    }

    fn index(&self, key: Key) -> usize {
        ((key as u128 * self.slots.len() as u128) >> 64) as usize
    }

    /// The two words of the slot at `index`: check and data.
    fn load(&self, index: usize) -> (u64, u64) {
        let slot = &self.slots[index].0;
        (slot[0].load(Relaxed), slot[1].load(Relaxed))
    }

    fn read(&self, index: usize, key: Key) -> Option<(Entry, u8)> {
        let (check, data) = self.load(index);
        if data & VALID == 0 || check ^ data != key {
            return None;
        }
        Some(decode(data))
    }

    /// Ask the cache for the slot of `key` ahead of its probe, so the memory access overlaps other work.
    #[inline]
    pub fn prefetch(&self, key: &Key) {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: the index is inside the slice and a prefetch never faults or changes memory.
        unsafe {
            let slot = self.slots.as_ptr().add(self.index(*key)) as *const i8;
            std::arch::x86_64::_mm_prefetch(slot, std::arch::x86_64::_MM_HINT_T0);
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = key;
    }

    pub fn probe(&self, key: &Key) -> Option<Entry> {
        let key = *key;
        self.read(self.index(key), key).map(|(entry, _)| entry)
    }

    /// Store a result, classifying it against the original window of the search. A slot holding
    /// a deeper entry of the current search for another position is kept. Returns the depth of the
    /// entry of another position that was overwritten, if any.
    pub fn store(
        &self,
        key: Key,
        value: i32,
        best: Option<MoveId>,
        depth: i32,
        original_window: (i32, i32),
    ) -> Option<i32> {
        let index = self.index(key);
        let age = self.age.load(Relaxed);
        let mut evicted = None;
        if let Some((old, old_age)) = self.read_any(index) {
            if old_age == age && old.0 != key && old.1.depth > depth {
                return None;
            }
            if old.0 != key {
                evicted = Some(old.1.depth);
            }
        }
        let flag = Bound::classify(value, original_window);
        debug_assert!(i16::try_from(value).is_ok(), "{value}");
        let data = VALID
            | best.map_or(0, |id| u64::from(id.bits()) + 1)
            | ((depth.clamp(0, BYTE as i32) as u64) << DEPTH_SHIFT)
            | ((flag as u64) << BOUND_SHIFT)
            | ((age as u64) << AGE_SHIFT)
            | (u64::from(value as u16) << VALUE_SHIFT);
        let slot = &self.slots[index].0;
        slot[1].store(data, Relaxed);
        slot[0].store(key ^ data, Relaxed);
        evicted
    }

    /// The valid slot at `index` whatever its key: `(key, entry)` and its age.
    fn read_any(&self, index: usize) -> Option<((u64, Entry), u8)> {
        let (check, data) = self.load(index);
        if data & VALID == 0 {
            return None;
        }
        let (entry, age) = decode(data);
        Some(((check ^ data, entry), age))
    }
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
    let entry = Entry {
        value: i32::from((data >> VALUE_SHIFT) as u16 as i16),
        best: if best == 0 {
            None
        } else {
            Some(MoveId::from_bits(best - 1))
        },
        depth: ((data >> DEPTH_SHIFT) & BYTE) as i32,
        flag: Bound::from_bits(data >> BOUND_SHIFT),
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
            Some(MoveId::from_bits(1234)),
            5,
            (-32_000, 32_000),
        );
        let entry = table.probe(&key(1)).unwrap();
        assert_eq!(
            (entry.value, entry.best, entry.depth, entry.flag),
            (-30_995, Some(MoveId::from_bits(1234)), 5, Bound::Exact)
        );
        table.store(key(2), 90, None, 3, (-100, 50));
        let entry = table.probe(&key(2)).unwrap();
        assert_eq!((entry.best, entry.flag), (None, Bound::Lower));
        assert!(table.probe(&key(3)).is_none());
    }

    #[test]
    fn the_extreme_values_do_not_spill_into_the_other_fields() {
        let table = Table::with_slots(4096);
        for value in [-INFINITE, -MATE, -1, 0, MATE, INFINITE] {
            let best = Some(MoveId::MAX);
            table.store(key(1), value, best, 255, (-INFINITE - 1, INFINITE + 1));
            let entry = table.probe(&key(1)).unwrap();
            assert_eq!(
                (entry.value, entry.best, entry.depth, entry.flag),
                (value, best, 255, Bound::Exact)
            );
        }
    }

    #[test]
    fn the_table_in_use_counts_only_the_entries_of_the_current_search() {
        let table = Table::with_slots(1024);
        assert_eq!(table.hashfull(), 0);
        for n in 0..5000 {
            table.store(key(n), 0, None, 1, (-10, 10));
        }
        let full = table.hashfull();
        assert!((500..=1000).contains(&full), "{full}");
        table.new_search();
        assert_eq!(table.hashfull(), 0);
    }

    #[test]
    fn bounds_are_classified_against_the_original_window() {
        let table = Table::with_slots(4096);
        table.store(key(1), -80, None, 3, (-50, 200));
        table.store(key(2), 300, None, 3, (-50, 200));
        table.store(key(3), 10, None, 3, (-50, 200));
        assert_eq!(table.probe(&key(1)).unwrap().flag, Bound::Upper);
        assert_eq!(table.probe(&key(2)).unwrap().flag, Bound::Lower);
        assert_eq!(table.probe(&key(3)).unwrap().flag, Bound::Exact);
    }

    #[test]
    fn a_deeper_entry_of_the_same_search_is_not_replaced_by_a_shallower_one_of_another_position() {
        let table = Table::with_slots(1024);
        // find two keys that share a slot
        let first = key(1);
        let slot = table.index(first);
        let second = (2..100_000u64)
            .map(key)
            .find(|k| table.index(*k) == slot)
            .unwrap();
        table.store(first, 0, None, 6, (-100, 100));
        table.store(second, 20, None, 2, (-100, 100));
        assert!(table.probe(&first).is_some() && table.probe(&second).is_none());
        table.new_search();
        table.store(second, 20, None, 2, (-100, 100));
        assert!(
            table.probe(&second).is_some(),
            "an old entry yields to a new search"
        );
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
                            Some(MoveId::from_bits((n % 1000) as u16)),
                            (n % 30) as i32,
                            (-1000, 1000),
                        );
                        let probe = (round * 31 + thread) % 5000;
                        if let Some(entry) = table.probe(&key(probe)) {
                            assert_eq!(entry.value, expected(probe));
                            assert_eq!(entry.best, Some(MoveId::from_bits((probe % 1000) as u16)));
                        }
                    }
                });
            }
        });
    }
}
