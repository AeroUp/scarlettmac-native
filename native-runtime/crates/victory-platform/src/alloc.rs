//! A global allocator that counts the bytes Rust code holds, so a run's memory line can say how
//! much of the process's malloc is the host's own heap and how much is somebody else's (the
//! title's UCRT heap calls the C library's `malloc` directly and does not pass through here,
//! Rosetta's translated code is mapped, not allocated).
//!
//! The counters are two relaxed atomics on the allocator's path: an allocation adds its size, a
//! free takes it away (saturating: a block allocated before this allocator was in place, or by
//! another runtime, still counts its free), and the high-water mark follows the live total. The
//! figures are for a memory line, not for accounting a leak; a run's `rust_heap_mib` next to
//! its footprint is what says whether to look at the host's structures at all.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// What the counters wrap: base macOS allocations go to mimalloc, the C library the title's own
/// `malloc` is (`victory_hle`'s `host_posix::ucrt::heap`), so a block either side allocated the
/// host can free, and a frame's many small host allocations are made in mimalloc's per-thread
/// arenas. Elsewhere the platform's `malloc`, as before.
#[cfg(target_os = "macos")]
const INNER: mimalloc::MiMalloc = mimalloc::MiMalloc;
#[cfg(not(target_os = "macos"))]
const INNER: System = System;

/// The allocator `apps/victory` installs on macOS (`#[global_allocator]`).
pub struct CountingAlloc;

static LIVE: AtomicU64 = AtomicU64::new(0);
static PEAK: AtomicU64 = AtomicU64::new(0);
/// Blocks of at least [`LARGE`] bytes live, and the rest: a footprint of a few big buffers is a
/// different problem from one of millions of small ones.
static LIVE_LARGE: AtomicU64 = AtomicU64::new(0);
/// What counts as a large block (the sync's batch buffers and the like).
pub const LARGE: usize = 1 << 20;

/// Bytes Rust code holds now, and the most it has held.
pub fn live_and_peak() -> (u64, u64) {
    (LIVE.load(Relaxed), PEAK.load(Relaxed))
}

/// Bytes of live blocks of at least [`LARGE`], and of the rest.
pub fn live_by_size() -> (u64, u64) {
    let large = LIVE_LARGE.load(Relaxed);
    (large, LIVE.load(Relaxed).saturating_sub(large))
}

/// Adds `n` bytes to the live total (and the high-water mark).
fn add(n: usize) {
    if n >= LARGE {
        LIVE_LARGE.fetch_add(n as u64, Relaxed);
    }
    let live = LIVE.fetch_add(n as u64, Relaxed) + n as u64;
    // The peak is the larger of what it was and what it is: a lost race writes a smaller value to
    // the same space, which the next allocation past it sets right.
    let mut peak = PEAK.load(Relaxed);
    while live > peak {
        match PEAK.compare_exchange_weak(peak, live, Relaxed, Relaxed) {
            Ok(_) => break,
            Err(seen) => peak = seen,
        }
    }
}

fn take(n: usize) {
    if n >= LARGE {
        let mut large = LIVE_LARGE.load(Relaxed);
        loop {
            let next = large.saturating_sub(n as u64);
            match LIVE_LARGE.compare_exchange_weak(large, next, Relaxed, Relaxed) {
                Ok(_) => break,
                Err(seen) => large = seen,
            }
        }
    }
    let mut live = LIVE.load(Relaxed);
    loop {
        let next = live.saturating_sub(n as u64);
        match LIVE.compare_exchange_weak(live, next, Relaxed, Relaxed) {
            Ok(_) => return,
            Err(seen) => live = seen,
        }
    }
}

// SAFETY: every method forwards to `INNER` (mimalloc on macOS, else the platform's `malloc`) and
// only adds the counters around it; the layout rules are the trait's.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: forwarded, with the caller's layout.
        let p = unsafe { INNER.alloc(layout) };
        if !p.is_null() {
            add(layout.size());
        }
        p
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: forwarded, with the caller's layout.
        let p = unsafe { INNER.alloc_zeroed(layout) };
        if !p.is_null() {
            add(layout.size());
        }
        p
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        take(layout.size());
        // SAFETY: forwarded, with the caller's layout.
        unsafe { INNER.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: forwarded, with the caller's layout and the new size.
        let p = unsafe { INNER.realloc(ptr, layout, new_size) };
        if !p.is_null() {
            take(layout.size());
            add(new_size);
        }
        p
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The counters follow what the allocator allocates and frees: a megabyte shows in the live
    /// total and goes when it is freed. The allocator is called directly (`CountingAlloc.alloc`):
    /// the test binary's own allocator is not this one, so nothing else is counted.
    #[test]
    fn the_live_total_follows_allocations() {
        let layout = Layout::from_size_align(1 << 20, 16).unwrap();
        let before = live_and_peak().0;
        // SAFETY: a layout of a megabyte, freed below with the same layout.
        let block = unsafe { CountingAlloc.alloc(layout) };
        assert!(!block.is_null());
        let (during, peak) = live_and_peak();
        assert!(during >= before + (1 << 20), "the megabyte is counted: {before} then {during}");
        assert!(peak >= during, "and the peak covers it");
        // SAFETY: the block above, with its own layout.
        unsafe { CountingAlloc.dealloc(block, layout) };
        let after = live_and_peak().0;
        assert!(after + (1 << 20) <= during, "and given back: {during} then {after}");
        // The megabyte is a large block; a small one is not.
        let (large, small) = live_by_size();
        let small_layout = Layout::from_size_align(4096, 16).unwrap();
        // SAFETY: a layout, freed below with the same one.
        let tiny = unsafe { CountingAlloc.alloc(small_layout) };
        let (large_after, small_after) = live_by_size();
        assert_eq!(large_after, large, "a 4 KiB block is not large");
        assert!(small_after >= small + 4096, "and is counted as small: {small} then {small_after}");
        // SAFETY: the block above, with its own layout.
        unsafe { CountingAlloc.dealloc(tiny, small_layout) };
        // A free with nothing to match it (a block from before the allocator was installed) does
        // not wrap the total: it stops at zero.
        take(1 << 40);
        assert_eq!(live_and_peak().0, 0);
        assert_eq!(live_by_size().0, 0);
    }
}
