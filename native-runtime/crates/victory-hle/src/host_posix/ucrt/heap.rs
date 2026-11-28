//! `api-ms-win-crt-heap`: the title's allocator -- mimalloc (16-byte aligned, and `_aligned_*`
//! memory is freeable by `free`, so either free works).
//!
//! The title calls `malloc`/`free` from every thread it has, many times a frame. On macOS the
//! process runs x86-64 under Rosetta, where even a relaxed atomic read-modify-write costs a
//! handshake mimalloc's own counters avoid: the live-bytes accounting is therefore per thread (see
//! [`heap_bytes`]).

use std::cell::Cell;
use std::ffi::c_void;
use std::sync::atomic::{AtomicI32, AtomicIsize, Ordering};
use std::sync::{Mutex, OnceLock};

use libmimalloc_sys as mi;

use super::{EINVAL, ENOMEM, exports, set_errno};

unsafe extern "C" {
    /// `mi_usable_size`, which the bindings only declare behind their `extended` feature: the bytes
    /// a block holds (at least what was asked for, rounded up as the allocator's size class is).
    fn mi_usable_size(p: *const c_void) -> usize;
}

static NEW_MODE: AtomicI32 = AtomicI32::new(0);

/// Every thread's live-bytes counter, for [`heap_bytes`]: this thread's is in [`LIVE`].
///
/// A thread's counter is a cache line of its own that only that thread writes -- a plain load and a
/// store, never a read-modify-write, which under Rosetta costs a handshake between the cores. A
/// counter stays here after its thread ends, because a block can outlive the thread that allocated
/// it and be freed by another one: that free counts against the dead thread's counter, and dropping
/// the counter would lose it. The cost is one cache line per thread that has ever allocated.
static COUNTERS: OnceLock<Mutex<Vec<&'static AtomicIsize>>> = OnceLock::new();

fn registry() -> &'static Mutex<Vec<&'static AtomicIsize>> {
    COUNTERS.get_or_init(|| Mutex::new(Vec::new()))
}

thread_local! {
    /// This thread's counter, or null until it first allocates.
    static LIVE: Cell<*const AtomicIsize> = const { Cell::new(std::ptr::null()) };
}

/// This thread's live-bytes counter, made on first use.
fn counter() -> &'static AtomicIsize {
    LIVE.with(|slot| {
        let p = slot.get();
        if !p.is_null() {
            // SAFETY: the counter this thread registered, which never leaves the registry.
            return unsafe { &*p };
        }
        let counter: &'static AtomicIsize = Box::leak(Box::new(AtomicIsize::new(0)));
        registry()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(counter);
        slot.set(counter);
        counter
    })
}

/// Counts `delta` bytes into this thread's counter.
#[inline]
fn count(delta: isize) {
    let c = counter();
    c.store(c.load(Ordering::Relaxed) + delta, Ordering::Relaxed);
}

/// Bytes live in the title's C runtime heap -- the allocator behind its `malloc`/`new`.
///
/// On the console this heap comes out of the title's memory budget like everything else, so it is
/// counted as the title's (not the host's): `xmem::title_memory` reports it, and the memory line
/// shows it. Without this the title's pools (7,607 MiB, its whole console budget) plus 2+ GB of
/// heap looked like 7.6 GB used, while the process held 13 GB.
///
/// The figure is the sum of the threads' counters ([`COUNTERS`]), clamped at zero: a block freed on
/// another thread than the one that allocated it counts against that thread, which may take its own
/// figure below zero.
pub fn heap_bytes() -> u64 {
    let live: i64 = registry()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .map(|c| c.load(Ordering::Relaxed) as i64)
        .sum();
    live.max(0) as u64
}

/// The block `p` holds, in bytes (0 for null).
fn block_size(p: *const c_void) -> usize {
    if p.is_null() {
        return 0;
    }
    // SAFETY: a block this module allocated, and has not freed yet.
    unsafe { mi_usable_size(p) }
}

/// Counts `p` (a live block) and returns it; a null answer is out of memory.
fn checked(p: *mut c_void) -> *mut c_void {
    if p.is_null() {
        set_errno(ENOMEM);
        return p;
    }
    count(block_size(p) as isize);
    p
}

pub extern "system" fn malloc(size: usize) -> *mut c_void {
    // SAFETY: plain allocation.
    checked(unsafe { mi::mi_malloc(size.max(1)) })
}

pub extern "system" fn calloc(count: usize, size: usize) -> *mut c_void {
    let (count, size) = if count == 0 || size == 0 {
        (1, 1)
    } else {
        (count, size)
    };
    let Some(total) = count.checked_mul(size) else {
        set_errno(ENOMEM);
        return std::ptr::null_mut();
    };
    // SAFETY: plain zeroed allocation.
    checked(unsafe { mi::mi_zalloc(total) })
}

pub extern "system" fn realloc(p: *mut c_void, size: usize) -> *mut c_void {
    if size == 0 && !p.is_null() {
        // The CRT frees on a zero size and returns null.
        free(p);
        return std::ptr::null_mut();
    }
    let before = block_size(p);
    // SAFETY: null or the title's own allocation; on failure the old block stays live.
    let q = unsafe { mi::mi_realloc(p, size.max(1)) };
    if q.is_null() {
        set_errno(ENOMEM);
        return q;
    }
    count(block_size(q) as isize - before as isize);
    q
}

pub extern "system" fn free(p: *mut c_void) {
    if p.is_null() {
        return;
    }
    count(-(block_size(p) as isize));
    // SAFETY: the title's own allocation (aligned ones included).
    unsafe { mi::mi_free(p) };
}

pub extern "system" fn _recalloc(p: *mut c_void, count: usize, size: usize) -> *mut c_void {
    let Some(total) = count.checked_mul(size) else {
        set_errno(ENOMEM);
        return std::ptr::null_mut();
    };
    if total == 0 {
        return if p.is_null() {
            calloc(1, 1)
        } else {
            free(p);
            std::ptr::null_mut()
        };
    }
    let old = block_size(p);
    let q = realloc(p, total);
    if !q.is_null() && total > old {
        // SAFETY: the new tail of the block just resized.
        unsafe { q.cast::<u8>().add(old).write_bytes(0, total - old) };
    }
    q
}

pub extern "system" fn _msize(p: *mut c_void) -> usize {
    if p.is_null() {
        set_errno(EINVAL);
        return usize::MAX;
    }
    block_size(p)
}

pub extern "system" fn _expand(_p: *mut c_void, _size: usize) -> *mut c_void {
    // Never grows in place.
    std::ptr::null_mut()
}

pub extern "system" fn _aligned_malloc(size: usize, align: usize) -> *mut c_void {
    if !align.is_power_of_two() {
        set_errno(EINVAL);
        return std::ptr::null_mut();
    }
    // SAFETY: `align` is a power of two, at least 16 as the CRT's own blocks are.
    checked(unsafe { mi::mi_malloc_aligned(size.max(1), align.max(16)) })
}

pub extern "system" fn _aligned_free(p: *mut c_void) {
    // Aligned blocks are freed by the plain `free`, as the CRT documents.
    free(p);
}

pub extern "system" fn _aligned_realloc(p: *mut c_void, size: usize, align: usize) -> *mut c_void {
    if p.is_null() {
        return _aligned_malloc(size, align);
    }
    if size == 0 {
        free(p);
        return std::ptr::null_mut();
    }
    if !align.is_power_of_two() {
        set_errno(EINVAL);
        return std::ptr::null_mut();
    }
    let before = block_size(p);
    // SAFETY: the title's own allocation; on failure the old block stays live.
    let q = unsafe { mi::mi_realloc_aligned(p, size, align.max(16)) };
    if q.is_null() {
        set_errno(ENOMEM);
        return q;
    }
    count(block_size(q) as isize - before as isize);
    q
}

pub extern "system" fn _aligned_msize(p: *mut c_void, _align: usize, _offset: usize) -> usize {
    _msize(p)
}

pub extern "system" fn _set_new_mode(mode: i32) -> i32 {
    if !(0..=1).contains(&mode) {
        set_errno(EINVAL);
        return -1;
    }
    NEW_MODE.swap(mode, Ordering::Relaxed)
}

pub extern "system" fn _query_new_mode() -> i32 {
    NEW_MODE.load(Ordering::Relaxed)
}

/// No new-handler: `operator new` does not retry.
pub extern "system" fn _callnewh(_size: usize) -> i32 {
    0
}

pub extern "system" fn _set_new_handler(_handler: usize) -> usize {
    0
}

pub extern "system" fn _get_heap_handle() -> usize {
    1
}

/// `_HEAPOK`.
pub extern "system" fn _heapchk() -> i32 {
    -2
}

pub extern "system" fn _heapmin() -> i32 {
    0
}

exports!(pub(super) fn lookup;
    malloc, calloc, realloc, free, _recalloc, _msize, _expand, _aligned_malloc, _aligned_free,
    _aligned_realloc, _aligned_msize, _set_new_mode, _query_new_mode, _callnewh,
    _set_new_handler, _get_heap_handle, _heapchk, _heapmin;
    "_malloc_base" => malloc, "_calloc_base" => calloc, "_realloc_base" => realloc,
    "_free_base" => free, "_msize_base" => _msize, "_recalloc_base" => _recalloc);

#[cfg(test)]
mod tests {
    use super::*;

    /// The title's heap is the title's memory: what it allocates is counted, and what it frees is
    /// given back (other tests allocate at the same time, so only this test's own growth is
    /// asserted).
    #[test]
    fn the_title_heap_is_counted_and_given_back() {
        let before = heap_bytes();
        let p = malloc(4096);
        assert!(!p.is_null());
        assert!(heap_bytes() >= before + 4096, "malloc counts the block");
        let q = realloc(p, 8192);
        assert!(!q.is_null());
        assert!(heap_bytes() >= before + 8192, "realloc counts what replaced it");
        free(q);
        let a = malloc(65536);
        assert!(!a.is_null());
        assert!(heap_bytes() >= before + 65536, "and a later block is counted too");
        free(a);
    }

    /// A block freed on another thread than it was allocated on still leaves the sum.
    #[test]
    fn the_sum_survives_a_block_freed_by_another_thread() {
        let before = heap_bytes();
        let p = malloc(1 << 20) as usize;
        assert!(heap_bytes() >= before + (1 << 20));
        std::thread::spawn(move || free(p as *mut c_void))
            .join()
            .unwrap();
        assert!(heap_bytes() <= before + 4096, "the freed megabyte is gone");
    }

    #[test]
    fn blocks_are_16_byte_aligned_and_resizable() {
        let p = malloc(100);
        assert_eq!(p as usize % 16, 0);
        assert!(_msize(p) >= 100);
        let p = realloc(p, 1000);
        assert!(_msize(p) >= 1000);
        assert!(realloc(p, 0).is_null());
        let z = calloc(4, 8);
        // SAFETY: 32 bytes were allocated.
        assert!(
            unsafe { std::slice::from_raw_parts(z.cast::<u8>(), 32) }
                .iter()
                .all(|&b| b == 0)
        );
        let z = _recalloc(z, 8, 8);
        // SAFETY: 64 bytes now.
        assert!(
            unsafe { std::slice::from_raw_parts(z.cast::<u8>(), 64) }
                .iter()
                .all(|&b| b == 0)
        );
        free(z);
        let a = _aligned_malloc(10, 256);
        assert_eq!(a as usize % 256, 0);
        let a = _aligned_realloc(a, 5000, 256);
        assert_eq!(a as usize % 256, 0);
        _aligned_free(a);
        assert!(_aligned_malloc(8, 3).is_null());
        assert_eq!(_set_new_mode(1), 0);
        assert_eq!(_set_new_mode(0), 1);
    }

    #[test]
    fn calloc_and_recalloc_handle_zero_counts_and_sizes() {
        let a = calloc(0, usize::MAX);
        assert!(!a.is_null());
        free(a);
        let b = calloc(usize::MAX, 0);
        assert!(!b.is_null());
        free(b);

        let p = calloc(4, 8);
        assert!(!p.is_null());
        assert!(_recalloc(p, 0, 8).is_null());
        let p = calloc(4, 8);
        assert!(!p.is_null());
        assert!(_recalloc(p, 4, 0).is_null());

        let z = _recalloc(std::ptr::null_mut(), 0, 8);
        assert!(!z.is_null());
        // SAFETY: one zeroed byte was allocated.
        assert_eq!(unsafe { z.cast::<u8>().read() }, 0);
        free(z);
    }

    /// The title's heap under the load the game puts on it: eight threads, blocks of 16 B to
    /// 64 KiB, mostly small, allocating, reallocating and freeing. A measurement, not a check.
    ///
    /// `cargo test --release -p victory-hle --target x86_64-apple-darwin --
    /// --ignored bench_the_title_heap --nocapture`
    #[test]
    #[ignore = "a measurement, not a check: run it by name with --release"]
    fn bench_the_title_heap() {
        for threads in [1usize, 8] {
            let wall = std::time::Instant::now();
            std::thread::scope(|s| {
                for t in 0..threads as u64 {
                    s.spawn(move || bench_one_thread(t));
                }
            });
            let ns = wall.elapsed().as_nanos() as f64 / (BENCH_OPS * threads) as f64;
            println!("title heap: {threads} thread(s): {ns:.1} ns/op");
        }
    }

    /// Blocks per op, and the operations each thread of [`bench_the_title_heap`] does.
    const BENCH_OPS: usize = 500_000;
    const BENCH_SLOTS: usize = 64;

    /// A game-like size mix: mostly small, a few large (16 B to 64 KiB).
    fn bench_size(r: u64) -> usize {
        match r % 10 {
            0..=6 => 16 << (r / 10 % 5),  // 16 B to 256 B
            7..=8 => 256 << (r / 10 % 4), // 256 B to 2 KiB
            _ => 4096 << (r / 10 % 5),    // 4 KiB to 64 KiB
        }
    }

    fn bench_one_thread(thread: u64) {
        let mut state = 0x2545_f491_4f6c_dd1d ^ (thread + 1);
        let mut slots = [std::ptr::null_mut::<c_void>(); BENCH_SLOTS];
        for _ in 0..BENCH_OPS {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let slot = (state as usize) & (BENCH_SLOTS - 1);
            let n = bench_size(state >> 12);
            match (state >> 40) % 10 {
                // Churn: free what was there, then allocate again.
                0..=5 => {
                    free(slots[slot]);
                    slots[slot] = malloc(n);
                }
                6 => slots[slot] = realloc(slots[slot], n),
                // Free and leave the slot empty.
                7..=8 => {
                    free(slots[slot]);
                    slots[slot] = std::ptr::null_mut();
                }
                // A zeroed block, as the title's pools are.
                _ => {
                    free(slots[slot]);
                    slots[slot] = calloc(1, n);
                }
            }
        }
        for p in slots {
            free(p);
        }
    }
}
