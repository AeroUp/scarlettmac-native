//! The native host: victory-gpu's work for a host GPU API reached through `victory_backend`'s
//! traits instead of `windows::Win32::Graphics::Direct3D12`. Platform neutral and generic over the
//! backend, so it builds (and is linted) on the Windows target too; on macOS it is instantiated with
//! `victory_metal::metal::Metal` ([`Host`]). The D3D12 host (`host.rs`, `draw.rs`, ...) is untouched.
//!
//! Module selection is by `cfg`, not at run time: `crate::host` and everything under it exist only
//! with `cfg(windows)`, and this module is what a macOS build links the title-facing objects
//! (`list.rs`, `queue.rs`, `fence.rs`) to.
//!
//! [`memory`] title memory as zero-copy pools (no shadow, watch or copy-back), [`descriptors`]
//! the title's views for the backend, [`list`] a command list, [`host`] queues, pipelines, heaps and
//! submission, [`title`] the title's queues, fences and lists on top of them; `glue` (macOS) is
//! the one instance the title-facing objects call, and its [`pool_observer`] is what the runtime's
//! physical-memory observer forwards to.

/// Whether environment variable `$name` is set, read once per call site (draws ask per draw).
macro_rules! env_set {
    ($name:literal) => {{
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os($name).is_some())
    }};
}

/// Whether the pass trace's window is open (`VICTORY_TRACE_PASSES`, see `glue::pass_present`):
/// false unless that variable is set, so every pass-trace line costs one relaxed load otherwise.
static PASS_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(crate) fn pass_on() -> bool {
    PASS_ON.load(std::sync::atomic::Ordering::Relaxed)
}

pub mod addr;
#[cfg(target_os = "macos")]
pub mod builder;
pub mod console_state;
pub(crate) mod descriptor_trace;
pub mod descriptors;
pub mod freed;
#[cfg(target_os = "macos")]
pub(crate) mod geometry_trace;
pub mod pipelines;
pub(crate) mod glue;
#[cfg(target_os = "macos")]
pub(crate) mod gpu_vertex_trace;
/// `VICTORY_TRACE_FRAME`: the host's side of a frame (call times, lock waits, texture work).
#[cfg(target_os = "macos")]
pub(crate) mod hosttime;
pub mod host;
pub mod list;
/// `VICTORY_TRACE_LOCK`: what the host's lock is held for, by call site and by part.
pub(crate) mod locktime;
pub mod memory;
#[cfg(target_os = "macos")]
pub(crate) mod rt;
pub mod shaders;
pub mod state;
/// `VICTORY_TRACE_TEX_SYNC`: the bytes of texture memory submissions read, by why they read them.
pub(crate) mod tex_sync_trace;
pub mod textures;
pub mod title;
#[cfg(target_os = "macos")]
pub(crate) mod title_watch;

#[cfg(target_os = "macos")]
pub type Host = host::NativeHost<victory_metal::metal::Metal>;

#[cfg(target_os = "macos")]
pub use glue::{
    FramePacing, MemoryParts, create_layer, draws, frame_pacing, frames_presented, gpu_busy_nanos,
    last_frame, last_frame_size, memory_parts, pool_observer, pools, render_target_shapes, set_event_hook,
    set_caller_hook, set_layer, shader_stats, structure_report, texture_budget_bytes, title_residency,
};

/// Frames presented so far, read without the host's lock: a stall report must not wait behind the
/// call that is stalling.
#[cfg(target_os = "macos")]
pub fn presented_frames() -> u64 {
    crate::queue::presented()
}

/// What the last host call entered, how long ago, on which host thread number: a stall report
/// joins this with the loader's thread dump (which names the title's own threads).
#[cfg(target_os = "macos")]
pub fn host_phase() -> Option<(&'static str, f64, u64)> {
    hosttime::phase_now()
}

#[cfg(test)]
thread_local! {
    /// [`safe_read`] calls on this thread (a system call each), for tests.
    pub(crate) static SAFE_READS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Reads `out.len()` bytes at `at` from this process, false if they cannot be read (unmapped
/// memory: the kernel checks, nothing faults).
pub fn safe_read(at: *const u8, out: &mut [u8]) -> bool {
    #[cfg(test)]
    SAFE_READS.with(|n| n.set(n.get() + 1));
    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            static mach_task_self_: u32;
            fn mach_vm_read_overwrite(
                task: u32,
                address: u64,
                size: u64,
                data: u64,
                out_size: *mut u64,
            ) -> i32;
        }
        let mut got = 0u64;
        // SAFETY: `out` is writable for its length; the kernel validates the source range.
        let r = unsafe {
            mach_vm_read_overwrite(
                mach_task_self_,
                at as u64,
                out.len() as u64,
                out.as_mut_ptr() as u64,
                &mut got,
            )
        };
        r == 0 && got == out.len() as u64
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (at, out);
        false
    }
}

/// The most [`safe_read_copied`] asks the kernel for in one call: one 16 KiB page.
pub(crate) const COPIED_READ_PIECE: usize = 16 << 10;

/// Whether [`safe_read_copied`] reads a range of `len` bytes a piece at a time (`whole`:
/// `VICTORY_TEXTURE_READ_WHOLE`, which asks for one call as before).
pub(crate) fn reads_in_pieces(len: usize, whole: bool) -> bool {
    !whole && len > COPIED_READ_PIECE
}

/// [`safe_read`] for large ranges (texture memory): the same bytes, read at most
/// [`COPIED_READ_PIECE`] a call.
///
/// A `mach_vm_read_overwrite` of more than a couple of pages into a page-aligned buffer does not
/// copy bytes into the buffer: the kernel makes a copy object and puts it in the buffer's place in
/// the address map. Each page of the buffer then faults when it is first read (the hash) and the
/// pages the buffer had are thrown away, and with several threads reading at once the map
/// changes queue behind one another. A read of one page is copied straight into the buffer the
/// caller already has. Measured under Rosetta on a 32 MiB texture mapped 64 KiB at a time from a
/// memory entry, six threads (docs/native-host.md, "What reading a texture's memory costs"):
/// read + hash 29.7 ms a texture in one call, 14.2 ms in 16 KiB pieces.
///
/// False as soon as a piece cannot be read. What `out` holds then is not to be relied on (the
/// pieces before it are read; a failed whole read may leave the buffer as it was): the texture
/// reads that call this go over the range again region by region and write every byte of it.
/// `VICTORY_TEXTURE_READ_WHOLE=1` reads in one call as before.
pub fn safe_read_copied(at: *const u8, out: &mut [u8]) -> bool {
    static WHOLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let whole = *WHOLE.get_or_init(|| {
        let whole = crate::switch::on("VICTORY_TEXTURE_READ_WHOLE");
        tracing::info!(whole, "texture memory reads (VICTORY_TEXTURE_READ_WHOLE=1 for one call a span, as before)");
        whole
    });
    if !reads_in_pieces(out.len(), whole) {
        return safe_read(at, out);
    }
    out.chunks_mut(COPIED_READ_PIECE)
        .enumerate()
        .all(|(i, piece)| safe_read(at.wrapping_add(i * COPIED_READ_PIECE), piece))
}

#[cfg(all(test, target_os = "macos"))]
mod tests;

#[cfg(test)]
mod vertex_tests;
