//! Per-frame ray-tracing telemetry on the native host.
//!
//! The title builds its acceleration structures with the console's BVH builder
//! ([`super::builder`]) and walks them from compute programs that contain
//! `image_bvh*_intersect_ray` (`victory_shader`'s BVH lowering). Both live on the
//! title's own lists, so the host can count them as it records them:
//!
//! * **Acceleration-structure builds**: dispatches of a builder pipeline, with
//!   the thread counts of a `DispatchX` (one thread a node for its node
//!   writers) or the group counts of a plain dispatch, and any the builder's
//!   hold dropped (`VICTORY_BVH_BUILDER=1`).
//! * **Ray dispatches**: dispatches of a program that walks a structure, direct
//!   and indirect, and for an indirect one the groups its record asks for **as
//!   title memory holds it when the command is recorded**, by the gate's rule
//!   (`victory_metal::gfx::dispatch_record_runs`: `[x, 0, 0]` runs x groups).
//!   That read is on the CPU, before the GPU has run anything of the frame: a
//!   record a pass earlier in the same submission writes reads as whatever the
//!   last use left there, often zero. It does not decide what runs; the gate
//!   reads the record on the GPU right before the dispatch.
//! * **What the GPU ran** (`VICTORY_TRACE_RT` only): each landed indirect ray
//!   dispatch's group counts as its gate wrote them on the GPU
//!   (`victory_metal::gfx::take_gpu_dispatch_reads`), the `gpu_*` fields.
//! * **Dropped ray work**: a walked program's dispatch the host could not run
//!   (no host pipeline) and a builder dispatch its hold dropped.
//!
//! `VICTORY_TRACE_RT=1` logs one line a presented frame. Without it a line is
//! logged every 256 frames that carried any of this work, so a normal run shows
//! whether ray tracing ran at all. `ray_zero` and `ray_groups` are what the host
//! recorded; `gpu_zero` and `gpu_groups` are what ran.
//!
//! Observed, not console behaviour: the counters and their lines.

use std::collections::BTreeSet;
use std::sync::Mutex;

/// One frame's counters.
#[derive(Default, Clone)]
struct Frame {
    /// The frame the counters belong to (`u64::MAX`: none yet).
    frame: u64,
    /// The builder's dispatches that ran, and the nodes their counts name
    /// (thread counts of a `DispatchX`, or groups of a plain dispatch).
    builder_dispatches: u64,
    builder_nodes: u64,
    builder_dims: [u64; 3],
    /// The builder's dispatches a hold dropped.
    builder_dropped: u64,
    /// Walked programs' dispatches: direct and indirect, the indirect records
    /// recorded, how many of those asked for no groups as recorded, how many
    /// asked for x groups with a zero in y or z (which run x groups), the groups
    /// they asked for, and dispatches dropped for want of a host pipeline.
    ray_direct: u64,
    ray_indirect: u64,
    ray_records: u64,
    ray_zero: u64,
    ray_x_only: u64,
    ray_groups: u64,
    ray_dropped: u64,
    /// The walked programs involved ("compute <hash>"), each with its indirect records,
    /// zero records and groups asked for.
    ray_shaders: BTreeSet<String>,
    by_shader: std::collections::BTreeMap<String, [u64; 4]>,
}

/// The counters since the last present.
static FRAME: Mutex<Frame> = Mutex::new(Frame {
    frame: u64::MAX,
    builder_dispatches: 0,
    builder_nodes: 0,
    builder_dims: [0; 3],
    builder_dropped: 0,
    ray_direct: 0,
    ray_indirect: 0,
    ray_records: 0,
    ray_zero: 0,
    ray_x_only: 0,
    ray_groups: 0,
    ray_dropped: 0,
    ray_shaders: BTreeSet::new(),
    by_shader: std::collections::BTreeMap::new(),
});

fn with(f: impl FnOnce(&mut Frame)) {
    let mut frame = FRAME.lock().unwrap_or_else(|e| e.into_inner());
    let now = crate::frame::current();
    if frame.frame != now {
        *frame = Frame {
            frame: now,
            ..Default::default()
        };
    }
    f(&mut frame);
}

/// A builder dispatch that ran, with the counts it asked for: its `DispatchX`
/// thread counts (one a node) or a plain dispatch's groups.
pub(crate) fn note_builder(counts: [u32; 3], threads: bool) {
    with(|f| {
        f.builder_dispatches += 1;
        for (d, c) in f.builder_dims.iter_mut().zip(counts) {
            *d += u64::from(c);
        }
        let nodes =
            u64::from(counts[0]) * u64::from(counts[1].max(1)) * u64::from(counts[2].max(1));
        f.builder_nodes += if threads { nodes } else { 0 };
    });
}

/// A builder dispatch a hold dropped.
pub(crate) fn note_builder_dropped() {
    with(|f| f.builder_dropped += 1);
}

/// A walked program's direct dispatch: its group counts.
pub(crate) fn note_ray_direct(shader: &str, groups: [u32; 3]) {
    with(|f| {
        f.ray_direct += 1;
        let n = groups.iter().map(|&g| u64::from(g)).product::<u64>();
        f.ray_groups += n;
        f.ray_shaders.insert(shader.to_owned());
        let e = f.by_shader.entry(shader.to_owned()).or_default();
        e[3] += n;
    });
}

/// A walked program's indirect dispatch: the record's three words as title
/// memory holds them when the command is recorded.
pub(crate) fn note_ray_indirect(shader: &str, record: [u32; 3]) {
    note_ray_indirect_running(shader, record, victory_metal::gfx::dispatch_record_runs(record));
}

/// [`note_ray_indirect`] with the groups the gate's rule runs for `record`.
fn note_ray_indirect_running(shader: &str, record: [u32; 3], runs: [u32; 3]) {
    remember(shader);
    with(|f| {
        f.ray_indirect += 1;
        f.ray_records += 1;
        let n = runs.iter().map(|&g| u64::from(g)).product::<u64>();
        let zero = n == 0;
        if zero {
            f.ray_zero += 1;
        }
        if record[0] > 0 && record[1..].contains(&0) {
            f.ray_x_only += 1;
        }
        f.ray_groups += n;
        f.ray_shaders.insert(shader.to_owned());
        let e = f.by_shader.entry(shader.to_owned()).or_default();
        e[0] += 1;
        e[1] += 1;
        e[2] += u64::from(zero);
        e[3] += n;
    });
}

/// The walked programs seen so far ("compute <hash>"), so the GPU's counts, which name every
/// indirect dispatch's pipeline, can be kept to them. Bounded: the title has a dozen.
static WALKERS: Mutex<BTreeSet<String>> = Mutex::new(BTreeSet::new());

fn remember(shader: &str) {
    let mut walkers = WALKERS.lock().unwrap_or_else(|e| e.into_inner());
    if walkers.len() < 256 && !walkers.contains(shader) {
        walkers.insert(shader.to_owned());
    }
}

/// The walked programs' share of the GPU's counts (`[records, zero, groups]` by pipeline name):
/// totals, and each program's.
fn walked_reads(
    reads: &std::collections::BTreeMap<String, [u64; 3]>,
) -> ([u64; 3], std::collections::BTreeMap<String, [u64; 3]>) {
    let walkers = WALKERS.lock().unwrap_or_else(|e| e.into_inner());
    let mine: std::collections::BTreeMap<String, [u64; 3]> =
        reads.iter().filter(|(n, _)| walkers.contains(*n)).map(|(n, c)| (n.clone(), *c)).collect();
    let total = mine.values().fold([0; 3], |a, c| [a[0] + c[0], a[1] + c[1], a[2] + c[2]]);
    (total, mine)
}

/// A walked program's dispatch the host dropped (no host pipeline).
pub(crate) fn note_ray_dropped(shader: &str) {
    with(|f| {
        f.ray_dropped += 1;
        f.ray_shaders.insert(shader.to_owned());
    });
}

/// Whether `VICTORY_TRACE_RT` is set: the per-frame lines and the indirect readback
/// (`victory_metal::gfx::rt_tracing`).
pub(crate) fn tracing() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TRACE_RT").is_some())
}

fn per_frame() -> bool {
    tracing()
}

/// At each present: the frame's builder and ray work. Every frame under
/// `VICTORY_TRACE_RT`, else every 256th frame that carried any (and the first
/// one), so a run does not fill its log with counters.
pub(crate) fn present() {
    let taken = {
        let mut frame = FRAME.lock().unwrap_or_else(|e| e.into_inner());
        if frame.frame == u64::MAX {
            return;
        }
        std::mem::take(&mut *frame)
    };
    let any = taken.builder_dispatches
        + taken.builder_dropped
        + taken.ray_direct
        + taken.ray_indirect
        + taken.ray_dropped
        > 0;
    let frame = taken.frame;
    let every = frame.is_multiple_of(256);
    if !per_frame() && !(any && every) {
        return;
    }
    // What the GPU ran: the walked programs' gates in the command buffers that landed since the
    // last line (only `VICTORY_TRACE_RT` reads them back).
    let (gpu, gpu_by) = walked_reads(&victory_metal::gfx::take_gpu_dispatch_reads());
    let mut shaders: Vec<String> = taken
        .by_shader
        .iter()
        .map(|(name, n)| {
            let ran = gpu_by.get(name).map_or(String::new(), |g| {
                format!(" gpu_records={} gpu_zero={} gpu_groups={}", g[0], g[1], g[2])
            });
            format!("{name} indirect={} zero={} groups={}{ran}", n[0], n[2], n[3])
        })
        .collect();
    shaders.extend(gpu_by.iter().filter(|(n, _)| !taken.by_shader.contains_key(*n)).map(|(name, g)| {
        format!("{name} gpu_records={} gpu_zero={} gpu_groups={}", g[0], g[1], g[2])
    }));
    tracing::info!(
        frame,
        builder_dispatches = taken.builder_dispatches,
        builder_nodes = taken.builder_nodes,
        builder_dims = ?taken.builder_dims,
        builder_dropped = taken.builder_dropped,
        ray_dispatches = taken.ray_direct + taken.ray_indirect,
        ray_direct = taken.ray_direct,
        ray_indirect = taken.ray_indirect,
        ray_records = taken.ray_records,
        ray_zero = taken.ray_zero,
        ray_x_only = taken.ray_x_only,
        ray_groups = taken.ray_groups,
        ray_dropped = taken.ray_dropped,
        gpu_records = gpu[0],
        gpu_zero = gpu[1],
        gpu_groups = gpu[2],
        shaders = ?shaders,
        "rt: a frame's acceleration-structure and ray work"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    static LOCK: Mutex<()> = Mutex::new(());

    /// Builder and ray counts add up per frame; a zero indirect record counts as
    /// zero groups; a new frame starts over.
    #[test]
    fn a_frame_counts_builder_nodes_and_ray_groups() {
        let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        *FRAME.lock().unwrap() = Frame {
            frame: u64::MAX,
            ..Default::default()
        };
        note_builder([45, 1, 1], true);
        note_builder([8, 2, 1], false);
        note_ray_direct("compute a", [12, 1, 1]);
        note_ray_indirect("compute b", [0, 0, 0]);
        note_ray_indirect("compute b", [5, 1, 1]);
        note_ray_dropped("compute c");
        let f = FRAME.lock().unwrap().clone();
        assert_eq!((f.builder_dispatches, f.builder_nodes), (2, 45));
        assert_eq!(f.ray_x_only, 0);
        assert_eq!((f.ray_direct, f.ray_indirect), (1, 2));
        assert_eq!((f.ray_records, f.ray_zero), (2, 1));
        assert_eq!(f.ray_groups, 12 + 5);
        assert_eq!(f.ray_dropped, 1);
        assert_eq!(f.ray_shaders.len(), 3);
    }

    /// A record of x groups with a zero in y or z runs x groups (the gate's one-dimensional rule),
    /// so it is not counted as a zero record; a zero x is, and so is a garbage record the gate
    /// runs empty. Counted by what the gate's rule runs, not by any zero word.
    #[test]
    fn a_one_dimensional_record_counts_its_x_groups() {
        let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        *FRAME.lock().unwrap() = Frame {
            frame: u64::MAX,
            ..Default::default()
        };
        note_ray_indirect_running("compute a", [1796, 0, 0], [1796, 1, 1]);
        note_ray_indirect_running("compute a", [0, 1, 1], [0, 1, 1]);
        note_ray_indirect_running("compute b", [32, 1_048_576, 1], [0, 0, 0]);
        let f = FRAME.lock().unwrap().clone();
        assert_eq!((f.ray_records, f.ray_zero, f.ray_x_only), (3, 2, 1));
        assert_eq!(f.ray_groups, 1796);
        assert_eq!(f.by_shader["compute a"], [2, 2, 1, 1796]);
    }

    /// The GPU's counts are kept to the walked programs: another pipeline's indirect dispatches
    /// (a culling pass's, say) are not ray work.
    #[test]
    fn the_gpu_counts_are_the_walked_programs_only() {
        let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        remember("compute 867fcbb1884c521b");
        let reads = [
            ("compute 867fcbb1884c521b".to_owned(), [2, 1, 40]),
            ("compute 0000000000000000".to_owned(), [5, 5, 0]),
        ]
        .into_iter()
        .collect();
        let (total, by) = walked_reads(&reads);
        assert_eq!(total, [2, 1, 40]);
        assert_eq!(by.len(), 1);
    }
}
