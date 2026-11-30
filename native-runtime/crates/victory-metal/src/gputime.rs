//! `VICTORY_TRACE_GPU_TIME=1`: which shaders the GPU's time goes to, aggregated on the host.
//!
//! Apple GPUs cannot time an encoder (`sampleCountersInBuffer` asserts, `docs/native-host.md`), so
//! the only GPU time is a whole command buffer's (`GPUEndTime - GPUStartTime`). With
//! `VICTORY_PASSES_PER_BUFFER=<n>` a submission is split into command buffers of at most `n`
//! passes; this module takes each completed one's time and shares it out over the pipelines its
//! encoders ran, and every [`EVERY`] presents logs one `gpu time` line with the shaders that took
//! the most of it.
//!
//! - **Weighting.** A command buffer's time is first split evenly over its encoders (passes). Within
//!   an encoder it is split by weight: a compute dispatch weighs its thread groups (`x*y*z`), a
//!   render pipeline its draws. An encoder with an indirect dispatch (group count unknown on the
//!   CPU) weighs each of its dispatches 1. With `VICTORY_PASSES_PER_BUFFER=1` each command buffer
//!   is one encoder, so the first split is exact and only the in-pass split is an estimate.
//! - **Overlap.** Pieces of a split submission, and command buffers of other queues, may overlap on
//!   the GPU (a piece's `GPUStartTime` can precede the previous piece's end: its wait for that
//!   piece is counted in its time). Each command buffer is counted only from the latest end seen so
//!   far: `end - max(start, prev_end)`, never below zero. The sums then add up to the time the GPU
//!   was busy rather than double-counting. Command buffers are counted in completion order; one that
//!   completes after a later-started one has its overlap removed the same way.
//! - **Unattributed**: time of command buffers that encoded no pass (waits and signals only).

use std::collections::HashMap;
use std::sync::Mutex;

/// Presents between two `gpu time` lines.
pub const EVERY: u64 = 64;
/// Shaders named on a line.
pub const TOP: usize = 15;

/// `VICTORY_TRACE_GPU_TIME=1`. Read once; off, nothing is recorded.
pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_TRACE_GPU_TIME").is_ok_and(|v| v.trim() == "1"))
}

/// What a pipeline is, for the line.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Kind {
    Compute,
    Draw,
    Blit,
    /// A render pass with no draws (a clear or a load-store), and the like.
    Other,
}

impl Kind {
    fn name(self) -> &'static str {
        match self {
            Kind::Compute => "compute",
            Kind::Draw => "draw",
            Kind::Blit => "blit",
            Kind::Other => "other",
        }
    }
}

/// One pipeline's work in an encoder: its name (shader hashes), kind, how many dispatches or draws,
/// and its weight (thread groups or draws; `None` for an indirect dispatch).
#[derive(Clone, Debug, PartialEq)]
pub struct Item {
    pub name: String,
    pub kind: Kind,
    pub count: u32,
    pub weight: Option<f64>,
}

/// An encoder (pass): the pipelines it ran.
pub type Encoder = Vec<Item>;

/// How one command buffer's `ms` is shared over its encoders' pipelines (see the module notes).
pub fn split(ms: f64, encoders: &[Encoder]) -> Vec<(&Item, f64)> {
    let encoders: Vec<&Encoder> = encoders.iter().filter(|e| !e.is_empty()).collect();
    let mut out = Vec::new();
    if encoders.is_empty() {
        return out;
    }
    let per = ms / encoders.len() as f64;
    for e in encoders {
        let known = e.iter().all(|i| i.weight.is_some_and(|w| w > 0.0));
        let w = |i: &Item| if known { i.weight.unwrap_or(1.0) } else { f64::from(i.count.max(1)) };
        let total: f64 = e.iter().map(w).sum();
        for i in e {
            out.push((i, per * w(i) / total));
        }
    }
    out
}

/// The window since the last line.
#[derive(Default)]
pub struct Agg {
    /// The latest `GPUEndTime` seen (seconds): what the next buffer's start is clamped to.
    prev_end: f64,
    busy_ms: f64,
    unattributed_ms: f64,
    buffers: u64,
    by: HashMap<(String, Kind), (f64, u64)>,
    frames: u64,
}

impl Agg {
    /// A command buffer completed: GPU start and end (seconds) and what it encoded.
    pub fn completed(&mut self, start: f64, end: f64, encoders: &[Encoder]) {
        let ms = (end - start.max(self.prev_end)).max(0.0) * 1000.0;
        self.prev_end = self.prev_end.max(end);
        self.buffers += 1;
        self.busy_ms += ms;
        let parts = split(ms, encoders);
        if parts.is_empty() {
            self.unattributed_ms += ms;
        }
        for (i, ms) in parts {
            let e = self.by.entry((i.name.clone(), i.kind)).or_default();
            e.0 += ms;
            e.1 += u64::from(i.count);
        }
    }

    /// The line for the window so far, which is then started again (the overlap clamp is kept).
    pub fn line(&mut self, top: usize, per_buffer: usize) -> String {
        let mut rows: Vec<_> = self.by.drain().collect();
        rows.sort_by(|a, b| b.1.0.total_cmp(&a.1.0).then_with(|| a.0.cmp(&b.0)));
        let shown = rows
            .iter()
            .take(top)
            .map(|((name, kind), (ms, n))| format!("{ms:.1}ms x{n} {} {name}", kind.name()))
            .collect::<Vec<_>>()
            .join(" | ");
        let pct = if self.busy_ms > 0.0 { 100.0 * self.unattributed_ms / self.busy_ms } else { 0.0 };
        let line = format!(
            "gpu time frames={} buffers={} per_buffer={per_buffer} busy_ms={:.1} unattributed_ms={:.1} ({pct:.0}%) shaders={} top: {shown}",
            self.frames,
            self.buffers,
            self.busy_ms,
            self.unattributed_ms,
            rows.len(),
        );
        let prev_end = self.prev_end;
        *self = Agg { prev_end, ..Agg::default() };
        line
    }
}

static AGG: Mutex<Option<Agg>> = Mutex::new(None);

/// A command buffer with these encoders completed on the GPU (`GPUStartTime`, `GPUEndTime`).
pub(crate) fn completed(start: f64, end: f64, encoders: &[Encoder]) {
    let mut g = AGG.lock().unwrap_or_else(|e| e.into_inner());
    g.get_or_insert_with(Agg::default).completed(start, end, encoders);
}

/// A frame was presented: every [`EVERY`] frames, the `gpu time` line (only when on).
pub fn presented() {
    if !enabled() {
        return;
    }
    // What the line's numbers rest on: 0 (no split) shares a whole submission's time by passes.
    static PER_BUFFER: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let per_buffer = *PER_BUFFER.get_or_init(|| {
        if crate::frametime::passes() {
            return crate::frametime::passes_per_buffer();
        }
        std::env::var("VICTORY_PASSES_PER_BUFFER").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0)
    });
    let mut g = AGG.lock().unwrap_or_else(|e| e.into_inner());
    let a = g.get_or_insert_with(Agg::default);
    a.frames += 1;
    if a.frames >= EVERY {
        let line = a.line(TOP, per_buffer);
        drop(g);
        tracing::info!("{line}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn item(name: &str, kind: Kind, count: u32, weight: Option<f64>) -> Item {
        Item { name: name.into(), kind, count, weight }
    }

    #[test]
    fn a_buffer_is_split_by_encoder_then_by_groups_or_draws() {
        let encoders = vec![
            vec![item("a", Kind::Compute, 1, Some(3.0)), item("b", Kind::Compute, 1, Some(1.0))],
            vec![item("vs ps", Kind::Draw, 4, Some(4.0))],
        ];
        let parts = split(8.0, &encoders);
        let ms: Vec<(&str, f64)> = parts.iter().map(|(i, ms)| (i.name.as_str(), *ms)).collect();
        assert_eq!(ms, vec![("a", 3.0), ("b", 1.0), ("vs ps", 4.0)]);
    }

    #[test]
    fn an_indirect_dispatch_makes_its_encoder_split_by_dispatches() {
        let encoders = vec![vec![item("a", Kind::Compute, 1, Some(1000.0)), item("b", Kind::Compute, 1, None)]];
        let parts = split(10.0, &encoders);
        assert_eq!(parts[0].1, 5.0);
        assert_eq!(parts[1].1, 5.0);
    }

    #[test]
    fn overlapping_buffers_count_only_what_is_past_the_previous_end() {
        let mut a = Agg::default();
        let enc = vec![vec![item("a", Kind::Compute, 1, Some(1.0))]];
        a.completed(1.000, 1.010, &enc); // 10 ms
        a.completed(1.005, 1.020, &enc); // overlaps 5 ms: 10 ms counted
        a.completed(1.012, 1.018, &enc); // wholly inside: 0 ms
        a.completed(1.030, 1.032, &[]); // nothing encoded: 2 ms unattributed
        assert!((a.busy_ms - 22.0).abs() < 1e-6, "{}", a.busy_ms);
        assert!((a.unattributed_ms - 2.0).abs() < 1e-6);
        let (ms, n) = a.by[&("a".to_string(), Kind::Compute)];
        assert!((ms - 20.0).abs() < 1e-6);
        assert_eq!(n, 3);
    }

    #[test]
    fn the_line_names_the_top_shaders_longest_first_and_starts_a_new_window() {
        let mut a = Agg { frames: 64, ..Agg::default() };
        for (k, ms) in [("small", 1.0), ("big", 6.0), ("mid", 3.0)] {
            let end = a.prev_end.max(1.0) + ms / 1000.0;
            a.completed(end - ms / 1000.0, end, &[vec![item(k, Kind::Compute, 2, Some(1.0))]]);
        }
        a.completed(a.prev_end, a.prev_end + 0.010, &[vec![item("vs 1 ps 2", Kind::Draw, 7, Some(7.0))]]);
        a.completed(a.prev_end, a.prev_end + 0.010, &[]);
        let line = a.line(2, 1);
        assert_eq!(
            line,
            "gpu time frames=64 buffers=5 per_buffer=1 busy_ms=30.0 unattributed_ms=10.0 (33%) shaders=4 \
             top: 10.0ms x7 draw vs 1 ps 2 | 6.0ms x2 compute big"
        );
        // The next window starts empty, and the overlap clamp carries over.
        let end = a.prev_end;
        a.completed(end - 0.005, end + 0.001, &[]);
        assert!((a.busy_ms - 1.0).abs() < 1e-6);
        assert_eq!(a.frames, 0);
    }
}
