//! Which dispatches of a compute pass must wait for the ones before them, and how many the title
//! records between its barriers.
//!
//! * `VICTORY_CONCURRENT_COMPUTE=1` (default off): a compute pass's dispatches run side by side on
//!   Metal, a dispatch waiting for the ones before it only where the title recorded a barrier or
//!   the console runtime would flush (`list::marks`), and at the start of each title list.
//!   `VICTORY_CONCURRENT_COMPUTE=pipeline` also orders a dispatch whose pipeline differs from the
//!   one before (a stricter reading of what the console might flush, for when the first shows
//!   artefacts).
//! * `VICTORY_TRACE_BARRIER_GAPS=1` (default off): once a frame, how many dispatches each compute
//!   pass ran between two ordering points, as a histogram, by both rules, with the barriers the
//!   title recorded by kind.
//!
//! docs/metal-backend.md, "Concurrent compute dispatches".

// The title-facing calls that record marks and the frame line are the macOS host's; the rest is
// the platform-neutral host's.
#![cfg_attr(not(target_os = "macos"), allow(dead_code))]

use super::list::marks;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// The value of `VICTORY_CONCURRENT_COMPUTE`, read once: `None` off, `Some(true)` with pipeline
/// changes as marks too.
fn asked() -> Option<bool> {
    static ASKED: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    *ASKED.get_or_init(|| {
        let v = std::env::var("VICTORY_CONCURRENT_COMPUTE").ok()?;
        let v = v.trim();
        (!v.is_empty() && v != "0").then(|| v.eq_ignore_ascii_case("pipeline"))
    })
}

/// `VICTORY_CONCURRENT_COMPUTE=pipeline`: a pipeline change orders a dispatch too.
pub(crate) fn pipeline_marks() -> bool {
    asked() == Some(true)
}

/// `VICTORY_TRACE_BARRIER_GAPS` set (not empty, not `0`).
pub(crate) fn gaps_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_TRACE_BARRIER_GAPS")
            .is_ok_and(|v| !v.trim().is_empty() && v.trim() != "0")
    })
}

/// Whether the title's barriers are recorded into the native lists at all: only for the switch or
/// the trace, so that with both off a barrier costs the title nothing.
pub(crate) fn recording() -> bool {
    asked().is_some() || gaps_on()
}

/// Title calls that order dispatches, counted as they are recorded (under [`recording`]):
/// `ResourceBarrier` calls and their barriers by type, split halves among them, enhanced barrier
/// calls, pipeline syncs and 0x470 calls.
static CALLS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
const BARRIER_CALLS: usize = 0;
const UAV: usize = 1;
const TRANSITION: usize = 2;
const ALIASING: usize = 3;
const SPLIT: usize = 4;
const ENHANCED: usize = 5;
const SYNC: usize = 6;
const STATE_FLUSH: usize = 7;

/// A `ResourceBarrier` call's barriers, as `(type, flags)`: the marks they make, counted for the
/// trace. Any type orders (conservatively: a transition between two dispatches that names neither
/// of their resources orders them too); an unknown type counts as aliasing.
pub(crate) fn resource_barrier(barriers: impl Iterator<Item = (u32, u32)>) -> u8 {
    const BEGIN_ONLY: u32 = 1;
    const END_ONLY: u32 = 2;
    CALLS[BARRIER_CALLS].fetch_add(1, Relaxed);
    let mut m = 0;
    for (kind, flags) in barriers {
        let (bit, at) = match kind {
            0 => (marks::TRANSITION, TRANSITION),
            2 => (marks::UAV, UAV),
            _ => (marks::ALIASING, ALIASING),
        };
        m |= bit;
        CALLS[at].fetch_add(1, Relaxed);
        if flags & (BEGIN_ONLY | END_ONLY) != 0 {
            CALLS[SPLIT].fetch_add(1, Relaxed);
        }
    }
    m
}

/// An enhanced barrier call, a pipeline sync or a 0x470 call: its mark, counted.
pub(crate) fn other_mark(mark: u8) -> u8 {
    let at = match mark {
        marks::ENHANCED => ENHANCED,
        marks::SYNC => SYNC,
        _ => STATE_FLUSH,
    };
    CALLS[at].fetch_add(1, Relaxed);
    mark
}

/// Run lengths by bucket: 1, 2, 3-4, 5-8, ..., 129-256, more.
const BUCKETS: usize = 10;

fn bucket(len: usize) -> usize {
    (usize::BITS - (len.max(1) - 1).leading_zeros()).min(BUCKETS as u32 - 1) as usize
}

fn bucket_name(b: usize) -> String {
    match b {
        0 => "1".into(),
        1 => "2".into(),
        b if b == BUCKETS - 1 => format!(">{}", 1 << (b - 1)),
        b => format!("{}-{}", (1 << (b - 1)) + 1, 1 << b),
    }
}

/// One rule's runs: per bucket, the runs and the dispatches in them.
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
struct Hist {
    runs: [u64; BUCKETS],
    dispatches: [u64; BUCKETS],
}

impl Hist {
    /// The runs that `breaks` (one per dispatch, true where a run starts) make.
    fn add(&mut self, breaks: &[bool]) -> (u64, usize) {
        let (mut runs, mut longest, mut len) = (0, 0, 0);
        for (k, b) in breaks.iter().enumerate() {
            if *b && k > 0 {
                self.one(len);
                (runs, longest) = (runs + 1, longest.max(len));
                len = 0;
            }
            len += 1;
        }
        if len > 0 {
            self.one(len);
            (runs, longest) = (runs + 1, longest.max(len));
        }
        (runs, longest)
    }

    fn one(&mut self, len: usize) {
        let b = bucket(len);
        self.runs[b] += 1;
        self.dispatches[b] += len as u64;
    }

    fn line(&self) -> String {
        (0..BUCKETS)
            .filter(|&b| self.runs[b] > 0)
            .map(|b| format!("{}:{}/{}", bucket_name(b), self.runs[b], self.dispatches[b]))
            .collect::<Vec<_>>()
            .join(" ")
    }
}

/// One compute pass, for the frame's largest.
#[derive(Clone, Debug, PartialEq, Eq)]
struct PassGaps {
    dispatches: usize,
    first_groups: [usize; 3],
    runs: u64,
    longest: usize,
    runs_pipeline: u64,
}

/// What the trace gathered since the last frame line.
#[derive(Default)]
struct Frame {
    passes: u64,
    dispatches: u64,
    title: Hist,
    pipeline: Hist,
    /// Dispatches (not first in their pass) ordered by each mark bit, by a list start, by a
    /// pipeline change.
    by_mark: [u64; 6],
    list_starts: u64,
    pipeline_changes: u64,
    largest: Vec<PassGaps>,
}

static FRAME: Mutex<Option<Frame>> = Mutex::new(None);

/// What orders each dispatch of one compute pass after the ones before it.
pub(crate) struct PassOrder<'a> {
    /// The marks recorded before each dispatch (those of dropped dispatches carried to the next).
    pub marks: &'a [u8],
    /// Whether each dispatch starts a title list (its list is not the one before's).
    pub list_starts: &'a [bool],
    /// Whether each dispatch's pipeline is not the one before's.
    pub pipeline_changes: &'a [bool],
    /// The first dispatch's group counts (0 for an indirect one), to tell passes apart.
    pub first_groups: [usize; 3],
}

impl PassOrder<'_> {
    /// Whether dispatch `k` waits for the ones before it under the switch (`pipeline`: under
    /// `VICTORY_CONCURRENT_COMPUTE=pipeline`). The first always does (the pass waits for the
    /// passes before it anyway).
    pub(crate) fn barrier(&self, k: usize, pipeline: bool) -> bool {
        k == 0
            || self.marks[k] != 0
            || self.list_starts[k]
            || (pipeline && self.pipeline_changes[k])
    }
}

/// Under [`gaps_on`]: one compute pass submitted.
pub(crate) fn note_pass(p: &PassOrder<'_>) {
    let n = p.marks.len();
    if n == 0 {
        return;
    }
    let title: Vec<bool> = (0..n).map(|k| p.barrier(k, false)).collect();
    let piped: Vec<bool> = (0..n).map(|k| p.barrier(k, true)).collect();
    let mut f = FRAME.lock().unwrap_or_else(|e| e.into_inner());
    let f = f.get_or_insert_with(Frame::default);
    f.passes += 1;
    f.dispatches += n as u64;
    let (runs, longest) = f.title.add(&title);
    let (runs_pipeline, _) = f.pipeline.add(&piped);
    for k in 1..n {
        for (bit, count) in f.by_mark.iter_mut().enumerate() {
            *count += u64::from(p.marks[k] >> bit & 1);
        }
        f.list_starts += u64::from(p.list_starts[k]);
        f.pipeline_changes += u64::from(p.pipeline_changes[k]);
    }
    f.largest.push(PassGaps {
        dispatches: n,
        first_groups: p.first_groups,
        runs,
        longest,
        runs_pipeline,
    });
    f.largest.sort_by_key(|g| std::cmp::Reverse(g.dispatches));
    f.largest.truncate(3);
}

/// Under [`gaps_on`], at a present: the frame's line, and the counts start again.
pub(crate) fn log_frame() {
    static FRAMES: AtomicU64 = AtomicU64::new(0);
    let frame = FRAMES.fetch_add(1, Relaxed);
    let calls: Vec<u64> = CALLS.iter().map(|c| c.swap(0, Relaxed)).collect();
    let Some(f) = FRAME.lock().unwrap_or_else(|e| e.into_inner()).take() else {
        return;
    };
    let largest = f
        .largest
        .iter()
        .map(|g| {
            let [x, y, z] = g.first_groups;
            format!(
                "{} dispatches from {x}x{y}x{z}: {} runs (longest {}), {} with pipeline changes",
                g.dispatches, g.runs, g.longest, g.runs_pipeline
            )
        })
        .collect::<Vec<_>>()
        .join("; ");
    tracing::info!(
        frame,
        passes = f.passes,
        dispatches = f.dispatches,
        runs = f.title.runs.iter().sum::<u64>(),
        runs_pipeline = f.pipeline.runs.iter().sum::<u64>(),
        barrier_calls = calls[BARRIER_CALLS],
        uav = calls[UAV],
        transition = calls[TRANSITION],
        aliasing = calls[ALIASING],
        split = calls[SPLIT],
        enhanced = calls[ENHANCED],
        sync = calls[SYNC],
        state_flush = calls[STATE_FLUSH],
        ordered_by_uav = f.by_mark[0],
        ordered_by_transition = f.by_mark[1],
        ordered_by_aliasing = f.by_mark[2],
        ordered_by_enhanced = f.by_mark[3],
        ordered_by_sync = f.by_mark[4],
        ordered_by_state_flush = f.by_mark[5],
        ordered_by_list_start = f.list_starts,
        pipeline_changes = f.pipeline_changes,
        "barrier gaps: dispatches between ordering points, run length: runs/dispatches; title [{}]; with pipeline changes [{}]; largest passes: {largest}",
        f.title.line(),
        f.pipeline.line(),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn run_lengths_fall_in_power_of_two_buckets() {
        let names: Vec<String> = (0..BUCKETS).map(bucket_name).collect();
        assert_eq!(
            names,
            [
                "1", "2", "3-4", "5-8", "9-16", "17-32", "33-64", "65-128", "129-256", ">256"
            ]
        );
        for (len, b) in [
            (1, 0),
            (2, 1),
            (3, 2),
            (4, 2),
            (5, 3),
            (8, 3),
            (9, 4),
            (256, 8),
            (257, 9),
            (100_000, 9),
        ] {
            assert_eq!(bucket(len), b, "{len}");
        }
    }

    #[test]
    fn runs_end_at_each_ordering_point() {
        let mut h = Hist::default();
        // 1 | 3 | 1 dispatches: a pass of five with breaks at 1 and 4.
        assert_eq!(h.add(&[true, true, false, false, true]), (3, 3));
        assert_eq!(h.runs[..3], [2, 0, 1]);
        assert_eq!(h.dispatches[..3], [2, 0, 3]);
        assert_eq!(h.line(), "1:2/2 3-4:1/3");
    }

    #[test]
    fn a_dispatch_waits_for_a_mark_a_list_start_and_under_the_strict_rule_a_pipeline_change() {
        let p = PassOrder {
            marks: &[0, 0, marks::UAV, 0, 0],
            list_starts: &[true, false, false, true, false],
            pipeline_changes: &[false, false, false, false, true],
            first_groups: [1, 1, 1],
        };
        let rule = |pipeline| (0..5).map(|k| p.barrier(k, pipeline)).collect::<Vec<_>>();
        assert_eq!(rule(false), [true, false, true, true, false]);
        assert_eq!(rule(true), [true, false, true, true, true]);
    }

    #[test]
    fn every_barrier_type_marks_and_unknown_types_count_as_aliasing() {
        assert_eq!(resource_barrier([(2, 0)].into_iter()), marks::UAV);
        assert_eq!(
            resource_barrier([(0, 1), (0, 2)].into_iter()),
            marks::TRANSITION
        );
        assert_eq!(
            resource_barrier([(1, 0), (9, 0)].into_iter()),
            marks::ALIASING
        );
        assert_eq!(resource_barrier(std::iter::empty()), 0);
    }
}
