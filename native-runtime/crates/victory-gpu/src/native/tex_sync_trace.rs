//! `VICTORY_TRACE_TEX_SYNC=1`: why the textures a submission reads whole are read, by bytes.
//!
//! The frame line's `tex_mb` is what the submissions of a frame read of title memory to bring
//! their host copies up to date. This trace splits it by why each texture was read, and names the
//! textures that cost most, so a run tells genuine title writes from the host re-reading memory
//! nobody changed for the title. Every 64 presents it logs one `tex sync reasons` line:
//!
//! - bytes and count by reason: `first` (never uploaded), `scanner` (the scanner thread saw its
//!   memory change), `probe` (a hot or blank texture's probe did), `partial` (its last whole read
//!   met unmapped or protected pages, which read as zeros), `copy-back` (a texture the host copied
//!   back into title memory, `VICTORY_TEXTURE_BACK`) and `other` (a copy given up and made again,
//!   or one whose fine mips were mapped since);
//! - bytes by what the read found: `changed` (not what the host texture holds), `same`,
//!   `streamed` (a host writer, such as DirectStorage, wrote it since the last read),
//!   `gpu_overlap` (its memory overlaps a range GPU work wrote in title memory this window or the
//!   last: a compute dispatch's unordered-access buffer views, a buffer copy or fill, a texture
//!   download, or a texture sampled and written straight in title memory) and `dup` (another
//!   texture over overlapping memory was read in the same frame);
//! - the scanner's backlog at the log: changed textures still waiting to be read;
//! - the five textures with the most bytes read: their key, title address, size, DXGI format,
//!   dimensions, mips, tiling, how many frames in a row they were read, how many distinct contents
//!   their last eight reads found, and the other textures over their memory.
//!
//! Off, each hook is one read of a cached switch.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Mutex, OnceLock};

/// Presents between lines.
pub(crate) const EVERY: u64 = 64;
/// Textures named on a line.
const TOP: usize = 5;
/// Reads per texture whose contents are compared for `distinct`.
const RECENT: usize = 8;

/// Whether the trace is on (`VICTORY_TRACE_TEX_SYNC`, any value but empty, `0` or `false`).
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_TRACE_TEX_SYNC").is_ok_and(|v| {
            let v = v.trim();
            !v.is_empty() && v != "0" && v != "false"
        })
    })
}

/// Why a submission read a texture whole.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Why {
    First,
    Scanner,
    Probe,
    Partial,
    CopyBack,
    Other,
}

pub(crate) const WHYS: [(Why, &str); 6] = [
    (Why::First, "first"),
    (Why::Scanner, "scanner"),
    (Why::Probe, "probe"),
    (Why::Partial, "partial"),
    (Why::CopyBack, "copy-back"),
    (Why::Other, "other"),
];

fn why_index(why: Why) -> usize {
    WHYS.iter().position(|&(w, _)| w == why).unwrap_or(WHYS.len() - 1)
}

/// The reason for listing a texture: the first that applies, in this order.
pub(crate) fn classify(
    never_uploaded: bool,
    unloaded: bool,
    copied_back: bool,
    partial: bool,
    from_scanner: bool,
) -> Why {
    if unloaded {
        if never_uploaded { Why::First } else { Why::Other }
    } else if copied_back {
        Why::CopyBack
    } else if partial {
        Why::Partial
    } else if from_scanner {
        Why::Scanner
    } else {
        Why::Probe
    }
}

/// What one whole read of a texture found.
#[derive(Clone, Debug, Default)]
pub(crate) struct Read {
    pub key: usize,
    pub memory: usize,
    pub bytes: u64,
    pub format: u32,
    pub dims: (u32, u32, u32),
    pub mips: usize,
    pub tiled: bool,
    pub target: bool,
    pub uav: bool,
    /// Not what the host texture held: detiled and uploaded.
    pub changed: bool,
    pub streamed: bool,
    pub partial: bool,
    /// The first bytes of the content hash, to count distinct contents.
    pub hash: u64,
}

/// One texture's reads in the window.
#[derive(Clone, Debug, Default)]
pub(crate) struct PerKey {
    pub read: Read,
    pub bytes: u64,
    pub reads: u64,
    pub changed: u64,
    pub streamed: u64,
    pub partial: u64,
    pub by_why: [u64; 6],
    /// Frames in a row (presents) with at least one read, ending at `last_frame`, and the most in
    /// the window.
    pub streak: u64,
    pub max_streak: u64,
    pub last_frame: u64,
    pub recent: Vec<u64>,
    pub gpu_overlap: bool,
}

impl PerKey {
    fn distinct(&self) -> usize {
        let mut seen = self.recent.clone();
        seen.sort_unstable();
        seen.dedup();
        seen.len()
    }

    fn why(&self) -> &'static str {
        let i = (0..self.by_why.len()).max_by_key(|&i| self.by_why[i]).unwrap_or(0);
        WHYS[i].1
    }
}

/// What the line says about the textures over a top texture's memory ([`Title`]'s side).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Aliases {
    /// Other host copies over overlapping title memory.
    pub others: usize,
    /// Of those, ones the GPU wrote (draws, clears, copies, dispatches).
    pub gpu_written: usize,
    /// Of those, ones sampled or written straight in title memory.
    pub zero_copy: usize,
}

/// The window's figures.
#[derive(Default)]
pub(crate) struct Window {
    pub first_frame: Option<u64>,
    pub by_why: [(u64, u64); 6],
    pub changed: u64,
    pub same: u64,
    pub streamed: u64,
    pub gpu_overlap: u64,
    pub dup: u64,
    pub keys: HashMap<usize, PerKey>,
    /// This frame's reads, `(memory, end, key)`, for `dup`.
    frame: u64,
    this_frame: Vec<(usize, usize, usize)>,
}

impl Window {
    /// A read of `r`, listed for `why`, in presented frame `frame`, whose memory GPU work wrote
    /// (`gpu_overlap`).
    pub(crate) fn add(&mut self, r: Read, why: Why, frame: u64, gpu_overlap: bool) {
        self.first_frame.get_or_insert(frame);
        if self.frame != frame {
            self.frame = frame;
            self.this_frame.clear();
        }
        let w = why_index(why);
        self.by_why[w].0 += 1;
        self.by_why[w].1 += r.bytes;
        if r.changed {
            self.changed += r.bytes;
        } else {
            self.same += r.bytes;
        }
        if r.streamed {
            self.streamed += r.bytes;
        }
        if gpu_overlap {
            self.gpu_overlap += r.bytes;
        }
        let end = r.memory.saturating_add(r.bytes as usize);
        if self.this_frame.iter().any(|&(at, e, k)| k != r.key && at < end && r.memory < e) {
            self.dup += r.bytes;
        }
        self.this_frame.push((r.memory, end, r.key));
        let k = self.keys.entry(r.key).or_default();
        if k.reads == 0 || frame != k.last_frame {
            k.streak = if k.reads > 0 && frame == k.last_frame + 1 { k.streak + 1 } else { 1 };
            k.max_streak = k.max_streak.max(k.streak);
            k.last_frame = frame;
        }
        k.bytes += r.bytes;
        k.reads += 1;
        k.changed += u64::from(r.changed);
        k.streamed += u64::from(r.streamed);
        k.partial += u64::from(r.partial);
        k.by_why[w] += 1;
        k.gpu_overlap |= gpu_overlap;
        if k.recent.len() == RECENT {
            k.recent.remove(0);
        }
        k.recent.push(r.hash);
        k.read = r;
    }

    /// The keys with the most bytes read, most first.
    pub(crate) fn top(&self) -> Vec<usize> {
        let mut keys: Vec<(&usize, &PerKey)> = self.keys.iter().collect();
        keys.sort_by(|a, b| b.1.bytes.cmp(&a.1.bytes).then(a.0.cmp(b.0)));
        keys.into_iter().take(TOP).map(|(&k, _)| k).collect()
    }
}

fn mib(bytes: u64) -> String {
    let m = bytes as f64 / 1048576.0;
    if m >= 10.0 { format!("{m:.0}") } else { format!("{m:.1}") }
}

/// The line for `w`, ending at presented frame `frame`, with the scanner's backlog (`backlog`:
/// count and bytes) and what lies over each top texture (`aliases`, in [`Window::top`]'s order).
pub(crate) fn line(w: &Window, frame: u64, backlog: (u64, u64), aliases: &[(usize, Aliases)]) -> String {
    let first = w.first_frame.unwrap_or(frame);
    let (count, bytes) = w.by_why.iter().fold((0, 0), |(c, b), &(n, s)| (c + n, b + s));
    let mut out = format!("tex sync reasons frames={first}..{frame} reads={count} mib={}:", mib(bytes));
    for (i, &(_, name)) in WHYS.iter().enumerate() {
        let (n, b) = w.by_why[i];
        out += &format!(" {name}={n}/{}", mib(b));
    }
    out += &format!(
        "; changed={} same={} streamed={} gpu_overlap={} dup={}; backlog={}/{}; top:",
        mib(w.changed),
        mib(w.same),
        mib(w.streamed),
        mib(w.gpu_overlap),
        mib(w.dup),
        backlog.0,
        mib(backlog.1),
    );
    for (i, &(key, a)) in aliases.iter().enumerate() {
        let Some(k) = w.keys.get(&key) else { continue };
        let r = &k.read;
        out += &format!(
            "{}key={key:#x} at={:#x} mib={} reads={} changed={} streamed={} partial={} why={} size={} fmt={} dims={}x{}x{} mips={} tiled={} rt={} uav={} streak={} max_streak={} distinct={}/{} gpu_overlap={} aliases={} aliases_gpu={} aliases_zero_copy={}",
            if i == 0 { " " } else { " | " },
            r.memory,
            mib(k.bytes),
            k.reads,
            k.changed,
            k.streamed,
            k.partial,
            k.why(),
            mib(r.bytes),
            r.format,
            r.dims.0,
            r.dims.1,
            r.dims.2,
            r.mips,
            u8::from(r.tiled),
            u8::from(r.target),
            u8::from(r.uav),
            k.streak,
            k.max_streak,
            k.distinct(),
            k.recent.len(),
            u8::from(k.gpu_overlap),
            a.others,
            a.gpu_written,
            a.zero_copy,
        );
    }
    out
}

/// Title-memory ranges GPU work wrote, this window and the last: start to end, merged.
#[derive(Default)]
pub(crate) struct Writes {
    now: BTreeMap<usize, usize>,
    before: BTreeMap<usize, usize>,
}

fn insert(map: &mut BTreeMap<usize, usize>, mut start: usize, mut end: usize) {
    if end <= start {
        return;
    }
    if let Some((&s, &e)) = map.range(..=start).next_back()
        && e >= start
    {
        if e >= end {
            return;
        }
        start = s;
        end = end.max(e);
        map.remove(&s);
    }
    while let Some((&s, &e)) = map.range(start..=end).next() {
        end = end.max(e);
        map.remove(&s);
    }
    map.insert(start, end);
}

fn overlaps(map: &BTreeMap<usize, usize>, start: usize, end: usize) -> bool {
    map.range(..end).next_back().is_some_and(|(_, &e)| e > start)
}

impl Writes {
    pub(crate) fn note(&mut self, at: usize, len: usize) {
        insert(&mut self.now, at, at.saturating_add(len));
    }

    pub(crate) fn overlaps(&self, at: usize, len: usize) -> bool {
        let end = at.saturating_add(len);
        overlaps(&self.now, at, end) || overlaps(&self.before, at, end)
    }

    fn roll(&mut self) {
        self.before = std::mem::take(&mut self.now);
    }
}

struct State {
    window: Window,
    writes: Writes,
    /// Why each key was last listed.
    listed: HashMap<usize, Why>,
    /// Keys the host copied back into title memory.
    copied_back: std::collections::HashSet<usize>,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

fn with<R>(f: impl FnOnce(&mut State) -> R) -> R {
    let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
    f(s.get_or_insert_with(|| State {
        window: Window::default(),
        writes: Writes::default(),
        listed: HashMap::new(),
        copied_back: Default::default(),
    }))
}

/// GPU work writes `[at, at + len)` of title memory.
pub(crate) fn gpu_wrote(at: u64, len: u64) {
    if enabled() {
        with(|s| s.writes.note(at as usize, len as usize));
    }
}

/// The host copied texture `key` back into its title memory.
pub(crate) fn copied_back(key: usize) {
    if enabled() {
        with(|s| {
            s.copied_back.insert(key);
        });
    }
}

pub(crate) fn was_copied_back(key: usize) -> bool {
    enabled() && with(|s| s.copied_back.contains(&key))
}

/// A submission lists `key` to be read for `why`.
pub(crate) fn listed(key: usize, why: Why) {
    with(|s| {
        s.listed.insert(key, why);
    });
}

/// A submission read `r` whole, in presented frame `frame`.
pub(crate) fn read(r: Read, frame: u64) {
    with(|s| {
        let why = s.listed.get(&r.key).copied().unwrap_or(Why::Other);
        let gpu = s.writes.overlaps(r.memory, r.bytes as usize);
        s.window.add(r, why, frame, gpu);
    });
}

/// Whether a line is due at presented frame `frame`.
pub(crate) fn due(frame: u64) -> bool {
    with(|s| s.window.first_frame.is_some_and(|first| frame >= first + EVERY))
}

/// The top keys of the window, with their title memory and size.
pub(crate) fn top() -> Vec<(usize, usize, u64)> {
    with(|s| {
        s.window
            .top()
            .into_iter()
            .filter_map(|k| s.window.keys.get(&k).map(|p| (k, p.read.memory, p.read.bytes)))
            .collect()
    })
}

/// Logs the window's line and starts the next window.
pub(crate) fn log(frame: u64, backlog: (u64, u64), aliases: &[(usize, Aliases)]) {
    let text = with(|s| {
        let text = line(&s.window, frame, backlog, aliases);
        s.window = Window::default();
        s.writes.roll();
        s.listed.clear();
        text
    });
    tracing::info!("{text}");
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(key: usize, memory: usize, mib: u64, changed: bool, hash: u64) -> Read {
        Read {
            key,
            memory,
            bytes: mib << 20,
            format: 71,
            dims: (2048, 1024, 1),
            mips: 12,
            tiled: true,
            changed,
            hash,
            ..Default::default()
        }
    }

    #[test]
    fn the_reason_is_the_first_that_applies() {
        assert_eq!(classify(true, true, true, true, true), Why::First);
        assert_eq!(classify(false, true, false, false, true), Why::Other);
        assert_eq!(classify(false, false, true, true, true), Why::CopyBack);
        assert_eq!(classify(false, false, false, true, true), Why::Partial);
        assert_eq!(classify(false, false, false, false, true), Why::Scanner);
        assert_eq!(classify(false, false, false, false, false), Why::Probe);
    }

    #[test]
    fn the_line_splits_bytes_by_reason_and_names_the_top_textures() {
        let mut w = Window::default();
        // Texture 1 read in frames 10, 11 and 12 (twice in 12), two contents alternating.
        w.add(read(1, 0x1000_0000, 8, true, 1), Why::Scanner, 10, true);
        w.add(read(1, 0x1000_0000, 8, true, 2), Why::Scanner, 11, true);
        w.add(read(1, 0x1000_0000, 8, true, 1), Why::Scanner, 12, true);
        w.add(read(1, 0x1000_0000, 8, false, 1), Why::Probe, 12, true);
        // Texture 2 over the same memory, read in frame 12: a duplicate read.
        w.add(read(2, 0x1000_0000, 4, true, 3), Why::First, 12, false);
        let top = w.top();
        assert_eq!(top, vec![1, 2]);
        let aliases = [(1, Aliases { others: 1, gpu_written: 0, zero_copy: 1 }), (2, Aliases::default())];
        let line = line(&w, 74, (3, 24 << 20), &aliases);
        assert_eq!(
            line,
            "tex sync reasons frames=10..74 reads=5 mib=36: first=1/4.0 scanner=3/24 probe=1/8.0 partial=0/0.0 copy-back=0/0.0 other=0/0.0; \
changed=28 same=8.0 streamed=0.0 gpu_overlap=32 dup=4.0; backlog=3/24; top: \
key=0x1 at=0x10000000 mib=32 reads=4 changed=3 streamed=0 partial=0 why=scanner size=8.0 fmt=71 dims=2048x1024x1 mips=12 tiled=1 rt=0 uav=0 streak=3 max_streak=3 distinct=2/4 gpu_overlap=1 aliases=1 aliases_gpu=0 aliases_zero_copy=1 | \
key=0x2 at=0x10000000 mib=4.0 reads=1 changed=1 streamed=0 partial=0 why=first size=4.0 fmt=71 dims=2048x1024x1 mips=12 tiled=1 rt=0 uav=0 streak=1 max_streak=1 distinct=1/1 gpu_overlap=0 aliases=0 aliases_gpu=0 aliases_zero_copy=0"
        );
    }

    #[test]
    fn a_gap_restarts_the_streak() {
        let mut w = Window::default();
        for f in [1, 2, 3, 5, 6] {
            w.add(read(7, 0, 1, true, f), Why::Scanner, f, false);
        }
        let k = &w.keys[&7];
        assert_eq!((k.streak, k.max_streak, k.reads), (2, 3, 5));
    }

    #[test]
    fn gpu_writes_merge_and_are_kept_one_window() {
        let mut w = Writes::default();
        w.note(100, 50);
        w.note(140, 20);
        w.note(300, 10);
        assert_eq!(w.now.len(), 2);
        assert!(w.overlaps(155, 10));
        assert!(!w.overlaps(160, 140));
        assert!(w.overlaps(0, 101));
        w.roll();
        assert!(w.overlaps(305, 1));
        w.roll();
        assert!(!w.overlaps(305, 1));
    }
}
