//! Compiled pipeline states kept across runs in an `MTLBinaryArchive` (files in the library
//! cache's folder, `disk::use_dir`). A pipeline is looked up in the archive first (failing on a
//! miss); a miss is compiled as before and added. Each pipeline goes in a file of its own,
//! `<cache>/native-shaders/metal/pipelines-<gpu>-pipelines/<key>.metalarchive`, written as soon as
//! it is added (`VICTORY_NO_ARCHIVE_FIX=1`: one archive for the run, written whole every few
//! seconds, as runs did before). A game run's one archive loses its pipelines' compiled bodies
//! after a few minutes (in a run measured here: 66 MB of 539 entries came back as 4.4 MB of 1,179,
//! 3.7 KB an entry, and every one of those missed on the next run), and a body that was written
//! when its pipeline was compiled cannot be lost that way. The run-wide file, when it is used, is
//! written on a thread of its own (a write takes about half a second, and the frame's thread used
//! to wait for it) and when the backend is dropped, so a run that is killed loses at most the last
//! few seconds' pipelines. A file Metal refuses (another GPU or OS) is kept beside it as
//! `<name>.rejected` (`VICTORY_NO_ARCHIVE_REJECTED=1` deletes it, as runs did before); a write that
//! fails keeps its pipelines counted for the next one, so neither loses a run's compiles without a
//! line in the log.

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSArray, NSString, NSURL};
use objc2_metal::*;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

/// How often the archive is written back: every 5 s, the frame's work does not wait for it.
/// `VICTORY_ARCHIVE_SAVE_MS` sets it instead (a run's archive is a file of compiled pipelines
/// whose bodies Metal may let go of as they age: a shorter cadence writes each one sooner).
const SAVE_EVERY: Duration = Duration::from_secs(5);

/// How long the `pipeline-archive` thread sleeps between writes: [`SAVE_EVERY`], or
/// `VICTORY_ARCHIVE_SAVE_MS` milliseconds.
fn save_every() -> Duration {
    static EVERY: std::sync::OnceLock<Duration> = std::sync::OnceLock::new();
    *EVERY.get_or_init(|| {
        std::env::var("VICTORY_ARCHIVE_SAVE_MS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .map(Duration::from_millis)
            .unwrap_or(SAVE_EVERY)
    })
}

pub(crate) struct Archive {
    archive: Retained<ProtocolObject<dyn MTLBinaryArchive>>,
    list: Retained<NSArray<ProtocolObject<dyn MTLBinaryArchive>>>,
    path: std::path::PathBuf,
    /// The files of earlier runs lookups also look in ([`per_pipeline`]: kept for their sake).
    layers: Vec<Retained<ProtocolObject<dyn MTLBinaryArchive>>>,
    /// The folder of one file per pipeline ([`per_pipeline`]); `None` keeps the run's own file.
    keyed: Option<std::path::PathBuf>,
    added: AtomicU32,
    /// Held for writing to add a pipeline, for reading to look one up or to write the file.
    /// Guess: Apple does not say an archive may be added to while another thread uses it.
    changing: RwLock<()>,
}

// SAFETY: Metal's devices and archives may be used from any thread; `changing` orders the adds.
unsafe impl Send for Archive {}
// SAFETY: as above.
unsafe impl Sync for Archive {}

/// Pipelines the archive served, those it did not, and those added to it since the start. A hit
/// logs nothing (it is fast), so a run's end-of-run line reports these
/// (`victory_gpu::shader_cache::summary`).
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);
static ADDED: AtomicU64 = AtomicU64::new(0);

/// [`HITS`], [`MISSES`] and [`ADDED`].
pub fn counts() -> (u64, u64, u64) {
    (HITS.load(Ordering::Relaxed), MISSES.load(Ordering::Relaxed), ADDED.load(Ordering::Relaxed))
}

/// Hits logged at once: enough to see a run reuse its archive, without a line per pipeline.
const HITS_LOGGED: u64 = 4;

/// `VICTORY_NO_ARCHIVE_REJECTED=1`: delete a file Metal will not load, as runs did before
/// (otherwise it is kept beside the archive as `<name>.rejected`).
fn rejected_kept() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    !*OFF.get_or_init(|| {
        std::env::var_os("VICTORY_NO_ARCHIVE_REJECTED").is_some_and(|v| !v.is_empty() && v != "0")
    })
}

/// Whether each pipeline goes in a file of its own as soon as it is added
/// (`VICTORY_NO_ARCHIVE_FIX=1`: the run's own file, written whole every few seconds). A game run
/// that keeps one archive for minutes watches it lose its pipelines' compiled bodies and shrink
/// (a 66 MB file of 539 entries came back as 4.4 MB of 1,179: 3.7 KB an entry), so the last write
/// of such a run is a file of keys that serves nothing. One file a pipeline, written right after
/// its add, cannot lose another pipeline's body and is never rewritten.
fn per_pipeline() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    !*OFF.get_or_init(|| {
        std::env::var_os("VICTORY_NO_ARCHIVE_FIX").is_some_and(|v| !v.is_empty() && v != "0")
    })
}

/// How many archive files a GPU's folder keeps: one per run that wrote one, the newest few.
const LAYERS: usize = 4;

/// Whether each run writes its own archive file (`VICTORY_NO_ARCHIVE_LAYERS=1`: the single file
/// every run rewrote). A run that rewrites the one file writes its own picture of it, taken at
/// start-up: a second run that started earlier, or before the first added anything, drops the
/// first's pipelines when it saves. One file per run keeps each run's own.
fn layers() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    !*OFF.get_or_init(|| {
        std::env::var_os("VICTORY_NO_ARCHIVE_LAYERS").is_some_and(|v| !v.is_empty() && v != "0")
    })
}

/// This GPU's archive files in `dir`, newest first, at most [`LAYERS`].
fn kept(dir: &std::path::Path, stem: &str) -> Vec<std::path::PathBuf> {
    let mut found: Vec<(std::time::SystemTime, std::path::PathBuf)> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            let ours = name.starts_with(stem) && name.ends_with(".metalarchive");
            let when = e.metadata().ok()?.modified().ok()?;
            ours.then(|| (when, e.path()))
        })
        .collect();
    found.sort_by(|a, b| b.0.cmp(&a.0));
    found.into_iter().take(LAYERS).map(|(_, p)| p).collect()
}

/// A file Metal will not load: moved aside as `.rejected` (`VICTORY_NO_ARCHIVE_REJECTED=1`
/// deletes it) with Metal's own reason, once a file. A run that cannot read its archive compiles
/// every pipeline again, so this gets a line whether or not the log switch is set.
fn rejected(file: &std::path::Path, e: &objc2_foundation::NSError) {
    let kept = file.with_extension("rejected");
    if rejected_kept() {
        let _ = std::fs::rename(file, &kept);
        eprintln!(
            "metal: pipeline archive {} not loaded ({}): kept as {}",
            file.display(),
            e.localizedDescription(),
            kept.display()
        );
    } else {
        let _ = std::fs::remove_file(file);
        eprintln!(
            "metal: pipeline archive {} not loaded ({}): deleted",
            file.display(),
            e.localizedDescription()
        );
    }
}

/// `VICTORY_ARCHIVE_LOG=1`: report the archive's file and size, every pipeline it refuses to add
/// and every refused write, with Metal's own text.
fn logging() -> bool {
    static LOG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *LOG.get_or_init(|| {
        std::env::var_os("VICTORY_ARCHIVE_LOG").is_some_and(|v| !v.is_empty() && v != "0")
    })
}

type Dev = Retained<ProtocolObject<dyn MTLDevice>>;

impl Archive {
    /// The archive for this GPU, if libraries are kept on disk.
    pub(crate) fn open(dev: &Dev) -> Option<Arc<Archive>> {
        Self::open_in(dev, crate::disk::dir()?)
    }

    fn open_in(dev: &Dev, dir: &std::path::Path) -> Option<Arc<Archive>> {
        let gpu = blake3::hash(dev.name().to_string().as_bytes()).to_hex();
        let stem = format!("pipelines-{}", &gpu[..8]);
        let single = dir.join(format!("{stem}.metalarchive"));
        // This run writes a file of its own (`VICTORY_NO_ARCHIVE_LAYERS`: the one file every run
        // rewrote, which is what a second run overwrites from its own, older, picture of it).
        let path = if layers() {
            static RUNS: AtomicU32 = AtomicU32::new(0);
            let n = RUNS.fetch_add(1, Ordering::Relaxed);
            dir.join(format!("{stem}-{}-{n}.metalarchive", std::process::id()))
        } else {
            single.clone()
        };
        let make = |load: Option<&std::path::Path>| {
            let d = MTLBinaryArchiveDescriptor::new();
            if let Some(file) = load {
                d.setUrl(Some(&url(file)));
            }
            dev.newBinaryArchiveWithDescriptor_error(&d)
        };
        // One file a pipeline (a folder of its own, so the per-run files beside it stay apart):
        // looked up when that pipeline is asked for, written when it is added.
        let keyed = per_pipeline().then(|| dir.join(format!("{stem}-pipelines"))).filter(|d| {
            std::fs::create_dir_all(d).map_err(|e| eprintln!("metal: no pipeline archives at {}: {e}", d.display())).is_ok()
        });
        // Every file this GPU's pipelines may be in: the single one runs wrote before layers, and
        // one per run since. Each is looked in; only this run's is written.
        let found: Vec<std::path::PathBuf> = if layers() {
            kept(&dir, &stem).into_iter().filter(|f| *f != path).collect()
        } else if single.exists() {
            vec![single.clone()]
        } else {
            Vec::new()
        };
        let mut loaded = Vec::new();
        let mut bytes = 0u64;
        for file in &found {
            match make(Some(file)) {
                Ok(a) => {
                    bytes += std::fs::metadata(file).map(|m| m.len()).unwrap_or(0);
                    loaded.push(a);
                }
                Err(e) => rejected(file, &e),
            }
        }
        if logging() {
            eprintln!(
                "metal: pipeline archive {stem} held {bytes} bytes in {} files{}",
                loaded.len(),
                match &keyed {
                    Some(d) => format!(
                        ", {} pipeline files in {}",
                        std::fs::read_dir(d).map(|e| e.count()).unwrap_or(0),
                        d.display()
                    ),
                    None => String::new(),
                }
            );
        }
        let archive = make(None).ok()?;
        let mut all: Vec<Retained<ProtocolObject<dyn MTLBinaryArchive>>> = loaded.clone();
        all.push(archive.clone());
        let list = NSArray::from_retained_slice(&all);
        let archive = Arc::new(Archive {
            archive,
            list,
            layers: loaded,
            path,
            keyed,
            added: AtomicU32::new(0),
            changing: RwLock::new(()),
        });
        // The run's own file is written every few seconds; a pipeline's own file already is.
        if archive.keyed.is_none() {
            let weak = Arc::downgrade(&archive);
            let _ = std::thread::Builder::new().name("pipeline-archive".into()).spawn(move || {
                loop {
                    std::thread::sleep(save_every());
                    let Some(a) = weak.upgrade() else { return };
                    a.save();
                }
            });
        }
        Some(archive)
    }

    fn read(&self) -> std::sync::RwLockReadGuard<'_, ()> {
        self.changing.read().unwrap_or_else(|e| e.into_inner())
    }

    /// The archives to look a pipeline up in: its own file, once it has one ([`per_pipeline`]),
    /// else every file this run opened of its GPU's.
    fn lookup(
        &self,
        dev: &Dev,
        key: &str,
    ) -> Result<Retained<NSArray<ProtocolObject<dyn MTLBinaryArchive>>>, String> {
        let Some(dir) = &self.keyed else {
            return Ok(self.list.clone());
        };
        // Its own file first (the newest copy of this pipeline), then the run-written files that
        // were in the folder already: a cache made before this, they cost nothing when they miss.
        let mut found = Vec::with_capacity(1 + self.layers.len());
        let file = dir.join(format!("{key}.metalarchive"));
        if file.exists() {
            let d = MTLBinaryArchiveDescriptor::new();
            d.setUrl(Some(&url(&file)));
            match dev.newBinaryArchiveWithDescriptor_error(&d) {
                Ok(a) => found.push(a),
                Err(e) => rejected(&file, &e),
            }
        }
        found.extend(self.layers.iter().cloned());
        if found.is_empty() {
            return Err("no archive of its own yet".into());
        }
        Ok(NSArray::from_retained_slice(&found))
    }

    /// Counts a pipeline `add` put in the archive.
    fn add(
        &self,
        dev: &Dev,
        what: &str,
        key: &str,
        add: impl FnOnce(&ProtocolObject<dyn MTLBinaryArchive>) -> Result<(), String>,
    ) {
        let started = Instant::now();
        let _changing = self.changing.write().unwrap_or_else(|e| e.into_inner());
        let added = match &self.keyed {
            Some(dir) => Self::add_keyed(dev, dir, key, add),
            None => add(&self.archive),
        };
        match added {
            Ok(()) => {
                if self.keyed.is_none() {
                    self.added.fetch_add(1, Ordering::Relaxed);
                }
                ADDED.fetch_add(1, Ordering::Relaxed);
                if logging() {
                    added_this_run().lock().unwrap_or_else(|e| e.into_inner()).insert(key.to_owned());
                }
            }
            Err(e) => {
                if logging() {
                    eprintln!("metal: {what} refused: {e}");
                }
            }
        }
        note(started, what);
    }

    /// `add` into an archive of its own, written to `<dir>/<key>.metalarchive`: the pipeline's
    /// compiled body is on disk as soon as it is added, and nothing else can take it away.
    fn add_keyed(
        dev: &Dev,
        dir: &std::path::Path,
        key: &str,
        add: impl FnOnce(&ProtocolObject<dyn MTLBinaryArchive>) -> Result<(), String>,
    ) -> Result<(), String> {
        let fresh = dev
            .newBinaryArchiveWithDescriptor_error(&MTLBinaryArchiveDescriptor::new())
            .map_err(|e| e.localizedDescription().to_string())?;
        add(&fresh)?;
        let file = dir.join(format!("{key}.metalarchive"));
        let tmp = dir.join(format!("{key}.tmp"));
        let written = fresh
            .serializeToURL_error(&url(&tmp))
            .map_err(|e| e.localizedDescription().to_string())
            .and_then(|()| std::fs::rename(&tmp, &file).map_err(|e| e.to_string()));
        if written.is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
        written
    }

    /// Counts a pipeline the archive served, and logs the first few (a hit is fast, so the
    /// slow-work lines never show one).
    fn hit(&self, what: &str) {
        if HITS.fetch_add(1, Ordering::Relaxed) < HITS_LOGGED {
            eprintln!("metal: {what}");
        }
    }

    /// Counts a pipeline the archive did not have (it is compiled and added), and with
    /// `VICTORY_ARCHIVE_LOG` says which one and why: the lookup's own error text, the pipeline's
    /// key (the same in two runs for the same shaders) and the descriptor fields that decide the
    /// key, so two runs' logs can be sorted and diffed.
    fn miss(&self, kind: &str, key: &str, why: &str, fields: &str) {
        MISSES.fetch_add(1, Ordering::Relaxed);
        if logging() {
            let again = if added_this_run().lock().unwrap_or_else(|e| e.into_inner()).contains(key) {
                " (added by this run)"
            } else {
                ""
            };
            eprintln!(
                "metal: {kind} pipeline miss key={key}{again}: {} | {fields}",
                one_line(why)
            );
        }
    }

    /// The pipeline of `d`: from the archive, else compiled and added.
    pub(crate) fn render(
        &self,
        dev: &Dev,
        d: &MTLRenderPipelineDescriptor,
        crash_key: &str,
    ) -> Result<Retained<ProtocolObject<dyn MTLRenderPipelineState>>, String> {
        let started = Instant::now();
        let why = match self.lookup(dev, crash_key) {
            Err(why) => why,
            Ok(list) => {
                d.setBinaryArchives(Some(&list));
                let _reading = self.read();
                match dev.newRenderPipelineStateWithDescriptor_options_reflection_error(
                    d,
                    MTLPipelineOption::FailOnBinaryArchiveMiss,
                    None,
                ) {
                    Ok(p) => {
                        note(started, "render pipeline from the archive");
                        self.hit("render pipeline from the archive");
                        return Ok(p);
                    }
                    Err(e) => e.localizedDescription().to_string(),
                }
            }
        };
        self.miss("render", crash_key, &why, &render_fields(d));
        // No archive to look in this time: the miss is known, and the compile would read the
        // archive without holding `changing`.
        d.setBinaryArchives(None);
        let p = compile_render(dev, d, crash_key)?;
        self.add(dev, "render pipeline added to the archive", crash_key, |a| {
            a.addRenderPipelineFunctionsWithDescriptor_error(d)
                .map_err(|e| e.localizedDescription().to_string())
        });
        Ok(p)
    }

    /// As [`Self::render`], for a mesh pipeline. Without this each run compiled every mesh pipeline
    /// again on the frame that first draws with it: seconds each at the first frame of the world.
    pub(crate) fn mesh(&self, dev: &Dev, d: &MTLMeshRenderPipelineDescriptor, crash_key: &str) -> Result<RenderPso, String> {
        let started = Instant::now();
        match self.archived_mesh(dev, d, crash_key) {
            Ok(p) => {
                note(started, "mesh pipeline from the archive");
                self.hit("mesh pipeline from the archive");
                return Ok(p);
            }
            Err(why) => self.miss("mesh", crash_key, &why, &mesh_fields(d)),
        }
        d.setBinaryArchives(None);
        let p = compile_mesh(dev, d, crash_key)?;
        self.add(dev, "mesh pipeline added to the archive", crash_key, |a| {
            a.addMeshRenderPipelineFunctionsWithDescriptor_error(d)
                .map_err(|e| e.localizedDescription().to_string())
        });
        Ok(p)
    }

    fn archived_mesh(
        &self,
        dev: &Dev,
        d: &MTLMeshRenderPipelineDescriptor,
        key: &str,
    ) -> Result<RenderPso, String> {
        let list = self.lookup(dev, key)?;
        d.setBinaryArchives(Some(&list));
        let _reading = self.read();
        dev.newRenderPipelineStateWithMeshDescriptor_options_reflection_error(
            d,
            MTLPipelineOption::FailOnBinaryArchiveMiss,
            None,
        )
        .map_err(|e| e.localizedDescription().to_string())
    }

    /// As [`Self::render`], for a compute function.
    pub(crate) fn compute(
        &self,
        dev: &Dev,
        d: &MTLComputePipelineDescriptor,
        crash_key: &str,
    ) -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>, String> {
        let started = Instant::now();
        let why = match self.lookup(dev, crash_key) {
            Err(why) => why,
            Ok(list) => {
                d.setBinaryArchives(Some(&list));
                let _reading = self.read();
                match dev.newComputePipelineStateWithDescriptor_options_reflection_error(
                    d,
                    MTLPipelineOption::FailOnBinaryArchiveMiss,
                    None,
                ) {
                    Ok(p) => {
                        note(started, "compute pipeline from the archive");
                        self.hit("compute pipeline from the archive");
                        return Ok(p);
                    }
                    Err(e) => e.localizedDescription().to_string(),
                }
            }
        };
        self.miss("compute", crash_key, &why, &compute_fields(d));
        d.setBinaryArchives(None);
        let p = compile_compute(dev, d, crash_key)?;
        self.add(dev, "compute pipeline added to the archive", crash_key, |a| {
            a.addComputePipelineFunctionsWithDescriptor_error(d)
                .map_err(|e| e.localizedDescription().to_string())
        });
        Ok(p)
    }

    /// Writes the archive back (to a temporary name, then renamed) if pipelines were added. With
    /// one file a pipeline there is nothing to write: each was written when it was added.
    fn save(&self) {
        if self.keyed.is_some() {
            return;
        }
        // One writer at a time: the temporary name is the process's.
        static WRITING: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _writing = WRITING.lock().unwrap_or_else(|e| e.into_inner());
        let pending = self.added.swap(0, Ordering::Relaxed);
        if pending == 0 {
            return;
        }
        let started = Instant::now();
        let _reading = self.read();
        let tmp = self.path.with_extension("tmp");
        let written = self
            .archive
            .serializeToURL_error(&url(&tmp))
            .map_err(|e| e.localizedDescription().to_string())
            .and_then(|()| std::fs::rename(&tmp, &self.path).map_err(|e| e.to_string()));
        match written {
            Ok(()) => {
                if logging() {
                    let size = std::fs::metadata(&self.path).map(|m| m.len()).unwrap_or(0);
                    eprintln!("metal: pipeline archive written: {} {size} bytes", self.path.display());
                }
                prune(&self.path);
            }
            Err(e) => {
                // The pipelines are still in the archive in memory: counted again so the next
                // save writes them, instead of their work being lost for good.
                self.added.fetch_add(pending, Ordering::Relaxed);
                if logging() {
                    eprintln!("metal: pipeline archive not written ({e}): {pending} pipelines kept for the next save");
                }
                let _ = std::fs::remove_file(&tmp);
            }
        }
        note(started, "pipeline archive written");
    }
}

impl Drop for Archive {
    fn drop(&mut self) {
        self.save();
    }
}

/// How long a render pipeline may compile before it is refused for this run. Metal's compiler
/// service crashes on some pipelines, and Metal retries before it reports the crash: about 30 s a
/// pipeline on macOS 15 (0.7 s on macOS 27), on the frame. A normal compile takes well under this.
/// shortcut: a pipeline that compiles slower than this is refused for the run, and the compile it
/// finishes is dropped (not archived); keep it in the archive if a real one ever needs longer.
/// It was 10 s while the frame's thread waited for it. Compiles now run side by side on the
/// `pipeline-compile` threads, where a cold world frame's took up to 15 s each, and the frame
/// waits for them only the archive's 20 ms window (`metal::within`, `glue::compile_wait`).
const COMPILE_DEADLINE: Duration = Duration::from_secs(60);

type RenderPso = Retained<ProtocolObject<dyn MTLRenderPipelineState>>;
type ComputePso = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

/// Metal objects handed to the compile thread: Metal's devices, descriptors and pipeline states
/// may be used from any thread.
pub(crate) struct Sendable<T>(pub(crate) T);
// SAFETY: as above; only the compile thread uses them once moved.
unsafe impl<T> Send for Sendable<T> {}

fn compile_with_deadline<P: 'static>(
    what: &str,
    crash_key: &str,
    compile: impl FnOnce() -> Result<P, String> + Send + 'static,
) -> Result<P, String> {
    let job = move || Sendable(compile());
    let late_key = crash_key.to_owned();
    let started = Instant::now();
    let made = with_deadline(COMPILE_DEADLINE, job, move |r| remember_crash(&r.0, &late_key));
    note(started, what);
    let Some(Sendable(r)) = made else {
        return Err(format!(
            "Metal's compiler took over {} s (refused for this run; a crash is remembered when it ends)",
            COMPILE_DEADLINE.as_secs()
        ));
    };
    remember_crash(&r, crash_key);
    r
}

/// Compiles the render pipeline `d` on a thread of its own, waiting at most `COMPILE_DEADLINE`.
/// A compile that ends in a compiler crash, in time or after, is remembered under `crash_key`
/// ([`crate::disk::remember_crash`]), so later runs refuse it at once.
pub(crate) fn compile_render(dev: &Dev, d: &MTLRenderPipelineDescriptor, crash_key: &str) -> Result<RenderPso, String> {
    use objc2_foundation::NSCopying;
    let job = Sendable((dev.clone(), d.copy()));
    compile_with_deadline("render pipeline compiled", crash_key, move || {
        let job = job;
        let (dev, d) = &job.0;
        dev.newRenderPipelineStateWithDescriptor_error(d)
            .map_err(|e| e.localizedDescription().to_string())
    })
}

/// As [`compile_render`], for a mesh render pipeline descriptor.
pub(crate) fn compile_mesh(dev: &Dev, d: &MTLMeshRenderPipelineDescriptor, crash_key: &str) -> Result<RenderPso, String> {
    use objc2_foundation::NSCopying;
    let job = Sendable((dev.clone(), d.copy()));
    compile_with_deadline("mesh pipeline compiled", crash_key, move || {
        let job = job;
        let (dev, d) = &job.0;
        dev.newRenderPipelineStateWithMeshDescriptor_options_reflection_error(d, MTLPipelineOption::None, None)
            .map_err(|e| e.localizedDescription().to_string())
    })
}

/// As [`compile_render`], for a compute pipeline descriptor.
pub(crate) fn compile_compute(dev: &Dev, d: &MTLComputePipelineDescriptor, crash_key: &str) -> Result<ComputePso, String> {
    use objc2_foundation::NSCopying;
    let job = Sendable((dev.clone(), d.copy()));
    compile_with_deadline("compute pipeline compiled", crash_key, move || {
        let job = job;
        let (dev, d) = &job.0;
        dev.newComputePipelineStateWithDescriptor_options_reflection_error(d, MTLPipelineOption::None, None)
            .map_err(|e| e.localizedDescription().to_string())
    })
}

/// Whether `error`, the text of a pipeline that would not compile, is Metal's compiler dying on
/// the pipeline (its service crashed and the compile was retried, or it reported an internal
/// error) rather than a shader or a pipeline state the host cannot run. The first kind is the
/// pipeline's fault and worth remembering and retrying later; the second is the translation's.
pub fn is_compiler_crash(error: &str) -> bool {
    error.contains("XPC_ERROR_CONNECTION_INTERRUPTED") || error.contains("Compiler encountered an internal error")
}

/// The pipelines this run put in the archive, by key, while `VICTORY_ARCHIVE_LOG` is on: a miss
/// for one of them means the archive did not serve what it was given, not that the key differs.
fn added_this_run() -> &'static std::sync::Mutex<std::collections::BTreeSet<String>> {
    static KEYS: std::sync::Mutex<std::collections::BTreeSet<String>> =
        std::sync::Mutex::new(std::collections::BTreeSet::new());
    &KEYS
}

/// Metal's text on one line: its miss text is several lines, and carries the archive key it
/// computed (the function's hash, the air-nt library's, the plugin's and the framework's), which
/// is what two runs are compared on. One line per miss keeps both greppable and sortable.
fn one_line(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// A function's name, or `-` for a stage the descriptor leaves empty.
fn fn_name(f: Option<&ProtocolObject<dyn MTLFunction>>) -> String {
    f.map_or_else(|| "-".to_owned(), |f| f.name().to_string())
}

/// The colour attachments' formats, in order: what decides a render pipeline's key.
fn color_formats(a: &MTLRenderPipelineColorAttachmentDescriptorArray) -> String {
    let mut out = String::new();
    for i in 0..8 {
        if i > 0 {
            out.push(',');
        }
        // SAFETY: 8 is the array's own count, as `gfx::color_attachments` sets them.
        let at = unsafe { a.objectAtIndexedSubscript(i) };
        out.push_str(&format!("{:?}", at.pixelFormat()));
    }
    out
}

/// [`MTLRenderPipelineDescriptor`] as the fields that decide the archive's key, as text: two runs
/// building the same pipeline print the same line, and one that differs shows where.
fn render_fields(d: &MTLRenderPipelineDescriptor) -> String {
    let args = d.vertexDescriptor().map(|vd| {
        let mut attrs = String::new();
        // SAFETY: 31 slots, the count of a vertex descriptor's attributes; unused ones read
        // `Invalid` (32 aborts the process: `vertex attribute index (31) must be < 31`).
        for i in 0..31 {
            let at = unsafe { vd.attributes().objectAtIndexedSubscript(i) };
            if at.format() != MTLVertexFormat::Invalid {
                attrs.push_str(&format!(
                    "{}:{:?}:{}:{};",
                    i,
                    at.format(),
                    at.offset(),
                    at.bufferIndex()
                ));
            }
        }
        let mut layouts = String::new();
        // SAFETY: as above, for the 31 buffer layouts a vertex descriptor has.
        for i in 0..31 {
            let l = unsafe { vd.layouts().objectAtIndexedSubscript(i) };
            if l.stride() != 0 {
                layouts.push_str(&format!("{}:{}:{:?};", i, l.stride(), l.stepFunction()));
            }
        }
        format!("attrs={attrs} layouts={layouts}")
    });
    format!(
        "vs={} ps={} color={} depth={:?} stencil={:?} samples={} topo={:?} {}",
        fn_name(d.vertexFunction().as_deref()),
        fn_name(d.fragmentFunction().as_deref()),
        color_formats(&d.colorAttachments()),
        d.depthAttachmentPixelFormat(),
        d.stencilAttachmentPixelFormat(),
        d.rasterSampleCount(),
        d.inputPrimitiveTopology(),
        args.unwrap_or_else(|| "attrs=-".into())
    )
}

/// As [`render_fields`], for a mesh pipeline's descriptor.
fn mesh_fields(d: &MTLMeshRenderPipelineDescriptor) -> String {
    format!(
        "object={} mesh={} ps={} color={} depth={:?} stencil={:?} payload={} max_object={} max_mesh={} groups={}",
        fn_name(d.objectFunction().as_deref()),
        fn_name(d.meshFunction().as_deref()),
        fn_name(d.fragmentFunction().as_deref()),
        color_formats(&d.colorAttachments()),
        d.depthAttachmentPixelFormat(),
        d.stencilAttachmentPixelFormat(),
        d.payloadMemoryLength(),
        d.maxTotalThreadsPerObjectThreadgroup(),
        d.maxTotalThreadsPerMeshThreadgroup(),
        d.maxTotalThreadgroupsPerMeshGrid()
    )
}

/// As [`render_fields`], for a compute pipeline's descriptor.
fn compute_fields(d: &MTLComputePipelineDescriptor) -> String {
    format!(
        "fn={} multiple_of_width={} max_threads={} indirect={}",
        fn_name(d.computeFunction().as_deref()),
        d.threadGroupSizeIsMultipleOfThreadExecutionWidth(),
        d.maxTotalThreadsPerThreadgroup(),
        d.supportIndirectCommandBuffers()
    )
}

/// Logs slow pipeline work, as `msc` does a slow conversion: the frame's thread waits for it.
fn note(started: Instant, what: &str) {
    let ms = started.elapsed().as_millis();
    if ms >= 20 {
        eprintln!("metal: {what}: {ms} ms");
    }
}

fn remember_crash<T>(r: &Result<T, String>, key: &str) {
    if let Err(e) = r
        && is_compiler_crash(e)
    {
        crate::disk::remember_crash(key.as_bytes());
    }
}

/// `f`'s result if it comes within `deadline`; else `None`, and `late` gets it when it comes.
fn with_deadline<T: Send + 'static>(
    deadline: Duration,
    f: impl FnOnce() -> T + Send + 'static,
    late: impl FnOnce(T) + Send + 'static,
) -> Option<T> {
    use std::sync::{Arc, Mutex, mpsc};
    let gave_up = Arc::new(Mutex::new(false));
    let (tx, rx) = mpsc::channel();
    let flag = gave_up.clone();
    std::thread::spawn(move || {
        let r = f();
        let gave_up = flag.lock().unwrap_or_else(|e| e.into_inner());
        if *gave_up {
            late(r);
        } else {
            let _ = tx.send(r);
        }
    });
    match rx.recv_timeout(deadline) {
        Ok(r) => Some(r),
        Err(_) => {
            *gave_up.lock().unwrap_or_else(|e| e.into_inner()) = true;
            // The result may have been sent between the timeout and the flag.
            rx.try_recv().ok()
        }
    }
}

/// Drops this GPU's older archive files once a new one is written: a run's file holds the
/// pipelines it added, so the newest [`LAYERS`] of them are what the next run looks in.
fn prune(written: &std::path::Path) {
    let (Some(parent), Some(name)) = (written.parent(), written.file_name()) else { return };
    let name = name.to_string_lossy();
    let stem = name.split('-').take(2).collect::<Vec<_>>().join("-");
    for (i, file) in kept(parent, &stem).into_iter().enumerate() {
        if i >= LAYERS && file != written {
            let _ = std::fs::remove_file(&file);
        }
    }
}

fn url(p: &std::path::Path) -> Retained<NSURL> {
    NSURL::fileURLWithPath(&NSString::from_str(&p.to_string_lossy()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    #[test]
    fn a_result_past_its_deadline_goes_to_the_late_handler() {
        let (tx, rx) = mpsc::channel();
        let quick = with_deadline(Duration::from_secs(5), || 1, |_| panic!("not late"));
        assert_eq!(quick, Some(1));
        let slow = with_deadline(
            Duration::from_millis(10),
            || {
                std::thread::sleep(Duration::from_millis(200));
                2
            },
            move |r| tx.send(r).unwrap(),
        );
        assert_eq!(slow, None);
        assert_eq!(rx.recv_timeout(Duration::from_secs(5)), Ok(2));
    }

    #[test]
    fn recognizes_reported_metal_compiler_failures() {
        assert!(is_compiler_crash("Compiler encountered an internal error"));
        assert!(is_compiler_crash("Compilation failed: Compiler encountered an internal error."));
        assert!(is_compiler_crash(
            "Compilation failed due to an interrupted connection: XPC_ERROR_CONNECTION_INTERRUPTED"
        ));
        assert!(!is_compiler_crash("Fragment input mismatching vertex shader output type"));
        assert!(!is_compiler_crash("not enough memory to create pipeline"));
    }

    /// The test's mesh pipeline, under `tag`'s functions: another tag is another pipeline.
    fn mesh_descriptor_named(dev: &Dev, tag: &str) -> Retained<MTLMeshRenderPipelineDescriptor> {
        let source = format!(
            r#"
            #include <metal_stdlib>
            using namespace metal;
            struct Corner {{ float4 position [[position]]; }};
            using Triangle = metal::mesh<Corner, void, 3, 1, metal::topology::triangle>;
            [[mesh]] void mesh_{tag}(Triangle out) {{
                out.set_primitive_count(1);
                for (uint i = 0; i < 3; i++) {{
                    Corner c;
                    c.position = float4(i == 1 ? 3.0 : -1.0, i == 2 ? 3.0 : -1.0, 0.0, 1.0);
                    out.set_vertex(i, c);
                    out.set_index(i, i);
                }}
            }}
            fragment float4 fragment_{tag}() {{ return float4(0.0, 1.0, 0.0, 1.0); }}
        "#
        );
        let library =
            dev.newLibraryWithSource_options_error(&NSString::from_str(&source), None).expect("test shaders");
        let d = MTLMeshRenderPipelineDescriptor::new();
        // SAFETY: the functions are of the stages they are set as; the descriptor has attachment 0.
        unsafe {
            d.setMeshFunction(library.newFunctionWithName(&NSString::from_str(&format!("mesh_{tag}"))).as_deref());
            d.setFragmentFunction(
                library.newFunctionWithName(&NSString::from_str(&format!("fragment_{tag}"))).as_deref(),
            );
            d.colorAttachments().objectAtIndexedSubscript(0).setPixelFormat(MTLPixelFormat::RGBA8Unorm);
        }
        d
    }

    fn mesh_descriptor(dev: &Dev) -> Retained<MTLMeshRenderPipelineDescriptor> {
        mesh_descriptor_named(dev, "test")
    }

    /// A mesh pipeline is compiled once: a later run finds it in the archive's file.
    #[test]
    fn a_mesh_pipeline_is_kept_in_the_archive() {

        let Some(dev) = MTLCreateSystemDefaultDevice() else { return };
        let dir = tempfile::tempdir().unwrap();
        let first = Archive::open_in(&dev, dir.path()).unwrap();
        assert!(first.archived_mesh(&dev, &mesh_descriptor(&dev), "mesh").is_err());
        first.mesh(&dev, &mesh_descriptor(&dev), "mesh").unwrap();
        // Written here, not left to the drop: the writing thread may hold the archive just then.
        first.save();
        drop(first);
        let second = Archive::open_in(&dev, dir.path()).unwrap();
        assert!(second.archived_mesh(&dev, &mesh_descriptor(&dev), "mesh").is_ok());
    }

    /// Two runs where the second opens the file before the first adds anything: the first run's
    /// pipeline must still be there for the first run after both (`VICTORY_NO_ARCHIVE_LAYERS`
    /// fails this: both write the one file, from their own picture of it).
    #[test]
    fn a_run_that_started_first_does_not_drop_a_run_that_wrote_first() {
        let Some(dev) = MTLCreateSystemDefaultDevice() else { return };
        let dir = tempfile::tempdir().unwrap();
        let first = Archive::open_in(&dev, dir.path()).unwrap();
        // The second run opens before the first has written anything: its picture of the folder is
        // an empty one, as a game run that starts while another is running has.
        let second = Archive::open_in(&dev, dir.path()).unwrap();
        first.mesh(&dev, &mesh_descriptor(&dev), "mesh").unwrap();
        first.save();
        second.mesh(&dev, &mesh_descriptor_named(&dev, "second"), "second").unwrap();
        second.save();
        let third = Archive::open_in(&dev, dir.path()).unwrap();
        assert!(third.archived_mesh(&dev, &mesh_descriptor(&dev), "mesh").is_ok(), "the first run's pipeline survives");
        assert!(
            third.archived_mesh(&dev, &mesh_descriptor_named(&dev, "second"), "second").is_ok(),
            "and so does the second's"
        );
    }

    /// A pipeline is written to its own file as soon as it is added, so a run that is killed before
    /// it ever saves keeps what it compiled (`VICTORY_NO_ARCHIVE_FIX=1`: nothing is on disk until
    /// the run's next save, and a kill loses it).
    #[test]
    fn a_pipeline_survives_a_run_that_is_killed_before_it_saves() {
        let Some(dev) = MTLCreateSystemDefaultDevice() else { return };
        let dir = tempfile::tempdir().unwrap();
        let killed = Archive::open_in(&dev, dir.path()).unwrap();
        killed.mesh(&dev, &mesh_descriptor(&dev), "mesh").unwrap();
        // No save, no drop: the run ended here, the way a title that is killed does.
        std::mem::forget(killed);
        let next = Archive::open_in(&dev, dir.path()).unwrap();
        assert!(
            next.archived_mesh(&dev, &mesh_descriptor(&dev), "mesh").is_ok(),
            "the killed run's pipeline is there for the next run"
        );
    }

    /// A file Metal will not load is kept beside the archive (`.rejected`) instead of deleted, so
    /// a run that loses its archive leaves the file that explains why.
    #[test]
    fn a_file_metal_will_not_load_is_kept_aside() {
        let Some(dev) = MTLCreateSystemDefaultDevice() else { return };
        let dir = tempfile::tempdir().unwrap();
        let gpu = blake3::hash(dev.name().to_string().as_bytes()).to_hex();
        let path = dir.path().join(format!("pipelines-{}.metalarchive", &gpu[..8]));
        std::fs::write(&path, b"not an archive").unwrap();
        let archive = Archive::open_in(&dev, dir.path()).unwrap();
        assert!(!path.exists(), "the archive starts from the empty one");
        assert!(path.with_extension("rejected").exists(), "and the file it could not read is kept");
        assert_eq!(archive.added.load(Ordering::Relaxed), 0);
    }

    /// A write that fails keeps its pipelines counted, so the next save writes them instead of a
    /// run's compiles being lost for good.
    #[test]
    fn a_write_that_fails_keeps_its_pipelines_for_the_next_save() {
        let Some(dev) = MTLCreateSystemDefaultDevice() else { return };
        let dir = tempfile::tempdir().unwrap();
        let archive = Archive::open_in(&dev, dir.path()).unwrap();
        archive.added.store(3, Ordering::Relaxed);
        // The temporary file is made in the archive's folder: with it gone, nothing can be written.
        std::fs::remove_dir_all(dir.path()).unwrap();
        archive.save();
        assert_eq!(archive.added.load(Ordering::Relaxed), 3, "the failed write's pipelines stay counted");
    }

    /// A compute pipeline is found by a reloaded archive too, whatever URL its library came from.
    #[test]
    fn compute_archive_hits_after_flush_across_reloaded_libraries() {
        let Some(m) = crate::metal::Metal::new().ok() else { return };
        let Some(msc) = m.msc().ok() else { return };
        let affine = include_bytes!("../tests/affine.dxil");
        let (_, lib) = msc.convert(affine, None).unwrap();
        let dir = tempfile::tempdir().unwrap();

        let l1 = crate::metal::load_library(&m.dev, &lib).unwrap();
        let name1 = l1.functionNames().iter().next().unwrap();
        let f1 = l1.newFunctionWithName(&name1).unwrap();
        let d1 = MTLComputePipelineDescriptor::new();
        d1.setComputeFunction(Some(&f1));

        let a1 = Archive::open_in(&m.dev, dir.path()).unwrap();
        a1.compute(&m.dev, &d1, "affine").unwrap();
        // What the `pipeline-archive` thread does every `SAVE_EVERY`, with no drop (`Title` is in a static).
        a1.save();
        assert_eq!(a1.added.load(Ordering::Relaxed), 0);
        let stored = a1.path.exists()
            || a1.keyed.as_ref().is_some_and(|d| d.join("affine.metalarchive").exists());
        assert!(stored, "the pipeline reached the disk");

        // Reload the converted metallib from a fresh temporary URL (as a second run does)
        // and verify FailOnBinaryArchiveMiss hits on the reopened archive.
        let l2 = crate::metal::load_library(&m.dev, &lib).unwrap();
        let name2 = l2.functionNames().iter().next().unwrap();
        let f2 = l2.newFunctionWithName(&name2).unwrap();
        let d2 = MTLComputePipelineDescriptor::new();
        d2.setComputeFunction(Some(&f2));
        let a2 = Archive::open_in(&m.dev, dir.path()).unwrap();
        let list = a2.lookup(&m.dev, "affine").expect("the reopened archive holds this pipeline");
        d2.setBinaryArchives(Some(&list));
        m.dev
            .newComputePipelineStateWithDescriptor_options_reflection_error(
                &d2,
                MTLPipelineOption::FailOnBinaryArchiveMiss,
                None,
            )
            .expect("reopened archive should hit FailOnBinaryArchiveMiss");
    }
}
