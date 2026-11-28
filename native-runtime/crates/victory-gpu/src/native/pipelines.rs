//! Pipelines earlier runs made, for `victory translate --cache --pipelines` on a Mac: the warm
//! step compiles them into Metal's pipeline archive before a run, where a compile takes 20 to
//! 52 s and keeps a pipeline put off for whole runs (33 shaders stayed unmade for the 12 minutes
//! of the run of 28 November 20:33, 19,455 dispatches dropped).
//!
//! A record is a pipeline's **stages**, the container hashes its shaders were translated from.
//! The warm translates those containers (the same pass already did) and makes the host pipeline
//! the run would. Metal's archive is keyed by the pipeline's content -- the DXIL, the root layout
//! and the pipeline's own functions (`victory_metal::disk`, "their keys are content") -- and its
//! file is per GPU, beside the per-build translation folders, so an unchanged pipeline is a hit
//! on the next run, and only a translator change that changes the DXIL loses it.
//!
//! Only compute pipelines are recorded: a compute dispatch is the work dropped for good (a draw
//! is drawn again next frame), and its state is its shader alone -- no blend, formats, depth or
//! input layout to replay. A render pipeline's `RenderPipelineDesc` (attributes, streams,
//! formats, color state) would have to be serialized with it.

use std::io::Write;
use std::path::{Path, PathBuf};

/// The file recorded pipelines are kept in, beside the containers (`prewarm::kept_dir`'s parent):
/// it names containers, not translations, so it outlives a changed translator.
pub fn record_file() -> Option<PathBuf> {
    Some(crate::shader_cache::first_binds_file()?.parent()?.join("pipelines.txt"))
}

/// The covered stage lines of a compute pipeline: `compute <container hash>`.
fn compute_line(hash: &str) -> String {
    format!("compute {hash}")
}

/// Records compute pipeline `hash` once (the hash is its compute stage's container hash).
/// Best effort: a cache folder that cannot be written loses the warm, not the run.
pub fn record_compute(hash: &str) {
    use std::sync::Mutex;
    static SEEN: Mutex<Option<std::collections::HashSet<String>>> = Mutex::new(None);
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let seen = seen.get_or_insert_with(|| {
        let mut set = std::collections::HashSet::new();
        if let Some(path) = record_file() {
            for h in records(&path) {
                set.insert(h);
            }
        }
        set
    });
    if !seen.insert(hash.to_owned()) {
        return;
    }
    let Some(path) = record_file() else { return };
    let line = compute_line(hash);
    let _ = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .and_then(|mut f| f.write_all(format!("{line}\n").as_bytes()));
}

/// The compute pipeline hashes in `file`, in order, deduplicated; a line that is not one is
/// skipped (a half-written line from a killed run).
pub fn records(file: &Path) -> Vec<String> {
    let Ok(text) = std::fs::read_to_string(file) else {
        return Vec::new();
    };
    let mut seen = std::collections::HashSet::new();
    text.lines()
        .filter_map(|l| l.trim().strip_prefix("compute "))
        .map(str::trim)
        .filter(|h| h.len() == 16 && h.bytes().all(|b| b.is_ascii_hexdigit()))
        .filter(|h| seen.insert((*h).to_owned()))
        .map(str::to_owned)
        .collect()
}

#[cfg(target_os = "macos")]
pub use metal::warm_compute;

/// [`warm_compute`] over a Metal device of this process: the warm step's entry point.
#[cfg(target_os = "macos")]
pub fn warm_compute_pipelines(containers: &Path, hashes: Vec<String>) -> Result<(usize, usize, Vec<String>), String> {
    let metal = victory_metal::metal::Metal::new()?;
    let r = warm_compute(&metal, containers, hashes);
    // Dropped here, which writes the archive back.
    drop(metal);
    Ok(r)
}

#[cfg(target_os = "macos")]
mod metal {
    use super::*;
    use std::time::{Duration, Instant};

    /// How long the whole warm may take, and how long one compile may be outstanding before it
    /// is given up on (a compile that hangs would hold the warm for ever).
    const WARM_LIMIT: Duration = Duration::from_secs(900);
    const COMPILE_LIMIT: Duration = Duration::from_secs(300);

    /// Compiles the recorded compute pipelines whose containers are in `containers` into
    /// `metal`'s pipeline archive. Every compile is started with a zero wait, so Metal compiles
    /// them side by side (`setShouldMaximizeConcurrentCompilation`), and the list is walked again
    /// until each is done, refused or past [`COMPILE_LIMIT`]. Returns how many were made, how many
    /// were not (refused or still compiling), and the first reasons.
    pub fn warm_compute(
        metal: &victory_metal::metal::Metal,
        containers: &Path,
        hashes: Vec<String>,
    ) -> (usize, usize, Vec<String>) {
        use victory_backend::backend::ComputeBackend;
        struct Pending {
            hash: String,
            dxil: Vec<u8>,
            layout: Option<victory_backend::backend::RootLayout>,
            started: Instant,
        }
        let mut pending = Vec::new();
        let mut reasons = Vec::new();
        let total = hashes.len();
        for hash in hashes {
            let file = containers.join(&hash);
            let Ok(container) = std::fs::read(&file) else {
                reasons.push(format!("{hash}: no container kept"));
                continue;
            };
            match crate::native::shaders::translate(&container) {
                Ok(shader) => {
                    let layout = crate::native::list::Binding::of(&shader).layout();
                    pending.push(Pending { hash, dxil: shader.dxil.clone(), layout, started: Instant::now() });
                }
                Err(e) => reasons.push(format!("{hash}: {e}")),
            }
        }
        let began = Instant::now();
        let mut made = 0usize;
        let mut waiting = pending;
        while !waiting.is_empty() && began.elapsed() < WARM_LIMIT {
            let mut still = Vec::new();
            for p in waiting {
                match metal.create_compute_pipeline_within(&p.dxil, p.layout.as_ref(), Duration::ZERO) {
                    Ok(Some(_)) => made += 1,
                    Ok(None) if p.started.elapsed() < COMPILE_LIMIT => still.push(p),
                    Ok(None) => reasons.push(format!("{}: still compiling after {:?}", p.hash, COMPILE_LIMIT)),
                    Err(e) => reasons.push(format!("{}: {e}", p.hash)),
                }
            }
            waiting = still;
            if !waiting.is_empty() {
                std::thread::sleep(Duration::from_millis(20));
            }
        }
        for p in &waiting {
            reasons.push(format!("{}: not compiled within {:?}", p.hash, WARM_LIMIT));
        }
        (made, total.saturating_sub(made), reasons)
    }
}

#[cfg(test)]
mod tests {
    use super::{compute_line, record_compute, records};

    /// The warm step compiles a recorded compute pipeline's container into Metal's archive: the
    /// container is translated (the same pass the warms use) and the pipeline made, so the next
    /// run finds it in the archive instead of compiling it for 20 to 52 s mid-frame.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_recorded_compute_pipeline_is_compiled_by_the_warm() {
        if std::path::Path::new(victory_metal::msc::DEFAULT_DYLIB).exists() == false
            && std::env::var_os("VICTORY_MSC_DYLIB").is_none()
        {
            eprintln!("skipped: Metal Shader Converter not installed");
            return;
        }
        let container = crate::pipeline::test_compute_container(&[0xBF81_0000], &[], 7);
        let hash = blake3::hash(&container).to_hex()[..16].to_owned();
        let dir = std::env::temp_dir().join(format!("victory-warm-{}", std::process::id()));
        let containers = dir.join("containers");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&containers).unwrap();
        std::fs::write(containers.join(&hash), &container).unwrap();
        // The archive is the process's one (`victory_metal::disk`): this compiles into it.
        let _ = victory_metal::disk::use_dir(dir.join("metal"));
        let (made, lost, reasons) = super::warm_compute_pipelines(&containers, vec![hash]).unwrap();
        assert_eq!((made, lost), (1, 0), "{reasons:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A record is one `compute <hash>` line, written once, and a half-written or foreign line is
    /// skipped; the warm step reads back exactly the pipelines the run made.
    #[test]
    fn recorded_pipelines_are_read_back_once_each() {
        let dir = std::env::temp_dir().join(format!("victory-pipelines-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("pipelines.txt");
        // The record functions go through `record_file`, so test the format and the reader here:
        // a compute line, a duplicate, a foreign line and a half-written one.
        let mut text = String::new();
        for h in ["0123456789abcdef", "0123456789abcdef", "fedcba9876543210"] {
            text.push_str(&compute_line(h));
            text.push('\n');
        }
        text.push_str("render 0123456789abcdef\n");
        text.push_str("compute 0123\n");
        std::fs::write(&file, text).unwrap();
        assert_eq!(records(&file), ["0123456789abcdef", "fedcba9876543210"]);
        assert!(records(&dir.join("none.txt")).is_empty());
        let _ = record_compute;
        let _ = std::fs::remove_dir_all(&dir);
    }
}
