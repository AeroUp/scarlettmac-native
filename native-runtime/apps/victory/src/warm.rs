//! The native host's warm-up (`victory translate --cache` on a Mac): the
//! containers earlier runs kept (`victory_gpu::native::shaders::keep`) are
//! translated into the cache a run reads (`<cache>/native-shaders`), by the
//! run's own code, with no title running. It is for the first run after the
//! translator changed, whose cache is empty.
//!
//! It goes from what runs saw, not from the game's files: the title hands the
//! native host pieces and the container is put together there, so a container
//! found in a file has another cache key. Only the plain translation is made
//! (`native::shaders::translate`, what a run's prewarm asks for): the
//! translations a run asks for by how a shader is drawn (rectangle lists,
//! extra parameters, thread counts) and the Metal libraries and pipelines are
//! still the run's.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use victory_gpu::native::shaders;

pub fn native(jobs: Option<usize>, pipelines: bool) -> anyhow::Result<()> {
    let dir = victory_core::Config::load()?.cache_subdir("native-shaders")?;
    let Some(cache) = victory_gpu::shader_cache::use_native_cache(dir.clone()) else {
        anyhow::bail!("no native shader cache in {}", dir.display());
    };
    let files = shaders::kept();
    anyhow::ensure!(
        !files.is_empty(),
        "no containers kept in {} yet: run the title once, then warm up after the translator changes",
        dir.join("containers").display()
    );
    let threads =
        jobs.unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get()));
    let started = Instant::now();
    let ([cached, translated, refused, damaged], reasons) = translate(&files, threads, true);
    println!("cache        {}", cache.display());
    println!(
        "containers   {} in {:.1} s: {cached} already cached, {translated} translated, {refused} refused, {damaged} damaged",
        files.len(),
        started.elapsed().as_secs_f64()
    );
    // What the refusals are, most costly first: a shader dropped is work the run loses, so
    // the translator's work is ordered by these counts.
    let mut reasons: Vec<_> = reasons.into_iter().collect();
    reasons.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
    for (reason, n) in &reasons {
        println!("  {n:>7}  {reason}");
    }
    if pipelines {
        warm_pipelines(&dir)?;
    }
    Ok(())
}

/// `--pipelines`: compiles the compute pipelines earlier runs made into Metal's pipeline archive,
/// before a run, where a compile takes 20 to 52 s and a pipeline can stay put off for a whole run.
/// The archive's key is the pipeline's content and its file is per GPU, beside the per-build
/// translation folders, so an unchanged pipeline is a hit on the next run.
fn warm_pipelines(dir: &std::path::Path) -> anyhow::Result<()> {
    let Some(file) = victory_gpu::native::pipelines::record_file() else {
        anyhow::bail!("no pipeline record: is the shader cache on?");
    };
    let hashes = victory_gpu::native::pipelines::records(&file);
    let renders = victory_gpu::native::pipelines::renders(&file);
    anyhow::ensure!(
        !hashes.is_empty() || !renders.is_empty(),
        "no pipelines recorded in {} yet: run the title once",
        file.display()
    );
    let (computes, graphics) = (hashes.len(), renders.len());
    let containers = dir.join("containers");
    let started = Instant::now();
    let (made, lost, reasons) =
        victory_gpu::native::pipelines::warm_pipelines(&containers, hashes, renders)
            .map_err(anyhow::Error::msg)?;
    println!(
        "pipelines    {} in {:.1} s: {made} compiled, {lost} not ({computes} compute, {graphics} render/mesh)",
        computes + graphics,
        started.elapsed().as_secs_f64()
    );
    let [.., archived, added] = victory_gpu::shader_cache::summary();
    println!("archive      {archived} pipelines from the archive, {added} added to it");
    for r in reasons.iter().take(16) {
        println!("  {r}");
    }
    Ok(())
}

/// The reason without the instruction's address, the way the sweep and the run's log group
/// them (`GFX10 code at 0x1a2b: x is not supported` is `x is not supported`): the address
/// differs per program, the reason is what a fix answers.
fn reason_bucket(reason: &str) -> String {
    match reason.split_once(": ") {
        Some((head, tail)) if head.starts_with("GFX10 code at 0x") => tail.to_owned(),
        _ => reason.to_owned(),
    }
}

/// Translates the kept containers in `files` on `threads` workers. Returns
/// how many the cache held already, were translated now, were refused now, and
/// did not read back, and the refusals by reason.
fn translate(
    files: &[PathBuf],
    threads: usize,
    progress: bool,
) -> ([usize; 4], BTreeMap<String, usize>) {
    let counts = [const { AtomicUsize::new(0) }; 4];
    let reasons: Mutex<BTreeMap<String, usize>> = Mutex::new(BTreeMap::new());
    let next = AtomicUsize::new(0);
    let started = Instant::now();
    let tally = |reason: String| {
        *reasons
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entry(reason_bucket(&reason))
            .or_default() += 1;
    };
    std::thread::scope(|s| {
        let workers: Vec<_> = (0..threads.clamp(1, files.len().max(1)))
            .map(|_| {
                s.spawn(|| {
                    while let Some(file) = files.get(next.fetch_add(1, Ordering::Relaxed)) {
                        let k = match shaders::read_kept(file) {
                            None => 3,
                            Some(container) if shaders::cached(&container) => 0,
                            Some(container) => match shaders::translate(&container) {
                                Ok(_) => 1,
                                Err(reason) => {
                                    tally(reason);
                                    2
                                }
                            },
                        };
                        counts[k].fetch_add(1, Ordering::Relaxed);
                    }
                })
            })
            .collect();
        // A line every 10 s: a cold cache takes minutes.
        let mut shown = Instant::now();
        while progress && !workers.iter().all(|w| w.is_finished()) {
            std::thread::sleep(Duration::from_millis(100));
            if shown.elapsed() >= Duration::from_secs(10) {
                shown = Instant::now();
                let done: usize = counts.iter().map(|c| c.load(Ordering::Relaxed)).sum();
                eprintln!("{done} of {} containers, {:.0} s", files.len(), started.elapsed().as_secs_f64());
            }
        }
    });
    (counts.map(AtomicUsize::into_inner), reasons.into_inner().unwrap_or_else(|e| e.into_inner()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A container a run kept is, after the warm-up, where the run looks for
    /// its translation; a second warm-up finds it there, and a damaged file
    /// is counted, not translated.
    #[test]
    fn the_warm_up_translates_what_a_run_kept() {
        let dir = std::env::temp_dir().join(format!("victory-warm-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        victory_gpu::shader_cache::use_native_cache(dir.clone()).expect("a cache folder");

        // A synthetic pixel program: v_mov_b32 v0, 1; an export; s_endpgm.
        let code: Vec<u8> = [0x7E00_0281u32, 0xF800_180F, 0x0000_0000, 0xBF81_0000]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        let container =
            victory_shader::emit::graphics::container(victory_shader::HwStage::Ps, &code, &[0; 0x10])
                .unwrap();
        assert!(shaders::kept().is_empty());
        shaders::keep(&container);
        std::fs::write(dir.join("containers").join("00000000000000aa"), b"cut short").unwrap();
        let files = shaders::kept();
        assert_eq!(files.len(), 2);

        assert!(!shaders::cached(&container));
        let ([cached, translated, refused, damaged], reasons) = translate(&files, 2, false);
        assert_eq!((cached, translated + refused, damaged), (0, 1, 1));
        // The unreadable file is no translation, so no reason; nothing refused.
        assert!(reasons.is_empty(), "{reasons:?}");
        assert!(shaders::cached(&container), "where a run's `translate` looks");
        assert_eq!(translate(&files, 2, false).0, [1, 0, 0, 1]);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
