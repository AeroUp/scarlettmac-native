//! One title compute container timed on this GPU, offline: the measurement behind the hot-shader
//! note, not a behaviour test. `VICTORY_HOT_CONTAINER=<file>` names the container (a run's kept
//! one); the test prints what the translation made and how long a dispatch costs, and is skipped
//! without the variable or without Apple's converter.

use crate::native::list::NativeList;
use crate::native::memory::PoolTable;
use crate::native::title::{Pipe, Title};
use std::sync::Arc;
use std::time::{Duration, Instant};
use victory_metal::metal::Metal;
use victory_shader::emit::{HostShader, Options, translate_with};

fn container() -> Option<(String, Vec<u8>)> {
    let path = std::env::var("VICTORY_HOT_CONTAINER").ok()?;
    let bytes = std::fs::read(&path).ok()?;
    Some((path, bytes))
}

/// What the translation made of it: the flags that decide the emitted program's shape.
fn describe(label: &str, s: &HostShader) {
    println!("{label}: {:?} dxil={} B", s.stage, s.dxil.len());
    println!(
        "  memory={} memory_writes={} view_addresses={} heap={} heap_writes={} view_marks={} traces={}",
        s.memory, s.memory_writes, s.view_addresses, s.heap, s.heap_writes, s.view_marks, s.traces
    );
    println!(
        "  user_data={} dwords, root_cbvs={:?} root_srvs={:?} root_uavs={:?}, tables={:?}",
        s.user_data_dwords(),
        s.root_cbvs,
        s.root_srvs,
        s.root_uavs,
        s.table_entries
    );
    if let Ok(dir) = std::env::var("VICTORY_HOT_DUMP") {
        let name = label
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .collect::<String>();
        let _ = std::fs::write(format!("{dir}/hot-{name}.dxil"), &s.dxil);
        // The host's own converter output, to read the code the GPU runs.
        if let Ok(msc) = victory_metal::msc::Msc::try_open_default()
            && let Ok((_stage, lib)) = msc.convert(&s.dxil, None)
        {
            let _ = std::fs::write(format!("{dir}/hot-{name}.metallib"), &lib);
        }
    }
}

/// `k` dispatches of `groups` in one command buffer: the time from submit to the GPU's fence,
/// which the first dispatch's own cost dominates when `k` is one, and the per-dispatch cost when
/// `k` is large.
fn time(k: usize, groups: (u32, u32, u32), words: &[u32], pso: &Pipe<Metal>, t: &Title<Metal>) -> Duration {
    let mut l = NativeList::<Metal>::default();
    if let Pipe::Compute(pso) = pso {
        l.set_compute_pipeline(pso);
    }
    l.set_compute_root_constants(2, words);
    for _ in 0..k {
        l.dispatch(groups.0, groups.1, groups.2).unwrap();
    }
    let started = Instant::now();
    super::run(&t.host, &[&l]);
    started.elapsed()
}

#[test]
fn a_hot_containers_dispatch_costs_this_much() {
    let Some((path, bytes)) = container() else {
        eprintln!("skipped: VICTORY_HOT_CONTAINER unset");
        return;
    };
    println!("container {path} ({} B)", bytes.len());
    // The native host's options; the page-table form is measured too, to see whether the toggle
    // changes anything for this program at all.
    for (label, o) in [
        ("views", Options { wave32_host: true, zero_copy_memory: true, ..Options::default() }),
        ("table", Options { wave32_host: true, zero_copy_memory: false, ..Options::default() }),
    ] {
        let shader = match translate_with(&bytes, o) {
            Ok(s) => s,
            Err(e) => {
                println!("{label}: refused: {e}");
                continue;
            }
        };
        describe(label, &shader);
        let mut t = Title::new(Metal::new().unwrap(), Arc::new(PoolTable::default()));
        let name = format!("hot {label}");
        let pso = match t.compute_pipe(&shader, &name) {
            Pipe::Compute(pso) => Pipe::Compute(pso),
            _ => {
                println!("{label}: no compute pipeline (refusals {})", t.shaders.refusals());
                continue;
            }
        };
        let n = shader.user_data_dwords() as usize;
        // The constants as data: zeros (an empty dispatch), small counts, and every bit set (walks
        // whatever the program walks for as long as its loop limit allows).
        let patterns: [(&str, Vec<u32>); 3] = [
            ("zeros", vec![0; n]),
            ("counts", (0..n as u32).map(|i| i + 1).collect()),
            ("spread", (0..n as u32).map(|i| 0x1000 * (i + 1) + 7).collect()),
        ];
        for (what, words) in patterns {
            for (k, groups) in [(1usize, (35, 1, 1)), (51, (1, 1, 1)), (51, (35, 1, 1))] {
                let took = time(k, groups, &words, &pso, &t);
                println!(
                    "  {label} {what}: {}x of {}x{}x{} in {:.3} ms ({:.2} us each)",
                    k,
                    groups.0,
                    groups.1,
                    groups.2,
                    took.as_secs_f64() * 1e3,
                    took.as_secs_f64() * 1e6 / k as f64
                );
            }
        }
    }
}

/// The same container translated both ways, the two forms of the back edge of the waterfall loops
/// it keeps: with `resource::Tracer::waterfall` taking the title's `s_andn2_wrexec` + `s_cbranch_scc1`
/// retry (the proof as it stands), and with that form refused (`VICTORY_NO_WREXEC_LOOP=1`, the loops
/// left whole as before). Prints what each translation made, the DXIL of each (VICTORY_HOT_DUMP),
/// and what the dispatch costs either way on this GPU.
///
/// Ignored: it reads a container a run kept and is no behaviour test. Run it with
/// `VICTORY_HOT_CONTAINER=<file> cargo test -p victory-gpu --release --lib hot_tests -- --ignored
/// --test-threads=1`; one thread, because the switch is the process's environment.
#[test]
#[ignore = "measures one kept container, translated two ways"]
fn a_hot_containers_loops_come_out_both_ways() {
    let Some((path, bytes)) = container() else {
        eprintln!("skipped: VICTORY_HOT_CONTAINER unset");
        return;
    };
    println!("container {path} ({} B)", bytes.len());
    let options = || Options {
        wave32_host: true,
        zero_copy_memory: true,
        ..Options::default()
    };
    let proven = translate_with(&bytes, options());
    // SAFETY: this test is run on its own (`--test-threads=1`), and the switch only removes an
    // acceptance from the waterfall proof, so no other translation in this process reads it.
    let kept = unsafe {
        std::env::set_var("VICTORY_NO_WREXEC_LOOP", "1");
        let kept = translate_with(&bytes, options());
        std::env::remove_var("VICTORY_NO_WREXEC_LOOP");
        kept
    };
    let (proven, kept) = match (proven, kept) {
        (Ok(p), Ok(k)) => (p, k),
        (a, b) => {
            println!("refused: wrexec proof {:?}, without it {:?}", a.err(), b.err());
            return;
        }
    };
    describe("wrexec", &proven);
    describe("kept", &kept);
    println!(
        "  dxil with the proof {} B, without {} B, {} bytes differ",
        proven.dxil.len(),
        kept.dxil.len(),
        proven
            .dxil
            .iter()
            .zip(&kept.dxil)
            .filter(|(a, b)| a != b)
            .count()
    );
    let mut t = Title::new(Metal::new().unwrap(), Arc::new(PoolTable::default()));
    for (label, shader) in [("wrexec", &proven), ("kept", &kept)] {
        let pso = match t.compute_pipe(shader, label) {
            Pipe::Compute(pso) => Pipe::Compute(pso),
            _ => {
                println!("{label}: no compute pipeline (refusals {})", t.shaders.refusals());
                continue;
            }
        };
        let n = shader.user_data_dwords() as usize;
        for (what, words) in [
            ("zeros", vec![0; n]),
            ("counts", (0..n as u32).map(|i| i + 1).collect()),
            ("spread", (0..n as u32).map(|i| 0x1000 * (i + 1) + 7).collect()),
        ] {
            for (k, groups) in [(1usize, (35, 1, 1)), (51, (35, 1, 1))] {
                let took = time(k, groups, &words, &pso, &t);
                println!(
                    "  {label} {what}: {k}x of {}x{}x{} in {:.3} ms ({:.2} us each)",
                    groups.0,
                    groups.1,
                    groups.2,
                    took.as_secs_f64() * 1e3,
                    took.as_secs_f64() * 1e6 / k as f64
                );
            }
        }
    }
}
