//! The host's own allocation throughput: `Vec`/`Box` churn, which the submission code does a lot
//! of per frame.
//!
//! Run with
//! `cargo run --release --target x86_64-apple-darwin -p victory-hle --example alloc_bench`
//! (x86-64 under Rosetta, like the game).

use std::hint::black_box;
use std::time::Instant;

/// The allocator `apps/victory` installs on macOS, so these are the host's own numbers.
#[global_allocator]
static ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

const OPS: usize = 500_000;

/// A game-like size mix: mostly small blocks, a few large ones (16 B to 64 KiB).
fn size_of(r: u64) -> usize {
    match r % 10 {
        0..=6 => 16 << (r / 10 % 5),  // 16 B to 256 B
        7..=8 => 256 << (r / 10 % 4), // 256 B to 2 KiB
        _ => 4096 << (r / 10 % 5),    // 4 KiB to 64 KiB
    }
}

fn rng(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

/// One thread's churn: a `Vec` built, filled and dropped, a list grown by pushing, a short-lived
/// small box, and a few buffers kept live across iterations.
fn churn(thread: u64) -> f64 {
    let mut state = 0x2545_f491_4f6c_dd1d ^ (thread + 1);
    let src: Vec<u8> = (0..65536).map(|i| i as u8).collect();
    let mut live: Vec<Vec<u8>> = Vec::with_capacity(16);
    let start = Instant::now();
    for _ in 0..OPS {
        let r = rng(&mut state);
        let n = size_of(r >> 8);
        match r % 10 {
            0..=3 => {
                let mut v = Vec::with_capacity(n);
                v.extend_from_slice(&src[..n]);
                black_box(&v);
            }
            4..=6 => {
                let mut v: Vec<u8> = Vec::new();
                for b in src[..n.min(4096)].iter() {
                    v.push(*b);
                }
                black_box(&v);
            }
            7..=8 => {
                let b = Box::new([0u32; 16]);
                black_box(&b);
            }
            _ => {
                if live.len() == 16 {
                    black_box(live.remove(0));
                }
                let mut v = Vec::with_capacity(n);
                v.extend_from_slice(&src[..n]);
                live.push(v);
            }
        }
    }
    let ns = start.elapsed().as_nanos() as f64 / OPS as f64;
    while let Some(v) = live.pop() {
        black_box(&v);
    }
    ns
}

fn main() {
    for threads in [1usize, 8] {
        let start = Instant::now();
        let per: Vec<f64> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..threads as u64)
                .map(|t| s.spawn(move || churn(t)))
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let wall = start.elapsed().as_nanos() as f64 / (OPS * threads) as f64;
        let mean = per.iter().sum::<f64>() / per.len() as f64;
        println!(
            "host heap: {threads} thread(s): {wall:.1} ns/op wall, {mean:.1} ns/op per thread"
        );
    }
}
