//! `VICTORY_CONCURRENT_COMPUTE` on Metal: a compute pass's dispatches run side by side
//! (`MTLDispatchTypeConcurrent`), ordered by the title's barriers (`list::marks`) and by the host's
//! own needs (the indirect gate). Each test turns the switch on for its own backend.

use super::super::list::{NativeList, marks};
use super::{N, Pool, fixture_affine, host, run};

/// The backend's `[concurrent passes, barriers between dispatches]` since `before`.
fn counted(h: &super::Host, before: [u64; 2]) -> [u64; 2] {
    let now = h.backend.concurrent_counts();
    [now[0] - before[0], now[1] - before[1]]
}

/// A chain of dependent dispatches, each reading what the one before wrote, with a UAV barrier
/// between each two: every step sees the step before (a missing barrier lets a step read a
/// half-written buffer, and the sums come out short). A barrier recorded before a dispatch the host
/// drops still orders the dispatch after it.
#[test]
fn dispatches_with_a_uav_barrier_between_them_read_what_the_one_before_wrote() {
    let Some(h) = host() else { return };
    h.backend.set_concurrent_compute(true);
    let pool = Pool::new(&h, 4);
    let (src, ping, pong) = (0, 16384, 32768);
    pool.write(src, &(0..N as u32).collect::<Vec<_>>());
    pool.write(ping, &[0xEEEE_EEEEu32; N]);
    pool.write(pong, &[0xEEEE_EEEEu32; N]);
    let pso = h.compute_pipeline(&fixture_affine(), [64, 1, 1]).unwrap();

    // src -> ping (* 5 + 7), then 16 steps of + 1 between ping and pong.
    const STEPS: usize = 16;
    let mut l = NativeList::default();
    l.set_compute_pipeline(&pso);
    l.set_compute_root_constants(0, &[5, 7]);
    l.set_compute_root_view(1, pool.va(src));
    l.set_compute_root_view(2, pool.va(ping));
    l.dispatch((N / 64) as u32, 1, 1).unwrap();
    for step in 0..STEPS {
        let (from, to) = if step % 2 == 0 {
            (ping, pong)
        } else {
            (pong, ping)
        };
        l.mark(marks::UAV);
        l.set_compute_root_constants(0, &[1, 1]);
        l.set_compute_root_view(1, pool.va(from));
        l.set_compute_root_view(2, pool.va(to));
        l.dispatch((N / 64) as u32, 1, 1).unwrap();
    }
    let before = h.backend.concurrent_counts();
    run(&h, &[&l]);
    assert_eq!(
        counted(&h, before),
        [1, STEPS as u64],
        "one concurrent pass, one barrier per mark"
    );
    let out: Vec<u32> = pool.read(ping, N);
    assert!(
        out.iter()
            .enumerate()
            .all(|(i, v)| *v == i as u32 * 5 + 7 + STEPS as u32),
        "{:?}",
        &out[..8]
    );

    // Producer, barrier, a dispatch the host drops (its source is no title memory it knows),
    // consumer: the barrier still parts the producer from the consumer.
    pool.write(ping, &[0xEEEE_EEEEu32; N]);
    pool.write(pong, &[0xEEEE_EEEEu32; N]);
    let mut l = NativeList::default();
    l.set_compute_pipeline(&pso);
    l.set_compute_root_constants(0, &[5, 7]);
    l.set_compute_root_view(1, pool.va(src));
    l.set_compute_root_view(2, pool.va(ping));
    l.dispatch((N / 64) as u32, 1, 1).unwrap();
    l.mark(marks::UAV);
    l.set_compute_root_view(1, 0xDEAD_0000);
    l.set_compute_root_view(2, pool.va(pong));
    l.dispatch((N / 64) as u32, 1, 1).unwrap();
    l.set_compute_root_constants(0, &[3, 1]);
    l.set_compute_root_view(1, pool.va(ping));
    l.dispatch((N / 64) as u32, 1, 1).unwrap();
    let (unmapped, before) = (h.unmapped(), h.backend.concurrent_counts());
    run(&h, &[&l]);
    assert_eq!(h.unmapped(), unmapped + 1);
    assert_eq!(
        counted(&h, before),
        [1, 1],
        "the dropped dispatch's barrier went to the consumer"
    );
    let out: Vec<u32> = pool.read(pong, N);
    assert!(
        out.iter()
            .enumerate()
            .all(|(i, v)| *v == (i as u32 * 5 + 7) * 3 + 1),
        "{:?}",
        &out[..8]
    );
}

/// Dispatches that share nothing, with no barrier between them, run side by side in one pass, and
/// each writes what it should. A second list in the same submission starts with a barrier.
#[test]
fn independent_dispatches_without_a_barrier_run_side_by_side_and_all_land() {
    let Some(h) = host() else { return };
    h.backend.set_concurrent_compute(true);
    let pool = Pool::new(&h, 4);
    let src = 0;
    pool.write(src, &(0..N as u32).collect::<Vec<_>>());
    // Four outputs of N/4 words each, in two pages.
    let outs = [16384, 16384 + N, 32768, 32768 + N];
    for o in outs {
        pool.write(o, &[0xEEEE_EEEEu32; N / 4]);
    }
    let pso = h.compute_pipeline(&fixture_affine(), [64, 1, 1]).unwrap();
    let mut l = NativeList::default();
    l.set_compute_pipeline(&pso);
    for (k, o) in outs.iter().enumerate() {
        l.set_compute_root_constants(0, &[k as u32 + 2, k as u32]);
        l.set_compute_root_view(1, pool.va(src + k * N));
        l.set_compute_root_view(2, pool.va(*o));
        l.dispatch((N / 4 / 64) as u32, 1, 1).unwrap();
    }
    let before = h.backend.concurrent_counts();
    run(&h, &[&l]);
    assert_eq!(
        counted(&h, before),
        [1, 0],
        "one concurrent pass and no barrier"
    );
    for (k, o) in outs.iter().enumerate() {
        let out: Vec<u32> = pool.read(*o, N / 4);
        let base = (k * N / 4) as u32;
        assert!(
            out.iter()
                .enumerate()
                .all(|(i, v)| *v == (base + i as u32) * (k as u32 + 2) + k as u32),
            "output {k}: {:?}",
            &out[..4]
        );
    }

    // The same dispatches as two lists of one submission: one pass, one barrier at the second
    // list's start (a guess: the console may finish a list's work before the next list's).
    let (mut a, mut b) = (NativeList::default(), NativeList::default());
    for (k, o) in outs.iter().enumerate() {
        let l = if k < 2 { &mut a } else { &mut b };
        l.set_compute_pipeline(&pso);
        l.set_compute_root_constants(0, &[1, 0]);
        l.set_compute_root_view(1, pool.va(src + k * N));
        l.set_compute_root_view(2, pool.va(*o));
        l.dispatch((N / 4 / 64) as u32, 1, 1).unwrap();
    }
    let before = h.backend.concurrent_counts();
    run(&h, &[&a, &b]);
    assert_eq!(counted(&h, before), [1, 1]);
    for (k, o) in outs.iter().enumerate() {
        let out: Vec<u32> = pool.read(*o, N / 4);
        assert!(
            out.iter()
                .enumerate()
                .all(|(i, v)| *v == (k * N / 4 + i) as u32),
            "list output {k}"
        );
    }

    // Under the stricter rule (`VICTORY_CONCURRENT_COMPUTE=pipeline`) a pipeline change is a barrier
    // too; the same pipeline again is not.
    h.set_pipeline_marks(true);
    let before = h.backend.concurrent_counts();
    run(&h, &[&l]);
    assert_eq!(counted(&h, before), [1, 0], "one pipeline: no barrier");
    h.set_pipeline_marks(false);
}

/// The host's own ordering inside a concurrent pass: the indirect gate reads a record a dispatch
/// before it wrote (after the title's barrier) and its indirect dispatch reads what the gate wrote;
/// counted records with no barrier between them are each gated before they run.
#[test]
fn a_gate_and_its_indirect_dispatch_stay_ordered_in_a_concurrent_pass() {
    let Some(h) = host() else { return };
    h.backend.set_concurrent_compute(true);
    let pool = Pool::new(&h, 4);
    let (src, dst, staged, record) = (0, 16384, 32768, 33024);
    pool.write(src, &(0..N as u32).collect::<Vec<_>>());
    pool.write(dst, &[0u32; N]);
    // 64 words, the first three the record: N/128 groups.
    let mut words = [0u32; 64];
    words[..3].copy_from_slice(&[(N / 128) as u32, 1, 1]);
    pool.write(staged, &words);
    pool.write(record, &[0u32; 64]);
    let pso = h.compute_pipeline(&fixture_affine(), [64, 1, 1]).unwrap();

    // A compute dispatch writes the record (staged * 1 + 0), the title's barrier, the indirect
    // dispatch reads it through the gate.
    let mut l = NativeList::default();
    l.set_compute_pipeline(&pso);
    l.set_compute_root_constants(0, &[1, 0]);
    l.set_compute_root_view(1, pool.va(staged));
    l.set_compute_root_view(2, pool.va(record));
    l.dispatch(1, 1, 1).unwrap();
    l.mark(marks::TRANSITION);
    l.set_compute_root_constants(0, &[5, 7]);
    l.set_compute_root_view(1, pool.va(src));
    l.set_compute_root_view(2, pool.va(dst));
    l.dispatch_indirect(pool.va(record)).unwrap();
    let before = h.backend.concurrent_counts();
    run(&h, &[&l]);
    assert_eq!(counted(&h, before), [1, 1]);
    let out: Vec<u32> = pool.read(dst, N);
    assert!(
        out[..N / 2]
            .iter()
            .enumerate()
            .all(|(i, v)| *v == i as u32 * 5 + 7),
        "{:?}",
        &out[..8]
    );
    assert!(
        out[N / 2..].iter().all(|v| *v == 0),
        "only the record's groups ran"
    );

    // Three counted records and no title barrier: the count (2) lets the first two run.
    let (records, count) = (33536, 33600);
    pool.write(dst, &[0u32; N]);
    pool.write(records, &[2u32, 1, 1, 4, 1, 1, 8, 1, 1]);
    pool.write(count, &[2u32]);
    let mut l = NativeList::default();
    l.set_compute_pipeline(&pso);
    l.set_compute_root_constants(0, &[5, 7]);
    l.set_compute_root_view(1, pool.va(src));
    l.set_compute_root_view(2, pool.va(dst));
    for i in 0..3 {
        l.dispatch_indirect_counted(pool.va(records + 12 * i as usize), pool.va(count), i)
            .unwrap();
    }
    let before = h.backend.concurrent_counts();
    run(&h, &[&l]);
    assert_eq!(counted(&h, before), [1, 0], "only the gates' own barriers");
    let out: Vec<u32> = pool.read(dst, N);
    let want: Vec<u32> = (0..N as u32)
        .map(|i| if i < 256 { i * 5 + 7 } else { 0 })
        .collect();
    assert_eq!(out, want);
}
