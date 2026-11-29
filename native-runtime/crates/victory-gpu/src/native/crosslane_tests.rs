//! Cross-lane operations in divergent code, in groups of several 64-lane console waves, on the
//! GPU: GFX10 programs of our own (encoded here, with the opcodes of `victory_shader`'s
//! `gfx10/opcodes.rs`) that read other lanes, ballot a compare, count EXEC, or branch on a wave
//! vote inside a branch some lanes skip, run on Metal and checked lane by lane against what the
//! console computes. Each console wave is two 32-lane host waves; the fast path refuses such an
//! operation there (`DIVERGENT_EXCHANGE`: the halves would not meet at its group barrier), and
//! lockstep runs each console wave on its own, the halves syncing in pairs (`lockstep.rs`,
//! `Lower::pair_barrier` in `victory_shader`).
//!
//! [`model`] runs each console wave of a group as the console does (one PC, EXEC); [`random`]
//! programs mix branches that skip on EXEC, else arms, loops whose lanes leave at different
//! iterations, votes as branches, ballots and EXEC counts read as data, lane reads, stores and
//! atomics, with conditions on the thread's id in the group or on data, so the console waves of
//! a group take different ways. Skipped without the Metal Shader Converter.

use super::addr_tests::{CANARY, Fixture, VA_A, dispatch, halves, title, try_translate_wave};
use crate::native::shaders;
use crate::native::title::Title;
use std::collections::BTreeMap;
use victory_metal::metal::Metal;

/// Pool offset of `dst` (`s[2:3]`), at `VA_A + 0x4_0000`.
const DST: usize = 0x6_0000;
/// Byte offsets from `dst`: the final VGPRs (`4 * threads` bytes each), each store site's
/// (`4 * threads` bytes each), the atomic's dword.
const FINAL: u32 = 0;
const SITES: u32 = 0x2000;
const ATOMIC: u32 = 0x7F00;
const WORDS: usize = 0x8000 / 4;
/// Store sites a program may have (each `4 * threads` bytes from `SITES`, below `ATOMIC`).
const MAX_SITES: u32 = 20;

const EXEC: u32 = 126;
const VCC: u32 = 106;
/// `v7`: the thread's byte offset; `v8`: a store's address; `v9`: the atomic's.
const V_LANE4: u32 = 7;
const V_ADDR: u32 = 8;
const V_ATOMIC: u32 = 9;
/// Data VGPRs `v1` to `v6`.
const DATA: u32 = 6;

#[derive(Clone, Copy, Debug)]
enum Src {
    V(u32),
    /// An inline constant, 0 to 64.
    K(u32),
    /// A literal.
    L(u32),
}

#[derive(Clone, Copy, Debug)]
enum BinOp {
    Add,
    Xor,
    MaxU,
    MinU,
    /// `v_cndmask_b32`: src1 where VCC holds, else src0.
    Cndmask,
}

#[derive(Clone, Copy, Debug)]
enum CmpOp {
    Lt,
    Eq,
    Gt,
}

/// A compare `src0 op v[src1]`, into VCC.
type Cmp = (CmpOp, Src, u32);

#[derive(Clone, Debug)]
enum Node {
    /// `dst = op(src0, v[src1])`.
    Valu(BinOp, u32, Src, u32),
    /// A compare (off lanes get 0), then `v_cndmask_b32 dst, a, v[b], vcc`.
    Select(Cmp, u32, Src, u32),
    /// A compare, `s_and_saveexec`, the arm, and for an else `s_andn2 exec, saved, exec` and its
    /// arm, then `s_or exec, exec, saved`; `skip`s are `s_cbranch_execz` over an arm.
    If { cmp: Cmp, skip: bool, then: Vec<Node>, els: Option<(bool, Vec<Node>)> },
    /// Loop `k` (0 or 1: its counter is `v[10 + k]`, its limit `v[12 + k]`), which each lane
    /// leaves after `1 + (thread + add) % 4` iterations (`s_andn2 exec, exec, vcc;
    /// s_cbranch_execnz`).
    Loop { k: u32, add: u32, body: Vec<Node> },
    /// A wave vote as a branch: a compare, then `s_cbranch_vccz` over the body, which runs with
    /// EXEC as it was where any lane on holds the compare.
    Vote { cmp: Cmp, body: Vec<Node> },
    /// A compare's ballot as data: `v_mov_b32 v[lo], vcc_lo; v_mov_b32 v[hi], vcc_hi`.
    Ballot { cmp: Cmp, lo: u32, hi: u32 },
    /// `s_bcnt1_i32_b64 s22, exec; v_mov_b32 v[dst], s22`.
    Count { dst: u32 },
    /// `global_store_dword` of a VGPR at a site of its own.
    Store(u32, u32),
    /// `global_atomic_add` of a VGPR to the one dword.
    Atomic(u32),
    /// `v_readlane_b32 s20, v[src], lane; v_mov_b32 v[dst], s20`.
    ReadLane { src: u32, lane: u32, dst: u32 },
    /// `v_readfirstlane_b32 s21, v[src]; v_mov_b32 v[dst], s21`.
    ReadFirst { src: u32, dst: u32 },
}

// ---- encoding (GFX10, wave64) ----

struct Asm {
    w: Vec<u32>,
    /// Bytes from one store site to the next: 4 per thread.
    site: u32,
}

fn src9(s: Src) -> u32 {
    match s {
        Src::V(v) => 256 + v,
        Src::K(k) => 128 + k,
        Src::L(_) => 255,
    }
}

impl Asm {
    fn literal(&mut self, s: Src) {
        if let Src::L(x) = s {
            self.w.push(x);
        }
    }
    fn vop2(&mut self, op: u32, dst: u32, src0: Src, src1: u32) {
        self.w.push(op << 25 | dst << 17 | src1 << 9 | src9(src0));
        self.literal(src0);
    }
    fn vop1(&mut self, op: u32, dst: u32, src0: u32) {
        self.w.push(0x7E00_0000 | dst << 17 | op << 9 | src0);
    }
    fn vopc(&mut self, (op, src0, src1): Cmp) {
        // v_cmp_{lt,eq,gt}_u32.
        let op = match op {
            CmpOp::Lt => 0xC1,
            CmpOp::Eq => 0xC2,
            CmpOp::Gt => 0xC4,
        };
        self.w.push(0x7C00_0000 | op << 17 | src1 << 9 | src9(src0));
        self.literal(src0);
    }
    fn sop1(&mut self, op: u32, dst: u32, src: u32) {
        self.w.push(0xBE80_0000 | dst << 16 | op << 8 | src);
    }
    fn sop2(&mut self, op: u32, dst: u32, a: u32, b: u32) {
        self.w.push(0x8000_0000 | op << 23 | dst << 16 | b << 8 | a);
    }
    /// A branch placeholder; [`Asm::land`] sets its distance.
    fn branch(&mut self, op: u32) -> usize {
        self.w.push(0xBF80_0000 | op << 16);
        self.w.len() - 1
    }
    fn land(&mut self, at: usize) {
        let d = (self.w.len() - at - 1) as u32;
        self.w[at] |= d & 0xFFFF;
    }
    fn global(&mut self, op: u32, vaddr: u32, vdata: u32) {
        self.w.extend([0xDC00_8000 | op << 18, vaddr | vdata << 8 | 2 << 16]);
    }
    fn store_at(&mut self, offset: u32, v: u32) {
        self.vop2(0x25, V_ADDR, Src::L(offset), V_LANE4); // v_add_nc_u32 v8, offset, v7
        self.global(0x1C, V_ADDR, v); // global_store_dword v8, v, s[2:3]
    }

    fn nodes(&mut self, nodes: &[Node], depth: u32) {
        for n in nodes {
            self.node(n, depth);
        }
    }

    fn node(&mut self, n: &Node, depth: u32) {
        const AND_SAVEEXEC: u32 = 0x24;
        const MOV: u32 = 0x04;
        const OR: u32 = 0x11;
        const ANDN2: u32 = 0x15;
        let saved = 30 + 2 * depth;
        match n {
            &Node::Valu(op, dst, src0, src1) => {
                let op = match op {
                    BinOp::Cndmask => 0x01,
                    BinOp::MinU => 0x13,
                    BinOp::MaxU => 0x14,
                    BinOp::Xor => 0x1D,
                    BinOp::Add => 0x25,
                };
                self.vop2(op, dst, src0, src1);
            }
            &Node::Select(cmp, dst, a, b) => {
                self.vopc(cmp);
                self.vop2(0x01, dst, a, b); // v_cndmask_b32
            }
            Node::If { cmp, skip, then, els } => {
                self.vopc(*cmp);
                self.sop1(AND_SAVEEXEC, saved, VCC);
                let over = skip.then(|| self.branch(8)); // s_cbranch_execz
                self.nodes(then, depth + 1);
                if let Some(at) = over {
                    self.land(at);
                }
                if let Some((skip, els)) = els {
                    self.sop2(ANDN2, EXEC, saved, EXEC);
                    let over = skip.then(|| self.branch(8));
                    self.nodes(els, depth + 1);
                    if let Some(at) = over {
                        self.land(at);
                    }
                }
                self.sop2(OR, EXEC, EXEC, saved);
            }
            Node::Loop { k, add, body } => {
                let (count, limit) = (10 + k, 12 + k);
                self.vop2(0x25, limit, Src::K(*add), 0); // v_add_nc_u32 limit, add, v0
                self.vop2(0x1B, limit, Src::K(3), limit); // v_and_b32 limit, 3, limit
                self.vop2(0x25, limit, Src::K(1), limit); // v_add_nc_u32 limit, 1, limit
                self.vop1(0x01, count, 128); // v_mov_b32 count, 0
                self.sop1(MOV, saved, EXEC);
                let head = self.w.len();
                self.nodes(body, depth + 1);
                self.vop2(0x25, count, Src::K(1), count);
                // vcc: limit <= count, leaving (v_cmp_le_u32).
                self.w.push(0x7C00_0000 | 0xC3 << 17 | count << 9 | (256 + limit));
                self.sop2(ANDN2, EXEC, EXEC, VCC);
                let back = self.branch(9); // s_cbranch_execnz
                self.w[back] |= (head as i32 - back as i32 - 1) as u32 & 0xFFFF;
                self.sop2(OR, EXEC, EXEC, saved);
            }
            Node::Vote { cmp, body } => {
                self.vopc(*cmp);
                let over = self.branch(6); // s_cbranch_vccz
                self.nodes(body, depth + 1);
                self.land(over);
            }
            &Node::Ballot { cmp, lo, hi } => {
                self.vopc(cmp);
                self.vop1(0x01, lo, VCC); // v_mov_b32 lo, vcc_lo
                self.vop1(0x01, hi, VCC + 1); // v_mov_b32 hi, vcc_hi
            }
            &Node::Count { dst } => {
                self.sop1(0x10, 22, EXEC); // s_bcnt1_i32_b64 s22, exec
                self.vop1(0x01, dst, 22);
            }
            &Node::Store(v, site) => self.store_at(SITES + site * self.site, v),
            &Node::Atomic(v) => self.global(0x32, V_ATOMIC, v),
            &Node::ReadLane { src, lane, dst } => {
                self.w.extend([0xD760_0014, (256 + src) | (128 + lane) << 9]);
                self.vop1(0x01, dst, 20);
            }
            &Node::ReadFirst { src, dst } => {
                self.vop1(0x02, 21, 256 + src);
                self.vop1(0x01, dst, 21);
            }
        }
    }
}

/// The data VGPRs' first values, by thread.
fn first(v: u32, thread: u32) -> u32 {
    (thread * 0x9E37).wrapping_add(v.wrapping_mul(0x1234_5679)) ^ (v << 20)
}

/// `nodes` as a whole program: data set up, the nodes, every data VGPR stored.
fn assemble(nodes: &[Node], threads: u32) -> Vec<u32> {
    let mut a = Asm { w: Vec::new(), site: 4 * threads };
    a.vop2(0x1A, V_LANE4, Src::K(2), 0); // v_lshlrev_b32 v7, 2, v0
    a.vop1(0x01, V_ATOMIC, 255); // v_mov_b32 v9, ATOMIC
    a.w.push(ATOMIC);
    // [`first`]: v15 = thread * 0x9E37, then each data VGPR.
    a.vop2(0x0B, 15, Src::L(0x9E37), 0); // v_mul_u32_u24 v15, 0x9E37, v0
    for v in 1..=DATA {
        a.vop2(0x25, v, Src::L(v.wrapping_mul(0x1234_5679)), 15); // v_add_nc_u32 v, k, v15
        a.vop2(0x1D, v, Src::L(v << 20), v); // v_xor_b32 v, v << 20, v
    }
    a.nodes(nodes, 0);
    for v in 1..=DATA {
        a.store_at(FINAL + (v - 1) * 4 * threads, v);
    }
    a.w.push(0xBF81_0000); // s_endpgm
    a.w
}

// ---- the console's waves ----

/// One console wave of the group: lanes `base..base + 64`, those below the group's size there.
struct Wave<'m> {
    base: u32,
    exec: u64,
    vcc: u64,
    v: Vec<Vec<u32>>,
    mem: &'m mut BTreeMap<u32, u32>,
    site: u32,
}

fn model(nodes: &[Node], threads: u32) -> BTreeMap<u32, u32> {
    let mut mem = BTreeMap::new();
    for base in (0..threads).step_by(64) {
        let present = (threads - base).min(64);
        let mut w = Wave {
            base,
            exec: if present == 64 { u64::MAX } else { (1 << present) - 1 },
            vcc: 0,
            // A lane the group lacks holds 0 (what the translation reads there).
            v: vec![vec![0; 64]; 16],
            mem: &mut mem,
            site: 4 * threads,
        };
        for l in 0..present {
            let t = base + l;
            w.v[0][l as usize] = t;
            w.v[V_LANE4 as usize][l as usize] = t * 4;
            for v in 1..=DATA {
                w.v[v as usize][l as usize] = first(v, t);
            }
        }
        w.run(nodes);
        for v in 1..=DATA {
            for l in 0..present {
                w.mem.insert(FINAL + (v - 1) * 4 * threads + (base + l) * 4, w.v[v as usize][l as usize]);
            }
        }
    }
    mem
}

impl Wave<'_> {
    fn on(&self, l: u32) -> bool {
        self.exec >> l & 1 != 0
    }
    /// The lanes on.
    fn active(&self) -> Vec<u32> {
        (0..64).filter(|&l| self.on(l)).collect()
    }
    fn src(&self, s: Src, l: u32) -> u32 {
        match s {
            Src::V(v) => self.v[v as usize][l as usize],
            Src::K(k) | Src::L(k) => k,
        }
    }
    fn cmp(&mut self, (op, a, b): Cmp) {
        let mut vcc = 0;
        for l in self.active() {
            let (x, y) = (self.src(a, l), self.v[b as usize][l as usize]);
            let t = match op {
                CmpOp::Lt => x < y,
                CmpOp::Eq => x == y,
                CmpOp::Gt => x > y,
            };
            vcc |= u64::from(t) << l;
        }
        self.vcc = vcc;
    }
    /// `x` in every lane on.
    fn broadcast(&mut self, dst: u32, x: u32) {
        for l in self.active() {
            self.v[dst as usize][l as usize] = x;
        }
    }
    fn run(&mut self, nodes: &[Node]) {
        for n in nodes {
            match n {
                &Node::Valu(op, dst, a, b) => {
                    for l in self.active() {
                        let (x, y) = (self.src(a, l), self.v[b as usize][l as usize]);
                        self.v[dst as usize][l as usize] = match op {
                            BinOp::Add => x.wrapping_add(y),
                            BinOp::Xor => x ^ y,
                            BinOp::MaxU => x.max(y),
                            BinOp::MinU => x.min(y),
                            BinOp::Cndmask => {
                                if self.vcc >> l & 1 != 0 {
                                    y
                                } else {
                                    x
                                }
                            }
                        };
                    }
                }
                &Node::Select(cmp, dst, a, b) => {
                    self.cmp(cmp);
                    self.run(&[Node::Valu(BinOp::Cndmask, dst, a, b)]);
                }
                Node::If { cmp, skip, then, els } => {
                    self.cmp(*cmp);
                    let saved = self.exec;
                    self.exec = saved & self.vcc;
                    if !(*skip && self.exec == 0) {
                        self.run(then);
                    }
                    if let Some((skip, els)) = els {
                        self.exec = saved & !self.exec;
                        if !(*skip && self.exec == 0) {
                            self.run(els);
                        }
                    }
                    self.exec |= saved;
                }
                Node::Loop { add, body, .. } => {
                    let saved = self.exec;
                    let mut count = [0u32; 64];
                    loop {
                        self.run(body);
                        let mut vcc = 0;
                        for l in self.active() {
                            count[l as usize] += 1;
                            let limit = ((self.base + l + add) & 3) + 1;
                            vcc |= u64::from(limit <= count[l as usize]) << l;
                        }
                        self.vcc = vcc;
                        self.exec &= !vcc;
                        if self.exec == 0 {
                            break;
                        }
                    }
                    self.exec |= saved;
                }
                Node::Vote { cmp, body } => {
                    self.cmp(*cmp);
                    if self.vcc != 0 {
                        self.run(body);
                    }
                }
                &Node::Ballot { cmp, lo, hi } => {
                    self.cmp(cmp);
                    let vcc = self.vcc;
                    self.broadcast(lo, vcc as u32);
                    self.broadcast(hi, (vcc >> 32) as u32);
                }
                &Node::Count { dst } => self.broadcast(dst, self.exec.count_ones()),
                &Node::Store(v, site) => {
                    for l in self.active() {
                        let at = SITES + site * self.site + (self.base + l) * 4;
                        let x = self.v[v as usize][l as usize];
                        self.mem.insert(at, x);
                    }
                }
                &Node::Atomic(v) => {
                    let sum = self
                        .active()
                        .iter()
                        .fold(0u32, |s, &l| s.wrapping_add(self.v[v as usize][l as usize]));
                    let old = self.mem.get(&ATOMIC).copied().unwrap_or(0);
                    self.mem.insert(ATOMIC, old.wrapping_add(sum));
                }
                &Node::ReadLane { src, lane, dst } => {
                    let s = self.v[src as usize][lane as usize];
                    self.broadcast(dst, s);
                }
                &Node::ReadFirst { src, dst } => {
                    let first = if self.exec == 0 { 0 } else { self.exec.trailing_zeros() };
                    let s = self.v[src as usize][first as usize];
                    self.broadcast(dst, s);
                }
            }
        }
    }
}

// ---- running ----

struct Gpu {
    t: Title<Metal>,
    f: Fixture,
}

impl Gpu {
    fn new() -> Option<Gpu> {
        let t = title()?;
        let f = Fixture::new(&t);
        Some(Gpu { t, f })
    }

    /// `nodes` run on the GPU as one group of `threads`: the words of `dst` the program wrote
    /// (by byte offset), or why the translation refused it.
    fn run(&mut self, nodes: &[Node], threads: u32) -> Result<BTreeMap<u32, u32>, String> {
        let words = assemble(nodes, threads);
        let cs = try_translate_wave(&words, 5, 0, threads, true, shaders::options())
            .map_err(|e| e.to_string())?;
        self.f.put(DST, &[CANARY; WORDS]);
        // The atomic's dword starts at 0.
        self.f.put(DST + ATOMIC as usize, &[0u32]);
        let [c, d] = halves(VA_A + 0x4_0000);
        dispatch(&mut self.t, &cs, &[0, 0, c, d, 0], false);
        assert_eq!(self.t.shaders.refusals(), 0, "{:?}", self.t.shaders.refused);
        let got = self.f.get(DST, WORDS);
        Ok((0..WORDS as u32)
            .map(|i| (i * 4, got[i as usize]))
            .filter(|&(at, x)| x != CANARY || at == ATOMIC)
            .collect())
    }

    /// [`Gpu::run`] against [`model`]: why the translation refused it, or a panic on the first
    /// words that differ.
    fn check(&mut self, nodes: &[Node], threads: u32) -> Result<(), String> {
        let got = self.run(nodes, threads)?;
        let mut want = model(nodes, threads);
        // A word written as the canary reads as unwritten.
        want.retain(|&at, x| *x != CANARY || at == ATOMIC);
        want.entry(ATOMIC).or_insert(0);
        if got != want {
            let diff: Vec<_> = want
                .iter()
                .filter(|&(k, v)| got.get(k) != Some(v))
                .take(8)
                .map(|(k, v)| format!("@{k:#x}: want {v:#x} got {:?}", got.get(k).map(|g| format!("{g:#x}"))))
                .chain(got.keys().filter(|k| !want.contains_key(k)).take(4).map(|k| format!("@{k:#x}: stray")))
                .collect();
            panic!("{threads} threads {nodes:?}:\n{}", diff.join("\n"));
        }
        Ok(())
    }
}

/// Threads below `n` (by their id in the group, `v0`).
fn below(n: u32) -> Cmp {
    (CmpOp::Gt, Src::L(n), 0)
}

fn skip_if(cmp: Cmp, then: Vec<Node>) -> Node {
    Node::If { cmp, skip: true, then, els: None }
}

#[test]
fn a_lane_read_in_one_console_wave_of_a_group_reads_across_its_halves() {
    // Threads 0..39 read lane 35 and the ballot of `v0 > 20` behind `s_cbranch_execz`: the second
    // console wave has no thread there and skips it, so no group barrier fits.
    let Some(mut g) = Gpu::new() else { return };
    for threads in [128, 256] {
        let p = [skip_if(
            below(40),
            vec![
                Node::ReadLane { src: 1, lane: 35, dst: 2 },
                Node::Ballot { cmp: (CmpOp::Lt, Src::K(20), 0), lo: 3, hi: 4 },
                Node::Count { dst: 5 },
            ],
        )];
        g.check(&p, threads).unwrap();
        let got = g.run(&p, threads).unwrap();
        let at = |v: u32, t: u32| got[&(FINAL + (v - 1) * 4 * threads + t * 4)];
        for t in 0..40 {
            assert_eq!(at(2, t), first(1, 35), "thread {t}");
            // Lanes 21..39 of the 40 on: bits 21..31 low, 0..7 high.
            assert_eq!((at(3, t), at(4, t)), (!0 << 21, 0xFF), "thread {t}");
            assert_eq!(at(5, t), 40, "thread {t}");
        }
        assert_eq!(at(2, 40), first(2, 40));
    }
}

#[test]
fn console_waves_of_a_group_go_round_a_loop_with_lane_reads_apart() {
    // Each console wave goes round as often as its slowest lane (`1 + (thread + 1) % 4`) only
    // where its own threads are on; in a group of four waves, the first two skip the loop for
    // threads below 100 and above 180: the waves meet different numbers of exchanges.
    let Some(mut g) = Gpu::new() else { return };
    let body = vec![
        Node::ReadLane { src: 1, lane: 50, dst: 2 },
        Node::Valu(BinOp::Add, 1, Src::V(2), 1),
        Node::Ballot { cmp: (CmpOp::Lt, Src::V(3), 4), lo: 5, hi: 6 },
        Node::Valu(BinOp::Xor, 3, Src::V(5), 3),
    ];
    let p = [skip_if(
        (CmpOp::Lt, Src::L(100), 0),
        vec![skip_if(below(181), vec![Node::Loop { k: 0, add: 1, body }]), Node::Store(1, 0)],
    )];
    g.check(&p, 256).unwrap();
}

#[test]
fn a_wave_vote_as_a_branch_in_a_group_of_waves() {
    // `if (WaveActiveAnyTrue(data < v4))`, in an arm some threads skip: a vote each console wave
    // takes on its own, which its halves' lanes then all follow.
    let Some(mut g) = Gpu::new() else { return };
    let p = [skip_if(
        (CmpOp::Lt, Src::L(70), 0),
        vec![Node::Vote {
            cmp: (CmpOp::Lt, Src::V(2), 4),
            body: vec![
                Node::Count { dst: 1 },
                Node::ReadFirst { src: 3, dst: 5 },
                Node::ReadLane { src: 3, lane: 40, dst: 6 },
                Node::Atomic(1),
            ],
        }],
    )];
    for threads in [128, 192, 256] {
        g.check(&p, threads).unwrap();
    }
}

#[test]
fn a_group_whose_last_console_wave_lacks_lanes_exchanges_with_what_it_has() {
    // 96 and 160 threads: the last console wave has 32 lanes, one host wave, and no upper half
    // to wait for.
    let Some(mut g) = Gpu::new() else { return };
    let p = [skip_if(
        (CmpOp::Lt, Src::K(10), 0),
        vec![
            Node::ReadLane { src: 1, lane: 3, dst: 2 },
            Node::Ballot { cmp: (CmpOp::Lt, Src::V(3), 4), lo: 5, hi: 6 },
            Node::Count { dst: 3 },
            Node::ReadFirst { src: 4, dst: 1 },
        ],
    )];
    for threads in [96, 160] {
        g.check(&p, threads).unwrap();
    }
}

// ---- random programs ----

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        // SplitMix64.
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: u64) -> u32 {
        (self.next() % n) as u32
    }
    fn data(&mut self) -> u32 {
        1 + self.below(u64::from(DATA))
    }
    fn src(&mut self) -> Src {
        match self.below(4) {
            0 => Src::K(self.below(65)),
            1 => Src::L(self.next() as u32),
            _ => Src::V(self.data()),
        }
    }
}

struct Gen {
    rng: Rng,
    threads: u32,
    sites: u32,
    loops: u32,
}

impl Gen {
    /// Against the thread's id (some threads of some console waves each way) or data.
    fn cmp(&mut self) -> Cmp {
        let r = &mut self.rng;
        let op = [CmpOp::Lt, CmpOp::Eq, CmpOp::Gt][r.below(3) as usize];
        if r.below(2) == 0 {
            (op, Src::L(r.below(u64::from(self.threads))), 0)
        } else {
            let (a, b) = (r.data(), r.data());
            (op, Src::V(a), b)
        }
    }

    fn body(&mut self, depth: u32) -> Vec<Node> {
        let n = 1 + self.rng.below(4);
        (0..n).map(|_| self.node(depth)).collect()
    }

    fn node(&mut self, depth: u32) -> Node {
        match self.rng.below(100) {
            0..=15 if depth < 3 => {
                let cmp = self.cmp();
                let skip = self.rng.below(3) != 0;
                let els = (self.rng.below(2) == 0).then_some(self.rng.below(2) == 0);
                let then = self.body(depth + 1);
                let els = els.map(|s| (s, self.body(depth + 1)));
                Node::If { cmp, skip, then, els }
            }
            16..=21 if depth < 3 && self.loops < 2 => {
                self.loops += 1;
                let (k, add) = (self.loops - 1, self.rng.below(4));
                Node::Loop { k, add, body: self.body(depth + 1) }
            }
            22..=26 if depth < 3 => Node::Vote { cmp: self.cmp(), body: self.body(depth + 1) },
            27..=33 if self.sites < MAX_SITES => {
                self.sites += 1;
                Node::Store(self.rng.data(), self.sites - 1)
            }
            34..=36 => Node::Atomic(self.rng.data()),
            37..=44 => Node::ReadLane {
                src: self.rng.data(),
                lane: self.rng.below(64),
                dst: self.rng.data(),
            },
            45..=49 => Node::ReadFirst { src: self.rng.data(), dst: self.rng.data() },
            50..=55 => Node::Ballot { cmp: self.cmp(), lo: self.rng.data(), hi: self.rng.data() },
            56..=59 => Node::Count { dst: self.rng.data() },
            60..=69 => {
                let cmp = self.cmp();
                Node::Select(cmp, self.rng.data(), self.rng.src(), self.rng.data())
            }
            _ => {
                let op = [BinOp::Add, BinOp::Xor, BinOp::MaxU, BinOp::MinU][self.rng.below(4) as usize];
                Node::Valu(op, self.rng.data(), self.rng.src(), self.rng.data())
            }
        }
    }
}

/// A random program of seed `seed` for a group of `threads`: an arm some threads skip that reads
/// another lane first and stores it (which the fast path refuses, so the program runs in
/// lockstep), then random nodes in it and after it.
fn random(seed: u64, threads: u32) -> Vec<Node> {
    let mut g = Gen { rng: Rng(seed), threads, sites: 1, loops: 0 };
    let cmp = g.cmp();
    let read = g.rng.data();
    let mut then = vec![
        Node::ReadLane { src: g.rng.data(), lane: g.rng.below(64), dst: read },
        Node::Store(read, 0),
    ];
    then.extend(g.body(1));
    let mut p = vec![skip_if(cmp, then)];
    let n = 1 + g.rng.below(5);
    p.extend((0..n).map(|_| g.node(0)));
    p
}

/// How many random programs [`random_programs_match_the_console`] runs:
/// `VICTORY_TEST_CROSSLANE_PROGRAMS`, 60 by default.
fn programs() -> u64 {
    std::env::var("VICTORY_TEST_CROSSLANE_PROGRAMS").ok().and_then(|v| v.parse().ok()).unwrap_or(60)
}

#[test]
fn random_programs_match_the_console() {
    let Some(mut g) = Gpu::new() else { return };
    let mut refused: BTreeMap<String, u32> = BTreeMap::new();
    let mut ran = 0;
    for seed in 0..programs() {
        let threads = [128, 192, 256, 96, 160, 64][seed as usize % 6];
        let p = random(seed, threads);
        match g.check(&p, threads) {
            Ok(()) => ran += 1,
            Err(why) => *refused.entry(why).or_default() += 1,
        }
    }
    eprintln!("ran {ran}, refused {refused:?}");
    assert!(ran as u64 * 10 >= programs() * 9, "most translate: {refused:?}");
}
