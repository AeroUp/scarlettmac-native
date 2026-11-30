//! Wave votes taken as branches, on the GPU: GFX10 programs of our own (encoded here, with the
//! opcodes of `victory_shader`'s `gfx10/opcodes.rs`) that branch on VCC (`s_cbranch_vccz`,
//! `vccnz`) or on SCC of a mask operation after a compare, run on Metal and checked lane by lane
//! against what the console computes. The console's wave takes such a branch whole (VCC is 0, some
//! bit of the result is set), so `if (WaveActiveAnyTrue(c)) x += 1` adds 1 in every lane on, not
//! only those where `c` holds (`structure::Lanes::votes` in `victory_shader`).
//!
//! [`model`] runs each console wave (32 or 64 lanes) as the console does (one PC, EXEC); the
//! programs mix EXEC skips and else arms (some lanes off), loops whose lanes leave at different
//! iterations, votes, uniform VCC branches (the compiler's `v_cmp_* vcc, s, k; s_and vcc, exec,
//! vcc`), ballots and EXEC counts read as data, selects, stores and atomics. Skipped without the
//! Metal Shader Converter.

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
const MAX_SITES: u32 = 20;

const EXEC: u32 = 126;
const VCC: u32 = 106;
/// `s22`: an EXEC count; `s24`: a mask operation's result.
const S_COUNT: u32 = 22;
const S_AND: u32 = 24;
const V_LANE4: u32 = 7;
const V_ADDR: u32 = 8;
const V_ATOMIC: u32 = 9;
/// Data VGPRs `v1` to `v6`.
const DATA: u32 = 6;

#[derive(Clone, Copy, Debug)]
enum Src {
    V(u32),
    K(u32),
    L(u32),
}

#[derive(Clone, Copy, Debug)]
enum BinOp {
    Add,
    Xor,
    MaxU,
    MinU,
}

#[derive(Clone, Copy, Debug)]
enum CmpOp {
    Lt,
    Eq,
    Gt,
}

/// A compare `src0 op v[src1]`, into VCC (lanes off get 0).
type Cmp = (CmpOp, Src, u32);

/// How a vote branches over its body.
#[derive(Clone, Copy, Debug)]
enum Vote {
    /// `s_cbranch_vccz`: the body runs where some lane holds the compare.
    Vccz,
    /// `s_cbranch_vccnz`: where none does.
    Vccnz,
    /// `s_and s24, vcc, exec; s_cbranch_scc0`: where some lane on holds it.
    SccAny,
    /// `s_cmp_eq vcc, exec; s_cbranch_scc0`: where every lane on holds it.
    SccAll,
}

#[derive(Clone, Debug)]
enum Node {
    Valu(BinOp, u32, Src, u32),
    /// A compare, then `v_cndmask_b32 dst, a, v[b], vcc`.
    Select(Cmp, u32, Src, u32),
    /// A compare, `s_and_saveexec`, the arm, and for an else `s_andn2 exec, saved, exec` and its
    /// arm, then `s_or exec, exec, saved`; `skip`s are `s_cbranch_execz` over an arm.
    If { cmp: Cmp, skip: bool, then: Vec<Node>, els: Option<(bool, Vec<Node>)> },
    /// Loop `k` (counter `v[10 + k]`, limit `v[12 + k]`), which each lane leaves after
    /// `1 + (thread + add) % 4` iterations (`s_andn2 exec, exec, vcc; s_cbranch_execnz`).
    Loop { k: u32, add: u32, body: Vec<Node> },
    /// A wave vote on a compare as a branch over `body`, which runs with EXEC as it was.
    Vote { cmp: Cmp, how: Vote, body: Vec<Node> },
    /// Loop `k` (as [`Node::Loop`]) whose back edge is a wave vote: `do body while
    /// (WaveActiveAnyTrue(count < limit))`, by `s_cbranch_vccnz` or, with `scc`, `s_and s24, vcc,
    /// exec; s_cbranch_scc1`. EXEC stays as it was: every lane on goes round while one does.
    VoteLoop { k: u32, add: u32, scc: bool, body: Vec<Node> },
    /// The compiler's uniform condition: `s_bcnt1 s22, exec; v_cmp_gt_u32_e64 vcc, k, s22;
    /// s_and vcc, exec, vcc; s_cbranch_vccz` over `body` (the count of lanes on is below `k`).
    Uniform { k: u32, body: Vec<Node> },
    /// A compare's ballot as data: `v_mov_b32 v[lo], vcc_lo` (and `v[hi], vcc_hi` in wave64).
    Ballot { cmp: Cmp, lo: u32, hi: u32 },
    /// `s_bcnt1 s22, exec; v_mov_b32 v[dst], s22`.
    Count { dst: u32 },
    /// `global_store_dword` of a VGPR at a site of its own.
    Store(u32, u32),
    /// `global_atomic_add` of a VGPR to the one dword.
    Atomic(u32),
}

// ---- encoding (GFX10) ----

struct Asm {
    w: Vec<u32>,
    wave64: bool,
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
    /// `_b32` in wave32, `_b64` in wave64: SOP1 and SOP2 opcodes of the two widths.
    fn wide(&self, b32: u32, b64: u32) -> u32 {
        if self.wave64 { b64 } else { b32 }
    }
    fn sop1(&mut self, op: u32, dst: u32, src: u32) {
        self.w.push(0xBE80_0000 | dst << 16 | op << 8 | src);
    }
    fn sop2(&mut self, op: u32, dst: u32, a: u32, b: u32) {
        self.w.push(0x8000_0000 | op << 23 | dst << 16 | b << 8 | a);
    }
    fn sopc(&mut self, op: u32, a: u32, b: u32) {
        self.w.push(0xBF00_0000 | op << 16 | b << 8 | a);
    }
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
    fn count(&mut self) {
        let bcnt1 = self.wide(0x0F, 0x10); // s_bcnt1_i32_b32 / _b64
        self.sop1(bcnt1, S_COUNT, EXEC);
    }

    fn nodes(&mut self, nodes: &[Node], depth: u32) {
        for n in nodes {
            self.node(n, depth);
        }
    }

    fn node(&mut self, n: &Node, depth: u32) {
        let and_saveexec = self.wide(0x3C, 0x24);
        let mov = self.wide(0x03, 0x04);
        let (and, or, andn2) = (self.wide(0x0E, 0x0F), self.wide(0x10, 0x11), self.wide(0x14, 0x15));
        let saved = 30 + 2 * depth;
        match n {
            &Node::Valu(op, dst, src0, src1) => {
                let op = match op {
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
                self.sop1(and_saveexec, saved, VCC);
                let over = skip.then(|| self.branch(8)); // s_cbranch_execz
                self.nodes(then, depth + 1);
                if let Some(at) = over {
                    self.land(at);
                }
                if let Some((skip, els)) = els {
                    self.sop2(andn2, EXEC, saved, EXEC);
                    let over = skip.then(|| self.branch(8));
                    self.nodes(els, depth + 1);
                    if let Some(at) = over {
                        self.land(at);
                    }
                }
                self.sop2(or, EXEC, EXEC, saved);
            }
            Node::Loop { k, add, body } => {
                let (count, limit) = (10 + k, 12 + k);
                self.vop2(0x25, limit, Src::K(*add), 0); // v_add_nc_u32 limit, add, v0
                self.vop2(0x1B, limit, Src::K(3), limit); // v_and_b32 limit, 3, limit
                self.vop2(0x25, limit, Src::K(1), limit); // v_add_nc_u32 limit, 1, limit
                self.vop1(0x01, count, 128); // v_mov_b32 count, 0
                self.sop1(mov, saved, EXEC);
                let head = self.w.len();
                self.nodes(body, depth + 1);
                self.vop2(0x25, count, Src::K(1), count);
                // vcc: limit <= count, leaving (v_cmp_le_u32).
                self.w.push(0x7C00_0000 | 0xC3 << 17 | count << 9 | (256 + limit));
                self.sop2(andn2, EXEC, EXEC, VCC);
                let back = self.branch(9); // s_cbranch_execnz
                self.w[back] |= (head as i32 - back as i32 - 1) as u32 & 0xFFFF;
                self.sop2(or, EXEC, EXEC, saved);
            }
            Node::VoteLoop { k, add, scc, body } => {
                let (count, limit) = (10 + k, 12 + k);
                self.vop2(0x25, limit, Src::K(*add), 0); // v_add_nc_u32 limit, add, v0
                self.vop2(0x1B, limit, Src::K(3), limit); // v_and_b32 limit, 3, limit
                self.vop2(0x25, limit, Src::K(1), limit); // v_add_nc_u32 limit, 1, limit
                self.vop1(0x01, count, 128); // v_mov_b32 count, 0
                let head = self.w.len();
                self.nodes(body, depth + 1);
                self.vop2(0x25, count, Src::K(1), count);
                // vcc: limit > count, going round.
                self.vopc((CmpOp::Gt, Src::V(limit), count));
                let back = if *scc {
                    self.sop2(and, S_AND, VCC, EXEC);
                    self.branch(5) // s_cbranch_scc1
                } else {
                    self.branch(7) // s_cbranch_vccnz
                };
                self.w[back] |= (head as i32 - back as i32 - 1) as u32 & 0xFFFF;
            }
            Node::Vote { cmp, how, body } => {
                self.vopc(*cmp);
                let over = match how {
                    Vote::Vccz => self.branch(6),
                    Vote::Vccnz => self.branch(7),
                    Vote::SccAny => {
                        self.sop2(and, S_AND, VCC, EXEC);
                        self.branch(4) // s_cbranch_scc0
                    }
                    Vote::SccAll => {
                        // s_cmp_eq_u32 / _u64 vcc, exec.
                        let eq = self.wide(0x06, 0x12);
                        self.sopc(eq, VCC, EXEC);
                        self.branch(4)
                    }
                };
                self.nodes(body, depth + 1);
                self.land(over);
            }
            Node::Uniform { k, body } => {
                self.count();
                // v_cmp_gt_u32_e64 vcc, k, s22: VOP3, the same bit in every lane.
                self.w.extend([0xD4C4_0000 | VCC, (128 + k) | S_COUNT << 9]);
                self.sop2(and, VCC, EXEC, VCC);
                let over = self.branch(6); // s_cbranch_vccz
                self.nodes(body, depth + 1);
                self.land(over);
            }
            &Node::Ballot { cmp, lo, hi } => {
                self.vopc(cmp);
                self.vop1(0x01, lo, VCC); // v_mov_b32 lo, vcc_lo
                if self.wave64 {
                    self.vop1(0x01, hi, VCC + 1); // v_mov_b32 hi, vcc_hi
                }
            }
            &Node::Count { dst } => {
                self.count();
                self.vop1(0x01, dst, S_COUNT);
            }
            &Node::Store(v, site) => self.store_at(SITES + site * self.site, v),
            &Node::Atomic(v) => self.global(0x32, V_ATOMIC, v),
        }
    }
}

/// The data VGPRs' first values, by thread.
fn first(v: u32, thread: u32) -> u32 {
    (thread * 0x9E37).wrapping_add(v.wrapping_mul(0x1234_5679)) ^ (v << 20)
}

/// `nodes` as a whole program: data set up, the nodes, every data VGPR stored.
fn assemble(nodes: &[Node], threads: u32, wave64: bool) -> Vec<u32> {
    let mut a = Asm { w: Vec::new(), wave64, site: 4 * threads };
    a.vop2(0x1A, V_LANE4, Src::K(2), 0); // v_lshlrev_b32 v7, 2, v0
    a.vop1(0x01, V_ATOMIC, 255); // v_mov_b32 v9, ATOMIC
    a.w.push(ATOMIC);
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

/// One console wave: lanes `base..base + width`, those below the group's size there.
struct Wave<'m> {
    base: u32,
    width: u32,
    exec: u64,
    vcc: u64,
    v: Vec<Vec<u32>>,
    mem: &'m mut BTreeMap<u32, u32>,
    site: u32,
}

fn model(nodes: &[Node], threads: u32, wave64: bool) -> BTreeMap<u32, u32> {
    let width = if wave64 { 64 } else { 32 };
    let mut mem = BTreeMap::new();
    for base in (0..threads).step_by(width as usize) {
        let present = (threads - base).min(width);
        let mut w = Wave {
            base,
            width,
            exec: if present == 64 { u64::MAX } else { (1 << present) - 1 },
            vcc: 0,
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
    fn active(&self) -> Vec<u32> {
        (0..self.width).filter(|&l| self.on(l)).collect()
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
                        };
                    }
                }
                &Node::Select(cmp, dst, a, b) => {
                    self.cmp(cmp);
                    for l in self.active() {
                        let set = self.vcc >> l & 1 != 0;
                        self.v[dst as usize][l as usize] =
                            if set { self.v[b as usize][l as usize] } else { self.src(a, l) };
                    }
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
                Node::VoteLoop { add, body, .. } => {
                    let mut count = [0u32; 64];
                    loop {
                        self.run(body);
                        let mut vcc = 0;
                        for l in self.active() {
                            count[l as usize] += 1;
                            let limit = ((self.base + l + add) & 3) + 1;
                            vcc |= u64::from(count[l as usize] < limit) << l;
                        }
                        self.vcc = vcc;
                        if vcc == 0 {
                            break;
                        }
                    }
                }
                Node::Vote { cmp, how, body } => {
                    self.cmp(*cmp);
                    let run = match how {
                        Vote::Vccz | Vote::SccAny => self.vcc != 0,
                        Vote::Vccnz => self.vcc == 0,
                        Vote::SccAll => self.vcc == self.exec,
                    };
                    if run {
                        self.run(body);
                    }
                }
                Node::Uniform { k, body } => {
                    let count = self.exec.count_ones();
                    if count < *k && self.exec != 0 {
                        self.run(body);
                    }
                }
                &Node::Ballot { cmp, lo, hi } => {
                    self.cmp(cmp);
                    let vcc = self.vcc;
                    self.broadcast(lo, vcc as u32);
                    if self.width == 64 {
                        self.broadcast(hi, (vcc >> 32) as u32);
                    }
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
            }
        }
    }
}

// ---- running ----

struct Gpu {
    t: Title<Metal>,
    f: Fixture,
    options: victory_shader::emit::Options,
}

impl Gpu {
    fn new() -> Option<Gpu> {
        let t = title()?;
        let f = Fixture::new(&t);
        Some(Gpu { t, f, options: shaders::options() })
    }

    /// [`Gpu::new`] with `VICTORY_REFUSE_SPLIT_VOTES` on ([`Options::refuse_split_votes`]): votes
    /// that need the exchange stay whole, or the program is refused.
    ///
    /// [`Options::refuse_split_votes`]: victory_shader::emit::Options::refuse_split_votes
    fn strict() -> Option<Gpu> {
        let mut g = Gpu::new()?;
        g.options.refuse_split_votes = true;
        Some(g)
    }

    /// `nodes` run on the GPU as one group of `threads`: the words of `dst` the program wrote
    /// (by byte offset), or why the translation refused it.
    fn run(&mut self, nodes: &[Node], threads: u32, wave64: bool) -> Result<BTreeMap<u32, u32>, String> {
        let words = assemble(nodes, threads, wave64);
        let cs = try_translate_wave(&words, 5, 0, threads, wave64, self.options)
            .map_err(|e| e.to_string())?;
        self.f.put(DST, &[CANARY; WORDS]);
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
    fn check(&mut self, nodes: &[Node], threads: u32, wave64: bool) -> Result<(), String> {
        let got = self.run(nodes, threads, wave64)?;
        let mut want = model(nodes, threads, wave64);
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
            panic!("wave{} {threads} threads {nodes:?}:\n{}", if wave64 { 64 } else { 32 }, diff.join("\n"));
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

/// `if (WaveActiveAnyTrue(thread < 20)) v1 += 1`.
fn vote_add(how: Vote) -> Node {
    Node::Vote { cmp: below(20), how, body: vec![Node::Valu(BinOp::Add, 1, Src::K(1), 1)] }
}

#[test]
fn a_vcc_vote_adds_in_every_lane_on() {
    // The console adds 1 in all of a wave's lanes once one of them is below 20; the lane's own
    // bit of VCC added it in threads 0 to 19 only.
    let Some(mut g) = Gpu::new() else { return };
    for (wave64, threads) in [(false, 32), (false, 64), (false, 96), (true, 64), (true, 128)] {
        let p = [vote_add(Vote::Vccz)];
        g.check(&p, threads, wave64).unwrap();
        let got = g.run(&p, threads, wave64).unwrap();
        let width = if wave64 { 64 } else { 32 };
        for t in 0..threads {
            let add = u32::from(t < width);
            assert_eq!(got[&(FINAL + t * 4)], first(1, t).wrapping_add(add), "thread {t}");
        }
    }
}

#[test]
fn votes_of_each_kind_under_partial_exec() {
    // Behind an EXEC skip (threads below 50 on) and with a short last wave: each kind of vote.
    let Some(mut g) = Gpu::new() else { return };
    let body = || {
        vec![
            Node::Valu(BinOp::Add, 1, Src::K(3), 1),
            Node::Count { dst: 2 },
            Node::Store(3, 0),
            Node::Atomic(4),
        ]
    };
    for how in [Vote::Vccz, Vote::Vccnz, Vote::SccAny, Vote::SccAll] {
        let votes = [
            // Some lanes hold it.
            Node::Vote { cmp: (CmpOp::Lt, Src::K(40), 0), how, body: body() },
            // Every lane on holds it (the threads on are below 50).
            Node::Vote { cmp: below(50), how, body: body() },
            // None does.
            Node::Vote { cmp: (CmpOp::Gt, Src::K(0), 0), how, body: body() },
        ];
        for vote in votes {
            for (wave64, threads) in [(false, 32), (false, 64), (false, 80), (true, 64), (true, 96)] {
                let p = [skip_if(below(50), vec![vote.clone()]), vote.clone()];
                g.check(&p, threads, wave64).unwrap_or_else(|why| {
                    // A wave64 vote inside the skip, in a group of several console waves: its ballot
                    // needs both halves in divergent code (refused on this branch).
                    assert!(wave64 && threads > 64, "wave64 {wave64} {threads}: {why}");
                });
            }
        }
    }
}

#[test]
fn a_uniform_vcc_branch_still_runs_every_lane_on() {
    let Some(mut g) = Gpu::new() else { return };
    let p = [
        Node::Uniform { k: 40, body: vec![Node::Valu(BinOp::Add, 1, Src::K(5), 1)] },
        skip_if(below(10), vec![Node::Uniform { k: 40, body: vec![Node::Valu(BinOp::Xor, 2, Src::K(7), 2)] }]),
    ];
    for (wave64, threads) in [(false, 32), (false, 64), (false, 96), (true, 64), (true, 128)] {
        g.check(&p, threads, wave64).unwrap_or_else(|why| {
            // The count of a wave64 EXEC inside the skip, in a group of several console waves.
            assert!(wave64 && threads > 64, "wave64 {wave64} {threads}: {why}");
        });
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
    /// Against the thread's id (some lanes of a wave each way) or data.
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
            0..=14 if depth < 3 => {
                let cmp = self.cmp();
                let skip = self.rng.below(3) != 0;
                let els = (self.rng.below(2) == 0).then_some(self.rng.below(2) == 0);
                let then = self.body(depth + 1);
                let els = els.map(|s| (s, self.body(depth + 1)));
                Node::If { cmp, skip, then, els }
            }
            15..=19 if depth < 3 && self.loops < 2 => {
                self.loops += 1;
                let (k, add) = (self.loops - 1, self.rng.below(4));
                Node::Loop { k, add, body: self.body(depth + 1) }
            }
            20..=31 if depth < 3 => {
                let how = [Vote::Vccz, Vote::Vccnz, Vote::SccAny, Vote::SccAll][self.rng.below(4) as usize];
                Node::Vote { cmp: self.cmp(), how, body: self.body(depth + 1) }
            }
            32..=35 if depth < 3 => Node::Uniform { k: self.rng.below(65), body: self.body(depth + 1) },
            36..=42 if self.sites < MAX_SITES => {
                self.sites += 1;
                Node::Store(self.rng.data(), self.sites - 1)
            }
            43..=45 => Node::Atomic(self.rng.data()),
            46..=50 => Node::Ballot { cmp: self.cmp(), lo: self.rng.data(), hi: self.rng.data() },
            51..=54 => Node::Count { dst: self.rng.data() },
            55..=66 => {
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

/// A random program of seed `seed` for a group of `threads`, with at least one vote.
fn random(seed: u64, threads: u32) -> Vec<Node> {
    let mut g = Gen { rng: Rng(seed), threads, sites: 0, loops: 0 };
    let n = 2 + g.rng.below(5);
    let mut p: Vec<Node> = (0..n).map(|_| g.node(0)).collect();
    let how = [Vote::Vccz, Vote::Vccnz, Vote::SccAny, Vote::SccAll][g.rng.below(4) as usize];
    let at = g.rng.below(u64::from(n) + 1) as usize;
    let vote = Node::Vote { cmp: g.cmp(), how, body: g.body(1) };
    p.insert(at, vote);
    p
}

/// How many random programs [`random_programs_match_the_console`] runs:
/// `VICTORY_TEST_VOTE_PROGRAMS`, 60 by default.
fn programs() -> u64 {
    std::env::var("VICTORY_TEST_VOTE_PROGRAMS").ok().and_then(|v| v.parse().ok()).unwrap_or(60)
}

#[test]
fn random_programs_match_the_console() {
    // With the switch: by default a program lockstep refuses after its votes' exchange keeps them
    // per lane (`a_vote_lockstep_refuses_keeps_its_votes_per_lane_by_default`), which the model
    // does not follow where a vote's lanes disagree.
    let Some(mut g) = Gpu::strict() else { return };
    let mut refused: BTreeMap<String, u32> = BTreeMap::new();
    let mut ran = 0;
    for seed in 0..programs() {
        let (wave64, threads) =
            [(false, 32), (false, 64), (false, 96), (true, 64), (true, 128), (false, 80), (true, 96)]
                [seed as usize % 7];
        let p = random(seed, threads);
        match g.check(&p, threads, wave64) {
            Ok(()) => ran += 1,
            Err(why) => {
                // Without the offset: one line a reason.
                let why = why.split_once(": ").map_or(why.clone(), |(_, w)| w.to_string());
                let wave = if wave64 { "wave64" } else { "wave32" };
                *refused.entry(format!("{wave} {threads}: {why}")).or_default() += 1;
            }
        }
    }
    eprintln!("ran {ran}, refused {refused:?}");
    assert!(ran as u64 * 4 >= programs() * 3, "most translate: {refused:?}");
}

/// The smallest program the random generator found of the class `VICTORY_REFUSE_SPLIT_VOTES`
/// refuses: in a group of several console waves, a loop whose lanes leave apart, then a vote
/// (`vccnz`: lanes from 59 hold the compare, so the first console wave skips the body) whose body
/// holds another vote. Taken whole, the votes need the exchange in divergent code, and lockstep
/// then refuses the program (a pair barrier in the loop).
fn split_vote_program() -> [Node; 2] {
    [
        Node::Loop { k: 0, add: 3, body: vec![] },
        Node::Vote {
            cmp: (CmpOp::Lt, Src::L(58), 0),
            how: Vote::Vccnz,
            body: vec![
                Node::Valu(BinOp::Add, 4, Src::V(6), 6),
                Node::Vote { cmp: (CmpOp::Lt, Src::L(67), 0), how: Vote::SccAny, body: vec![Node::Store(1, 1)] },
            ],
        },
    ]
}

#[test]
fn a_vote_lockstep_refuses_in_a_group_of_waves_is_not_taken_per_lane() {
    // With the switch it is refused or right. Before it, the fallback took the votes as each
    // lane's own bit even so: lanes 0 to 58 ran the body, and v4 was twice the console's.
    let Some(mut g) = Gpu::strict() else { return };
    let p = split_vote_program();
    for threads in [96, 128] {
        if let Err(why) = g.check(&p, threads, true) {
            assert!(why.contains("pair barrier") || why.contains("in a loop of a group"), "{threads}: {why}");
        }
    }
}

#[test]
fn a_vote_lockstep_refuses_keeps_its_votes_per_lane_by_default() {
    // By default it translates as on `main`, each vote the lane's own bit: the known gap, wrong
    // where a vote's lanes disagree. Here lane 0 of the first console wave runs the body the
    // console skips, so its v4 is v6 + v6.
    let Some(mut g) = Gpu::new() else { return };
    let p = split_vote_program();
    let got = g.run(&p, 96, true).expect("translated with per-lane votes");
    let v6 = first(6, 0);
    assert_eq!(got[&(FINAL + 3 * 4 * 96)], v6.wrapping_add(v6));
}

#[test]
fn a_converged_loops_vote_exit_goes_round_while_some_lane_does() {
    // A loop whose back edge is a wave vote, with a ballot after it: the loop's lanes leave
    // together (`structure::converged_loops`), and its exit is the converged loop's test of the
    // whole wave, not also a vote (`structure::Lanes::votes`). Every lane on goes round as long
    // as one of its console wave does, EXEC on, so v1 counts the wave's longest trip, not the
    // lane's own. Also behind an EXEC skip (threads below 50 on).
    let Some(mut g) = Gpu::new() else { return };
    let mut ran = 0;
    for scc in [false, true] {
        let body = || {
            vec![
                Node::VoteLoop { k: 0, add: 1, scc, body: vec![Node::Valu(BinOp::Add, 1, Src::K(3), 1)] },
                Node::Ballot { cmp: below(20), lo: 2, hi: 3 },
                Node::Count { dst: 4 },
            ]
        };
        let programs = [body(), vec![skip_if(below(50), body())]];
        for p in programs {
            for (wave64, threads) in [(false, 32), (false, 64), (false, 80), (true, 64), (true, 96), (true, 128)] {
                match g.check(&p, threads, wave64) {
                    Ok(()) => ran += 1,
                    // A wave64 ballot behind the skip, in a group of several console waves.
                    Err(why) => assert!(wave64 && threads > 64, "wave64 {wave64} {threads}: {why}"),
                }
            }
        }
    }
    assert!(ran >= 16, "ran {ran}");
}
