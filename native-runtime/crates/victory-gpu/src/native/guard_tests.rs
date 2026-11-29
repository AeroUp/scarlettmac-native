//! Lane guards and lane conditions on the GPU (#20): GFX10 programs of our own (encoded here, with
//! the opcodes of `victory_shader`'s `gfx10/opcodes.rs`) in which part of the wave is off, run on
//! Metal and checked lane by lane against what the console computes. The translation reads a value
//! written under a guard without its select inside a run under the same guard, and makes each lane
//! condition only as large as the lanes that compute it need; these programs observe what lanes
//! outside a guard keep (after the run, through `v_readlane`, through stores and atomics) and
//! what divergent branches and loops leave in each lane.
//!
//! [`model`] runs a program the way a console wave does (one PC, EXEC); [`random`] programs mix
//! guarded runs, branches that skip on EXEC, else arms, loops whose lanes leave at different
//! iterations, compares, `v_cndmask`, lane reads, stores and atomics, in 32- and 64-lane waves.
//! Skipped without the Metal Shader Converter.

use super::addr_tests::{CANARY, Fixture, VA_A, dispatch, halves, title, try_translate_wave};
use crate::native::shaders;
use crate::native::title::Title;
use std::collections::BTreeMap;
use victory_metal::metal::Metal;

/// Pool offset of `dst` (`s[2:3]`), at `VA_A + 0x4_0000`.
const DST: usize = 0x6_0000;
/// Byte offsets from `dst`: the final VGPRs (256 bytes each), each store site's (256 bytes
/// each), the atomic's dword.
const FINAL: u32 = 0;
const SITES: u32 = 0x800;
const ATOMIC: u32 = 0x3F00;
const WORDS: usize = 0x4000 / 4;

const EXEC: u32 = 126;
const VCC: u32 = 106;
/// `v7`: the lane's byte offset; `v8`: a store's address; `v9`: the atomic's.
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
}

#[derive(Clone, Copy, Debug)]
enum BinOp {
    Add,
    Sub,
    Xor,
    And,
    Or,
    MaxU,
    MinU,
    Shl,
    /// `v_cndmask_b32`: src1 where VCC holds, else src0.
    Cndmask,
}

#[derive(Clone, Copy, Debug)]
enum CmpOp {
    Lt,
    Eq,
    Le,
    Gt,
}

#[derive(Clone, Debug)]
enum Node {
    /// `dst = op(src0, v[src1])`.
    Valu(BinOp, u32, Src, u32),
    /// `vcc = src0 op v[src1]` in each lane on (off lanes get 0), then `v_cndmask_b32 dst, a,
    /// v[b], vcc`. ([`BinOp::Cndmask`] reads VCC wherever it is, such as after a loop, where a
    /// lane that left early holds 0:
    /// `vcc_after_a_loop_holds_only_the_lanes_of_its_last_iteration`.)
    Select((CmpOp, Src, u32), u32, Src, u32),
    /// A compare, `s_and_saveexec`, the arm, and for an else `s_andn2 exec, saved, exec` and its
    /// arm, then `s_or exec, exec, saved`; `skip`s are `s_cbranch_execz` over an arm.
    If {
        cmp: (CmpOp, Src, u32),
        skip: bool,
        then: Vec<Node>,
        els: Option<(bool, Vec<Node>)>,
    },
    /// Loop `k` (0 or 1: its counter is `v[10 + k]`, its limit `v[12 + k]`), which each lane
    /// leaves after `1 + (lane + add) % 4` iterations (`s_andn2 exec, exec, vcc;
    /// s_cbranch_execnz`).
    Loop { k: u32, add: u32, body: Vec<Node> },
    /// `global_store_dword` of a VGPR at a site of its own.
    Store(u32, u32),
    /// `global_atomic_add` of a VGPR to the one dword.
    Atomic(u32),
    /// `v_readlane_b32 s20, v[src], lane; v_mov_b32 v[dst], s20`.
    ReadLane { src: u32, lane: u32, dst: u32 },
    /// `v_readfirstlane_b32 s21, v[src]; v_mov_b32 v[dst], s21`.
    ReadFirst { src: u32, dst: u32 },
}

// ---- encoding (GFX10) ----

fn src9(s: Src) -> u32 {
    match s {
        Src::V(v) => 256 + v,
        Src::K(k) => 128 + k,
    }
}

struct Asm {
    w: Vec<u32>,
    wave64: bool,
}

impl Asm {
    fn vop2(&mut self, op: u32, dst: u32, src0: u32, src1: u32) {
        self.w.push(op << 25 | dst << 17 | src1 << 9 | src0);
    }
    fn vop2_literal(&mut self, op: u32, dst: u32, literal: u32, src1: u32) {
        self.vop2(op, dst, 255, src1);
        self.w.push(literal);
    }
    fn vop1(&mut self, op: u32, dst: u32, src0: u32) {
        self.w.push(0x7E00_0000 | dst << 17 | op << 9 | src0);
    }
    fn vopc(&mut self, op: CmpOp, src0: Src, src1: u32) {
        let op = match op {
            CmpOp::Lt => 0xC1,
            CmpOp::Eq => 0xC2,
            CmpOp::Le => 0xC3,
            CmpOp::Gt => 0xC4,
        };
        self.w.push(0x7C00_0000 | op << 17 | src1 << 9 | src9(src0));
    }
    /// A SOP1 of a mask: `b32` in wave32, `b64` in wave64.
    fn sop1(&mut self, (b32, b64): (u32, u32), dst: u32, src: u32) {
        let op = if self.wave64 { b64 } else { b32 };
        self.w.push(0xBE80_0000 | dst << 16 | op << 8 | src);
    }
    fn sop2(&mut self, (b32, b64): (u32, u32), dst: u32, a: u32, b: u32) {
        let op = if self.wave64 { b64 } else { b32 };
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
        self.w
            .extend([0xDC00_8000 | op << 18, vaddr | vdata << 8 | 2 << 16]);
    }
    fn store_at(&mut self, offset: u32, v: u32) {
        self.vop2_literal(0x25, V_ADDR, offset, V_LANE4); // v_add_nc_u32 v8, offset, v7
        self.global(0x1C, V_ADDR, v); // global_store_dword v8, v, s[2:3]
    }

    fn nodes(&mut self, nodes: &[Node], depth: u32) {
        for n in nodes {
            self.node(n, depth);
        }
    }

    fn node(&mut self, n: &Node, depth: u32) {
        const AND_SAVEEXEC: (u32, u32) = (0x3C, 0x24);
        const MOV: (u32, u32) = (0x03, 0x04);
        const OR: (u32, u32) = (0x10, 0x11);
        const ANDN2: (u32, u32) = (0x14, 0x15);
        let saved = 10 + 2 * depth;
        match n {
            &Node::Valu(op, dst, src0, src1) => {
                let op = match op {
                    BinOp::Cndmask => 0x01,
                    BinOp::MinU => 0x13,
                    BinOp::MaxU => 0x14,
                    BinOp::Shl => 0x1A,
                    BinOp::And => 0x1B,
                    BinOp::Or => 0x1C,
                    BinOp::Xor => 0x1D,
                    BinOp::Add => 0x25,
                    BinOp::Sub => 0x26,
                };
                self.vop2(op, dst, src9(src0), src1);
            }
            &Node::Select(cmp, dst, a, b) => {
                self.vopc(cmp.0, cmp.1, cmp.2);
                self.vop2(0x01, dst, src9(a), b); // v_cndmask_b32
            }
            Node::If {
                cmp,
                skip,
                then,
                els,
            } => {
                self.vopc(cmp.0, cmp.1, cmp.2);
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
                self.vop2(0x25, limit, 128 + add, 0); // v_add_nc_u32 limit, add, v0
                self.vop2(0x1B, limit, 128 + 3, limit); // v_and_b32 limit, 3, limit
                self.vop2(0x25, limit, 128 + 1, limit); // v_add_nc_u32 limit, 1, limit
                self.vop1(0x01, count, 128); // v_mov_b32 count, 0
                self.sop1(MOV, saved, EXEC);
                let head = self.w.len();
                self.nodes(body, depth + 1);
                self.vop2(0x25, count, 128 + 1, count);
                self.vopc(CmpOp::Le, Src::V(limit), count); // vcc: limit <= count, leaving
                self.sop2(ANDN2, EXEC, EXEC, VCC);
                let back = self.branch(9); // s_cbranch_execnz
                self.w[back] |= (head as i32 - back as i32 - 1) as u32 & 0xFFFF;
                self.sop2(OR, EXEC, EXEC, saved);
            }
            &Node::Store(v, site) => self.store_at(SITES + site * 256, v),
            &Node::Atomic(v) => self.global(0x32, V_ATOMIC, v),
            &Node::ReadLane { src, lane, dst } => {
                self.w
                    .extend([0xD760_0014, (256 + src) | (128 + lane) << 9]);
                self.vop1(0x01, dst, 20);
            }
            &Node::ReadFirst { src, dst } => {
                self.vop1(0x02, 21, 256 + src);
                self.vop1(0x01, dst, 21);
            }
        }
    }
}

/// The data VGPRs' first values.
fn first(v: u32, lane: u32) -> u32 {
    (lane * 0x9E37).wrapping_add(v.wrapping_mul(0x1234_5679)) ^ (v << 20)
}

/// `nodes` as a whole program: data set up, the nodes, every data VGPR stored.
fn assemble(nodes: &[Node], wave64: bool) -> Vec<u32> {
    let mut a = Asm {
        w: Vec::new(),
        wave64,
    };
    a.vop2(0x1A, V_LANE4, 128 + 2, 0); // v_lshlrev_b32 v7, 2, v0
    a.vop1(0x01, V_ATOMIC, 255); // v_mov_b32 v9, ATOMIC
    a.w.push(ATOMIC);
    // [`first`]: v15 = lane * 0x9E37, then each data VGPR.
    a.vop2_literal(0x0B, 15, 0x9E37, 0); // v_mul_u32_u24 v15, 0x9E37, v0
    for v in 1..=DATA {
        a.vop2_literal(0x25, v, v.wrapping_mul(0x1234_5679), 15); // v_add_nc_u32 v, k, v15
        a.vop2_literal(0x1D, v, v << 20, v); // v_xor_b32 v, v << 20, v
    }
    a.nodes(nodes, 0);
    for v in 1..=DATA {
        a.store_at(FINAL + (v - 1) * 256, v);
    }
    a.w.push(0xBF81_0000); // s_endpgm
    a.w
}

// ---- the console's wave ----

struct Wave {
    lanes: u32,
    exec: u64,
    vcc: u64,
    v: Vec<Vec<u32>>,
    mem: BTreeMap<u32, u32>,
}

fn model(nodes: &[Node], wave64: bool) -> BTreeMap<u32, u32> {
    let lanes = if wave64 { 64 } else { 32 };
    let mut w = Wave {
        lanes,
        exec: if wave64 {
            u64::MAX
        } else {
            u64::from(u32::MAX)
        },
        vcc: 0,
        v: vec![vec![0; lanes as usize]; 16],
        mem: BTreeMap::new(),
    };
    for l in 0..lanes {
        w.v[0][l as usize] = l;
        w.v[V_LANE4 as usize][l as usize] = l * 4;
        for v in 1..=DATA {
            w.v[v as usize][l as usize] = first(v, l);
        }
    }
    w.run(nodes);
    for v in 1..=DATA {
        for l in 0..lanes {
            w.mem
                .insert(FINAL + (v - 1) * 256 + l * 4, w.v[v as usize][l as usize]);
        }
    }
    w.mem
}

impl Wave {
    fn on(&self, l: u32) -> bool {
        self.exec >> l & 1 != 0
    }
    /// The lanes on.
    fn active(&self) -> Vec<u32> {
        (0..self.lanes).filter(|&l| self.on(l)).collect()
    }
    fn src(&self, s: Src, l: u32) -> u32 {
        match s {
            Src::V(v) => self.v[v as usize][l as usize],
            Src::K(k) => k,
        }
    }
    fn cmp(&mut self, (op, a, b): (CmpOp, Src, u32)) {
        let mut vcc = 0;
        for l in self.active() {
            let (x, y) = (self.src(a, l), self.v[b as usize][l as usize]);
            let t = match op {
                CmpOp::Lt => x < y,
                CmpOp::Eq => x == y,
                CmpOp::Le => x <= y,
                CmpOp::Gt => x > y,
            };
            vcc |= u64::from(t) << l;
        }
        self.vcc = vcc;
    }
    fn run(&mut self, nodes: &[Node]) {
        for n in nodes {
            match n {
                &Node::Valu(op, dst, a, b) => {
                    for l in self.active() {
                        let (x, y) = (self.src(a, l), self.v[b as usize][l as usize]);
                        self.v[dst as usize][l as usize] = match op {
                            BinOp::Add => x.wrapping_add(y),
                            BinOp::Sub => x.wrapping_sub(y),
                            BinOp::Xor => x ^ y,
                            BinOp::And => x & y,
                            BinOp::Or => x | y,
                            BinOp::MaxU => x.max(y),
                            BinOp::MinU => x.min(y),
                            BinOp::Shl => y << (x & 31),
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
                Node::If {
                    cmp,
                    skip,
                    then,
                    els,
                } => {
                    // An arm a branch skips with no lane on does not run: a compare in it would
                    // write VCC.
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
                    let mut count = vec![0u32; self.lanes as usize];
                    loop {
                        self.run(body);
                        let mut vcc = 0;
                        for l in self.active() {
                            count[l as usize] += 1;
                            let limit = ((l + add) & 3) + 1;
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
                &Node::Store(v, site) => {
                    for l in self.active() {
                        self.mem
                            .insert(SITES + site * 256 + l * 4, self.v[v as usize][l as usize]);
                    }
                }
                &Node::Atomic(v) => {
                    let sum = (0..self.lanes)
                        .filter(|&l| self.on(l))
                        .fold(0u32, |s, l| s.wrapping_add(self.v[v as usize][l as usize]));
                    let old = self.mem.get(&ATOMIC).copied().unwrap_or(0);
                    self.mem.insert(ATOMIC, old.wrapping_add(sum));
                }
                &Node::ReadLane { src, lane, dst } => {
                    let s = self.v[src as usize][lane as usize];
                    for l in self.active() {
                        self.v[dst as usize][l as usize] = s;
                    }
                }
                &Node::ReadFirst { src, dst } => {
                    let first = if self.exec == 0 {
                        0
                    } else {
                        self.exec.trailing_zeros()
                    };
                    let s = self.v[src as usize][first as usize];
                    for l in self.active() {
                        self.v[dst as usize][l as usize] = s;
                    }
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

    /// `nodes` run on the GPU: the words of `dst` the program wrote (by byte offset), or why the
    /// translation refused it.
    fn run(&mut self, nodes: &[Node], wave64: bool) -> Result<BTreeMap<u32, u32>, String> {
        let words = assemble(nodes, wave64);
        let lanes = if wave64 { 64 } else { 32 };
        let cs = try_translate_wave(&words, 5, 0, lanes, wave64, shaders::options())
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

    fn check(&mut self, nodes: &[Node], wave64: bool) -> Result<(), String> {
        let got = self.run(nodes, wave64)?;
        let mut want = model(nodes, wave64);
        want.entry(ATOMIC).or_insert(0);
        if got != want {
            let diff: Vec<_> = want
                .iter()
                .filter(|&(k, v)| got.get(k) != Some(v))
                .take(8)
                .map(|(k, v)| {
                    format!(
                        "@{k:#x}: want {v:#x} got {:?}",
                        got.get(k).map(|g| format!("{g:#x}"))
                    )
                })
                .chain(
                    got.keys()
                        .filter(|k| !want.contains_key(k))
                        .take(4)
                        .map(|k| format!("@{k:#x}: stray")),
                )
                .collect();
            panic!(
                "wave{} {nodes:?}:\n{}",
                if wave64 { 64 } else { 32 },
                diff.join("\n")
            );
        }
        Ok(())
    }
}

/// `v_add_nc_u32 v1, 1, v1`.
const V1_PLUS_1: Node = Node::Valu(BinOp::Add, 1, Src::K(1), 1);
/// Lanes 0 to 4.
const BELOW_5: (CmpOp, Src, u32) = (CmpOp::Gt, Src::K(5), 0);

fn guarded(body: Vec<Node>) -> Node {
    Node::If {
        cmp: BELOW_5,
        skip: false,
        then: body,
        els: None,
    }
}

#[test]
fn lanes_outside_a_run_keep_their_values_after_it() {
    let Some(mut g) = Gpu::new() else { return };
    for wave64 in [false, true] {
        let p = [guarded(vec![
            V1_PLUS_1,
            Node::Valu(BinOp::Xor, 2, Src::V(1), 2),
            V1_PLUS_1,
            V1_PLUS_1,
        ])];
        g.check(&p, wave64).unwrap();
        let got = g.run(&p, wave64).unwrap();
        for l in 0..if wave64 { 64 } else { 32 } {
            let want = if l < 5 { first(1, l) + 3 } else { first(1, l) };
            assert_eq!(got[&(FINAL + l * 4)], want, "lane {l}");
        }
    }
}

#[test]
fn a_lane_read_in_a_run_reads_what_its_lane_holds() {
    let Some(mut g) = Gpu::new() else { return };
    for wave64 in [false, true] {
        // Lane 7 is off: it holds v1 as it was; lane 2 is on: v1 plus one; the first lane on is
        // lane 0. In a 64-lane wave, lane 40 (off, in the other host wave) as it was.
        let far = if wave64 { 40 } else { 7 };
        let p = [guarded(vec![
            V1_PLUS_1,
            Node::ReadLane {
                src: 1,
                lane: 7,
                dst: 2,
            },
            Node::ReadLane {
                src: 1,
                lane: 2,
                dst: 3,
            },
            Node::ReadFirst { src: 1, dst: 4 },
            Node::ReadLane {
                src: 1,
                lane: far,
                dst: 5,
            },
            V1_PLUS_1,
        ])];
        g.check(&p, wave64).unwrap();
        let got = g.run(&p, wave64).unwrap();
        for l in 0..5 {
            assert_eq!(got[&(256 + l * 4)], first(1, 7), "v2, lane {l}");
            assert_eq!(got[&(512 + l * 4)], first(1, 2) + 1, "v3, lane {l}");
            assert_eq!(got[&(768 + l * 4)], first(1, 0) + 1, "v4, lane {l}");
            assert_eq!(got[&(1024 + l * 4)], first(1, far), "v5, lane {l}");
        }
    }
}

#[test]
fn stores_and_atomics_in_a_run_are_only_the_lanes_on() {
    let Some(mut g) = Gpu::new() else { return };
    for wave64 in [false, true] {
        let p = [guarded(vec![
            V1_PLUS_1,
            Node::Store(1, 0),
            Node::Atomic(1),
            V1_PLUS_1,
            Node::Store(1, 1),
        ])];
        g.check(&p, wave64).unwrap();
        let got = g.run(&p, wave64).unwrap();
        let sites: Vec<u32> = got
            .keys()
            .copied()
            .filter(|&k| (SITES..ATOMIC).contains(&k))
            .collect();
        assert_eq!(sites.len(), 10, "five lanes at each of two sites");
        assert_eq!(
            got[&ATOMIC],
            (0..5)
                .map(|l| first(1, l) + 1)
                .fold(0u32, u32::wrapping_add)
        );
    }
}

/// Lanes 6 and up.
const ABOVE_5: (CmpOp, Src, u32) = (CmpOp::Lt, Src::K(5), 0);

#[test]
fn a_first_lane_read_under_a_guard_reads_the_first_lane_on() {
    let Some(mut g) = Gpu::new() else { return };
    // No branch: every thread runs the read. Lane 6 is EXEC's first; with no lane on, the
    // console reads lane 0. Lanes outside the guard read the SGPR after it too.
    for (cmp, wave64) in [ABOVE_5, (CmpOp::Gt, Src::K(0), 0)]
        .into_iter()
        .flat_map(|c| [(c, false), (c, true)])
    {
        let p = [
            Node::If {
                cmp,
                skip: false,
                then: vec![V1_PLUS_1, Node::ReadFirst { src: 1, dst: 2 }],
                els: None,
            },
            Node::ReadFirst { src: 1, dst: 3 },
        ];
        g.check(&p, wave64).unwrap();
    }
}

#[test]
fn the_upper_half_of_a_wave64_reads_the_waves_first_lane() {
    let Some(mut g) = Gpu::new() else { return };
    // Every lane on: lane 0 for both host waves. Then lanes 38 and up, under a guard with no
    // branch: lane 38 for both, the lower half having none on.
    for p in [
        vec![V1_PLUS_1, Node::ReadFirst { src: 1, dst: 2 }],
        vec![Node::If {
            cmp: (CmpOp::Lt, Src::K(37), 0),
            skip: false,
            then: vec![V1_PLUS_1, Node::ReadFirst { src: 1, dst: 2 }],
            els: None,
        }],
    ] {
        g.check(&p, true).unwrap();
    }
}

/// A loop each lane leaves after `1 + lane % 4` iterations, adding one to `v1` in each.
fn uneven_loop(k: u32) -> Node {
    Node::Loop {
        k,
        add: 0,
        body: vec![V1_PLUS_1],
    }
}

// Each lane leaving a loop on its own, what runs after it relied on the host compiler running the
// lanes together again, which Apple's does not always do. Where something after the loop reads
// other lanes or VCC, the lanes now leave together, as on the console (`structure`,
// `converged_loops`; `docs/metal-backend.md`, "Lane reads in divergent code").

#[test]
fn a_lane_read_after_two_divergent_loops_waits_for_every_lane() {
    let Some(mut g) = Gpu::new() else { return };
    // Lane 30 leaves the first loop after 3 iterations, lanes 3, 7, ... after 4; those read
    // lane 30 apart from it and get 0. (A 64-lane wave reads through the exchange: right.)
    let p = [
        uneven_loop(0),
        Node::ReadLane {
            src: 4,
            lane: 30,
            dst: 4,
        },
        uneven_loop(1),
    ];
    g.check(&p, false).unwrap();
}

#[test]
fn vcc_after_a_loop_holds_only_the_lanes_of_its_last_iteration() {
    let Some(mut g) = Gpu::new() else { return };
    for wave64 in [false, true] {
        // The loop's last compare: lanes 3, 7, ... (four iterations) set, the others 0.
        let p = [
            uneven_loop(0),
            Node::Valu(BinOp::Cndmask, 2, Src::V(3), 4),
        ];
        g.check(&p, wave64).unwrap();
    }
    // Lanes 31 and up, each leaving after `1 + (lane + 1) % 4` iterations: in a 64-lane wave the
    // lower half's one lane leaves after the first and the upper half goes on to the fourth, so
    // both halves must go round until the whole wave has left. Lane 31 then holds 0.
    let p = [Node::If {
        cmp: (CmpOp::Lt, Src::K(30), 0),
        skip: false,
        then: vec![
            Node::Loop {
                k: 0,
                add: 1,
                body: vec![V1_PLUS_1],
            },
            Node::Valu(BinOp::Cndmask, 2, Src::V(3), 4),
        ],
        els: None,
    }];
    g.check(&p, true).unwrap();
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
        if self.below(3) == 0 {
            Src::K(self.below(65))
        } else {
            Src::V(self.data())
        }
    }
    fn cmp(&mut self) -> (CmpOp, Src, u32) {
        let op = [CmpOp::Lt, CmpOp::Eq, CmpOp::Le, CmpOp::Gt][self.below(4) as usize];
        // Against the lane index or data: some lanes each way.
        if self.below(2) == 0 {
            (op, Src::K(self.below(64)), 0)
        } else {
            let (a, b) = (self.data(), self.data());
            (op, Src::V(a), b)
        }
    }
}

struct Gen {
    rng: Rng,
    lanes: u32,
    sites: u32,
    loops: u32,
    /// VCC holds in each lane that runs here what the console's does: a compare's result, the
    /// last compare of a loop, or an if's own compare. Not past an else arm that a branch skips
    /// and that writes VCC: lanes of the first arm skip it one by one and keep their own compare,
    /// where the console wave runs the arm and writes 0 for them.
    vcc: bool,
}

/// Whether running `nodes` can write VCC.
fn writes_vcc(nodes: &[Node]) -> bool {
    nodes
        .iter()
        .any(|n| matches!(n, Node::Select(..) | Node::If { .. } | Node::Loop { .. }))
}

impl Gen {
    /// `converged`: every lane of the wave runs here (no lane branched away), where lane reads are
    /// the console's.
    fn body(&mut self, depth: u32, converged: bool) -> Vec<Node> {
        let n = 1 + self.rng.below(5);
        (0..n).map(|_| self.node(depth, converged)).collect()
    }

    fn node(&mut self, depth: u32, converged: bool) -> Node {
        let r = &mut self.rng;
        match r.below(100) {
            0..=19 if depth < 3 => {
                let cmp = r.cmp();
                let skip = r.below(2) == 0;
                let els = (r.below(2) == 0).then_some(r.below(2) == 0);
                // Each arm starts with the if's compare in VCC, or 0 in the else arm's lanes.
                self.vcc = true;
                let then = self.body(depth + 1, converged && !skip);
                let then_vcc = self.vcc;
                self.vcc = true;
                let els = els.map(|s| (s, self.body(depth + 1, converged && !s)));
                self.vcc = then_vcc
                    && (els.is_none() || self.vcc)
                    && !matches!(&els, Some((true, arm)) if writes_vcc(arm));
                Node::If {
                    cmp,
                    skip,
                    then,
                    els,
                }
            }
            20..=27 if depth < 3 && self.loops < 2 => {
                self.loops += 1;
                let (k, add) = (self.loops - 1, r.below(4));
                let body = self.body(depth + 1, false);
                // The loop's last compare.
                self.vcc = true;
                Node::Loop { k, add, body }
            }
            28..=35 if self.sites < 20 => {
                self.sites += 1;
                Node::Store(r.data(), self.sites - 1)
            }
            36..=39 => Node::Atomic(r.data()),
            // After loops too: their lanes leave together where a read follows
            // (`a_lane_read_after_two_divergent_loops_waits_for_every_lane`).
            40..=47 if converged => Node::ReadLane {
                src: r.data(),
                lane: r.below(u64::from(self.lanes)),
                dst: r.data(),
            },
            // Under guards with no branch too, where every thread runs the read and EXEC's first
            // lane is the ballot's; in a 64-lane wave both host waves read the console wave's.
            // Not where lanes branched away (the host's first lane in a 64-lane wave is each
            // half's there).
            48..=51 if converged => Node::ReadFirst {
                src: r.data(),
                dst: r.data(),
            },
            52..=63 => {
                let cmp = r.cmp();
                self.vcc = true;
                Node::Select(cmp, r.data(), r.src(), r.data())
            }
            64..=69 if self.vcc => Node::Valu(BinOp::Cndmask, r.data(), r.src(), r.data()),
            _ => {
                let op = [
                    BinOp::Add,
                    BinOp::Sub,
                    BinOp::Xor,
                    BinOp::And,
                    BinOp::Or,
                    BinOp::MaxU,
                    BinOp::MinU,
                    BinOp::Shl,
                ][r.below(8) as usize];
                Node::Valu(op, r.data(), r.src(), r.data())
            }
        }
    }
}

/// A random program of seed `seed`.
fn random(seed: u64, wave64: bool) -> Vec<Node> {
    let mut g = Gen {
        rng: Rng(seed),
        lanes: if wave64 { 64 } else { 32 },
        sites: 0,
        loops: 0,
        vcc: false,
    };
    let n = 3 + g.rng.below(6);
    (0..n).map(|_| g.node(0, true)).collect()
}

/// Whether `nodes` read lanes or VCC after a loop (in program order, past the loop's body).
fn reads_after_a_loop(nodes: &[Node], looped: &mut bool) -> bool {
    nodes.iter().any(|n| match n {
        Node::Loop { body, .. } => {
            let inside = reads_after_a_loop(body, looped);
            *looped = true;
            inside
        }
        Node::If { then, els, .. } => {
            reads_after_a_loop(then, looped)
                || els.as_ref().is_some_and(|(_, e)| reads_after_a_loop(e, looped))
        }
        Node::ReadLane { .. } | Node::ReadFirst { .. } | Node::Valu(BinOp::Cndmask, ..) => *looped,
        _ => false,
    })
}

/// How many random programs of each wave size [`random_programs_match_the_console`] runs:
/// `VICTORY_TEST_GUARD_PROGRAMS`, 40 by default.
fn programs() -> u64 {
    std::env::var("VICTORY_TEST_GUARD_PROGRAMS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(40)
}

#[test]
fn random_programs_match_the_console() {
    let Some(mut g) = Gpu::new() else { return };
    let mut refused: BTreeMap<String, u32> = BTreeMap::new();
    let (mut ran, mut after) = (0, 0);
    for wave64 in [false, true] {
        for seed in 0..programs() {
            let p = random(seed * 2 + u64::from(wave64), wave64);
            after += u32::from(reads_after_a_loop(&p, &mut false));
            match g.check(&p, wave64) {
                Ok(()) => ran += 1,
                Err(why) => *refused.entry(why).or_default() += 1,
            }
        }
    }
    eprintln!("ran {ran} ({after} read lanes or VCC after a loop), refused {refused:?}");
    assert!(
        ran as u64 * 10 >= programs() * 2 * 9,
        "most translate: {refused:?}"
    );
}
