//! A scalar register that holds a lane mask on one path and data on another, joined where lanes
//! went different ways (an EXEC skip over an arm) and read as data after it: GFX10 programs of
//! our own run on Metal and checked lane by lane against what the console computes.
//!
//! On the console the register is the wave's: after `s_cbranch_execz` over an arm, it holds what
//! the arm wrote whenever any lane ran the arm, in every lane, and what it held before the branch
//! only when no lane did. The translation follows each lane on its own path, so a lane that
//! skipped the arm must still read the arm's value (`Lower::wave_join_number`).
//!
//! [`model`] is the console wave (one PC, EXEC, one register pair `s[30:31]`), the model of
//! `guard_tests.rs` (#28) cut to what these programs use and given the scalar register;
//! [`random`] programs mix arms with and without skips, else arms, loops whose lanes leave at
//! different iterations, compares written to `s[30:31]` (directly or through VCC), data written
//! there, and reads of it as data and as a mask, in 32- and 64-lane waves. Half of them also hold
//! values the translation gives up on ([`Node::GiveUp`]) in some lanes and write the register's
//! reads into data VGPRs, which later guarded writes keep in the lanes outside them: those lanes
//! must hold the value from before. A program with a value given up on and not written over at once
//! runs with `VICTORY_REFUSE_UNKNOWN_KEPT_LANES`'s option: reading a lane given up on must then be
//! refused (without it the translation reads 0 there, a known gap).
//! Skipped without the Metal Shader Converter.

use super::addr_tests::{CANARY, Fixture, VA_A, dispatch, halves, title, try_translate_wave};
use crate::native::shaders;
use crate::native::title::Title;
use std::collections::BTreeMap;
use victory_metal::metal::Metal;

/// Pool offset of `dst` (`s[2:3]`), at `VA_A + 0x4_0000`.
const DST: usize = 0x6_0000;
/// Byte offsets from `dst`: the final VGPRs (256 bytes each), each store site's (256 bytes each).
const FINAL: u32 = 0;
const SITES: u32 = 0x800;
const WORDS: usize = 0x4000 / 4;
/// Store sites, 256 bytes each from `SITES`.
const SITE_COUNT: u32 = (0x4000 - SITES) / 256;

const EXEC: u32 = 126;
const VCC: u32 = 106;
/// The joined register (`s[30:31]` in a 64-lane wave).
const S: u32 = 30;
/// `v7`: the lane's byte offset; `v8`: a store's address; `v14`: what a read of the register
/// stores.
const V_LANE4: u32 = 7;
const V_ADDR: u32 = 8;
const V_READ: u32 = 14;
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
    Xor,
    MaxU,
    Shl,
}

#[derive(Clone, Copy, Debug)]
enum CmpOp {
    Lt,
    Eq,
    Le,
    Gt,
}

type Cmp = (CmpOp, Src, u32);

#[derive(Clone, Debug)]
enum Node {
    /// `dst = op(src0, v[src1])`.
    Valu(BinOp, u32, Src, u32),
    /// A compare, `s_and_saveexec`, the arm, and for an else `s_andn2 exec, saved, exec` and its
    /// arm, then `s_or exec, exec, saved`; `skip`s are `s_cbranch_execz` over an arm.
    If {
        cmp: Cmp,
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
    /// `v_cmp_* s[30:31], src0, v[src1]` (VOP3): the lanes on where it holds.
    SetMask(Cmp),
    /// `v_cmp_* vcc, src0, v[src1]` then `s_mov s[30:31], vcc`.
    SetMaskVcc(Cmp),
    /// `s_mov_b32 s30, lo` (and `s_mov_b32 s31, hi` in a 64-lane wave).
    SetData(u32, u32),
    /// `v_mov_b32 v[dst], s30` (`s31` if `high`, in a 64-lane wave), stored at a site of its
    /// own. `dst` is `v14` or a data VGPR, which the lanes outside a later guarded write keep.
    ReadData { site: u32, high: bool, dst: u32 },
    /// `s_and s[32:33], s[30:31], exec`, read by nothing: the register used as a mask (so the
    /// structurisation takes its joins as masks), with nothing to observe (what each lane's bit
    /// of it is after a skip is not what these programs test).
    UseMask,
    /// `s_cmp_eq_u32 s0, 0` (`s_cmp_lg_u32` if not `taken`; `s0` is 0) and `s_cbranch_scc1` to
    /// the end of the arm it is in: an early exit every lane takes alike, or none does. Only at
    /// the top of an if's skipped arm that has no else (in an arm with no skip it makes a join
    /// every lane takes alike, after which the translation may hold the register as data, and
    /// a later join with data is then taken per lane: not what these programs test).
    Leave(bool),
    /// `v_lerp_u8 v[dst], v[a], v[b], 0`, which the translation gives up on: what the lanes on
    /// hold in `dst` is unknown to it, and the lanes off keep what they held. A program that
    /// then reads an unknown lane (a store, a compare, the final stores) must be refused.
    GiveUp(u32, u32, u32),
}

// ---- encoding (GFX10) ----

fn src9(s: Src) -> u32 {
    match s {
        Src::V(v) => 256 + v,
        Src::K(k) => 128 + k,
    }
}

fn cmp_op(op: CmpOp) -> u32 {
    match op {
        CmpOp::Lt => 0xC1,
        CmpOp::Eq => 0xC2,
        CmpOp::Le => 0xC3,
        CmpOp::Gt => 0xC4,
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
    fn vopc(&mut self, (op, src0, src1): Cmp) {
        self.w
            .push(0x7C00_0000 | cmp_op(op) << 17 | src1 << 9 | src9(src0));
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
    fn store_at(&mut self, offset: u32, v: u32) {
        self.vop2_literal(0x25, V_ADDR, offset, V_LANE4); // v_add_nc_u32 v8, offset, v7
        // global_store_dword v8, v, s[2:3]
        self.w
            .extend([0xDC00_8000 | 0x1C << 18, V_ADDR | v << 8 | 2 << 16]);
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
                    BinOp::MaxU => 0x14,
                    BinOp::Shl => 0x1A,
                    BinOp::Xor => 0x1D,
                    BinOp::Add => 0x25,
                };
                self.vop2(op, dst, src9(src0), src1);
            }
            Node::If {
                cmp,
                skip,
                then,
                els,
            } => {
                self.vopc(*cmp);
                self.sop1(AND_SAVEEXEC, saved, VCC);
                let over = skip.then(|| self.branch(8)); // s_cbranch_execz
                let mut leaves = Vec::new();
                for n in then {
                    if let &Node::Leave(taken) = n {
                        self.w.push(if taken { 0xBF06_8000 } else { 0xBF07_8000 });
                        leaves.push(self.branch(5)); // s_cbranch_scc1
                    } else {
                        self.node(n, depth + 1);
                    }
                }
                for at in over.into_iter().chain(leaves) {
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
                self.vopc((CmpOp::Le, Src::V(limit), count)); // vcc: limit <= count, leaving
                self.sop2(ANDN2, EXEC, EXEC, VCC);
                let back = self.branch(9); // s_cbranch_execnz
                self.w[back] |= (head as i32 - back as i32 - 1) as u32 & 0xFFFF;
                self.sop2(OR, EXEC, EXEC, saved);
            }
            &Node::Store(v, site) => self.store_at(SITES + site * 256, v),
            &Node::SetMask((op, src0, src1)) => {
                // v_cmp_* s30, src0, v[src1] (VOP3, a pair in wave64).
                self.w.extend([
                    0xD400_0000 | cmp_op(op) << 16 | S,
                    src9(src0) | (256 + src1) << 9,
                ]);
            }
            &Node::SetMaskVcc(cmp) => {
                self.vopc(cmp);
                self.sop1(MOV, S, VCC);
            }
            &Node::SetData(lo, hi) => {
                self.w.extend([0xBE80_03FF | S << 16, lo]); // s_mov_b32 s30, lo
                if self.wave64 {
                    self.w.extend([0xBE80_03FF | (S + 1) << 16, hi]); // s_mov_b32 s31, hi
                }
            }
            &Node::ReadData { site, high, dst } => {
                self.vop1(0x01, dst, S + u32::from(high && self.wave64));
                self.store_at(SITES + site * 256, dst);
            }
            &Node::GiveUp(dst, a, b) => {
                // `v_lerp_u8` (VOP3 0x14D), src2 the inline 0.
                self.w
                    .extend([0xD54D_0000 | dst, (256 + a) | (256 + b) << 9 | 128 << 18]);
            }
            Node::Leave(_) => unreachable!("an early exit is only at the top of an arm"),
            Node::UseMask => {
                const AND: (u32, u32) = (0x0E, 0x0F);
                self.sop2(AND, S + 2, S, EXEC);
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
    /// `s[30:31]`, the low dword first.
    s: u64,
    wave64: bool,
    v: Vec<Vec<u32>>,
    /// Per VGPR and lane: holds a value made from a [`Node::GiveUp`].
    unknown: Vec<Vec<bool>>,
    /// `s[30:31]` is a compare of an unknown lane.
    s_unknown: bool,
    /// Something read an unknown lane: the translation must refuse the program.
    poisoned: bool,
    mem: BTreeMap<u32, u32>,
}

/// What the console stores, or `None` where the program reads a lane the translation cannot know
/// (it must then refuse it).
fn model(nodes: &[Node], wave64: bool) -> Option<BTreeMap<u32, u32>> {
    let lanes = if wave64 { 64 } else { 32 };
    let mut w = Wave {
        lanes,
        exec: if wave64 {
            u64::MAX
        } else {
            u64::from(u32::MAX)
        },
        vcc: 0,
        s: 0,
        wave64,
        v: vec![vec![0; lanes as usize]; 16],
        unknown: vec![vec![false; lanes as usize]; 16],
        s_unknown: false,
        poisoned: false,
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
            w.poisoned |= w.unknown[v as usize][l as usize];
            w.mem
                .insert(FINAL + (v - 1) * 256 + l * 4, w.v[v as usize][l as usize]);
        }
    }
    (!w.poisoned).then_some(w.mem)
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
    fn unknown(&self, s: Src, l: u32) -> bool {
        match s {
            Src::V(v) => self.unknown[v as usize][l as usize],
            Src::K(_) => false,
        }
    }
    /// Whether a compare reads an unknown lane.
    fn cmp_unknown(&self, (_, a, b): Cmp) -> bool {
        self.active()
            .into_iter()
            .any(|l| self.unknown(a, l) || self.unknown[b as usize][l as usize])
    }
    /// A compare's mask: the lanes on where it holds.
    fn cmp(&self, (op, a, b): Cmp) -> u64 {
        let mut m = 0;
        for l in self.active() {
            let (x, y) = (self.src(a, l), self.v[b as usize][l as usize]);
            let t = match op {
                CmpOp::Lt => x < y,
                CmpOp::Eq => x == y,
                CmpOp::Le => x <= y,
                CmpOp::Gt => x > y,
            };
            m |= u64::from(t) << l;
        }
        m
    }
    /// A mask written to `s[30:31]`: only `s30` in a 32-lane wave.
    fn set_mask(&mut self, m: u64) {
        self.s = if self.wave64 {
            m
        } else {
            self.s & !u64::from(u32::MAX) | m
        };
    }
    fn run(&mut self, nodes: &[Node]) {
        for n in nodes {
            match n {
                &Node::Valu(op, dst, a, b) => {
                    for l in self.active() {
                        self.unknown[dst as usize][l as usize] =
                            self.unknown(a, l) || self.unknown[b as usize][l as usize];
                        let (x, y) = (self.src(a, l), self.v[b as usize][l as usize]);
                        self.v[dst as usize][l as usize] = match op {
                            BinOp::Add => x.wrapping_add(y),
                            BinOp::Xor => x ^ y,
                            BinOp::MaxU => x.max(y),
                            BinOp::Shl => y << (x & 31),
                        };
                    }
                }
                Node::If {
                    cmp,
                    skip,
                    then,
                    els,
                } => {
                    self.poisoned |= self.cmp_unknown(*cmp);
                    self.vcc = self.cmp(*cmp);
                    let saved = self.exec;
                    self.exec = saved & self.vcc;
                    // A skip leaves the arm's scalar writes undone when no lane is on.
                    if !*skip || self.exec != 0 {
                        let left = then.iter().position(|n| matches!(n, Node::Leave(true)));
                        self.run(&then[..left.unwrap_or(then.len())]);
                    }
                    if let Some((skip, els)) = els {
                        self.exec = saved & !self.exec;
                        if !*skip || self.exec != 0 {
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
                        self.poisoned |= self.unknown[v as usize][l as usize];
                        self.mem
                            .insert(SITES + site * 256 + l * 4, self.v[v as usize][l as usize]);
                    }
                }
                &Node::SetMask(cmp) => {
                    self.s_unknown = self.cmp_unknown(cmp);
                    let m = self.cmp(cmp);
                    self.set_mask(m);
                }
                &Node::SetMaskVcc(cmp) => {
                    self.s_unknown = self.cmp_unknown(cmp);
                    self.vcc = self.cmp(cmp);
                    self.set_mask(self.vcc);
                }
                &Node::SetData(lo, hi) => {
                    let hi = if self.wave64 {
                        hi
                    } else {
                        (self.s >> 32) as u32
                    };
                    self.s = u64::from(hi) << 32 | u64::from(lo);
                    self.s_unknown = false;
                }
                &Node::ReadData { site, high, dst } => {
                    let x = (self.s >> if high && self.wave64 { 32 } else { 0 }) as u32;
                    self.poisoned |=
                        self.s_unknown && !(high && !self.wave64) && !self.active().is_empty();
                    for l in self.active() {
                        self.v[dst as usize][l as usize] = x;
                        self.unknown[dst as usize][l as usize] = false;
                        self.mem.insert(SITES + site * 256 + l * 4, x);
                    }
                }
                &Node::GiveUp(dst, ..) => {
                    for l in self.active() {
                        self.unknown[dst as usize][l as usize] = true;
                    }
                }
                Node::UseMask | Node::Leave(_) => {}
            }
        }
    }
}

// ---- running ----

struct Gpu {
    t: Title<Metal>,
    f: Fixture,
    /// Translate with `refuse_unknown_kept_lanes` (`VICTORY_REFUSE_UNKNOWN_KEPT_LANES=1`): a read
    /// of lanes a guarded write kept from a value given up on is refused, not 0.
    strict: bool,
}

impl Gpu {
    fn new() -> Option<Gpu> {
        let t = title()?;
        let f = Fixture::new(&t);
        Some(Gpu {
            t,
            f,
            strict: false,
        })
    }

    /// `nodes` run on the GPU: the words of `dst` the program wrote (by byte offset), or why the
    /// translation refused it.
    fn run(&mut self, nodes: &[Node], wave64: bool) -> Result<BTreeMap<u32, u32>, String> {
        let words = assemble(nodes, wave64);
        let lanes = if wave64 { 64 } else { 32 };
        let options = victory_shader::emit::Options {
            refuse_unknown_kept_lanes: self.strict,
            ..shaders::options()
        };
        let cs =
            try_translate_wave(&words, 5, 0, lanes, wave64, options).map_err(|e| e.to_string())?;
        self.f.put(DST, &[CANARY; WORDS]);
        let [c, d] = halves(VA_A + 0x4_0000);
        dispatch(&mut self.t, &cs, &[0, 0, c, d, 0], false);
        assert_eq!(self.t.shaders.refusals(), 0, "{:?}", self.t.shaders.refused);
        let got = self.f.get(DST, WORDS);
        Ok((0..WORDS as u32)
            .map(|i| (i * 4, got[i as usize]))
            .filter(|&(_, x)| x != CANARY)
            .collect())
    }

    fn check(&mut self, nodes: &[Node], wave64: bool) -> Result<(), String> {
        let want = model(nodes, wave64);
        let got = self.run(nodes, wave64)?;
        let Some(mut want) = want else {
            // Without the switch such a program reads 0 there (the known gap): not checked.
            if !self.strict {
                return Ok(());
            }
            panic!(
                "wave{} {nodes:?}: translated, though it reads a lane of a value given up on",
                if wave64 { 64 } else { 32 }
            );
        };
        // A word written with the canary's own value reads as not written (a mask can be it).
        want.retain(|_, v| *v != CANARY);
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

/// Lanes below `n`.
fn below(n: u32) -> Cmp {
    (CmpOp::Gt, Src::K(n), 0)
}

/// Data in `s[30:31]`, an arm over lanes below `arm` (skipped when none is on) that writes the
/// mask of lanes below `mask` there, and after it each dword read as data (stored at sites 0
/// and 1) and the register used as a mask; `mask_first` swaps the two writes (the mask before the
/// branch, the data in the arm).
fn skip_join(arm: u32, mask: u32, via_vcc: bool, mask_first: bool) -> Vec<Node> {
    let data = Node::SetData(0x5A5A_0F0F, 0x1234_5678);
    let mask = if via_vcc {
        Node::SetMaskVcc(below(mask))
    } else {
        Node::SetMask(below(mask))
    };
    let (before, inside) = if mask_first {
        (mask, data)
    } else {
        (data, mask)
    };
    vec![
        before,
        Node::If {
            cmp: below(arm),
            skip: true,
            then: vec![Node::Valu(BinOp::Add, 3, Src::K(1), 3), inside],
            els: None,
        },
        Node::ReadData {
            site: 0,
            high: false,
            dst: V_READ,
        },
        Node::ReadData {
            site: 1,
            high: true,
            dst: V_READ,
        },
        Node::UseMask,
    ]
}

#[test]
fn lanes_that_skipped_the_arm_read_what_the_arm_left() {
    let Some(mut g) = Gpu::new() else { return };
    for wave64 in [false, true] {
        let lanes = if wave64 { 64 } else { 32 };
        for via_vcc in [false, true] {
            // Lanes below 20 run the arm (below 40 in 64 lanes: both host halves), whose compare
            // holds below 8: every lane reads that mask's number, the skipping ones too.
            let arm = if wave64 { 40 } else { 20 };
            let p = skip_join(arm, 8, via_vcc, false);
            g.check(&p, wave64).unwrap();
            let got = g.run(&p, wave64).unwrap();
            for l in 0..lanes {
                assert_eq!(got[&(SITES + l * 4)], 0xFF, "lane {l}");
                if wave64 {
                    assert_eq!(got[&(SITES + 256 + l * 4)], 0, "high dword, lane {l}");
                }
            }
            // No lane runs the arm: the data stays, in every lane.
            let p = skip_join(0, 8, via_vcc, false);
            g.check(&p, wave64).unwrap();
            let got = g.run(&p, wave64).unwrap();
            for l in 0..lanes {
                assert_eq!(got[&(SITES + l * 4)], 0x5A5A_0F0F, "lane {l}");
            }
        }
    }
}

#[test]
fn lanes_that_skipped_an_arm_writing_data_read_that_data() {
    let Some(mut g) = Gpu::new() else { return };
    for wave64 in [false, true] {
        let lanes = if wave64 { 64 } else { 32 };
        for arm in [0, 5, lanes] {
            let p = skip_join(arm, 8, false, true);
            g.check(&p, wave64).unwrap();
            let got = g.run(&p, wave64).unwrap();
            let want = if arm == 0 { 0xFF } else { 0x5A5A_0F0F };
            for l in 0..lanes {
                assert_eq!(got[&(SITES + l * 4)], want, "arm {arm}, lane {l}");
            }
        }
    }
}

#[test]
fn an_arm_with_its_own_branches_leaves_its_value_to_lanes_that_skipped_it() {
    let Some(mut g) = Gpu::new() else { return };
    for wave64 in [false, true] {
        // The arm (lanes below 12) holds an if/else of its own, each part skipped when empty,
        // the else part writing the mask: the outer skip's lanes read what the arm left.
        let p = vec![
            Node::SetData(7, 9),
            Node::If {
                cmp: below(12),
                skip: true,
                then: vec![Node::If {
                    cmp: below(4),
                    skip: true,
                    then: vec![Node::SetData(3, 4)],
                    els: Some((true, vec![Node::SetMask(below(10))])),
                }],
                els: None,
            },
            Node::ReadData {
                site: 0,
                high: false,
                dst: V_READ,
            },
            Node::UseMask,
        ];
        g.check(&p, wave64).unwrap();
    }
}

#[test]
fn lanes_that_skipped_an_arm_left_early_read_what_it_left_there() {
    let Some(mut g) = Gpu::new() else { return };
    for wave64 in [false, true] {
        for taken in [false, true] {
            // The arm writes the mask, leaves (or not) on a value the same in every lane, then
            // writes data: the lanes that skipped it read where the wave left it.
            let p = vec![
                Node::SetData(7, 9),
                Node::If {
                    cmp: below(12),
                    skip: true,
                    then: vec![
                        Node::SetMask(below(10)),
                        Node::Leave(taken),
                        Node::SetData(3, 4),
                    ],
                    els: None,
                },
                Node::UseMask,
                Node::ReadData {
                    site: 0,
                    high: false,
                    dst: V_READ,
                },
            ];
            g.check(&p, wave64).unwrap();
            let got = g.run(&p, wave64).unwrap();
            let want = if taken { 0x3FF } else { 3 };
            for l in 0..if wave64 { 64 } else { 32 } {
                assert_eq!(got[&(SITES + l * 4)], want, "taken {taken}, lane {l}");
            }
        }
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
        if self.below(3) == 0 {
            Src::K(self.below(65))
        } else {
            Src::V(self.data())
        }
    }
    fn cmp(&mut self) -> Cmp {
        let op = [CmpOp::Lt, CmpOp::Eq, CmpOp::Le, CmpOp::Gt][self.below(4) as usize];
        // Against the lane index or data: some lanes each way.
        if self.below(2) == 0 {
            (op, Src::K(self.below(65)), 0)
        } else {
            let (a, b) = (self.data(), self.data());
            (op, Src::V(a), b)
        }
    }
}

/// What `s[30:31]` holds, as the structurisation sees it: data, or a lane mask (a compare, or a
/// join with a mask on one edge).
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Data,
    Mask,
}

struct Gen {
    rng: Rng,
    sites: u32,
    loops: u32,
    kind: Kind,
    writes: u32,
    /// The program has [`Node::GiveUp`]s.
    give_ups: bool,
    /// Bit `v`: data VGPR `v` may hold a value given up on in some lane. Compares read none of
    /// them, so where lanes go never depends on one (the model could not say where they go).
    tainted: u32,
    /// Loops the node is in. A compare there reads only the lane index where the program has
    /// `GiveUp`s: a register a later node of the body taints is read again on the next iteration.
    in_loop: u32,
}

impl Gen {
    /// `frozen`: nothing in it writes the register (see [`Gen::arm`]).
    fn body(&mut self, depth: u32, frozen: bool) -> Vec<Node> {
        let n = 1 + self.rng.below(4);
        let mut nodes = Vec::new();
        for _ in 0..n {
            self.node(depth, frozen, &mut nodes);
        }
        nodes
    }

    /// An arm. Where some lanes skip it (`skip`), a join follows whose edges the translation
    /// takes for each lane on its own path, and only a join of a mask and data is what these
    /// programs test. The console compiler never joins two values both paths write in an SGPR
    /// (it keeps such a value in a VGPR), and the translation takes those per lane, as it takes a
    /// value a lane that leaves a loop early held in its last iteration. So an arm that changes
    /// the register leaves it of the other kind than it found, every lane reads the join right
    /// after it (no edge goes unread), at most one arm of an if/else writes, and nothing in a
    /// loop does.
    fn arm(&mut self, depth: u32, frozen: bool, skip: bool, leave: bool) -> (Vec<Node>, bool) {
        let (entry, writes) = (self.kind, self.writes);
        let mut nodes = self.body(depth + 1, frozen);
        // An early exit, taken or not, somewhere in the arm.
        if leave && self.rng.below(3) == 0 {
            let at = self.rng.below(nodes.len() as u64 + 1) as usize;
            nodes.insert(at, Node::Leave(self.rng.below(2) == 0));
        }
        let changed = self.writes != writes;
        if skip && changed {
            if self.kind == entry {
                nodes.push(self.write(if entry == Kind::Data {
                    Kind::Mask
                } else {
                    Kind::Data
                }));
            }
            // The join holds a mask on one edge.
            self.kind = Kind::Mask;
        }
        (nodes, skip && changed)
    }

    /// A read of the register as data, at a site of its own while one is left, into `v14` or a
    /// data VGPR (which a later guarded write then keeps in the lanes outside it).
    fn read(&mut self, depth: u32) -> Option<Node> {
        (self.sites < SITE_COUNT).then(|| {
            self.sites += 1;
            let high = self.rng.below(3) == 0;
            let dst = if self.rng.below(2) == 0 {
                V_READ
            } else {
                self.rng.data()
            };
            if dst != V_READ {
                self.written(depth, dst, 0);
            }
            Node::ReadData {
                site: self.sites - 1,
                high,
                dst,
            }
        })
    }

    fn write(&mut self, kind: Kind) -> Node {
        self.writes += 1;
        self.kind = kind;
        match kind {
            Kind::Data => Node::SetData(self.rng.next() as u32, self.rng.next() as u32),
            Kind::Mask if self.rng.below(2) == 0 => Node::SetMask(self.cmp()),
            Kind::Mask => Node::SetMaskVcc(self.cmp()),
        }
    }

    /// A compare that reads no register [`Gen::tainted`] can reach.
    fn cmp(&mut self) -> Cmp {
        let cmp = self.rng.cmp();
        let reads = match cmp {
            (_, Src::V(a), b) => 1 << a | 1 << b,
            (_, Src::K(_), b) => 1 << b,
        };
        if self.give_ups && self.in_loop > 0 || reads & self.tainted != 0 {
            (cmp.0, Src::K(self.rng.below(65)), 0)
        } else {
            cmp
        }
    }

    fn taint(&self, s: Src) -> u32 {
        match s {
            Src::V(v) => self.tainted & 1 << v,
            Src::K(_) => 0,
        }
    }

    /// [`Gen::tainted`] after `dst` is written from `from` in the lanes on: all of them at depth
    /// 0, some of them (the others keep what they held) deeper.
    fn written(&mut self, depth: u32, dst: u32, from: u32) {
        let kept = if depth == 0 {
            0
        } else {
            self.tainted & 1 << dst
        };
        self.tainted = self.tainted & !(1 << dst) | kept | if from != 0 { 1 << dst } else { 0 };
    }

    fn node(&mut self, depth: u32, frozen: bool, out: &mut Vec<Node>) {
        let n = match self.rng.below(100) {
            0..=24 if depth < 3 => {
                let cmp = self.cmp();
                let r = &mut self.rng;
                let skip = r.below(4) != 0;
                let els = (r.below(3) == 0).then_some(r.below(4) != 0);
                // Which arm of an if/else may write.
                let else_writes = r.below(2) == 0;
                let then_frozen = frozen || els.is_some() && else_writes;
                let (then, joined) = self.arm(depth, then_frozen, skip, skip && els.is_none());
                let els = els.map(|s| (s, self.arm(depth, frozen || !else_writes, s, false)));
                let joined = joined || els.as_ref().is_some_and(|e| e.1.1);
                out.push(Node::If {
                    cmp,
                    skip,
                    then,
                    els: els.map(|(s, (e, _))| (s, e)),
                });
                // Every lane reads the join, as data and as a mask (so the structurisation
                // takes it as one).
                if joined {
                    out.push(Node::UseMask);
                    if let Some(read) = self.read(depth) {
                        out.push(read);
                    }
                }
                return;
            }
            25..=29 if depth < 3 && self.loops < 2 => {
                self.loops += 1;
                let (k, add) = (self.loops - 1, self.rng.below(4));
                self.in_loop += 1;
                let body = self.body(depth + 1, true);
                self.in_loop -= 1;
                Node::Loop { k, add, body }
            }
            30..=34 if self.sites < SITE_COUNT => {
                self.sites += 1;
                Node::Store(self.rng.data(), self.sites - 1)
            }
            35..=46 if !frozen => self.write(Kind::Mask),
            47..=55 if !frozen => self.write(Kind::Data),
            56..=69 if self.sites < SITE_COUNT => self.read(depth).expect("a site left"),
            70..=74 => Node::UseMask,
            // A value given up on under this guard, mostly written over under the same guard
            // right after (what later guarded writes then keep outside their own guards is the
            // value from before it); else its lanes stay unknown.
            75..=77 if self.give_ups => {
                let r = &mut self.rng;
                let (dst, a, b) = (r.data(), r.data(), r.data());
                out.push(Node::GiveUp(dst, a, b));
                if r.below(3) == 0 {
                    self.written(depth, dst, 1);
                    return;
                }
                let op = [BinOp::Add, BinOp::Xor, BinOp::MaxU, BinOp::Shl][r.below(4) as usize];
                let other = |r: &mut Rng| 1 + (dst + r.below(u64::from(DATA) - 1)) % DATA;
                let src = if r.below(3) == 0 {
                    Src::K(r.below(65))
                } else {
                    Src::V(other(r))
                };
                let b = other(r);
                let from = self.taint(src) | self.tainted & 1 << b;
                self.written(depth, dst, from);
                out.push(Node::Valu(op, dst, src, b));
                return;
            }
            _ => {
                let r = &mut self.rng;
                let op = [BinOp::Add, BinOp::Xor, BinOp::MaxU, BinOp::Shl][r.below(4) as usize];
                let (dst, src, b) = (r.data(), r.src(), r.data());
                let from = self.taint(src) | self.tainted & 1 << b;
                self.written(depth, dst, from);
                Node::Valu(op, dst, src, b)
            }
        };
        out.push(n);
    }
}

/// A random program of seed `seed`: data in `s[30:31]` first, so nothing reads it unwritten.
fn random(seed: u64) -> Vec<Node> {
    let mut g = Gen {
        rng: Rng(seed),
        sites: 0,
        loops: 0,
        kind: Kind::Data,
        writes: 0,
        give_ups: false,
        tainted: 0,
        in_loop: 0,
    };
    g.give_ups = g.rng.below(2) == 0;
    let mut nodes = vec![g.write(Kind::Data)];
    let n = 3 + g.rng.below(6);
    for _ in 0..n {
        g.node(0, false, &mut nodes);
    }
    nodes
}

/// Whether some [`Node::GiveUp`] is not followed at once by a write of its register (in the same
/// lanes).
fn uncovered(nodes: &[Node]) -> bool {
    nodes.iter().enumerate().any(|(k, n)| match n {
        &Node::GiveUp(dst, ..) => {
            !matches!(nodes.get(k + 1), Some(&Node::Valu(_, d, ..)) if d == dst)
        }
        Node::If { then, els, .. } => {
            uncovered(then) || els.as_ref().is_some_and(|e| uncovered(&e.1))
        }
        Node::Loop { body, .. } => uncovered(body),
        _ => false,
    })
}

/// How many random programs of each wave size [`random_programs_match_the_console`] runs:
/// `VICTORY_TEST_MASK_JOIN_PROGRAMS`, 40 by default.
fn programs() -> u64 {
    std::env::var("VICTORY_TEST_MASK_JOIN_PROGRAMS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(40)
}

#[test]
fn random_programs_match_the_console() {
    let Some(mut g) = Gpu::new() else { return };
    let mut refused: BTreeMap<String, u32> = BTreeMap::new();
    let mut ran = 0;
    for wave64 in [false, true] {
        for seed in 0..programs() {
            let seed = seed * 2 + u64::from(wave64);
            let p = random(seed);
            // A value given up on and not written over at once is read as 0 without the switch.
            g.strict = uncovered(&p);
            let checked =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| g.check(&p, wave64)));
            let checked = checked.unwrap_or_else(|e| {
                eprintln!("seed {seed}");
                std::panic::resume_unwind(e)
            });
            match checked {
                Ok(()) => ran += 1,
                // What it was refused for, past the offset; whether it reads a given-up lane.
                Err(why) => {
                    let why = why.split_once(": ").map_or(why.as_str(), |w| w.1);
                    let must = model(&p, wave64).is_none();
                    *refused.entry(format!("{why} (must {must})")).or_default() += 1;
                }
            }
        }
    }
    eprintln!("ran {ran}, refused {refused:?}");
    assert!(
        ran as u64 * 2 >= programs() * 2,
        "half translate: {refused:?}"
    );
}

/// An `if` over the lanes below `n`.
fn below_if(n: u32, skip: bool, then: Vec<Node>) -> Node {
    Node::If {
        cmp: below(n),
        skip,
        then,
        els: None,
    }
}

#[test]
fn lanes_outside_a_guarded_write_keep_what_they_held_before_a_value_given_up_on() {
    let Some(mut g) = Gpu::new() else { return };
    // `v1` given up on in the lanes below 16, then written there again: the lanes from 16 hold
    // `v1`'s first value, which the translation gave as 0.
    let again = || {
        vec![
            Node::GiveUp(1, 2, 3),
            Node::Valu(BinOp::Add, 1, Src::K(1), 2),
        ]
    };
    let programs = [
        vec![below_if(16, false, again())],
        // Written again in more lanes: those from 20 keep the first value.
        vec![
            below_if(16, false, vec![Node::GiveUp(1, 2, 3)]),
            below_if(20, false, vec![Node::Valu(BinOp::Add, 1, Src::K(1), 2)]),
        ],
        vec![below_if(16, true, again())],
        // A guarded write in between, of another register.
        vec![below_if(
            16,
            true,
            vec![
                Node::GiveUp(1, 2, 3),
                below_if(8, true, vec![Node::Valu(BinOp::Add, 4, Src::K(1), 2)]),
                Node::Valu(BinOp::Add, 1, Src::K(1), 2),
            ],
        )],
        // Each iteration of a loop whose lanes leave at different ones.
        vec![Node::Loop {
            k: 0,
            add: 1,
            body: vec![below_if(16, true, again())],
        }],
    ];
    for wave64 in [false, true] {
        for p in &programs {
            g.check(p, wave64).unwrap();
        }
    }
}

#[test]
fn a_lane_given_up_on_and_read_is_refused_with_the_switch() {
    let Some(mut g) = Gpu::new() else { return };
    g.strict = true;
    let programs = [
        // Read by the final stores.
        vec![below_if(16, false, vec![Node::GiveUp(1, 2, 3)])],
        // Written again in fewer lanes: 8 to 15 hold it.
        vec![
            below_if(16, true, vec![Node::GiveUp(1, 2, 3)]),
            below_if(8, true, vec![Node::Valu(BinOp::Add, 1, Src::K(1), 2)]),
        ],
        // Read by a write under the same guard.
        vec![below_if(
            16,
            false,
            vec![
                Node::GiveUp(3, 2, 3),
                Node::Valu(BinOp::Add, 2, Src::V(3), 5),
            ],
        )],
    ];
    for wave64 in [false, true] {
        for p in &programs {
            // Refused, or (never here) the console's values: `check` panics on any other.
            assert!(g.check(p, wave64).is_err(), "{p:?}");
        }
    }
}
