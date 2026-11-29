//! SGPR pairs swapped by three `s_xor_b64` whose dwords hold lane masks and data, in any mix,
//! read as data, as masks and through the swap's SCC: GFX10 programs of our own run on Metal and
//! checked lane by lane against what the console computes.
//!
//! The console compiler swaps two SGPR pairs with three 64-bit XORs whatever their dwords hold.
//! In a 32-lane program a mask is one dword, so a pair can hold a mask in one dword and data in
//! the other, and the swap's last XORs give each back on its own (`Lower::mixed_swap`).
//!
//! [`Wave`] is the console wave (EXEC, VCC, SCC, the SGPRs these programs use), cut from the
//! model of `mask_join_tests.rs` (#40) to what these programs use and given the pairs; [`random`]
//! programs write compares and data to four pairs, swap them (64- and 32-bit), and read them as
//! data, as masks (`v_cndmask`), as counts (`s_bcnt1`) and through SCC (`s_cselect`, 32-lane
//! waves only, see [`Gen::node`]), at the top level and in arms some lanes skip, in 32- and
//! 64-lane waves.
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
const SITE_COUNT: u32 = (0x4000 - SITES) / 256;

const EXEC: u32 = 126;
const VCC: u32 = 106;
/// The pairs swapped: `s[20:21]` to `s[26:27]`.
const PAIRS: u32 = 20;
/// Where a count or SCC read goes before it is stored.
const S_OUT: u32 = 40;
/// `v7`: the lane's byte offset; `v8`: a store's address; `v14`: what a read stores.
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
enum CmpOp {
    Lt,
    Eq,
    Le,
    Gt,
}

type Cmp = (CmpOp, Src, u32);

#[derive(Clone, Debug)]
enum Node {
    /// `v_add_nc_u32 dst, src0, v[src1]`.
    Add(u32, Src, u32),
    /// `v_cmp_*` (VOP3) into `s[r]` (the pair `s[r:r+1]` in a 64-lane wave).
    SetMask(u32, Cmp),
    /// `s_mov_b32 s[r], k`.
    SetData(u32, u32),
    /// Three `s_xor_b64` swapping `s[a:a+1]` and `s[b:b+1]`.
    Swap64(u32, u32),
    /// Three `s_xor_b32` swapping `s[a]` and `s[b]`.
    Swap32(u32, u32),
    /// `s_cselect_b32 s40, 1, 2` on the last swap's SCC, then stored.
    Scc(u32),
    /// `v_mov_b32 v14, s[r]`, stored.
    Read(u32, u32),
    /// `v_cndmask_b32 v14, 0, 1, s[r]` (the pair in a 64-lane wave), stored.
    Bit(u32, u32),
    /// `s_bcnt1_i32_b32 s40, s[r]` (`_b64` of the pair in a 64-lane wave), stored.
    Count(u32, u32),
    /// A compare, `s_and_saveexec_b32 s10, vcc`, optionally `s_cbranch_execz` over the arm, the
    /// arm (no scalar writes), `s_or exec, exec, s10`.
    If {
        cmp: Cmp,
        skip: bool,
        then: Vec<Node>,
    },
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
    fn sop2(&mut self, op: u32, dst: u32, a: u32, b: u32) {
        self.w.push(0x8000_0000 | op << 23 | dst << 16 | b << 8 | a);
    }
    fn store_at(&mut self, offset: u32, v: u32) {
        self.vop2_literal(0x25, V_ADDR, offset, V_LANE4); // v_add_nc_u32 v8, offset, v7
        // global_store_dword v8, v, s[2:3]
        self.w
            .extend([0xDC00_8000 | 0x1C << 18, V_ADDR | v << 8 | 2 << 16]);
    }

    fn node(&mut self, n: &Node) {
        match *n {
            Node::Add(dst, src0, src1) => self.vop2(0x25, dst, src9(src0), src1),
            Node::SetMask(r, (op, src0, src1)) => {
                self.w.extend([
                    0xD400_0000 | cmp_op(op) << 16 | r,
                    src9(src0) | (256 + src1) << 9,
                ]);
            }
            Node::SetData(r, k) => self.w.extend([0xBE80_03FF | r << 16, k]),
            Node::Swap64(a, b) | Node::Swap32(a, b) => {
                let op = if matches!(n, Node::Swap64(..)) {
                    0x13
                } else {
                    0x12
                };
                self.sop2(op, a, a, b);
                self.sop2(op, b, a, b);
                self.sop2(op, a, a, b);
            }
            Node::Scc(site) => {
                self.sop2(0x0A, S_OUT, 129, 130); // s_cselect_b32 s40, 1, 2
                self.w.push(0x7E00_0200 | V_READ << 17 | S_OUT); // v_mov_b32 v14, s40
                self.store_at(SITES + site * 256, V_READ);
            }
            Node::Read(r, site) => {
                self.w.push(0x7E00_0200 | V_READ << 17 | r); // v_mov_b32 v14, s[r]
                self.store_at(SITES + site * 256, V_READ);
            }
            Node::Bit(r, site) => {
                // v_cndmask_b32_e64 v14, 0, 1, s[r]
                self.w
                    .extend([0xD501_0000 | V_READ, 0x80 | 0x81 << 9 | r << 18]);
                self.store_at(SITES + site * 256, V_READ);
            }
            Node::Count(r, site) => {
                let op = if self.wave64 { 0x10 } else { 0x0F };
                self.w.push(0xBE80_0000 | S_OUT << 16 | op << 8 | r); // s_bcnt1_i32
                self.w.push(0x7E00_0200 | V_READ << 17 | S_OUT); // v_mov_b32 v14, s40
                self.store_at(SITES + site * 256, V_READ);
            }
            Node::If {
                cmp: (op, src0, src1),
                skip,
                ref then,
            } => {
                self.w
                    .push(0x7C00_0000 | cmp_op(op) << 17 | src1 << 9 | src9(src0));
                let (saveexec, or) = if self.wave64 {
                    (0x24, 0x11)
                } else {
                    (0x3C, 0x10)
                };
                self.w.push(0xBE80_0000 | 10 << 16 | saveexec << 8 | VCC);
                let over = skip.then(|| {
                    self.w.push(0xBF88_0000); // s_cbranch_execz
                    self.w.len() - 1
                });
                for n in then {
                    self.node(n);
                }
                if let Some(at) = over {
                    self.w[at] |= (self.w.len() - at - 1) as u32;
                }
                self.sop2(or, EXEC, EXEC, 10);
            }
        }
    }
}

/// The data VGPRs' first values.
fn first(v: u32, lane: u32) -> u32 {
    (lane * 0x9E37).wrapping_add(v.wrapping_mul(0x1234_5679)) ^ (v << 20)
}

fn assemble(nodes: &[Node], wave64: bool) -> Vec<u32> {
    let mut a = Asm {
        w: Vec::new(),
        wave64,
    };
    a.vop2(0x1A, V_LANE4, 128 + 2, 0); // v_lshlrev_b32 v7, 2, v0
    a.vop2_literal(0x0B, 15, 0x9E37, 0); // v_mul_u32_u24 v15, 0x9E37, v0
    for v in 1..=DATA {
        a.vop2_literal(0x25, v, v.wrapping_mul(0x1234_5679), 15); // v_add_nc_u32 v, k, v15
        a.vop2_literal(0x1D, v, v << 20, v); // v_xor_b32 v, v << 20, v
    }
    for n in nodes {
        a.node(n);
    }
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
    scc: bool,
    s: BTreeMap<u32, u32>,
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
        scc: false,
        s: BTreeMap::new(),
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
    fn wave64(&self) -> bool {
        self.lanes == 64
    }
    fn active(&self) -> Vec<u32> {
        (0..self.lanes)
            .filter(|&l| self.exec >> l & 1 != 0)
            .collect()
    }
    fn src(&self, s: Src, l: u32) -> u32 {
        match s {
            Src::V(v) => self.v[v as usize][l as usize],
            Src::K(k) => k,
        }
    }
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
    fn sgpr(&self, r: u32) -> u32 {
        self.s[&r]
    }
    /// A mask's lanes: `s[r]`, or the pair in a 64-lane wave.
    fn mask(&self, r: u32) -> u64 {
        let lo = u64::from(self.sgpr(r));
        if self.wave64() {
            lo | u64::from(self.sgpr(r + 1)) << 32
        } else {
            lo
        }
    }
    fn put(&mut self, site: u32, f: impl Fn(&Self, u32) -> u32) {
        for l in self.active() {
            let x = f(self, l);
            self.mem.insert(SITES + site * 256 + l * 4, x);
        }
    }
    fn xor(&mut self, dwords: u32, d: u32, a: u32, b: u32) {
        let mut any = false;
        for k in 0..dwords {
            let x = self.sgpr(a + k) ^ self.sgpr(b + k);
            any |= x != 0;
            self.s.insert(d + k, x);
        }
        self.scc = any;
    }
    fn run(&mut self, nodes: &[Node]) {
        for n in nodes {
            match *n {
                Node::Add(dst, a, b) => {
                    for l in self.active() {
                        let x = self.src(a, l).wrapping_add(self.v[b as usize][l as usize]);
                        self.v[dst as usize][l as usize] = x;
                    }
                }
                Node::SetMask(r, cmp) => {
                    let m = self.cmp(cmp);
                    self.s.insert(r, m as u32);
                    if self.wave64() {
                        self.s.insert(r + 1, (m >> 32) as u32);
                    }
                }
                Node::SetData(r, k) => {
                    self.s.insert(r, k);
                }
                Node::Swap64(a, b) | Node::Swap32(a, b) => {
                    let dwords = if matches!(n, Node::Swap64(..)) { 2 } else { 1 };
                    self.xor(dwords, a, a, b);
                    self.xor(dwords, b, a, b);
                    self.xor(dwords, a, a, b);
                }
                Node::Scc(site) => {
                    let x = if self.scc { 1 } else { 2 };
                    self.put(site, |_, _| x);
                }
                Node::Read(r, site) => {
                    let x = self.sgpr(r);
                    self.put(site, |_, _| x);
                }
                Node::Bit(r, site) => {
                    let m = self.mask(r);
                    self.put(site, |_, l| (m >> l & 1) as u32);
                }
                Node::Count(r, site) => {
                    let x = self.mask(r).count_ones();
                    self.scc = x != 0;
                    self.put(site, |_, _| x);
                }
                Node::If {
                    cmp,
                    skip,
                    ref then,
                } => {
                    let saved = self.exec;
                    self.exec = saved & self.cmp(cmp);
                    self.scc = self.exec != 0;
                    if !skip || self.exec != 0 {
                        self.run(then);
                    }
                    self.exec = saved;
                    self.scc = self.exec != 0;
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

    /// `nodes` run on the GPU: the words of `dst` the program wrote, or why the translation
    /// refused it.
    fn run(&mut self, nodes: &[Node], wave64: bool) -> Result<BTreeMap<u32, u32>, String> {
        let words = assemble(nodes, wave64);
        let lanes = if wave64 { 64 } else { 32 };
        let cs = try_translate_wave(&words, 5, 0, lanes, wave64, shaders::options())
            .map_err(|e| e.to_string())?;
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
        let got = self.run(nodes, wave64)?;
        let mut want = model(nodes, wave64);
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

/// A pair holding the mask of lanes below 9 and the number 7 swapped with one holding two numbers:
/// after it the mask is the other pair's low dword and 7 its high one; each is read as data, the
/// mask also as a mask and a count, and the swap's SCC.
#[test]
fn a_pair_of_a_mask_and_data_swaps_dword_by_dword() {
    let Some(mut g) = Gpu::new() else { return };
    let p = vec![
        Node::SetMask(20, below(9)),
        Node::SetData(21, 7),
        Node::SetData(22, 0x0F0F_0F0F),
        Node::SetData(23, 9),
        Node::Swap64(20, 22),
        Node::Scc(0),
        Node::Read(20, 1),
        Node::Read(21, 2),
        Node::Read(22, 3),
        Node::Read(23, 4),
        Node::Bit(22, 5),
        Node::Count(22, 6),
    ];
    g.check(&p, false).unwrap();
    let got = g.run(&p, false).unwrap();
    for l in 0..32 {
        let at = |site: u32| got[&(SITES + site * 256 + l * 4)];
        assert_eq!(
            [at(0), at(1), at(2), at(3), at(4), at(5), at(6)],
            [1, 0x0F0F_0F0F, 9, 0x1FF, 7, u32::from(l < 9), 9],
            "lane {l}"
        );
    }
}

/// In a 32-lane wave a 64-bit operation's SCC is whether either dword is not 0: a pair of two
/// masks whose low one has no lane swapped with data reads SCC 1 from its high mask (it read
/// the low dword alone, 0).
#[test]
fn a_swapped_pair_of_masks_sets_scc_from_either_dword() {
    let Some(mut g) = Gpu::new() else { return };
    let p = vec![
        Node::SetMask(20, below(0)),
        Node::SetMask(21, below(3)),
        Node::SetData(22, 5),
        Node::SetData(23, 6),
        Node::Swap64(22, 20),
        Node::Scc(0),
    ];
    g.check(&p, false).unwrap();
    let got = g.run(&p, false).unwrap();
    assert_eq!(got[&SITES], 1);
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
    fn cmp(&mut self) -> Cmp {
        let op = [CmpOp::Lt, CmpOp::Eq, CmpOp::Le, CmpOp::Gt][self.below(4) as usize];
        if self.below(2) == 0 {
            (op, Src::K(self.below(65)), 0)
        } else {
            let (a, b) = (self.data(), self.data());
            (op, Src::V(a), b)
        }
    }
}

/// What a dword holds: a lane mask (the pair's low dword in a 64-lane wave stands for both) or
/// data.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    Data,
    Mask,
}

struct Gen {
    rng: Rng,
    wave64: bool,
    sites: u32,
    /// `s20` to `s27`.
    kinds: [Kind; 8],
    /// Whether SCC is the last swap's.
    scc: bool,
}

impl Gen {
    fn site(&mut self) -> Option<u32> {
        (self.sites < SITE_COUNT).then(|| {
            self.sites += 1;
            self.sites - 1
        })
    }
    /// A dword of a pair (a pair's low dword in a 64-lane wave, whose masks fill the pair).
    fn reg(&mut self) -> u32 {
        if self.wave64 {
            PAIRS + 2 * self.rng.below(4)
        } else {
            PAIRS + self.rng.below(8)
        }
    }
    fn kind(&self, r: u32) -> Kind {
        self.kinds[(r - PAIRS) as usize]
    }
    fn set(&mut self, r: u32, k: Kind) {
        self.kinds[(r - PAIRS) as usize] = k;
        if self.wave64 {
            self.kinds[(r + 1 - PAIRS) as usize] = k;
        }
    }
    fn write(&mut self, r: u32, kind: Kind) -> Vec<Node> {
        self.set(r, kind);
        match kind {
            Kind::Mask => vec![Node::SetMask(r, self.rng.cmp())],
            Kind::Data if self.wave64 => {
                vec![
                    Node::SetData(r, self.rng.next() as u32),
                    Node::SetData(r + 1, self.rng.next() as u32),
                ]
            }
            Kind::Data => vec![Node::SetData(r, self.rng.next() as u32)],
        }
    }
    /// A read of a dword (as a mask only when it holds one).
    fn read(&mut self) -> Option<Node> {
        let r = self.reg();
        let site = self.site()?;
        Some(match self.rng.below(3) {
            0 if self.kind(r) == Kind::Mask => Node::Bit(r, site),
            1 if self.kind(r) == Kind::Mask => {
                // `s_bcnt1` writes SCC.
                self.scc = false;
                Node::Count(r, site)
            }
            _ => Node::Read(r + u32::from(self.wave64 && self.rng.below(2) == 0), site),
        })
    }
    fn node(&mut self, depth: u32, out: &mut Vec<Node>) {
        match self.rng.below(100) {
            // An arm some lanes skip, with reads and no scalar writes.
            0..=11 if depth == 0 => {
                let cmp = self.rng.cmp();
                let skip = self.rng.below(2) == 0;
                // `s_and_saveexec` writes SCC.
                self.scc = false;
                let mut then = Vec::new();
                for _ in 0..1 + self.rng.below(3) {
                    self.node(depth + 1, &mut then);
                }
                out.push(Node::If { cmp, skip, then });
                self.scc = false;
            }
            12..=21 if depth == 0 => {
                let r = self.reg();
                out.extend(self.write(r, Kind::Mask));
                self.scc = false;
            }
            22..=29 if depth == 0 => {
                let r = self.reg();
                out.extend(self.write(r, Kind::Data));
                self.scc = false;
            }
            30..=49 if depth == 0 => {
                let (a, b) = (2 * self.rng.below(4), 2 * self.rng.below(4));
                if a == b {
                    return;
                }
                out.push(Node::Swap64(PAIRS + a, PAIRS + b));
                for k in 0..2 {
                    self.kinds.swap((a + k) as usize, (b + k) as usize);
                }
                self.scc = true;
            }
            50..=54 if depth == 0 && !self.wave64 => {
                let (a, b) = (self.rng.below(8), self.rng.below(8));
                if a == b {
                    return;
                }
                out.push(Node::Swap32(PAIRS + a, PAIRS + b));
                self.kinds.swap(a as usize, b as usize);
                self.scc = true;
            }
            // Not in a 64-lane wave: a program that reads a mask operation's SCC as data and
            // nothing else that needs the console's lanes takes "some lane in the result" over its
            // host wave's 32 lanes (`lower::reads_mask_as_data` does not count the SCC read), a
            // fault of its own (docs/metal-backend.md).
            55..=59 if self.scc && !self.wave64 => {
                if let Some(site) = self.site() {
                    out.push(Node::Scc(site));
                }
            }
            60..=89 => out.extend(self.read()),
            _ => {
                let r = &mut self.rng;
                let (dst, a, b) = (r.data(), r.data(), r.data());
                out.push(Node::Add(dst, Src::V(a), b));
            }
        }
    }
}

/// A random program of seed `seed`: every dword of the four pairs written first, then nodes.
fn random(seed: u64, wave64: bool) -> Vec<Node> {
    let mut g = Gen {
        rng: Rng(seed),
        wave64,
        sites: 0,
        kinds: [Kind::Data; 8],
        scc: false,
    };
    let mut nodes = Vec::new();
    for r in (0..8).step_by(if wave64 { 2 } else { 1 }) {
        let kind = if g.rng.below(2) == 0 {
            Kind::Mask
        } else {
            Kind::Data
        };
        nodes.extend(g.write(PAIRS + r, kind));
    }
    for _ in 0..4 + g.rng.below(10) {
        g.node(0, &mut nodes);
    }
    nodes
}

/// How many random programs of each wave size [`random_swaps_match_the_console`] runs:
/// `VICTORY_TEST_MASK_SWAP_PROGRAMS`, 40 by default.
fn programs() -> u64 {
    std::env::var("VICTORY_TEST_MASK_SWAP_PROGRAMS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(40)
}

#[test]
fn random_swaps_match_the_console() {
    let Some(mut g) = Gpu::new() else { return };
    let mut refused: BTreeMap<String, u32> = BTreeMap::new();
    let mut ran = 0;
    for wave64 in [false, true] {
        for seed in 0..programs() {
            let p = random(seed, wave64);
            let checked =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| g.check(&p, wave64)));
            let checked = checked.unwrap_or_else(|e| {
                eprintln!("seed {seed}, wave64 {wave64}");
                std::panic::resume_unwind(e)
            });
            match checked {
                Ok(()) => ran += 1,
                Err(why) => *refused.entry(why).or_default() += 1,
            }
        }
    }
    eprintln!("ran {ran}, refused {refused:?}");
    assert!(ran as u64 >= programs(), "half translate: {refused:?}");
}
