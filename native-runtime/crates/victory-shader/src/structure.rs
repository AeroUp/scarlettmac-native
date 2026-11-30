//! Control-flow structurisation (decision 0003): the program as one lane
//! runs it, without EXEC.
//!
//! Lane masks (EXEC, compare and carry results, the SGPRs they are saved
//! in) become per-lane booleans ([`Bools`]). A branch on a wave-wide test of
//! a mask (`s_cbranch_execz`, `vccz`, SCC of a mask operation) becomes a
//! branch on the lane's own bit: compiled code only skips work that lanes
//! outside the mask would not change, or tests a value that is the same in
//! every lane, so either way each lane can decide alone. A path-sensitive
//! pass then proves, for each vector instruction, that EXEC holds in every
//! lane that reaches it; what it cannot prove stays as the instruction's
//! guard, a per-lane `if` around it.
//!
//! A pixel's discard (`s_andn2 live, live, exec`, then "no lane is left":
//! the exit) is the exception: on the console a discarded lane whose quad
//! has a live lane stays in EXEC (`s_wqm` of the live mask), a helper of
//! the quad's derivatives, and no lane takes the exit while its wave has a
//! live lane. Here it runs on as a live lane and is discarded at that point
//! ([`Structured::discards`]): the host's `discard` keeps it as a helper
//! (derivatives read it) and drops its outputs and stores.
//!
//! The control-flow graph keeps its shape and must be reducible (DXIL's
//! only requirement). Helper lanes of a pixel shader count as live: on PC
//! their side effects are dropped too, and what they compute is only read
//! through derivatives.

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

use crate::ShaderError;
use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{EXEC, Exit, Inst, Program, Reg, VCC, Value};
use crate::resource::lane_of;

/// A per-lane boolean: a node of [`Bools`]. Equal functions are equal nodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Bool(u32);

impl Bool {
    pub const FALSE: Bool = Bool(0);
    pub const TRUE: Bool = Bool(1);
}

/// What a variable of [`Bools`] stands for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Atom {
    /// The lane's bit of the compare or carry result in this VALU-written
    /// value, before EXEC masking.
    Lane(Value),
    /// An SCC value, the same in every lane.
    Uniform(Value),
    /// A lane mask joined at a block entry, by its low dword's phi.
    Phi(Value),
    /// `s_wqm` result: some lane of the quad is in the source mask.
    Quad(Value),
    /// A mask the pass cannot see into (loaded, built from scalars, an
    /// EXEC write it does not follow): the lane's bit of the `(lo, hi)`
    /// value pair (`lo == hi` in wave32).
    Opaque(Value, Value),
    /// A constant mask other than all lanes or none.
    Constant(u64),
    /// Some lane of the console wave has its bit of the mask (a node of the same [`Bools`]) where
    /// block `.1` ends: the same in every lane, like an SCC. The test of a loop whose lanes leave
    /// together ([`Structured::converged`]).
    Any(Bool, usize),
}

/// Reduced ordered binary decision diagrams over [`Atom`]s.
#[derive(Debug, Clone)]
pub struct Bools {
    /// (variable, low, high); nodes 0 and 1 are the constants.
    nodes: Vec<(u32, Bool, Bool)>,
    unique: Map<(u32, Bool, Bool), Bool>,
    memo: Map<(Bool, Bool, Bool), Bool>,
    atoms: Vec<Atom>,
    /// Reverse-postorder index of the block that defines each atom.
    born: Vec<usize>,
    ids: Map<Atom, u32>,
    overflow: bool,
}

/// The tables below have small integer keys; SipHash dominated run time. The
/// emitter's tables (`emit::lower`, `emit::bitcode`) use the same hasher.
pub type Map<K, V> = HashMap<K, V, BuildHasherDefault<Fx>>;
pub type Set<K> = HashSet<K, BuildHasherDefault<Fx>>;

/// A set of what a walk has met: a list scan while it is small (most lane
/// masks are a handful of nodes), a hash set once it grows.
struct Seen<T> {
    list: Vec<T>,
    set: Set<T>,
}

impl<T> Default for Seen<T> {
    fn default() -> Self {
        Seen {
            list: Vec::new(),
            set: Set::default(),
        }
    }
}

impl<T: Copy + Eq + std::hash::Hash> Seen<T> {
    const SCAN: usize = 32;

    /// Adds `x`; false if it was already in.
    fn insert(&mut self, x: T) -> bool {
        if self.set.is_empty() {
            if self.list.contains(&x) {
                return false;
            }
            if self.list.len() < Self::SCAN {
                self.list.push(x);
                return true;
            }
            self.set.extend(self.list.drain(..));
        }
        self.set.insert(x)
    }
}

/// FxHash's multiply-rotate step.
#[derive(Default)]
pub struct Fx(u64);

impl Hasher for Fx {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }

    fn write_u32(&mut self, n: u32) {
        self.write_u64(u64::from(n));
    }

    fn write_u64(&mut self, n: u64) {
        self.0 = (self.0.rotate_left(5) ^ n).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    fn write_usize(&mut self, n: usize) {
        self.write_u64(n as u64);
    }
}

const TERMINAL: u32 = u32::MAX;
const MAX_NODES: usize = 1 << 21;
/// Case splits [`Bools::meet`] makes before it gives up.
const MAX_MEET: usize = 1 << 16;
/// Cap the `ite` memo table so complex shaders cannot trigger multi-tens-of-MB
/// HashMap resizes (e.g. 35 MB at 2^21 buckets) under concurrent compilation.
const MAX_MEMO: usize = 1 << 18;

impl Bools {
    fn new() -> Self {
        Bools {
            nodes: vec![
                (TERMINAL, Bool::FALSE, Bool::FALSE),
                (TERMINAL, Bool::TRUE, Bool::TRUE),
            ],
            unique: Map::default(),
            memo: Map::default(),
            atoms: Vec::new(),
            born: Vec::new(),
            ids: Map::default(),
            overflow: false,
        }
    }

    /// The atom tested at the top of `b` and the results when it is false
    /// and true; `None` for the constants.
    pub fn node(&self, b: Bool) -> Option<(Atom, Bool, Bool)> {
        let (v, lo, hi) = self.nodes[b.0 as usize];
        (v != TERMINAL).then(|| (self.atoms[v as usize], lo, hi))
    }

    /// The atoms `b` depends on, in variable order.
    pub fn support(&self, b: Bool) -> Vec<Atom> {
        let mut vars = self.vars(b);
        vars.sort_unstable();
        vars.into_iter().map(|v| self.atoms[v as usize]).collect()
    }

    /// The variables `b` tests, in the order a depth-first walk meets them.
    /// Each node is visited once: scanning lists of every node and variable
    /// seen made this quadratic in the size of `b`.
    fn vars(&self, b: Bool) -> Vec<u32> {
        let (mut seen, mut found) = (Seen::default(), Seen::default());
        let (mut vars, mut stack) = (Vec::new(), vec![b]);
        while let Some(b) = stack.pop() {
            let (v, lo, hi) = self.nodes[b.0 as usize];
            if v == TERMINAL || !seen.insert(b) {
                continue;
            }
            if found.insert(v) {
                vars.push(v);
            }
            stack.extend([lo, hi]);
        }
        vars
    }

    fn atom(&mut self, atom: Atom, born: usize) -> Bool {
        let v = *self.ids.entry(atom).or_insert_with(|| {
            self.atoms.push(atom);
            self.born.push(born);
            (self.atoms.len() - 1) as u32
        });
        self.mk(v, Bool::FALSE, Bool::TRUE)
    }

    fn mk(&mut self, v: u32, lo: Bool, hi: Bool) -> Bool {
        if lo == hi {
            return lo;
        }
        if let Some(&b) = self.unique.get(&(v, lo, hi)) {
            return b;
        }
        if self.nodes.len() >= MAX_NODES {
            // The caller fails once it sees `overflow`.
            self.overflow = true;
            return Bool::FALSE;
        }
        let b = Bool(self.nodes.len() as u32);
        self.nodes.push((v, lo, hi));
        self.unique.insert((v, lo, hi), b);
        b
    }

    /// Cofactors of `b` for `v`, which is `b`'s top variable or above it.
    fn split(&self, b: Bool, v: u32) -> (Bool, Bool) {
        match self.nodes[b.0 as usize] {
            (bv, lo, hi) if bv == v => (lo, hi),
            _ => (b, b),
        }
    }

    fn ite(&mut self, f: Bool, g: Bool, h: Bool) -> Bool {
        if self.overflow {
            return Bool::FALSE;
        }
        if f == Bool::TRUE || g == h {
            return g;
        }
        if f == Bool::FALSE {
            return h;
        }
        if (g, h) == (Bool::TRUE, Bool::FALSE) {
            return f;
        }
        if let Some(&r) = self.memo.get(&(f, g, h)) {
            return r;
        }
        let top = |b: Bool| self.nodes[b.0 as usize].0;
        let v = top(f).min(top(g)).min(top(h));
        let ((f0, f1), (g0, g1), (h0, h1)) = (self.split(f, v), self.split(g, v), self.split(h, v));
        let lo = self.ite(f0, g0, h0);
        let hi = self.ite(f1, g1, h1);
        let r = self.mk(v, lo, hi);
        if !self.overflow {
            if self.memo.len() >= MAX_MEMO {
                self.memo.clear();
            }
            self.memo.insert((f, g, h), r);
        }
        r
    }

    fn and(&mut self, a: Bool, b: Bool) -> Bool {
        self.ite(a, b, Bool::FALSE)
    }

    fn or(&mut self, a: Bool, b: Bool) -> Bool {
        self.ite(a, Bool::TRUE, b)
    }

    fn not(&mut self, a: Bool) -> Bool {
        self.ite(a, Bool::FALSE, Bool::TRUE)
    }

    fn xor(&mut self, a: Bool, b: Bool) -> Bool {
        let nb = self.not(b);
        self.ite(a, nb, b)
    }

    /// Whether some lane can satisfy every `(b, holds)` of `all` at once:
    /// `b` where `holds`, its negation where not. Yes when the search grows
    /// too large to finish.
    pub fn meet(&self, all: &[(Bool, bool)]) -> bool {
        let mut budget = MAX_MEET;
        let mut all = all.to_vec();
        self.meet_in(&mut all, &mut budget, &mut Set::default(), &mut Vec::new())
    }

    /// `refuted`: conditions no lane meets, so a split reaching them again
    /// stops at once (diagrams sharing most atoms reach the same ones often).
    /// `spare`: lists for the splits below, reused rather than made for each.
    fn meet_in(
        &self,
        all: &mut Vec<(Bool, bool)>,
        budget: &mut usize,
        refuted: &mut Set<Vec<(Bool, bool)>>,
        spare: &mut Vec<Vec<(Bool, bool)>>,
    ) -> bool {
        let fails = |&(b, holds): &(Bool, bool)| b == if holds { Bool::FALSE } else { Bool::TRUE };
        if all.iter().any(fails) {
            return false;
        }
        all.retain(|&(b, _)| b != Bool::FALSE && b != Bool::TRUE);
        all.sort_unstable();
        all.dedup();
        if refuted.contains(all.as_slice()) {
            return false;
        }
        if all.is_empty() || *budget == 0 {
            return true;
        }
        *budget -= 1;
        let top = |b: Bool| self.nodes[b.0 as usize].0;
        let v = all.iter().map(|&(b, _)| top(b)).min().expect("not empty");
        let mut next = spare.pop().unwrap_or_default();
        let met = [false, true].into_iter().any(|value| {
            next.clear();
            next.extend(all.iter().map(|&(b, holds)| {
                let (lo, hi) = self.split(b, v);
                (if value { hi } else { lo }, holds)
            }));
            self.meet_in(&mut next, budget, refuted, spare)
        });
        spare.push(next);
        if !met {
            refuted.insert(all.clone());
        }
        met
    }

    /// The value `atom` has in every lane meeting `facts` (as [`Bools::meet`]
    /// takes them), if they decide it.
    pub fn decides(&self, facts: &[(Bool, bool)], atom: Atom) -> Option<bool> {
        let x = *self
            .unique
            .get(&(*self.ids.get(&atom)?, Bool::FALSE, Bool::TRUE))?;
        let can = |value| self.meet(&[facts, &[(x, value)]].concat());
        match (can(false), can(true)) {
            (false, true) => Some(true),
            (true, false) => Some(false),
            _ => None,
        }
    }

    fn implies(&mut self, a: Bool, b: Bool) -> bool {
        let nb = self.not(b);
        self.and(a, nb) == Bool::FALSE
    }

    /// `b` with every atom born at reverse-postorder index `from` or later
    /// existentially quantified: what still holds once those are redefined.
    fn forget(&mut self, b: Bool, from: usize, memo: &mut Map<Bool, Bool>) -> Bool {
        if self.overflow {
            return Bool::FALSE;
        }
        let (v, lo, hi) = self.nodes[b.0 as usize];
        if v == TERMINAL {
            return b;
        }
        if let Some(&r) = memo.get(&b) {
            return r;
        }
        let lo = self.forget(lo, from, memo);
        let hi = self.forget(hi, from, memo);
        let r = if self.born[v as usize] >= from {
            self.or(lo, hi)
        } else {
            self.mk(v, lo, hi)
        };
        memo.insert(b, r);
        r
    }

    /// `b` with every variable in `values` (sorted by variable) replaced by
    /// its value. Nothing below a node testing a later variable than the
    /// last of them changes.
    fn restrict(&mut self, b: Bool, values: &[(u32, bool)], memo: &mut Map<Bool, Bool>) -> Bool {
        let (v, lo, hi) = self.nodes[b.0 as usize];
        if v == TERMINAL || values.last().is_none_or(|&(last, _)| v > last) {
            return b;
        }
        if let Some(&r) = memo.get(&b) {
            return r;
        }
        let decided = values.binary_search_by_key(&v, |&(v, _)| v).ok();
        let r = match decided {
            Some(i) => self.restrict(if values[i].1 { hi } else { lo }, values, memo),
            None => {
                let l = self.restrict(lo, values, memo);
                let h = self.restrict(hi, values, memo);
                self.mk(v, l, h)
            }
        };
        // While only decided nodes were walked the walk is one path, which
        // meets no node twice: the table (and its allocation) can wait.
        if decided.is_none() || !memo.is_empty() {
            memo.insert(b, r);
        }
        r
    }

    /// A copy to make more nodes in (the `ite` cache left behind): node ids stay the same.
    pub(crate) fn fork(&self) -> Bools {
        Bools {
            nodes: self.nodes.clone(),
            unique: self.unique.clone(),
            memo: Map::default(),
            atoms: self.atoms.clone(),
            born: self.born.clone(),
            ids: self.ids.clone(),
            overflow: self.overflow,
        }
    }

    /// A function equal to `f` in every lane where `care` holds, and smaller than `f` if it can
    /// be (Coudert and Madre's restrict): what `f` says in lanes outside `care` is left to
    /// whatever makes it smallest. It tests only atoms `f` tests, so it can be written wherever
    /// `f` can. `care` is first weakened to what it says about those atoms (the others
    /// quantified out), which only widens the lanes it must agree in. The result is checked
    /// ([`Bools::agree`]); if that fails, it is not smaller, `f` writes no select
    /// ([`Bools::chooses`]) or the table would overflow, `f` is returned unchanged.
    pub(crate) fn within(&mut self, f: Bool, care: Bool) -> Bool {
        if self.overflow || care == Bool::TRUE || care == Bool::FALSE {
            return f;
        }
        // Only a select costs much to write: a condition with none is left as it is.
        if !self.chooses(f) {
            return f;
        }
        let nodes = self.nodes.len();
        // What the care set says about `f`'s atoms alone: the others quantified out once.
        let mut keep = self.vars(f);
        keep.sort_unstable();
        let care = self.project(care, &keep, &mut Map::default());
        let r = if care == Bool::TRUE { f } else { self.within_in(f, care, &mut Map::default()) };
        if self.overflow {
            // Undo every node made here: the caller's table stays as it was.
            self.overflow = false;
            self.nodes.truncate(nodes);
            self.unique.retain(|_, b| (b.0 as usize) < nodes);
            // A cache: its keys may name the nodes undone.
            self.memo.clear();
            return f;
        }
        if r != f && self.agree(r, f, care, &mut Set::default()) && self.size(r) < self.size(f) {
            r
        } else {
            f
        }
    }

    fn within_in(&mut self, f: Bool, c: Bool, memo: &mut Map<(Bool, Bool), Bool>) -> Bool {
        if self.overflow {
            return f;
        }
        // No lane: anything will do, and `f` itself is smallest to keep.
        if c == Bool::FALSE || c == Bool::TRUE || f == Bool::TRUE || f == Bool::FALSE {
            return f;
        }
        if f == c {
            return Bool::TRUE;
        }
        if let Some(&r) = memo.get(&(f, c)) {
            return r;
        }
        let (fv, flo, fhi) = self.nodes[f.0 as usize];
        let (cv, clo, chi) = self.nodes[c.0 as usize];
        let r = if cv < fv {
            // `f` does not test `c`'s top atom: the lanes cared about are those of either value.
            let c = self.or(clo, chi);
            self.within_in(f, c, memo)
        } else {
            let (c0, c1) = self.split(c, fv);
            if c0 == Bool::FALSE {
                self.within_in(fhi, c1, memo)
            } else if c1 == Bool::FALSE {
                self.within_in(flo, c0, memo)
            } else {
                let lo = self.within_in(flo, c0, memo);
                let hi = self.within_in(fhi, c1, memo);
                self.mk(fv, lo, hi)
            }
        };
        memo.insert((f, c), r);
        r
    }

    /// `c` with every variable not in `keep` (sorted) existentially quantified.
    fn project(&mut self, c: Bool, keep: &[u32], memo: &mut Map<Bool, Bool>) -> Bool {
        if self.overflow {
            return Bool::TRUE;
        }
        let (v, lo, hi) = self.nodes[c.0 as usize];
        if v == TERMINAL {
            return c;
        }
        // Nothing kept from here down, and a node is met by some lane.
        if keep.last().is_none_or(|&last| v > last) {
            return Bool::TRUE;
        }
        if let Some(&r) = memo.get(&c) {
            return r;
        }
        let l = self.project(lo, keep, memo);
        let h = self.project(hi, keep, memo);
        let r = if keep.binary_search(&v).is_ok() { self.mk(v, l, h) } else { self.or(l, h) };
        memo.insert(c, r);
        r
    }

    /// Whether `a` and `b` are the same in every lane where `c` holds: a walk of the three
    /// together that makes no node. The diagrams are canonical, so once `c` is true, `a` and `b`
    /// agree only as the same node; until then `c` tests a variable, which the walk splits on.
    fn agree(&self, a: Bool, b: Bool, c: Bool, seen: &mut Set<(Bool, Bool, Bool)>) -> bool {
        if c == Bool::FALSE || a == b {
            return true;
        }
        if c == Bool::TRUE {
            return false;
        }
        if !seen.insert((a, b, c)) {
            return true;
        }
        let top = |x: Bool| self.nodes[x.0 as usize].0;
        let v = top(a).min(top(b)).min(top(c));
        let ((a0, a1), (b0, b1), (c0, c1)) = (self.split(a, v), self.split(b, v), self.split(c, v));
        self.agree(a0, b0, c0, seen) && self.agree(a1, b1, c1, seen)
    }

    /// Whether a node of `b` is written as a select: one whose low cofactor is not false and
    /// whose high one is not true (the others are an `and`, an `or` or the atom).
    pub(crate) fn chooses(&self, b: Bool) -> bool {
        let (mut seen, mut stack) = (Seen::default(), vec![b]);
        while let Some(b) = stack.pop() {
            let (v, lo, hi) = self.nodes[b.0 as usize];
            if v == TERMINAL || !seen.insert(b) {
                continue;
            }
            if lo != Bool::FALSE && hi != Bool::TRUE {
                return true;
            }
            stack.extend([lo, hi]);
        }
        false
    }

    /// The number of decision nodes of `b`.
    pub(crate) fn size(&self, b: Bool) -> usize {
        let (mut seen, mut stack, mut n) = (Seen::default(), vec![b], 0);
        while let Some(b) = stack.pop() {
            let (v, lo, hi) = self.nodes[b.0 as usize];
            if v == TERMINAL || !seen.insert(b) {
                continue;
            }
            n += 1;
            stack.extend([lo, hi]);
        }
        n
    }

    /// `b` with each atom that `known` decides replaced by its value. The
    /// atoms are replaced together, in one walk of `b`: cofactors for
    /// different variables commute, and a walk per atom made this cost the
    /// size of `b` times the number of atoms.
    fn given(&mut self, b: Bool, known: Bool) -> Bool {
        let mut values = Vec::new();
        for v in self.vars(b) {
            let x = self.mk(v, Bool::FALSE, Bool::TRUE);
            let nx = self.not(x);
            if self.implies(known, x) {
                values.push((v, true));
            } else if self.implies(known, nx) {
                values.push((v, false));
            }
        }
        if values.is_empty() {
            return b;
        }
        values.sort_unstable();
        self.restrict(b, &values, &mut Map::default())
    }
}

/// How a lane leaves a block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LaneExit {
    Jump(usize),
    /// To `taken` in lanes where `when` holds. A condition over
    /// [`Atom::Uniform`]s only is a uniform branch.
    Branch {
        when: Bool,
        taken: usize,
        not_taken: usize,
    },
    End,
    Indirect,
}

/// A [`Program`] as one lane runs it: same blocks, per-lane branches.
#[derive(Debug, Clone)]
pub struct Structured {
    pub bools: Bools,
    /// Per block.
    pub exits: Vec<LaneExit>,
    /// Per block and instruction: the condition, beyond reaching it, under
    /// which a lane runs a vector instruction; `None` when reaching it is
    /// enough (lanes outside EXEC then never get there, so a VGPR write
    /// needs no old value). Always `None` for scalar instructions.
    pub guards: Vec<Vec<Option<Bool>>>,
    /// Per block: what holds in every lane that enters it (over forward
    /// edges; a loop header forgets what its loop redefines).
    pub reach: Vec<Bool>,
    /// The lane's bit of each lane-mask value, by its low dword's value.
    pub masks: Map<Value, Bool>,
    /// A lane mask a join's phi takes along an edge, by block, edge (predecessor index) and the
    /// mask's low dword, where a smaller function than [`Structured::masks`] gives the same bit
    /// in every lane that takes the edge (those [`Structured::reach`] says enter the predecessor
    /// and branch this way; [`Bools::within`]). Only those lanes read what the phi takes along
    /// the edge. Not made in [`lockstep`], where every lane takes every edge.
    pub joined: Map<(usize, usize, Value), Bool>,
    /// Lane masks not derived from EXEC or VALU results (constants, opaque
    /// values, uniform selects) resolved at uses such as `v_cndmask_b32`.
    pub other: Map<Value, Bool>,
    /// Exact Wave64 pairs for checking masks at their uses.
    paired_masks: Map<Key, Bool>,
    paired_other: Map<Key, Bool>,
    /// Wave64 masks: low dword's value by the high dword's.
    pub highs: Map<Value, Value>,
    /// Masks (low dwords) set only in lanes whose EXEC bit is set where
    /// they are written: every such lane reaches the writing block, so a
    /// ballot there gives the mask as data.
    pub active: Set<Value>,
    /// `v_readlane_b32` results of a constant lane: the SGPR value that
    /// `v_writelane_b32` spilled to that lane, the same along every path.
    pub restored: Map<Value, Value>,
    /// A pixel's discards, by block and instruction: the lanes (EXEC there)
    /// the instruction takes out of the live mask, which here stay in it.
    pub discards: Map<(usize, usize), Bool>,
    /// Made by [`lockstep`]: the lowering runs the console wave's one PC in every lane.
    pub lockstep: bool,
    /// Blocks whose branch tests an [`Atom::Any`]: the per-lane exits and back edges of loops whose
    /// lanes leave together, as the console wave's do (`converged_loops`).
    pub converged: Vec<usize>,
}

/// Whether every atom of `m` is uniform or the join of `v` itself: a mask the structurisation
/// knows only as the register's own value, which is what a join edge bringing `v` holds. Such a
/// mask is that register's lane function on the lanes of the edge that brings `v`, whatever
/// another edge's mask is. A value no join names (an opaque mask) keeps the path its number
/// takes.
pub(crate) fn mask_names_value(bools: &Bools, m: Bool, v: Value) -> bool {
    let support = bools.support(m);
    support.iter().any(|a| matches!(a, Atom::Phi(_)))
        && support.iter().all(|a| match a {
            Atom::Phi(id) => *id == v,
            Atom::Uniform(_) => true,
            _ => false,
        })
}

impl Structured {
    pub(crate) fn mask_bits(&self, low: Value, high: Option<Value>) -> Option<Bool> {
        match high {
            Some(high) => self.paired_masks.get(&(low, high)),
            None => self.masks.get(&low),
        }
        .copied()
    }

    pub(crate) fn mask_or_other(&self, low: Value, high: Option<Value>) -> Option<Bool> {
        match high {
            Some(high) => self
                .paired_masks
                .get(&(low, high))
                .or_else(|| self.paired_other.get(&(low, high))),
            None => self.masks.get(&low).or_else(|| self.other.get(&low)),
        }
        .copied()
    }
}

/// Builds the per-lane form of `program`.
pub fn structure(program: &Program) -> Result<Structured, ShaderError> {
    structure_as(program, true, false)
}

/// The per-lane form with a pixel's discarded lanes taken out of the live
/// mask, as the console does: wrong for derivatives after a discard, but
/// what a program needs whose discarded lanes would read values no
/// surviving lane does (see [`Structured::discards`]).
pub fn killing(program: &Program) -> Result<Structured, ShaderError> {
    structure_as(program, false, false)
}

/// The form a console wave run in lockstep takes (`emit/lockstep.rs`): every branch tests a
/// value the same in all lanes (the program's EXEC and VCC branches made SCC tests of the
/// whole mask first, [`crate::emit`]'s `lockstep_branches`), so every lane reaches every block
/// and each vector instruction keeps EXEC as its guard.
pub fn lockstep(program: &Program) -> Result<Structured, ShaderError> {
    structure_as(program, true, true)
}

fn structure_as(program: &Program, helpers: bool, lockstep: bool) -> Result<Structured, ShaderError> {
    let none = (Set::default(), Vec::new());
    let (first, mut unresolved) = structure_with(program, helpers, lockstep, none, HashSet::new())?;
    if lockstep {
        return Ok(first);
    }
    let converge = converged_loops(program, &first);
    if converge.0.is_empty() {
        return Ok(first);
    }
    // The joins found wrong per lane stay so, and so do the lane masks a loop whose lanes leave
    // together joins at its header (a lane that left comes round with its own): each would
    // otherwise cost a round of its own to find.
    for &h in &converge.1 {
        let phis = program.blocks[h].phis.iter();
        unresolved.extend(phis.filter(|f| matches!(f.reg, Reg::S(_))).map(|f| f.value));
    }
    // shortcut: where the lanes cannot leave together (the conditions grow too large), they
    // leave one by one as before.
    match structure_with(program, helpers, lockstep, converge, unresolved) {
        Ok((st, _)) => Ok(st),
        Err(_) => Ok(first),
    }
}

/// [`structure_as`] with the branches of `converge.0` taken by the whole console wave together,
/// `converge.1` the headers of their loops, and the joins of `unresolved` known not to be
/// constant. Also returns the joins found so in the end.
fn structure_with(
    program: &Program,
    helpers: bool,
    lockstep: bool,
    converge: (Set<usize>, Vec<usize>),
    unresolved: HashSet<Value>,
) -> Result<(Structured, HashSet<Value>), ShaderError> {
    let mut l = Lanes::new(program)?;
    l.lockstep = lockstep;
    (l.converge, l.headers) = converge;
    l.unresolved = unresolved;
    if !helpers {
        l.kills.clear();
    }
    loop {
        let (execs, kill_lanes) = l.masks_in_order();
        let cond = l.paths()?;
        let wrong = l.wrong_joins(&cond);
        if wrong.is_empty() {
            // Facts assumed at loop headers that the back edges do not keep: not assumed again.
            let broken = l.broken_facts(&cond);
            if broken.is_empty() {
                let unresolved = std::mem::take(&mut l.unresolved);
                return Ok((l.finish(&execs, kill_lanes, &cond)?, unresolved));
            }
            l.dropped.extend(broken);
        }
        l.unresolved.extend(wrong);
        l.reset();
    }
}

/// A lane mask by the values of its low and high dword (both the low one in
/// wave32).
type Key = (Value, Value);
type Execs = Vec<Vec<Option<Bool>>>;
type Discards = Map<(usize, usize), Bool>;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Spilled {
    Value(Value),
    Const(u32),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum HalfOp {
    Val(Value),
    Const(u32),
}

enum SplitPair {
    Not(HalfOp, HalfOp),
    Bin {
        op: &'static str,
        a0: HalfOp,
        b0: HalfOp,
        a1: HalfOp,
        b1: HalfOp,
        comm: bool,
    },
    Select {
        scc: Value,
        a: (HalfOp, HalfOp),
        c: (HalfOp, HalfOp),
    },
}

struct Lanes<'a> {
    p: &'a Program,
    order: Vec<usize>,
    /// Reverse-postorder index per block.
    index: Vec<usize>,
    /// Per block, in predecessor order: (block, over its taken edge).
    incoming: Vec<Vec<(usize, bool)>>,
    /// Block and instruction index writing each value.
    defs: Map<Value, (usize, usize)>,
    /// Block and index of each phi value.
    phis: Map<Value, (usize, usize)>,
    /// Mask joins found wrong when resolved to a constant: atoms instead.
    unresolved: HashSet<Value>,
    b: Bools,
    /// Masks derived from EXEC and VALU results.
    masks: Map<Key, Bool>,
    /// Other values read as masks: constants, uniform selects, opaque ones.
    other: Map<Key, Bool>,
    /// For branches: SCC of a mask operation ("some lane is set") as the
    /// lane's own bit.
    scc_lane: Map<Value, Bool>,
    /// Joins resolved to a constant, to check once all edges are known.
    joins: Vec<Join>,
    /// Per block: what a lane knows on entry, over forward edges only.
    first: Vec<Bool>,
    /// Per block ending in a branch: when a lane takes it.
    when: Vec<Option<Bool>>,
    /// See [`Structured::active`].
    active: Set<Value>,
    /// See [`Structured::restored`].
    restored: Map<Value, Value>,
    /// `v_readlane_b32` results of a constant lane whose spilled value was a
    /// 32-bit scalar constant.
    restored_const: Map<Value, u32>,
    /// A pixel's discards (see [`Structured::discards`]) by block and
    /// instruction.
    kills: HashSet<(usize, usize)>,
    /// [`lockstep`]: SCC of a mask operation is a wave-wide test, not the lane's bit.
    lockstep: bool,
    /// Blocks whose per-lane branch the whole console wave takes together ([`converged_loops`]).
    converge: Set<usize>,
    /// Per such block: its branch's condition, an [`Atom::Any`] (`when` holds the edges').
    any_when: Vec<Option<Bool>>,
    /// The headers of the loops of `converge` ([`Lanes::loop_facts`]).
    headers: Vec<usize>,
    /// Facts of [`Lanes::loop_facts`] found not to hold: (header, the other mask's low dword).
    dropped: Set<(usize, Value)>,
}

/// A mask join taken as `value` in every lane that reaches `block`: each
/// incoming mask held (or failed) on its edge.
struct Join {
    block: usize,
    /// The phi value naming the join.
    id: Value,
    value: bool,
    args: Vec<Key>,
}

struct SopMasks {
    dst: Option<(Key, Bool)>,
    exec: Option<(Key, Bool)>,
    /// Some operand derives from EXEC or a VALU result.
    derived: bool,
    /// For branches: SCC ("result is not zero") per lane.
    scc: Option<Bool>,
}

const MAX_ROUNDS: usize = 256;

impl<'a> Lanes<'a> {
    fn new(p: &'a Program) -> Result<Self, ShaderError> {
        let blocks = &p.blocks;
        let order = crate::ir::reverse_postorder(blocks);
        let mut index = vec![usize::MAX; blocks.len()];
        for (i, &b) in order.iter().enumerate() {
            index[b] = i;
        }
        check_reducible(p, &order, &index)?;
        let mut incoming = vec![Vec::new(); blocks.len()];
        let (mut defs, mut phis) = (Map::default(), Map::default());
        for (b, block) in blocks.iter().enumerate() {
            for (k, s) in block.exit.successors().into_iter().enumerate() {
                incoming[s].push((b, k == 0));
            }
            for (i, phi) in block.phis.iter().enumerate() {
                phis.insert(phi.value, (b, i));
            }
            for (i, inst) in block.insts.iter().enumerate() {
                for &(_, v) in &inst.writes {
                    defs.insert(v, (b, i));
                }
            }
        }
        let mut l = Lanes {
            p,
            order,
            index,
            incoming,
            defs,
            phis,
            unresolved: HashSet::new(),
            b: Bools::new(),
            masks: Map::default(),
            other: Map::default(),
            scc_lane: Map::default(),
            joins: Vec::new(),
            first: vec![Bool::FALSE; blocks.len()],
            when: vec![None; blocks.len()],
            active: Set::default(),
            restored: Map::default(),
            restored_const: Map::default(),
            kills: HashSet::new(),
            lockstep: false,
            converge: Set::default(),
            any_when: vec![None; blocks.len()],
            headers: Vec::new(),
            dropped: Set::default(),
        };
        for block in blocks {
            if let Exit::Branch { taken, not_taken } = block.exit
                && let Some(last) = block.insts.last()
                && (l.kill_exit(taken) || l.kill_exit(not_taken))
                && let Some(def) = l.discard_def(last)
            {
                l.kills.insert(def);
            }
        }
        for inst in blocks.iter().flat_map(|b| &b.insts) {
            if let Fields::Valu(v) = &inst.fields
                && inst.name() == "v_readlane_b32"
                && let [Operand::Vector { reg, .. }, lane] = v.src[..]
                && let Some(lane) = lane_of(lane)
                && let Some(spill) = inst.read(Reg::V(reg))
                && let Ok(Some(s)) = l.spilled(spill, lane, &mut Vec::new())
                && let Some(&(_, r)) = inst.writes.first()
            {
                match s {
                    Spilled::Value(v) => {
                        l.restored.insert(r, v);
                    }
                    Spilled::Const(c) => {
                        l.restored_const.insert(r, c);
                    }
                }
            }
        }
        Ok(l)
    }

    /// What lane `lane` of VGPR value `v` holds when `v_writelane_b32` put
    /// an SGPR or scalar constant there: `Ok(None)` for a phi in `seen`
    /// (being resolved).
    fn spilled(&self, v: Value, lane: u32, seen: &mut Vec<Value>) -> Result<Option<Spilled>, ()> {
        if let Some(&(b, i)) = self.phis.get(&v) {
            if seen.contains(&v) {
                return Ok(None);
            }
            seen.push(v);
            let mut found = None;
            for &a in &self.p.blocks[b].phis[i].args {
                if let Some(s) = self.spilled(a, lane, seen)? {
                    if found.is_some_and(|f| f != s) {
                        return Err(());
                    }
                    found = Some(s);
                }
            }
            return Ok(found);
        }
        let &(b, i) = self.defs.get(&v).ok_or(())?;
        let inst = &self.p.blocks[b].insts[i];
        let Fields::Valu(w) = &inst.fields else {
            return Err(());
        };
        let (Some(Operand::Vector { reg, .. }), [value, at]) = (w.dst, &w.src[..]) else {
            return Err(());
        };
        if inst.name() != "v_writelane_b32" {
            return Err(());
        }
        if lane_of(*at).ok_or(())? != lane {
            return self.spilled(inst.read(Reg::V(reg)).ok_or(())?, lane, seen);
        }
        match *value {
            Operand::Scalar { code: NULL, .. } => Ok(Some(Spilled::Const(0))),
            Operand::Scalar { code, .. } => inst
                .read(Reg::S(code))
                .map(|v| Some(Spilled::Value(v)))
                .ok_or(()),
            Operand::Const(c) => crate::resource::inline(c)
                .map(|x| Some(Spilled::Const(x)))
                .ok_or(()),
            Operand::Literal(x) => Ok(Some(Spilled::Const(x))),
            _ => Err(()),
        }
    }

    fn reset(&mut self) {
        self.b = Bools::new();
        self.masks.clear();
        self.other.clear();
        self.scc_lane.clear();
        self.joins.clear();
        self.first.fill(Bool::FALSE);
        self.when.fill(None);
        self.any_when.fill(None);
        self.active.clear();
    }

    /// Lane masks, branch conditions and forward-edge knowledge, block by
    /// block in reverse postorder; returns EXEC at each instruction reading it
    /// and the discarded lanes at each pixel discard.
    fn masks_in_order(&mut self) -> (Execs, Discards) {
        let p = self.p;
        let input = |reg| p.inputs.iter().find(|i| i.0 == reg).map(|i| i.1);
        if let Some(lo) = input(Reg::S(EXEC)) {
            let hi = if p.wave64 {
                input(Reg::S(EXEC + 1)).unwrap_or(lo)
            } else {
                lo
            };
            // Every lane, or the lanes a dispatch of thread counts launches
            // (the lowering gives each lane its bit).
            let on = if p.thread_counts {
                self.b.atom(Atom::Lane(lo), 0)
            } else {
                Bool::TRUE
            };
            self.masks.insert((lo, hi), on);
            self.active.insert(lo);
        }
        let mut execs: Vec<Vec<Option<Bool>>> =
            p.blocks.iter().map(|b| vec![None; b.insts.len()]).collect();
        let mut kill_lanes: Map<(usize, usize), Bool> = Map::default();
        for n in 0..self.order.len() {
            let b = self.order[n];
            let mut c = if n == 0 { Bool::TRUE } else { Bool::FALSE };
            for k in 0..self.incoming[b].len() {
                let (q, taken) = self.incoming[b][k];
                if self.index[q] < n {
                    let e = self.edge(self.first[q], q, taken);
                    c = self.b.or(c, e);
                }
            }
            self.first[b] = c;
            // EXEC joined at the block's entry holds the lanes that arrive.
            for phi in &p.blocks[b].phis {
                if phi.reg == Reg::S(EXEC) {
                    self.active.insert(phi.value);
                }
            }
            // EXEC where known in this block (read or written so far).
            let mut now = None;
            // Pending split 32-bit writes to exec_lo/exec_hi in wave64.
            let mut split_exec: (Option<Value>, Option<Value>) = (None, None);
            for (i, inst) in p.blocks[b].insts.iter().enumerate() {
                if let Some(k) = self.key(|r| inst.read(r), EXEC) {
                    let e = self.mask(k).0;
                    execs[b][i] = Some(e);
                    now = Some(e);
                }
                self.step(inst, now);
                if self.kills.contains(&(b, i))
                    && let Fields::Sop {
                        dst: Some(Operand::Scalar { code: dst_code, .. }),
                        src,
                        ..
                    } = &inst.fields
                    && let [
                        Operand::Scalar { code: live_code, .. },
                        Operand::Scalar { code: kill_code, .. },
                    ] = src[..]
                    && let (Some(old), Some(killed), Some(new)) = (
                        self.key(|r| inst.read(r), live_code),
                        self.key(|r| inst.read(r), kill_code),
                        self.key(|r| inst.write(r), *dst_code),
                    )
                {
                    let m = self.mask(old).0;
                    let k = self.mask(killed).0;
                    self.masks.insert(new, m);
                    if now.is_some_and(|e| self.b.implies(m, e)) {
                        self.active.insert(new.0);
                    }
                    if let Some(scc) = inst.write(Reg::Scc) {
                        self.scc_lane.insert(scc, m);
                    }
                    kill_lanes.insert((b, i), k);
                }
                if let Some(k) = self.key(|r| inst.write(r), EXEC) {
                    split_exec = (None, None);
                    now = self.masks.get(&k).or(self.other.get(&k)).copied();
                } else if p.wave64
                    && (inst.write(Reg::S(EXEC)).is_some()
                        || inst.write(Reg::S(EXEC + 1)).is_some())
                {
                    if let Some(lo) = inst.write(Reg::S(EXEC)) {
                        split_exec.0 = Some(lo);
                    }
                    if let Some(hi) = inst.write(Reg::S(EXEC + 1)) {
                        split_exec.1 = Some(hi);
                    }
                    if let (Some(lo), Some(hi)) = split_exec {
                        let m = self.mask((lo, hi)).0;
                        self.active.insert(lo);
                        now = Some(m);
                        split_exec = (None, None);
                    } else {
                        now = None;
                    }
                }
            }
            if let Exit::Branch { taken, not_taken } = p.blocks[b].exit
                && let Some(last) = p.blocks[b].insts.last()
            {
                let mut w = self.branch(last);
                // A discard's "no lane is left" exit: no lane takes it (the
                // live mask keeps every lane, see `kills`).
                if self.discard_def(last).is_some_and(|d| self.kills.contains(&d)) {
                    if self.kill_exit(taken) {
                        w = Bool::FALSE;
                    } else if self.kill_exit(not_taken) {
                        w = Bool::TRUE;
                    }
                }
                if self.converge.contains(&b) {
                    w = self.leave_together(b, last, w);
                }
                self.when[b] = Some(w);
            }
        }
        self.exec_copies_at_joins();
        self.exec_phis_at_mask_joins();
        (execs, kill_lanes)
    }

    /// An EXEC phi that another mask join takes as an edge: the join's number needs it as a
    /// mask (a join of the edges' EXECs), though no instruction in its own block reads EXEC
    /// there. Only these are masked eagerly; an EXEC value an instruction reads is masked when
    /// that instruction is reached.
    fn exec_phis_at_mask_joins(&mut self) {
        let p = self.p;
        let mut want = Vec::new();
        for block in &p.blocks {
            let phis = &block.phis;
            for phi in phis {
                let hi = match phi.reg {
                    Reg::S(c) if p.wave64 => phis
                        .iter()
                        .find(|q| q.reg == Reg::S(c + 1))
                        .map_or(phi.value, |q| q.value),
                    _ => phi.value,
                };
                if !self.masks.contains_key(&(phi.value, hi))
                    && !self.other.contains_key(&(phi.value, hi))
                {
                    continue;
                }
                for &a in &phi.args {
                    let Some(&(b, i)) = self.phis.get(&a) else { continue };
                    if p.blocks[b].phis[i].reg == Reg::S(EXEC) {
                        want.push((a, b));
                    }
                }
            }
        }
        for (v, b) in want {
            let hi = if p.wave64 {
                p.blocks[b]
                    .phis
                    .iter()
                    .find(|q| q.reg == Reg::S(EXEC + 1))
                    .map_or(v, |q| q.value)
            } else {
                v
            };
            self.mask((v, hi));
        }
    }

    /// A register joined at a block entry that takes EXEC's own incoming value on every edge
    /// (a copy of it, or the same result written to both) holds exactly the lanes that arrive,
    /// as EXEC there does: a structurized loop's "lanes still looping", which the compiler keeps
    /// beside EXEC and tests with `s_andn2_b64 s, s, exec` for its exit. It is that mask, and a
    /// ballot at the block gives it.
    fn exec_copies_at_joins(&mut self) {
        let p = self.p;
        let same = |a: Value, e: Value, reg: Reg| -> bool {
            if a == e {
                return true;
            }
            let Some(&(b, i)) = self.defs.get(&a) else { return false };
            let inst = &p.blocks[b].insts[i];
            // `s_mov` of EXEC: the copy reads the incoming value itself.
            let copy = matches!(inst.name(), "s_mov_b64" | "s_mov_b32") && inst.read(reg) == Some(e);
            // `s_*_wrexec_b64`: the destination and EXEC get the same result.
            let both = inst.name().contains("_wrexec_") && inst.write(reg) == Some(e);
            copy || both
        };
        let mut found = Vec::new();
        for b in 0..p.blocks.len() {
            let phis = &p.blocks[b].phis;
            let find = |r: Reg| phis.iter().find(|ph| ph.reg == r);
            let Some(elo) = find(Reg::S(EXEC)) else { continue };
            let ehi = if p.wave64 { find(Reg::S(EXEC + 1)) } else { Some(elo) };
            let Some(ehi) = ehi else { continue };
            let exec = (elo.value, ehi.value);
            for lo in phis {
                let Reg::S(code) = lo.reg else { continue };
                if code == EXEC || code == EXEC + 1 || (p.wave64 && code % 2 == 1) {
                    continue;
                }
                let hi = if p.wave64 { find(Reg::S(code + 1)) } else { Some(lo) };
                let Some(hi) = hi else { continue };
                let all = (0..lo.args.len()).all(|n| {
                    same(lo.args[n], elo.args[n], Reg::S(EXEC))
                        && (!p.wave64 || same(hi.args[n], ehi.args[n], Reg::S(EXEC + 1)))
                });
                if all && lo.args.len() == elo.args.len() {
                    found.push(((lo.value, hi.value), exec));
                }
            }
        }
        for (k, exec) in found {
            let m = self.mask(exec).0;
            self.masks.insert(k, m);
            self.active.insert(k.0);
        }
    }

    /// `c` narrowed by the branch at the end of `q` towards one successor.
    fn edge(&mut self, c: Bool, q: usize, taken: bool) -> Bool {
        match self.when[q] {
            Some(w) if taken => self.b.and(c, w),
            Some(w) => {
                let nw = self.b.not(w);
                self.b.and(c, nw)
            }
            None => c,
        }
    }

    /// Joins whose constant fails on some edge, given what lanes know.
    fn wrong_joins(&mut self, cond: &[Bool]) -> Vec<Value> {
        let mut wrong = Vec::new();
        let mut j = 0;
        // Checking an argument can resolve another join; it is checked too.
        while j < self.joins.len() {
            let (block, id, value) = (self.joins[j].block, self.joins[j].id, self.joins[j].value);
            for (n, a) in self.joins[j].args.clone().into_iter().enumerate() {
                let (q, taken) = self.incoming[block][n];
                let e = self.edge(cond[q], q, taken);
                let mut m = self.mask(a).0;
                if !value {
                    m = self.b.not(m);
                }
                if !self.b.implies(e, m) {
                    wrong.push(id);
                    break;
                }
            }
            j += 1;
        }
        wrong
    }

    fn finish(
        mut self,
        execs: &[Vec<Option<Bool>>],
        kill_lanes: Discards,
        cond: &[Bool],
    ) -> Result<Structured, ShaderError> {
        let blocks = &self.p.blocks;
        let b = &mut self.b;
        let guards = blocks
            .iter()
            .enumerate()
            .map(|(n, block)| {
                // Reachability is fixed within the block. Vector instructions
                // with the same EXEC therefore need the same guard.
                let mut last_guard = None;
                block
                    .insts
                    .iter()
                    .zip(&execs[n])
                    .map(|(inst, exec)| match (exec, &inst.fields) {
                        (None, _)
                        | (_, Fields::Sop { .. } | Fields::Sopp { .. } | Fields::Smem { .. }) => {
                            None
                        }
                        (&Some(e), _) => {
                            if let Some((prev, guard)) = last_guard
                                && prev == e
                            {
                                return guard;
                            }
                            let guard = (!b.implies(cond[n], e)).then(|| b.given(e, cond[n]));
                            last_guard = Some((e, guard));
                            guard
                        }
                    })
                    .collect()
            })
            .collect();
        let exits = blocks
            .iter()
            .enumerate()
            .map(|(n, block)| match block.exit {
                Exit::Jump(t) => LaneExit::Jump(t),
                Exit::End => LaneExit::End,
                Exit::Indirect => LaneExit::Indirect,
                Exit::Branch { taken, not_taken } => LaneExit::Branch {
                    when: match self.any_when[n] {
                        Some(any) => any,
                        None => b.given(self.when[n].unwrap_or(Bool::FALSE), cond[n]),
                    },
                    taken,
                    not_taken,
                },
            })
            .collect();
        let converged: Vec<usize> =
            (0..blocks.len()).filter(|&n| self.any_when[n].is_some()).collect();
        if self.b.overflow {
            return Err(TOO_LARGE);
        }
        let masks: Map<Value, Bool> = self.masks.iter().map(|(&(lo, _), &m)| (lo, m)).collect();
        let joined = if self.lockstep { Map::default() } else { self.joined(&masks, cond) };
        Ok(Structured {
            masks,
            joined,
            other: self.other.iter().map(|(&(lo, _), &m)| (lo, m)).collect(),
            highs: self
                .masks
                .keys()
                .filter(|(lo, hi)| lo != hi)
                .map(|&(lo, hi)| (hi, lo))
                .collect(),
            paired_masks: if self.p.wave64 {
                self.masks
            } else {
                Map::default()
            },
            paired_other: if self.p.wave64 {
                self.other
            } else {
                Map::default()
            },
            active: self.active,
            restored: self.restored,
            discards: kill_lanes,
            bools: self.b,
            exits,
            guards,
            reach: cond.to_vec(),
            lockstep: self.lockstep,
            converged,
        })
    }

    /// [`Structured::joined`].
    fn joined(
        &mut self,
        masks: &Map<Value, Bool>,
        cond: &[Bool],
    ) -> Map<(usize, usize, Value), Bool> {
        let p = self.p;
        let mut joined = Map::default();
        for (block, b) in p.blocks.iter().enumerate() {
            if b.phis.is_empty() {
                continue;
            }
            for n in 0..self.incoming[block].len() {
                let (q, taken) = self.incoming[block][n];
                if b.preds.get(n) != Some(&q) {
                    continue;
                }
                // Lanes taking the edge: those entering `q` that branch this way (either way
                // when both edges lead here, as the lowering joins them in one block).
                let both =
                    p.blocks[q].exit.successors().iter().filter(|&&s| s == block).count() > 1;
                let care = if both { cond[q] } else { self.edge(cond[q], q, taken) };
                for phi in &b.phis {
                    let Some(&arg) = phi.args.get(n) else { continue };
                    let Some(&m) = masks.get(&arg) else { continue };
                    let r = self.b.within(m, care);
                    if r != m {
                        joined.insert((block, n, arg), r);
                    }
                }
            }
        }
        joined
    }

    fn key(&self, value: impl Fn(Reg) -> Option<Value>, code: u8) -> Option<Key> {
        let lo = value(Reg::S(code))?;
        let hi = if self.p.wave64 {
            value(Reg::S(code + 1))?
        } else {
            lo
        };
        Some((lo, hi))
    }

    fn born(&self, v: Value) -> usize {
        match (self.defs.get(&v), self.phis.get(&v)) {
            (Some(&(b, _)), _) | (_, Some(&(b, _))) => self.index[b],
            _ => 0,
        }
    }

    fn constant(&mut self, v: u64) -> Bool {
        let v = if self.p.wave64 { v } else { v & 0xFFFF_FFFF };
        match v {
            0 => Bool::FALSE,
            _ if v == u64::MAX >> (32 * u8::from(!self.p.wave64)) => Bool::TRUE,
            _ => self.b.atom(Atom::Constant(v), 0),
        }
    }

    fn has_opaque(&self, b: Bool) -> bool {
        self.b
            .support(b)
            .iter()
            .any(|a| matches!(a, Atom::Opaque(..)))
    }

    fn half_const(op: &Operand) -> Option<u32> {
        match *op {
            Operand::Scalar { code: NULL, .. } => Some(0),
            Operand::Const(c) => crate::resource::inline(c),
            Operand::Literal(x) => Some(x),
            _ => None,
        }
    }

    /// The key the last XORs of a swap ([`xored_back`]) give back in `k`, each half, or both
    /// halves of a 32-lane key.
    fn copy_key(&self, k: Key) -> Option<Key> {
        let p = self.p;
        let def = |x: Value| self.defs.get(&x).map(|&(b, i)| &p.blocks[b].insts[i]);
        let copy = |v: Value| {
            let inst = def(v)?;
            xored_back(inst, inst.writes.iter().position(|&(_, x)| x == v)? as u8, def)
        };
        let lo = copy(k.0)?;
        let hi = if p.wave64 { copy(k.1)? } else { lo };
        Some((lo, hi))
    }

    /// One step back across a 32-bit value-preserving copy or spill restore.
    fn unwrap_half_step(&self, v: Value) -> Option<Value> {
        if let Some(&s) = self.restored.get(&v) {
            return Some(s);
        }
        if !self.p.wave64 {
            return None;
        }
        let &(b, i) = self.defs.get(&v)?;
        let inst = &self.p.blocks[b].insts[i];
        let Fields::Sop { src, .. } = &inst.fields else {
            return None;
        };
        let scalar = |op: &Operand| match *op {
            Operand::Scalar { code, .. } if code != NULL => inst.read(Reg::S(code)),
            _ => None,
        };
        match (inst.name(), src.as_slice()) {
            ("s_mov_b32", [a]) => scalar(a),
            ("s_and_b32", [a, c]) if Self::half_const(c) == Some(u32::MAX) => scalar(a),
            ("s_and_b32", [a, c]) if Self::half_const(a) == Some(u32::MAX) => scalar(c),
            ("s_or_b32" | "s_xor_b32", [a, c]) if Self::half_const(c) == Some(0) => scalar(a),
            ("s_or_b32" | "s_xor_b32", [a, c]) if Self::half_const(a) == Some(0) => scalar(c),
            ("s_andn2_b32", [a, c]) if Self::half_const(c) == Some(0) => scalar(a),
            _ => None,
        }
    }

    fn unwrap_key(&self, mut k: Key) -> Key {
        for _ in 0..16 {
            if self.masks.contains_key(&k) || self.other.contains_key(&k) {
                break;
            }
            let (u0, u1) = (self.unwrap_half_step(k.0), self.unwrap_half_step(k.1));
            let next = (u0.unwrap_or(k.0), u1.unwrap_or(k.1));
            if next == k {
                break;
            }
            k = next;
        }
        k
    }

    /// 32-bit constant held by scalar value `v`, following copies and spills.
    fn const32(&self, mut v: Value) -> Option<u32> {
        for _ in 0..16 {
            if let Some(&c) = self.restored_const.get(&v) {
                return Some(c);
            }
            if let Some(&(b, i)) = self.defs.get(&v) {
                let inst = &self.p.blocks[b].insts[i];
                if let Fields::Sop { src, imm, .. } = &inst.fields {
                    let same_reg = |a: &Operand, c: &Operand| {
                        matches!(a, Operand::Scalar { code, .. } if *code != NULL) && a == c
                    };
                    match (inst.name(), src.as_slice()) {
                        // A field mask of constant width and place; of a pair, this value's half.
                        ("s_bfm_b32" | "s_bfm_b64", [w, at]) => {
                            let bits = if inst.name() == "s_bfm_b32" { 31 } else { 63 };
                            let w = Self::half_const(w)? & bits;
                            let at = Self::half_const(at)? & bits;
                            let m = ((1u64 << w) - 1) << at;
                            let high = inst.writes.iter().position(|&(_, x)| x == v)? == 1;
                            return Some((m >> (32 * u8::from(high))) as u32);
                        }
                        // A pair's integer constant, sign-extended; of a pair, this value's half.
                        ("s_mov_b64", [Operand::Const(c @ 128..=208)]) => {
                            let c = i64::from(*c);
                            let m = (if c <= 192 { c - 128 } else { 192 - c }) as u64;
                            let high = inst.writes.iter().position(|&(_, x)| x == v)? == 1;
                            return Some((m >> (32 * u8::from(high))) as u32);
                        }
                        ("s_mov_b32", [a]) => {
                            if let Some(c) = Self::half_const(a) {
                                return Some(c);
                            }
                        }
                        ("s_movk_i32", _) => {
                            if let Some(x) = imm {
                                return Some(i32::from(*x as i16) as u32);
                            }
                        }
                        ("s_xor_b32" | "s_andn2_b32" | "s_sub_u32" | "s_sub_i32", [a, c])
                            if same_reg(a, c) =>
                        {
                            return Some(0);
                        }
                        ("s_orn2_b32", [a, c]) if same_reg(a, c) => return Some(u32::MAX),
                        ("s_and_b32", [a, c])
                            if Self::half_const(a) == Some(0)
                                || Self::half_const(c) == Some(0) =>
                        {
                            return Some(0);
                        }
                        ("s_or_b32", [a, c])
                            if Self::half_const(a) == Some(u32::MAX)
                                || Self::half_const(c) == Some(u32::MAX) =>
                        {
                            return Some(u32::MAX);
                        }
                        _ => {}
                    }
                }
            }
            v = self.unwrap_half_step(v)?;
        }
        None
    }

    fn half_op(&self, inst: &Inst, op: &Operand) -> Option<HalfOp> {
        if let Some(c) = Self::half_const(op) {
            return Some(HalfOp::Const(c));
        }
        match *op {
            Operand::Scalar { code, .. } if code != NULL => {
                let v = inst.read(Reg::S(code))?;
                Some(self.const32(v).map_or(HalfOp::Val(v), HalfOp::Const))
            }
            _ => None,
        }
    }

    /// Matches two distinct 32-bit SOP instructions defining the low and high
    /// halves of a wave64 pair with the same bitwise, select, or cmov op.
    fn split_pair(&self, k: Key) -> Option<SplitPair> {
        let (d0, d1) = (self.defs.get(&k.0)?, self.defs.get(&k.1)?);
        if d0 == d1 {
            return None;
        }
        let (i0, i1) = (
            &self.p.blocks[d0.0].insts[d0.1],
            &self.p.blocks[d1.0].insts[d1.1],
        );
        let (
            Fields::Sop {
                dst: dst0,
                src: s0,
                imm: imm0,
            },
            Fields::Sop {
                dst: dst1,
                src: s1,
                imm: imm1,
            },
        ) = (&i0.fields, &i1.fields)
        else {
            return None;
        };
        match (i0.name(), i1.name()) {
            ("s_not_b32", "s_not_b32") => Some(SplitPair::Not(
                self.half_op(i0, s0.first()?)?,
                self.half_op(i1, s1.first()?)?,
            )),
            ("s_cselect_b32", "s_cselect_b32") => {
                let scc = i0.read(Reg::Scc)?;
                if i1.read(Reg::Scc) != Some(scc) {
                    return None;
                }
                Some(SplitPair::Select {
                    scc,
                    a: (
                        self.half_op(i0, s0.first()?)?,
                        self.half_op(i1, s1.first()?)?,
                    ),
                    c: (
                        self.half_op(i0, s0.get(1)?)?,
                        self.half_op(i1, s1.get(1)?)?,
                    ),
                })
            }
            ("s_cmov_b32" | "s_cmovk_i32", "s_cmov_b32" | "s_cmovk_i32") => {
                let scc = i0.read(Reg::Scc)?;
                if i1.read(Reg::Scc) != Some(scc) {
                    return None;
                }
                let src_half = |inst: &Inst, s: &[Operand], imm: Option<u16>| {
                    if inst.name() == "s_cmovk_i32" {
                        imm.map(|x| HalfOp::Const(i32::from(x as i16) as u32))
                    } else {
                        self.half_op(inst, s.first()?)
                    }
                };
                Some(SplitPair::Select {
                    scc,
                    a: (src_half(i0, s0, *imm0)?, src_half(i1, s1, *imm1)?),
                    c: (
                        self.half_op(i0, dst0.as_ref()?)?,
                        self.half_op(i1, dst1.as_ref()?)?,
                    ),
                })
            }
            (n0, n1) if n0 == n1 => {
                let op = n0.strip_prefix("s_")?.strip_suffix("_b32")?;
                let comm = match op {
                    "and" | "or" | "xor" | "nand" | "nor" | "xnor" => true,
                    "andn2" | "orn2" => false,
                    _ => return None,
                };
                Some(SplitPair::Bin {
                    op,
                    a0: self.half_op(i0, s0.first()?)?,
                    b0: self.half_op(i0, s0.get(1)?)?,
                    a1: self.half_op(i1, s1.first()?)?,
                    b1: self.half_op(i1, s1.get(1)?)?,
                    comm,
                })
            }
            _ => None,
        }
    }

    /// Read-only check whether `k` derives from a tracked mask in `self.masks`
    /// without creating any `Atom::Opaque`.
    fn derives_mask(&self, k: Key, depth: u8) -> bool {
        if depth == 0 {
            return false;
        }
        if self.masks.contains_key(&k) {
            return true;
        }
        if self.other.contains_key(&k) {
            return false;
        }
        let (u0, u1) = (self.unwrap_half_step(k.0), self.unwrap_half_step(k.1));
        if u0.is_some() || u1.is_some() {
            let next = (u0.unwrap_or(k.0), u1.unwrap_or(k.1));
            if next != k && self.derives_mask(next, depth - 1) {
                return true;
            }
        }
        if !self.p.wave64 {
            return false;
        }
        let pair_has_mask = |a: HalfOp, c: HalfOp| match (a, c) {
            (HalfOp::Val(v0), HalfOp::Val(v1)) => self.derives_mask((v0, v1), depth - 1),
            _ => false,
        };
        let pair_compat = |a: HalfOp, c: HalfOp| {
            matches!(
                (a, c),
                (HalfOp::Const(_), HalfOp::Const(_)) | (HalfOp::Val(_), HalfOp::Val(_))
            )
        };
        match self.split_pair(k) {
            Some(SplitPair::Not(a0, a1)) => pair_has_mask(a0, a1),
            Some(SplitPair::Select { a, c, .. }) => {
                pair_compat(a.0, a.1)
                    && pair_compat(c.0, c.1)
                    && (pair_has_mask(a.0, a.1) || pair_has_mask(c.0, c.1))
            }
            Some(SplitPair::Bin {
                a0,
                b0,
                a1,
                b1,
                comm,
                ..
            }) => {
                pair_compat(a0, a1)
                    && pair_compat(b0, b1)
                    && (pair_has_mask(a0, a1) || pair_has_mask(b0, b1))
                    || comm
                        && pair_compat(a0, b1)
                        && pair_compat(b0, a1)
                        && (pair_has_mask(a0, b1) || pair_has_mask(b0, a1))
            }
            None => false,
        }
    }

    /// Resolves `k` only if it is a known structural mask or constant (never
    /// returning a diagram containing `Atom::Opaque`).
    fn try_known(&mut self, k: Key, depth: u8) -> Option<(Bool, bool)> {
        if depth == 0 {
            return None;
        }
        if let Some(&m) = self.masks.get(&k) {
            return (!self.has_opaque(m)).then_some((m, true));
        }
        if let Some(&m) = self.other.get(&k) {
            return (!self.has_opaque(m)).then_some((m, false));
        }
        if (self.phis.contains_key(&k.0) || self.phis.contains_key(&k.1)) && !self.joins_loaded(k) {
            if let Some((m, d)) = self.join(k)
                && !self.has_opaque(m)
            {
                let cache = if d { &mut self.masks } else { &mut self.other };
                cache.insert(k, m);
                return Some((m, d));
            }
            return None;
        }
        let (lo, hi) = (self.defs.get(&k.0).copied(), self.defs.get(&k.1).copied());
        if let (Some(at), Some(hi_at)) = (lo, hi)
            && at == hi_at
        {
            let inst = &self.p.blocks[at.0].insts[at.1];
            if let Some(r) = self.sop(inst)
                && let Some((_, m)) = r.dst
                && !self.has_opaque(m)
            {
                let cache = if r.derived {
                    &mut self.masks
                } else {
                    &mut self.other
                };
                cache.insert(k, m);
                return Some((m, r.derived));
            }
            // A wave32 constant a lane-width op does not make (`s_bfm_b64`'s halves).
            if self.p.wave64 {
                return None;
            }
        }
        if !self.p.wave64 {
            if let Some(c) = self.const32(k.0) {
                let m = self.constant(u64::from(c));
                self.other.insert(k, m);
                return Some((m, false));
            }
            return None;
        }
        let (m, d) = self.split_wave64(k, depth - 1)?;
        let cache = if d { &mut self.masks } else { &mut self.other };
        cache.insert(k, m);
        Some((m, d))
    }

    /// Resolves a wave64 mask or constant built from two 32-bit halves
    /// (copies, spill restores, constants, or matching 32-bit SOP ops).
    fn split_wave64(&mut self, k: Key, depth: u8) -> Option<(Bool, bool)> {
        if depth == 0 {
            return None;
        }
        let (u0, u1) = (self.unwrap_half_step(k.0), self.unwrap_half_step(k.1));
        if u0.is_some() || u1.is_some() {
            let next = (u0.unwrap_or(k.0), u1.unwrap_or(k.1));
            if next != k
                && let Some(res) = self.try_known(next, depth - 1)
            {
                return Some(res);
            }
        }
        if let (Some(c0), Some(c1)) = (self.const32(k.0), self.const32(k.1)) {
            let v = u64::from(c0) | (u64::from(c1) << 32);
            return Some((self.constant(v), false));
        }
        let eval_pair = |l: &mut Self, a: HalfOp, c: HalfOp| -> Option<(Bool, bool)> {
            match (a, c) {
                (HalfOp::Const(lo), HalfOp::Const(hi)) => {
                    let v = u64::from(lo) | (u64::from(hi) << 32);
                    Some((l.constant(v), false))
                }
                (HalfOp::Val(v0), HalfOp::Val(v1)) => l.try_known((v0, v1), depth - 1),
                _ => None,
            }
        };
        match self.split_pair(k)? {
            SplitPair::Not(a0, a1) => {
                let (a, d) = eval_pair(self, a0, a1)?;
                Some((self.b.not(a), d))
            }
            SplitPair::Select { scc, a, c } => {
                let (a, d0) = eval_pair(self, a.0, a.1)?;
                let (c, d1) = eval_pair(self, c.0, c.1)?;
                let born = self.born(scc);
                let u = self.b.atom(Atom::Uniform(scc), born);
                Some((self.b.ite(u, a, c), d0 || d1))
            }
            SplitPair::Bin {
                op,
                a0,
                b0,
                a1,
                b1,
                comm,
            } => {
                let (a, da, c, dc) =
                    if let (Some((a, da)), Some((c, dc))) =
                        (eval_pair(self, a0, a1), eval_pair(self, b0, b1))
                    {
                        (a, da, c, dc)
                    } else if comm
                        && let (Some((a, da)), Some((c, dc))) =
                            (eval_pair(self, a0, b1), eval_pair(self, b0, a1))
                    {
                        (a, da, c, dc)
                    } else {
                        return None;
                    };
                let r = self.combine(op, a, c)?;
                Some((r, da || dc))
            }
        }
    }

    fn exec(&mut self, inst: &Inst) -> Bool {
        match self.key(|r| inst.read(r), EXEC) {
            Some(k) => self.mask(k).0,
            None => Bool::TRUE,
        }
    }

    /// The mask a value pair holds, and whether it derives from EXEC or a
    /// VALU result.
    fn mask(&mut self, k: Key) -> (Bool, bool) {
        if let Some(&m) = self.masks.get(&k) {
            return (m, true);
        }
        if let Some(&m) = self.other.get(&k) {
            return (m, false);
        }
        let p = self.p;
        let restored = (
            self.restored.get(&k.0).copied(),
            self.restored.get(&k.1).copied(),
        );
        let (lo, hi) = (self.defs.get(&k.0).copied(), self.defs.get(&k.1).copied());
        let def = |d: Option<(usize, usize)>| d.map(|(b, i)| &p.blocks[b].insts[i]);
        // What an EXEC write the pass does not follow leaves there.
        let exec_write = |d: Option<(usize, usize)>, v: Value| {
            def(d).is_some_and(|i| {
                i.write(Reg::S(EXEC)) == Some(v) || i.write(Reg::S(EXEC + 1)) == Some(v)
            })
        };
        let exec_w = exec_write(lo, k.0) || exec_write(hi, k.1);
        let (m, derived) = match (self.join(k), restored) {
            (Some(join), _) => join,
            // A mask spilled to VGPR lanes and read back: the same mask.
            (None, (Some(rlo), Some(rhi))) => self.mask((rlo, rhi)),
            (None, _) => {
                if let (Some(at), Some(hi_at)) = (lo, hi)
                    && at == hi_at
                    && let Some(r) = def(lo).and_then(|i| self.sop(i))
                    && let Some((_, m)) = r.dst
                {
                    (m, r.derived || exec_w)
                } else if !p.wave64
                    && let Some(c) = self.const32(k.0)
                {
                    (self.constant(u64::from(c)), exec_w)
                } else if p.wave64
                    && let Some((m, d)) = self.split_wave64(k, 16)
                {
                    (m, d || exec_w)
                } else if let Some(src) = self.copy_key(k) {
                    // The last XOR of a swap (also of a pair a 32-lane program swaps with
                    // `s_xor_b64`): the mask it gives back, bit for bit. (Moves are `sop`'s.)
                    let (m, d) = self.mask(src);
                    (m, d || exec_w)
                } else {
                    let born = self.born(k.0).max(self.born(k.1));
                    (self.b.atom(Atom::Opaque(k.0, k.1), born), exec_w)
                }
            }
        };
        let cache = if derived {
            &mut self.masks
        } else {
            &mut self.other
        };
        cache.insert(k, m);
        (m, derived)
    }

    /// A mask joined by phis at a block entry, and whether a mask coming in
    /// on a forward edge derives from EXEC or a VALU result. Where every
    /// lane arriving so far has the incoming mask set (or clear), the join
    /// is that constant, for a lane can only read it after arriving.
    fn join(&mut self, k: Key) -> Option<(Bool, bool)> {
        let p = self.p;
        let (lo, hi) = (self.phis.get(&k.0).copied(), self.phis.get(&k.1).copied());
        let (lo, hi, block) = match (lo, hi) {
            (Some((a, ia)), Some((b, ib))) if a == b => (Some((a, ia)), Some((b, ib)), a),
            (Some((a, ia)), Some((b, ib))) => {
                let (ra, rb) = (self.index[a], self.index[b]);
                if ra == usize::MAX || rb == usize::MAX {
                    return None;
                }
                if ra > rb {
                    (Some((a, ia)), None, a)
                } else {
                    (None, Some((b, ib)), b)
                }
            }
            (Some((b, i)), None) => (Some((b, i)), None, b),
            (None, Some((b, i))) => (None, Some((b, i)), b),
            (None, None) => return None,
        };
        let target = &p.blocks[block];
        let arg = |phi: Option<(usize, usize)>, own: Value, n: usize| {
            phi.map_or(own, |(_, i)| target.phis[i].args[n])
        };
        let args: Vec<Key> = (0..target.preds.len())
            .map(|n| (arg(lo, k.0, n), arg(hi, k.1, n)))
            .collect();
        if let Some(x) = self.unchanged(k, &args) {
            return Some(self.mask(x));
        }
        let id = lo.map_or(k.1, |_| k.0);
        let mut derived = false;
        // (edge condition, mask) per forward edge; back edges come later.
        let mut forward = Vec::new();
        for (n, &a) in args.iter().enumerate() {
            let (q, taken) = self.incoming[block][n];
            if self.index[q] < self.index[block] {
                let (m, d) = self.mask(a);
                derived |= d;
                let e = self.edge(self.first[q], q, taken);
                forward.push((e, m));
            }
        }
        if forward.len() == args.len()
            && let Some(&(_, m)) = forward.first()
            && forward.iter().all(|f| f.1 == m)
        {
            return Some((m, derived));
        }
        if !self.unresolved.contains(&id) {
            for value in [true, false] {
                let b = &mut self.b;
                let holds = forward.iter().all(|&(e, m)| {
                    let m = if value { m } else { b.not(m) };
                    b.implies(e, m)
                });
                if holds {
                    self.joins.push(Join {
                        block,
                        id,
                        value,
                        args,
                    });
                    let m = if value { Bool::TRUE } else { Bool::FALSE };
                    return Some((m, derived));
                }
            }
        }
        let born = self.index[block];
        Some((self.b.atom(Atom::Phi(id), born), derived))
    }

    /// The one value a join of `args` at `k` holds when every edge brings `k` itself, a copy of
    /// it, or that value (a register a loop carries round and spills, but never changes).
    fn unchanged(&self, k: Key, args: &[Key]) -> Option<Key> {
        let p = self.p;
        let copy = |v: Value| -> Option<Value> {
            if let Some(&s) = self.restored.get(&v) {
                return Some(s);
            }
            let def = |x: Value| self.defs.get(&x).map(|&(b, i)| &p.blocks[b].insts[i]);
            copied(def(v)?, v, def)
        };
        let phi_args = |k: Key| -> Option<Vec<Key>> {
            let (&(b, i), &(hb, hi)) = (self.phis.get(&k.0)?, self.phis.get(&k.1)?);
            (b == hb).then(|| {
                let (lo, hi) = (&p.blocks[b].phis[i], &p.blocks[b].phis[hi]);
                lo.args.iter().copied().zip(hi.args.iter().copied()).collect()
            })
        };
        let (mut seen, mut todo, mut leaf) = (Set::default(), args.to_vec(), None);
        seen.insert(k);
        while let Some(mut a) = todo.pop() {
            // Each half on its own: a pair's copy can be two `s_mov_b32`s, or one half's.
            while let next @ (lo, hi) = (copy(a.0).unwrap_or(a.0), copy(a.1).unwrap_or(a.1))
                && next != a
            {
                a = (lo, hi);
            }
            if !seen.insert(a) {
                continue;
            }
            // shortcut: a bounded web, as joins of spilled loop registers are small.
            if seen.len() > 64 {
                return None;
            }
            match phi_args(a) {
                Some(more) => todo.extend(more),
                None if leaf.is_none_or(|x| x == a) => leaf = Some(a),
                None => return None,
            }
        }
        leaf
    }

    fn operand(&mut self, inst: &Inst, op: &Operand) -> Option<(Bool, bool)> {
        Some(match *op {
            Operand::Scalar { code: NULL, .. } => (Bool::FALSE, false),
            Operand::Scalar { code, .. } => {
                let k = self.key(|r| inst.read(r), code)?;
                self.mask(k)
            }
            Operand::Const(c @ 128..=208) => {
                let v = if c <= 192 {
                    i64::from(c) - 128
                } else {
                    192 - i64::from(c)
                };
                (self.constant(v as u64), false)
            }
            Operand::Literal(x) => (self.constant(u64::from(x)), false),
            _ => return None,
        })
    }

    /// Lane-mask meaning of a lane-width scalar operation.
    fn sop(&mut self, inst: &Inst) -> Option<SopMasks> {
        let Fields::Sop { dst, src, imm } = &inst.fields else {
            return None;
        };
        let dst_op = match dst {
            Some(op @ Operand::Scalar { code, .. }) if *code != NULL => Some(*op),
            _ => None,
        };
        let dst = match dst_op {
            Some(Operand::Scalar { code, .. }) => self.key(|r| inst.write(r), code),
            _ => None,
        };
        let exec_out = self.key(|r| inst.write(r), EXEC);
        if !self.p.wave64 {
            match inst.name() {
                "s_movk_i32" => {
                    let v = i32::from((*imm)? as i16) as u32;
                    let r = self.constant(u64::from(v));
                    return Some(SopMasks {
                        dst: dst.map(|d| (d, r)),
                        exec: exec_out.map(|e| (e, r)),
                        derived: exec_out.is_some(),
                        scc: None,
                    });
                }
                "s_cmovk_i32" => {
                    let v = i32::from((*imm)? as i16) as u32;
                    let a = self.constant(u64::from(v));
                    let (old, d) = self.operand(inst, &dst_op?)?;
                    let scc = inst.read(Reg::Scc)?;
                    let born = self.born(scc);
                    let u = self.b.atom(Atom::Uniform(scc), born);
                    let r = self.b.ite(u, a, old);
                    return Some(SopMasks {
                        dst: dst.map(|k| (k, r)),
                        exec: exec_out.map(|e| (e, r)),
                        derived: exec_out.is_some() || d,
                        scc: None,
                    });
                }
                _ => {}
            }
        }
        let width = if self.p.wave64 { "_b64" } else { "_b32" };
        let op = inst.name().strip_prefix("s_")?.strip_suffix(width)?;
        let (save, f) = match (op.strip_suffix("_saveexec"), op.strip_suffix("_wrexec")) {
            (Some(f), _) => (Some(true), f),
            (_, Some(f)) => (Some(false), f),
            _ => (None, op),
        };
        let mut derived = exec_out.is_some() || save.is_some();
        let mut arg = |n: usize, l: &mut Self| {
            let (m, d) = l.operand(inst, src.get(n)?)?;
            derived |= d;
            Some(m)
        };
        if let Some(saveexec) = save {
            let s = arg(0, self)?;
            let exec = self.exec(inst);
            let new = self.combine(f, s, exec)?;
            let saved = if saveexec { exec } else { new };
            return Some(SopMasks {
                dst: dst.map(|d| (d, saved)),
                exec: exec_out.map(|e| (e, new)),
                derived,
                scc: Some(new),
            });
        }
        let (result, scc) = match op {
            "mov" => (arg(0, self)?, None),
            "cmov" => {
                let a = arg(0, self)?;
                let (old, d) = self.operand(inst, &dst_op?)?;
                derived |= d;
                let scc = inst.read(Reg::Scc)?;
                let born = self.born(scc);
                let u = self.b.atom(Atom::Uniform(scc), born);
                (self.b.ite(u, a, old), None)
            }
            "not" => {
                let a = arg(0, self)?;
                let r = self.b.not(a);
                (r, Some(r))
            }
            "wqm" => {
                let a = arg(0, self)?;
                let lo = dst.or(exec_out)?.0;
                let born = self.born(lo);
                let q = self.b.atom(Atom::Quad(lo), born);
                let r = self.b.or(a, q);
                (r, Some(r))
            }
            "cselect" => {
                let (a, c) = (arg(0, self)?, arg(1, self)?);
                let scc = inst.read(Reg::Scc)?;
                let born = self.born(scc);
                let u = self.b.atom(Atom::Uniform(scc), born);
                (self.b.ite(u, a, c), None)
            }
            _ => {
                let (a, c) = (arg(0, self)?, arg(1, self)?);
                let r = self.combine(op, a, c)?;
                (r, Some(r))
            }
        };
        Some(SopMasks {
            dst: dst.map(|d| (d, result)),
            exec: exec_out.map(|e| (e, result)),
            derived,
            scc,
        })
    }

    fn combine(&mut self, f: &str, a: Bool, c: Bool) -> Option<Bool> {
        let b = &mut self.b;
        Some(match f {
            "and" => b.and(a, c),
            "or" => b.or(a, c),
            "xor" => b.xor(a, c),
            "andn2" => {
                let nc = b.not(c);
                b.and(a, nc)
            }
            "orn2" => {
                let nc = b.not(c);
                b.or(a, nc)
            }
            "andn1" => {
                let na = b.not(a);
                b.and(na, c)
            }
            "orn1" => {
                let na = b.not(a);
                b.or(na, c)
            }
            "nand" => {
                let r = b.and(a, c);
                b.not(r)
            }
            "nor" => {
                let r = b.or(a, c);
                b.not(r)
            }
            "xnor" => {
                let r = b.xor(a, c);
                b.not(r)
            }
            _ => return None,
        })
    }

    /// Records the masks `inst` defines; `exec` is EXEC there, if known.
    fn step(&mut self, inst: &Inst, exec: Option<Bool>) {
        let name = inst.name();
        match &inst.fields {
            Fields::Sop { dst, src, imm } => {
                let mut takes_mask = false;
                let extra = dst.as_ref().filter(|_| name.starts_with("s_cmov"));
                for s in src.iter().chain(extra) {
                    if let Operand::Scalar { code, .. } = *s
                        && code != NULL
                        && let Some(k) = self.key(|r| inst.read(r), code)
                    {
                        let u = self.unwrap_key(k);
                        let phi = self.phis.contains_key(&u.0) || self.phis.contains_key(&u.1);
                        takes_mask |= self.derives_mask(u, 8)
                            || phi && !self.joins_loaded(u) && self.mask(u).1;
                    }
                }
                let touches_exec =
                    inst.write(Reg::S(EXEC)).is_some() || inst.read(Reg::S(EXEC)).is_some();
                if (takes_mask || touches_exec)
                    && let Some(r) = self.sop(inst).filter(|r| r.derived)
                {
                    for (k, m) in r.dst.into_iter().chain(r.exec) {
                        self.masks.insert(k, m);
                        // EXEC itself holds the lanes that run here.
                        if (r.exec.is_some_and(|e| e.0 == k)
                            || exec.is_some_and(|e| self.b.implies(m, e)))
                            && inst.writes.iter().any(|w| w.1 == k.0)
                        {
                            self.active.insert(k.0);
                        }
                    }
                    if let (Some(scc), Some(m)) = (inst.write(Reg::Scc), r.scc) {
                        self.scc_lane.insert(scc, m);
                    }
                }
                // Wave64: `s_or_b32 tmp, lo, hi` sets SCC iff `(lo | hi) != 0`
                // ("some lane of the 64-bit mask is set").
                if self.p.wave64
                    && name == "s_or_b32"
                    && let Some(scc) = inst.write(Reg::Scc)
                    && let [
                        Operand::Scalar { code: a, .. },
                        Operand::Scalar { code: c, .. },
                    ] = src[..]
                    && a != NULL
                    && c != NULL
                    && let (Some(va), Some(vc)) = (inst.read(Reg::S(a)), inst.read(Reg::S(c)))
                {
                    for k in [(va, vc), (vc, va)] {
                        let u = self.unwrap_key(k);
                        if self.derives_mask(u, 8) {
                            let (m, d) = self.mask(k);
                            if d {
                                self.scc_lane.insert(scc, m);
                                break;
                            }
                        }
                    }
                }
                // `s_cmp_eq/lg` of a mask: "no lane differs" per lane.
                let width = if self.p.wave64 { "64" } else { "32" };
                if takes_mask
                    && let (Some(rest), Some(scc)) =
                        (name.strip_prefix("s_cmp_"), inst.write(Reg::Scc))
                    && rest.strip_suffix(width).is_some_and(|r| {
                        r == "eq_u" || r == "lg_u" || !self.p.wave64 && (r == "eq_i" || r == "lg_i")
                    })
                    && let [a, c] = &src[..]
                    && let (Some((a, _)), Some((c, _))) =
                        (self.operand(inst, a), self.operand(inst, c))
                {
                    let ne = self.b.xor(a, c);
                    let m = if rest.starts_with("eq") {
                        self.b.not(ne)
                    } else {
                        ne
                    };
                    self.scc_lane.insert(scc, m);
                }
                if !self.p.wave64
                    && takes_mask
                    && let (Some(rest), Some(scc), Some(imm)) =
                        (name.strip_prefix("s_cmpk_"), inst.write(Reg::Scc), *imm)
                    && matches!(rest, "eq_i32" | "lg_i32" | "eq_u32" | "lg_u32")
                    && let [a] = &src[..]
                    && let Some((a, _)) = self.operand(inst, a)
                {
                    let v = if rest.ends_with("i32") {
                        i32::from(imm as i16) as u32
                    } else {
                        u32::from(imm)
                    };
                    let c = self.constant(u64::from(v));
                    let ne = self.b.xor(a, c);
                    let m = if rest.starts_with("eq") {
                        self.b.not(ne)
                    } else {
                        ne
                    };
                    self.scc_lane.insert(scc, m);
                }
            }
            Fields::Valu(v) => {
                let exec = self.exec(inst);
                let lane = |l: &mut Self, k: Key| {
                    let born = l.born(k.0);
                    let a = l.b.atom(Atom::Lane(k.0), born);
                    let m = l.b.and(exec, a);
                    l.masks.insert(k, m);
                    l.active.insert(k.0);
                };
                // A select or carry-in reads a mask nothing else may: a join of
                // compare/carry results is resolved here, as for EXEC.
                if (name == "v_cndmask_b32" || name.ends_with("_ci_u32"))
                    && let Some(&Operand::Scalar { code, .. }) = v.src.get(2)
                    && code != NULL
                    && let Some(k) = self.key(|r| inst.read(r), code)
                {
                    self.mask(k);
                }
                if name.starts_with("v_cmpx") {
                    if let Some(k) = self.key(|r| inst.write(r), EXEC) {
                        lane(self, k);
                    }
                } else {
                    let compare = v.dst.filter(|_| name.starts_with("v_cmp"));
                    for op in compare.iter().chain(&v.carry) {
                        if let Operand::Scalar { code, .. } = *op
                            && let Some(k) = self.key(|r| inst.write(r), code)
                        {
                            lane(self, k);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    /// Whether a join takes a value loaded from memory on some edge: data
    /// that the other paths leave a stale lane mask in place of (a register
    /// reused after a branch), so operations on it are no mask operations.
    fn joins_loaded(&self, k: Key) -> bool {
        [k.0, k.1].iter().any(|v| {
            self.phis.get(v).is_some_and(|&(b, i)| {
                self.p.blocks[b].phis[i].args.iter().any(|a| {
                    self.defs.get(a).is_some_and(|&(db, di)| {
                        matches!(self.p.blocks[db].insts[di].fields, Fields::Smem { .. })
                    })
                })
            })
        })
    }

    /// The `s_andn2` updating a pixel's live mask before `inst` branches to a
    /// discard exit (`kill_exit`), if `inst` tests whether any lane remains.
    fn discard_def(&self, inst: &Inst) -> Option<(usize, usize)> {
        let andn2_name = if self.p.wave64 {
            "s_andn2_b64"
        } else {
            "s_andn2_b32"
        };
        let wqm_name = if self.p.wave64 {
            "s_wqm_b64"
        } else {
            "s_wqm_b32"
        };
        let is_andn2 = |at: (usize, usize)| -> bool {
            let def = &self.p.blocks[at.0].insts[at.1];
            let Fields::Sop {
                dst: Some(Operand::Scalar { code: d, .. }),
                src,
                ..
            } = &def.fields
            else {
                return false;
            };
            def.name() == andn2_name
                && *d != NULL
                && matches!(
                    src.as_slice(),
                    [
                        Operand::Scalar { code: s0, .. },
                        Operand::Scalar { code: s1, .. },
                    ] if *s0 != NULL && *s1 != NULL
                )
        };
        let def_of_pair = |inst: &Inst, code: u8| -> Option<(usize, usize)> {
            let k = self.key(|r| inst.read(r), code)?;
            let d0 = *self.defs.get(&k.0)?;
            let d1 = *self.defs.get(&k.1)?;
            (d0 == d1).then_some(d0)
        };
        let wqm_to_andn2 = |at: (usize, usize)| -> Option<(usize, usize)> {
            let def = &self.p.blocks[at.0].insts[at.1];
            if def.name() != wqm_name {
                return None;
            }
            let Fields::Sop { src, .. } = &def.fields else {
                return None;
            };
            let [Operand::Scalar { code, .. }] = src[..] else {
                return None;
            };
            let prev = def_of_pair(def, code)?;
            is_andn2(prev).then_some(prev)
        };
        let name = inst.name();
        if name.starts_with("s_cbranch_scc") {
            let at = *inst.read(Reg::Scc).and_then(|v| self.defs.get(&v))?;
            if is_andn2(at) {
                return Some(at);
            }
            if let Some(prev) = wqm_to_andn2(at) {
                return Some(prev);
            }
            // `s_cmp_{eq,lg}` of the updated live mask against 0.
            let def = &self.p.blocks[at.0].insts[at.1];
            let width = if self.p.wave64 { "64" } else { "32" };
            let cmp_ok = def
                .name()
                .strip_prefix("s_cmp_")
                .and_then(|r| r.strip_suffix(width))
                .is_some_and(|r| {
                    r == "eq_u" || r == "lg_u" || !self.p.wave64 && (r == "eq_i" || r == "lg_i")
                });
            if cmp_ok && let Fields::Sop { src, .. } = &def.fields {
                let code = match src.as_slice() {
                    [Operand::Scalar { code, .. }, z]
                    | [z, Operand::Scalar { code, .. }]
                        if *code != NULL && Self::half_const(z) == Some(0) =>
                    {
                        *code
                    }
                    _ => return None,
                };
                let prev = def_of_pair(def, code)?;
                if is_andn2(prev) {
                    return Some(prev);
                }
            }
            return None;
        }
        if matches!(name, "s_cbranch_execz" | "s_cbranch_execnz") {
            let at = def_of_pair(inst, EXEC)?;
            return wqm_to_andn2(at);
        }
        None
    }

    /// Whether a lane entering block `b` leaves the program doing nothing but
    /// scalar work and a `done` export to `null` (a discard's exit).
    fn kill_exit(&self, mut b: usize) -> bool {
        for _ in 0..8 {
            let block = &self.p.blocks[b];
            let mut null_done = false;
            for inst in &block.insts {
                match inst.fields {
                    Fields::Exp {
                        target: 9,
                        done: true,
                        ..
                    } => null_done = true,
                    Fields::Sop { .. } | Fields::Sopp { .. } => {}
                    _ => return false,
                }
            }
            match block.exit {
                Exit::End => return null_done,
                Exit::Jump(next) if !null_done => b = next,
                _ => return false,
            }
        }
        false
    }

    /// The per-lane condition under which a block's closing branch is taken.
    fn branch(&mut self, inst: &Inst) -> Bool {
        let exec = self.exec(inst);
        match inst.name() {
            "s_cbranch_execz" => self.b.not(exec),
            "s_cbranch_execnz" => exec,
            n @ ("s_cbranch_vccz" | "s_cbranch_vccnz") => {
                let vcc = match self.key(|r| inst.read(r), VCC) {
                    Some(k) => self.mask(k).0,
                    None => Bool::FALSE,
                };
                let any = self.b.and(vcc, exec);
                if n.ends_with("nz") {
                    any
                } else {
                    self.b.not(any)
                }
            }
            n => {
                let Some(scc) = inst.read(Reg::Scc) else {
                    return Bool::FALSE;
                };
                let set = match self.scc_lane.get(&scc) {
                    Some(&m) if !self.lockstep => m,
                    _ => {
                        let born = self.born(scc);
                        self.b.atom(Atom::Uniform(scc), born)
                    }
                };
                if n == "s_cbranch_scc1" {
                    set
                } else {
                    self.b.not(set)
                }
            }
        }
    }

    /// The branch `inst` ending block `b` of a loop whose lanes leave together
    /// ([`converged_loops`]), `w` its per-lane condition: it tests whether some lane of the
    /// console wave has the bit of the mask it reads (EXEC; VCC and EXEC; a mask operation's
    /// SCC), as the console does, and not the lane's own bit. A lane whose EXEC bit is off then
    /// goes round with the others. The branch's own condition is the [`Atom::Any`] alone
    /// (`any_when`); the edges' (returned) also say that a lane with the bit goes the way of
    /// "some lane", which the atom alone does not tell the diagrams.
    fn leave_together(&mut self, b: usize, inst: &Inst, w: Bool) -> Bool {
        let exec = self.exec(inst);
        let (m, some) = match inst.name() {
            "s_cbranch_execz" => (exec, false),
            "s_cbranch_execnz" => (exec, true),
            n @ ("s_cbranch_vccz" | "s_cbranch_vccnz") => {
                let vcc = match self.key(|r| inst.read(r), VCC) {
                    Some(k) => self.mask(k).0,
                    None => Bool::FALSE,
                };
                (self.b.and(vcc, exec), n.ends_with("nz"))
            }
            n @ ("s_cbranch_scc0" | "s_cbranch_scc1") => {
                match inst.read(Reg::Scc).and_then(|scc| self.scc_lane.get(&scc)) {
                    Some(&m) => (m, n == "s_cbranch_scc1"),
                    None => return w,
                }
            }
            _ => return w,
        };
        if m == Bool::TRUE || m == Bool::FALSE {
            return w;
        }
        let any = self.b.atom(Atom::Any(m, b), self.index[b]);
        let either = self.b.or(any, m);
        let (edge, own) = if some {
            (either, any)
        } else {
            (self.b.not(either), self.b.not(any))
        };
        self.any_when[b] = Some(own);
        edge
    }

    /// The facts assumed at the header `h` of a loop whose lanes leave together, as
    /// `(other mask's low dword, fact)`: for each lane mask `y` the header joins besides EXEC,
    /// "a lane that came in with EXEC on has EXEC or `y`" (`!e | exec | y`, `e` EXEC on entry).
    ///
    /// A lane that left such a loop goes round with EXEC off, and the diagrams cannot see that
    /// the loop keeps a lane that left in the mask it left by: LLVM's loops gather the lanes
    /// done in a mask (`s_or_b64 done, vcc, done; s_andn2_b64 exec, exec, done`) and restore
    /// EXEC from it after the loop (`s_or_b64 exec, exec, done`). Without the fact, every lane
    /// after the loop would be guarded by `exec | done` of its last iteration, which always
    /// holds. A fact holds as the lanes come in from before the loop (EXEC is then `e`); it is
    /// kept only if every back edge keeps it too where it held at the header
    /// ([`Lanes::broken_facts`]), so what remains holds whenever a lane enters the header.
    fn loop_facts(&mut self, h: usize) -> Vec<(Value, Bool)> {
        let p = self.p;
        let phis = &p.blocks[h].phis;
        let pair = |code: u8| {
            let lo = phis.iter().position(|f| f.reg == Reg::S(code))?;
            let hi = if p.wave64 {
                phis.iter().position(|f| f.reg == Reg::S(code + 1))?
            } else {
                lo
            };
            Some((lo, hi))
        };
        let forward: Vec<usize> = (0..self.incoming[h].len())
            .filter(|&n| self.index[self.incoming[h][n].0] < self.index[h])
            .collect();
        let (Some((xl, xh)), &[n]) = (pair(EXEC), &forward[..]) else { return Vec::new() };
        let key = |l: usize, k: usize, n: Option<usize>| match n {
            Some(n) => (phis[l].args[n], phis[k].args[n]),
            None => (phis[l].value, phis[k].value),
        };
        let known = |m: &Map<Key, Bool>, o: &Map<Key, Bool>, k: Key| {
            m.get(&k).or_else(|| o.get(&k)).copied()
        };
        let (Some(x), Some(e)) = (
            known(&self.masks, &self.other, key(xl, xh, None)),
            known(&self.masks, &self.other, key(xl, xh, Some(n))),
        ) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for f in phis {
            let Reg::S(code) = f.reg else { continue };
            if code == EXEC || code == EXEC + 1 || p.wave64 && code % 2 == 1 {
                continue;
            }
            let Some((yl, yh)) = pair(code) else { continue };
            if self.dropped.contains(&(h, f.value)) {
                continue;
            }
            let Some(y) = known(&self.masks, &self.other, key(yl, yh, None)) else { continue };
            let ne = self.b.not(e);
            let xy = self.b.or(x, y);
            out.push((f.value, self.b.or(ne, xy)));
        }
        out
    }

    /// The facts of [`Lanes::loop_facts`] that a back edge does not keep, given `cond`.
    fn broken_facts(&mut self, cond: &[Bool]) -> Vec<(usize, Value)> {
        let p = self.p;
        let mut broken = Vec::new();
        for h in self.headers.clone() {
            let facts = self.loop_facts(h);
            if facts.is_empty() {
                continue;
            }
            let phis = &p.blocks[h].phis;
            let find = |code: u8| phis.iter().position(|f| f.reg == Reg::S(code));
            let half = |l: usize| {
                let Reg::S(code) = phis[l].reg else { return Some(l) };
                if p.wave64 { find(code + 1) } else { Some(l) }
            };
            let Some(xl) = find(EXEC) else { continue };
            let Some(xh) = half(xl) else { continue };
            for n in 0..self.incoming[h].len() {
                let (q, taken) = self.incoming[h][n];
                if self.index[q] < self.index[h] {
                    continue;
                }
                let at = |l: usize, k: usize| (phis[l].args[n], phis[k].args[n]);
                let e = self.edge(cond[q], q, taken);
                let x = self.mask(at(xl, xh)).0;
                for &(y, _) in &facts {
                    if broken.contains(&(h, y)) {
                        continue;
                    }
                    let Some(yl) = phis.iter().position(|f| f.value == y) else { continue };
                    let Some(yh) = half(yl) else { continue };
                    // Where the fact's entry mask is off it holds anyway: only `x | y` is checked,
                    // in the lanes taking the back edge that came in with EXEC on.
                    let fwd = (0..self.incoming[h].len())
                        .find(|&k| self.index[self.incoming[h][k].0] < self.index[h]);
                    let Some(fwd) = fwd else { continue };
                    let entry = self.mask((phis[xl].args[fwd], phis[xh].args[fwd])).0;
                    let yv = self.mask(at(yl, yh)).0;
                    let xy = self.b.or(x, yv);
                    let ne = self.b.not(entry);
                    let fact = self.b.or(ne, xy);
                    if !self.b.implies(e, fact) {
                        broken.push((h, y));
                    }
                }
            }
        }
        broken
    }

    /// What a lane knows on entering each block, to a fixpoint. A loop
    /// header forgets what the back edge says about atoms the loop redefines.
    /// The header of a loop whose lanes leave together also knows its
    /// [`Lanes::loop_facts`].
    fn paths(&mut self) -> Result<Vec<Bool>, ShaderError> {
        let n = self.p.blocks.len();
        let mut cond = vec![Bool::FALSE; n];
        if let Some(&entry) = self.order.first() {
            cond[entry] = Bool::TRUE;
        }
        let mut facts = vec![Bool::TRUE; n];
        for h in self.headers.clone() {
            for (_, f) in self.loop_facts(h) {
                facts[h] = self.b.and(facts[h], f);
            }
        }
        for _ in 0..MAX_ROUNDS {
            let mut changed = false;
            for i in 1..self.order.len() {
                let s = self.order[i];
                let mut c = Bool::FALSE;
                for k in 0..self.incoming[s].len() {
                    let (q, taken) = self.incoming[s][k];
                    let mut e = self.edge(cond[q], q, taken);
                    if i <= self.index[q] {
                        e = self.b.forget(e, i, &mut Map::default());
                    }
                    c = self.b.or(c, e);
                }
                c = self.b.and(c, facts[s]);
                if c != cond[s] {
                    cond[s] = c;
                    changed = true;
                }
            }
            if self.b.overflow {
                return Err(TOO_LARGE);
            }
            if !changed {
                return Ok(cond);
            }
        }
        Err(ShaderError::Isa {
            offset: 0,
            reason: "lane conditions do not settle",
        })
    }
}

const TOO_LARGE: ShaderError = ShaderError::Isa {
    offset: 0,
    reason: "lane conditions too large",
};

/// `ir::build` splits irreducible loops; checked again because everything
/// here assumes a reducible graph.
fn check_reducible(p: &Program, order: &[usize], index: &[usize]) -> Result<(), ShaderError> {
    match crate::ir::irreducible_edge(&p.blocks, order, index) {
        Some((from, _)) => Err(ShaderError::Unsupported {
            offset: p.blocks[from].offset,
            what: "irreducible control flow",
        }),
        None => Ok(()),
    }
}

/// The loops whose lanes must leave together, as the console wave's do: the blocks of their
/// per-lane exits and back edges, which then test whether some lane of the wave is still on
/// ([`Atom::Any`]).
///
/// The per-lane form lets each lane leave a loop on its own, and what runs after it then relies
/// on the host compiler running the lanes that left early together with those that left last,
/// which DXIL does not promise and Apple's compiler does not always do. That matters only where
/// something after the loop looks at other lanes, or at what a lane mask the loop wrote holds in
/// lanes that left early (on the console a compare in a later iteration writes 0 there):
/// [`crosses_lanes`], [`reads_loop_masks`]. Every other loop keeps per-lane exits, which need no
/// guards in its body.
///
/// Not a waterfall loop (one block reading the first lane): its reads are each lane's own, so
/// every lane leaves it after one pass. Reads inside a loop's own body of lanes that left it
/// early are not looked for.
fn converged_loops(p: &Program, st: &Structured) -> (Set<usize>, Vec<usize>) {
    let n = p.blocks.len();
    let order = crate::ir::reverse_postorder(&p.blocks);
    let mut index = vec![usize::MAX; n];
    for (i, &b) in order.iter().enumerate() {
        index[b] = i;
    }
    let succ = |b: usize| p.blocks[b].exit.successors();
    // Natural loops, by header (the graph is reducible).
    let mut loops: Vec<(usize, Vec<bool>)> = Vec::new();
    for &q in &order {
        for h in succ(q) {
            if index[h] > index[q] {
                continue;
            }
            let k = match loops.iter().position(|l| l.0 == h) {
                Some(k) => k,
                None => {
                    loops.push((h, vec![false; n]));
                    loops.len() - 1
                }
            };
            let body = &mut loops[k].1;
            body[h] = true;
            let mut stack = vec![q];
            while let Some(x) = stack.pop() {
                if index[x] == usize::MAX || std::mem::replace(&mut body[x], true) {
                    continue;
                }
                stack.extend(p.blocks[x].preds.iter().copied());
            }
        }
    }
    let (mut out, mut headers) = (Set::default(), Vec::new());
    if loops.is_empty() {
        return (out, headers);
    }
    let per_lane: Vec<bool> = (0..n)
        .map(|b| {
            matches!(st.exits[b], LaneExit::Branch { when, .. }
                if st.bools.support(when).iter().any(|a| !matches!(a, Atom::Uniform(_))))
        })
        .collect();
    // Blocks that read other lanes.
    let crossing: Vec<bool> = (0..n)
        .map(|b| p.blocks[b].insts.iter().any(|i| crosses_lanes(p, st, b, i)))
        .collect();
    for (h, body) in loops {
        let leaves: Vec<usize> = (0..n)
            .filter(|&b| body[b] && per_lane[b] && succ(b).iter().any(|&s| s == h || !body[s]))
            .collect();
        let waterfall = (0..n).all(|b| body[b] == (b == h)) && waterfall_block(p, h);
        if leaves.is_empty() || waterfall {
            continue;
        }
        // The blocks run after the loop (an outer loop's included; the loop's own are not).
        let mut after = vec![false; n];
        let mut stack: Vec<usize> = (0..n)
            .filter(|&b| body[b])
            .flat_map(succ)
            .filter(|&s| !body[s])
            .collect();
        while let Some(x) = stack.pop() {
            if body[x] || std::mem::replace(&mut after[x], true) {
                continue;
            }
            stack.extend(succ(x));
        }
        if (0..n).any(|b| after[b] && crossing[b])
            || reads_loop_masks(p, st, &order, &body, &after)
        {
            out.extend(leaves);
            headers.push(h);
        }
    }
    (out, headers)
}

/// A loop of one block that reads the first lane: a waterfall loop, whose first-lane reads are
/// each lane's own on the host.
fn waterfall_block(p: &Program, b: usize) -> bool {
    p.blocks[b].exit.successors().contains(&b)
        && p.blocks[b].insts.iter().any(|i| i.name() == "v_readfirstlane_b32")
}

/// Whether code in the blocks `after` a loop (of blocks `body`) reads a lane mask the loop wrote,
/// such as VCC from its last compare. On the console a compare in a later iteration writes 0 for
/// a lane that has left; here that lane keeps its own last compare. (Reading other lanes,
/// [`crosses_lanes`], is the other way code after a loop sees the lanes that left it early.)
///
/// Such masks are those the loop's instructions and joins write, other than EXEC, and what
/// scalar code after the loop computes from them, other than EXEC. The masks EXEC is computed
/// from in the loop (the lanes done, the exit compare) are no such read where they rebuild EXEC
/// after it: a lane that left holds the same bit of them there as on the console (done, not on).
fn reads_loop_masks(
    p: &Program,
    st: &Structured,
    order: &[usize],
    body: &[bool],
    after: &[bool],
) -> bool {
    let is_mask = |v: Value| {
        st.masks.contains_key(&v) || st.other.contains_key(&v) || st.highs.contains_key(&v)
    };
    let exec = |r: Reg| matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1);
    // The masks EXEC is computed from in the loop.
    let mut leaving: Set<Value> = Set::default();
    for (b, block) in p.blocks.iter().enumerate() {
        if !body[b] {
            continue;
        }
        for inst in &block.insts {
            if inst.writes.iter().any(|w| exec(w.0)) {
                leaving.extend(inst.reads.iter().filter(|r| !exec(r.0)).map(|r| r.1));
            }
        }
    }
    let mut tainted: Set<Value> = Set::default();
    for (b, block) in p.blocks.iter().enumerate() {
        if !body[b] {
            continue;
        }
        let phis = block.phis.iter().map(|f| (f.reg, f.value));
        let writes = block.insts.iter().flat_map(|i| i.writes.iter().copied());
        for (r, v) in phis.chain(writes) {
            if matches!(r, Reg::S(_)) && !exec(r) && is_mask(v) {
                tainted.insert(v);
            }
        }
    }
    if tainted.is_empty() {
        return false;
    }
    // What scalar code and joins after the loop compute from them (in program order, again
    // only where a join takes a value from a later block).
    loop {
        let n = tainted.len();
        for &b in order {
            if !after[b] {
                continue;
            }
            let block = &p.blocks[b];
            for f in &block.phis {
                if !exec(f.reg) && f.args.iter().any(|a| tainted.contains(a)) {
                    tainted.insert(f.value);
                }
            }
            for inst in &block.insts {
                if matches!(inst.fields, Fields::Sop { .. })
                    && !inst.writes.iter().any(|w| exec(w.0))
                    && inst.reads.iter().any(|r| tainted.contains(&r.1))
                {
                    tainted.extend(inst.writes.iter().map(|w| w.1));
                }
            }
        }
        if tainted.len() == n {
            break;
        }
    }
    for (b, block) in p.blocks.iter().enumerate() {
        if !after[b] {
            continue;
        }
        for inst in &block.insts {
            let read = |v: &Value| tainted.contains(v);
            let observes = if matches!(inst.fields, Fields::Sop { .. }) {
                // EXEC rebuilt after the loop from a mask it was not computed from in the loop.
                inst.writes.iter().any(|w| exec(w.0))
                    && inst.reads.iter().any(|r| read(&r.1) && !leaving.contains(&r.1))
            } else {
                // A select, a carry-in, a branch on VCC or SCC.
                inst.reads.iter().any(|r| read(&r.1))
            };
            if observes {
                return true;
            }
        }
    }
    false
}

/// Whether `inst`, in block `b`, reads other lanes on the host, where a lane that left a loop
/// early and runs apart from the others would be missed. A waterfall loop's first-lane read is
/// the lane's own; a lane write and a spilled scalar read back are each lane's alone.
fn crosses_lanes(p: &Program, st: &Structured, b: usize, inst: &Inst) -> bool {
    let n = inst.name();
    let is_mask = |v: Value| st.masks.contains_key(&v) || st.highs.contains_key(&v);
    let mask_operand = |op: &Operand| {
        matches!(*op, Operand::Scalar { code, .. }
            if code != NULL && inst.read(Reg::S(code)).is_some_and(is_mask))
    };
    let whole_wave = match &inst.fields {
        Fields::Sop { src, .. } => match n {
            "s_or_saveexec_b64" | "s_or_saveexec_b32" => src.first() == Some(&Operand::Const(193)),
            "s_nand_saveexec_b64" | "s_nand_saveexec_b32" => {
                src.first() == Some(&Operand::Const(128))
            }
            _ => false,
        },
        _ => false,
    };
    // A lane mask read as a number (as `emit::lower`'s `reads_mask_as_data`), such as a lane count
    // (`v_mbcnt` of EXEC). Not a mask spilled to a VGPR lane: each lane writes its own.
    let as_data = match &inst.fields {
        _ if n == "v_writelane_b32" => false,
        Fields::Sop { .. }
            if inst.writes.iter().any(|&(r, w)| matches!(r, Reg::S(_)) && is_mask(w)) =>
        {
            false
        }
        Fields::Sop { src, .. } => src.iter().any(mask_operand),
        Fields::Valu(v) if n != "v_cndmask_b32" && !n.contains("_co_ci_") => {
            v.src.iter().any(mask_operand)
        }
        _ => false,
    };
    let restored = n == "v_readlane_b32"
        && inst.writes.first().is_some_and(|w| st.restored.contains_key(&w.1));
    (n == "v_readlane_b32" && !restored)
        || (n == "v_readfirstlane_b32" && !waterfall_block(p, b))
        || n.starts_with("ds_swizzle")
        || n.contains("permute")
        || n.starts_with("v_permlane")
        || matches!(n, "ds_append" | "ds_consume")
        || n.contains("addtid")
        || matches!(&inst.fields, Fields::Valu(v) if v.dpp.is_some())
        || whole_wave
        || as_data
}

/// What `v`, which `inst` writes, is a copy of: the SGPR an `s_mov` moves (each dword of a pair
/// on its own), or what a swap's last XOR gives back ([`xored_back`]). `def` gives a value's
/// instruction.
pub(crate) fn copied<'a>(
    inst: &Inst,
    v: Value,
    def: impl Fn(Value) -> Option<&'a Inst>,
) -> Option<Value> {
    let half = inst.writes.iter().position(|&(_, x)| x == v)? as u8;
    match (inst.name(), &inst.fields) {
        ("s_mov_b32" | "s_mov_b64", Fields::Sop { src, .. }) => match src.as_slice() {
            [Operand::Scalar { code, .. }] if *code != NULL => inst.read(Reg::S(code + half)),
            _ => None,
        },
        _ => xored_back(inst, half, def),
    }
}

/// The value dword `half` of `s_xor` `inst` equals when one operand is itself an XOR (of the
/// same width) of the other and that value: the last XOR of a swap by three, as the console
/// compiler swaps two SGPRs. `def` gives a value's instruction.
pub(crate) fn xored_back<'a>(
    inst: &Inst,
    half: u8,
    def: impl Fn(Value) -> Option<&'a Inst>,
) -> Option<Value> {
    let name = inst.name();
    if !matches!(name, "s_xor_b32" | "s_xor_b64") {
        return None;
    }
    let pair = |i: &Inst, k: u8| -> Option<(Value, Value)> {
        let Fields::Sop { src, .. } = &i.fields else { return None };
        let [Operand::Scalar { code: a, .. }, Operand::Scalar { code: b, .. }] = src[..] else {
            return None;
        };
        Some((i.read(Reg::S(a + k))?, i.read(Reg::S(b + k))?))
    };
    let (x, y) = pair(inst, half)?;
    let other = |v: Value, u: Value| {
        let i = def(v).filter(|i| i.name() == name)?;
        let k = i.writes.iter().position(|w| w.1 == v)? as u8;
        let (a, b) = pair(i, k)?;
        (b == u).then_some(a).or((a == u).then_some(b))
    };
    other(x, y).or_else(|| other(y, x))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir;

    const S_ENDPGM: u32 = 0xBF81_0000;

    fn build(words: &[u32], wave64: bool) -> Program {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        ir::build(&code, wave64, 256).unwrap()
    }

    fn guarded(s: &Structured) -> usize {
        s.guards.iter().flatten().filter(|g| g.is_some()).count()
    }

    #[test]
    fn divergent_if_becomes_a_lane_branch() {
        let p = build(
            &[
                0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
                0xBE80_3C6A, // s_and_saveexec_b32 s0, vcc_lo
                0xBF88_0001, // s_cbranch_execz -> 16
                0x7E02_0280, // v_mov_b32 v1, 0
                0x887E_007E, // 16: s_or_b32 exec_lo, exec_lo, s0
                0x7E04_0280, // v_mov_b32 v2, 0
                S_ENDPGM,
            ],
            false,
        );
        let s = structure(&p).unwrap();
        let LaneExit::Branch {
            when,
            taken: 2,
            not_taken: 1,
        } = s.exits[0]
        else {
            panic!("{:?}", s.exits)
        };
        // Skipped exactly where the compare fails.
        let cmp = p.blocks[0].insts[0].write(Reg::S(VCC)).unwrap();
        assert_eq!(
            s.bools.node(when),
            Some((Atom::Lane(cmp), Bool::TRUE, Bool::FALSE))
        );
        assert_eq!(guarded(&s), 0, "{:?}", s.guards);
    }

    #[test]
    fn a_mask_spilled_to_a_vgpr_lane_comes_back_as_itself() {
        let p = build(
            &[
                0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
                0xBE80_036A, // s_mov_b32 s0, vcc_lo
                0xD761_0001,
                0x0001_0600, // v_writelane_b32 v1, s0, 3
                0xD760_0005,
                0x0001_0701, // v_readlane_b32 s5, v1, 3
                0xBE86_3C05, // s_and_saveexec_b32 s6, s5
                0xBF88_0001, // s_cbranch_execz -> end
                0x7E06_0280, // v_mov_b32 v3, 0
                S_ENDPGM,
            ],
            false,
        );
        let s = structure(&p).unwrap();
        let insts = &p.blocks[0].insts;
        let saved = insts[1].write(Reg::S(0)).unwrap();
        let restored = insts[3].write(Reg::S(5)).unwrap();
        assert_eq!(s.restored.get(&restored), Some(&saved));
        // Skipped exactly where the compare fails, as without the spill.
        let LaneExit::Branch { when, .. } = s.exits[0] else {
            panic!("{:?}", s.exits)
        };
        let cmp = insts[0].write(Reg::S(VCC)).unwrap();
        assert_eq!(
            s.bools.node(when),
            Some((Atom::Lane(cmp), Bool::TRUE, Bool::FALSE))
        );
    }

    #[test]
    fn data_loaded_where_a_mask_was_is_no_mask() {
        // s1 holds a mask on one path and a loaded value on the other; the
        // bit test after the join is data (wave32: `_b32` operations would
        // otherwise read as mask operations).
        let p = build(
            &[
                0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
                0xBE81_036A, // s_mov_b32 s1, vcc_lo
                0xBF06_8004, // s_cmp_eq_u32 s4, 0
                0xBF85_0002, // s_cbranch_scc1 -> join
                0xF400_0041,
                0xFA00_0000, // s_load_dword s1, s[2:3], 0
                0x8702_FF01,
                0x0010_0000, // join: s_and_b32 s2, s1, 0x100000
                0xBF06_8002, // s_cmp_eq_u32 s2, 0
                0xBF85_0001, // s_cbranch_scc1 -> end
                0x7E06_0280, // v_mov_b32 v3, 0
                S_ENDPGM,
            ],
            false,
        );
        let s = structure(&p).unwrap();
        let join = p
            .blocks
            .iter()
            .position(|b| b.insts.iter().any(|i| i.name() == "s_and_b32"))
            .unwrap();
        let LaneExit::Branch { when, .. } = s.exits[join] else {
            panic!("{:?}", s.exits)
        };
        let scc = p.blocks[join].insts[1].write(Reg::Scc).unwrap();
        assert_eq!(s.bools.support(when), vec![Atom::Uniform(scc)]);
    }

    #[test]
    fn exec_narrowed_without_a_branch_leaves_a_guard() {
        let p = build(
            &[
                0x7DA4_0080, // v_cmpx_eq_u32 exec, 0, v0
                0x7E02_0280, // v_mov_b32 v1, 0
                S_ENDPGM,
            ],
            true,
        );
        let s = structure(&p).unwrap();
        assert_eq!(s.guards[0][0], None, "the compare runs in every lane");
        let g = s.guards[0][1].expect("guard");
        assert!(matches!(s.bools.support(g)[..], [Atom::Lane(_)]));
    }

    #[test]
    fn exec_on_entry_is_a_lane_mask_under_thread_counts() {
        let mut p = build(
            &[
                0x7E02_0280, // v_mov_b32 v1, 0
                S_ENDPGM,
            ],
            true,
        );
        assert_eq!(structure(&p).unwrap().guards[0][0], None, "every lane is on");
        // A dispatch of thread counts launches some of the lanes: the move is
        // guarded by the entry EXEC's own bit.
        p.thread_counts = true;
        let s = structure(&p).unwrap();
        let exec = p.inputs.iter().find(|i| i.0 == Reg::S(EXEC)).unwrap().1;
        let g = s.guards[0][0].expect("guard");
        assert_eq!(s.bools.node(g), Some((Atom::Lane(exec), Bool::FALSE, Bool::TRUE)));
    }

    #[test]
    fn guards_follow_exec_and_block_reachability() {
        let p = build(
            &[
                0x7DA4_0080, // v_cmpx_eq_u32 exec, 0, v0
                0x7E02_0280, // v_mov_b32 v1, 0
                0x7E04_0280, // v_mov_b32 v2, 0
                0xBF88_0005, // s_cbranch_execz -> end
                0x7E06_0280, // v_mov_b32 v3, 0
                0x7DA4_0880, // v_cmpx_eq_u32 exec, 0, v4
                0x7E06_0280, // v_mov_b32 v3, 0
                0xBE82_0480, // s_mov_b64 s[2:3], 0
                0x7E0A_0280, // v_mov_b32 v5, 0
                S_ENDPGM,
            ],
            true,
        );
        let s = structure(&p).unwrap();
        let lane = |block: usize, i: usize| {
            Atom::Lane(p.blocks[block].insts[i].write(Reg::S(EXEC)).unwrap())
        };
        let a = s.guards[0][1].unwrap();
        let b = s.guards[1][2].unwrap();
        assert_eq!(s.bools.node(a), Some((lane(0, 0), Bool::FALSE, Bool::TRUE)));
        assert_eq!(s.guards[0], [None, Some(a), Some(a), None]);
        // The fallthrough already implies the first compare. Only the second
        // compare needs testing, and the scalar move never needs a guard.
        assert_eq!(s.bools.node(b), Some((lane(1, 1), Bool::FALSE, Bool::TRUE)));
        assert_eq!(s.guards[1], [None, None, Some(b), None, Some(b)]);
    }

    #[test]
    fn divergent_loop_exits_per_lane() {
        let p = build(
            &[
                0xBE82_0480, // s_mov_b64 s[2:3], 0
                0x4A00_0081, // 4: v_add_nc_u32 v0, 1, v0
                0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
                0x8882_026A, // s_or_b64 s[2:3], vcc, s[2:3]
                0x8AFE_027E, // s_andn2_b64 exec, exec, s[2:3]
                0xBF89_FFFB, // s_cbranch_execnz -> 4
                0x88FE_027E, // s_or_b64 exec, exec, s[2:3]
                0x7E02_0280, // v_mov_b32 v1, 0
                S_ENDPGM,
            ],
            true,
        );
        let s = structure(&p).unwrap();
        assert_eq!(guarded(&s), 0, "{:?}", s.guards);
        let LaneExit::Branch {
            when,
            taken: 1,
            not_taken: 2,
        } = s.exits[1]
        else {
            panic!("{:?}", s.exits)
        };
        // Back while the lane's compare fails.
        assert!(matches!(
            s.bools.node(when),
            Some((Atom::Lane(_), Bool::TRUE, Bool::FALSE))
        ));
    }

    /// `divergent_loop_exits_per_lane`'s loop, then `tail`.
    fn loop_then(tail: &[u32]) -> Program {
        let mut w = vec![
            0xBE82_0480, // s_mov_b64 s[2:3], 0
            0x4A00_0081, // 4: v_add_nc_u32 v0, 1, v0
            0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
            0x8882_026A, // s_or_b64 s[2:3], vcc, s[2:3]
            0x8AFE_027E, // s_andn2_b64 exec, exec, s[2:3]
            0xBF89_FFFB, // s_cbranch_execnz -> 4
            0x88FE_027E, // s_or_b64 exec, exec, s[2:3]
        ];
        w.extend(tail);
        w.push(S_ENDPGM);
        build(&w, true)
    }

    /// Whether block `b` branches on whether some lane of the wave is on.
    fn tests_any(s: &Structured, b: usize) -> bool {
        matches!(s.exits[b], LaneExit::Branch { when, .. }
            if matches!(s.bools.support(when)[..], [Atom::Any(..)]))
    }

    #[test]
    fn lanes_leave_a_loop_together_where_a_lane_read_follows() {
        // v_readlane_b32 s4, v0, 1
        let s = structure(&loop_then(&[0xD760_0004, 0x0001_0300])).unwrap();
        assert_eq!(s.converged, [1]);
        assert!(tests_any(&s, 1), "{:?}", s.exits);
        // The lanes that left go round with EXEC off: the body is guarded.
        assert!(s.guards[1].iter().any(Option::is_some), "{:?}", s.guards);
        // After it every lane that came in is on again (`exec | done`, `Lanes::loop_facts`).
        let s = structure(&loop_then(&[0xD760_0004, 0x0001_0300, 0x7E02_0280])).unwrap();
        assert!(s.guards[2].iter().all(Option::is_none), "{:?}", s.guards);
        // So does a first-lane read, DPP, or VCC from the loop's last compare.
        for tail in [
            &[0x7E02_0500][..], // v_readfirstlane_b32 s1, v0
            &[0x7E02_02FA, 0xFF01_1100], // v_mov_b32_dpp v1, v0 row_shr:1
            &[0x0202_0280], // v_cndmask_b32 v1, 0, v1, vcc
        ] {
            let s = structure(&loop_then(tail)).unwrap();
            assert!(tests_any(&s, 1), "{tail:x?}: {:?}", s.exits);
        }
    }

    #[test]
    fn lanes_leave_a_loop_one_by_one_where_nothing_reads_other_lanes() {
        for tail in [
            &[0x7E02_0280][..], // v_mov_b32 v1, 0
            // A fresh compare: VCC no longer the loop's.
            &[0x7D84_0080, 0x0202_0280], // v_cmp_eq_u32 vcc, 0, v0; v_cndmask_b32 v1, 0, v1, vcc
        ] {
            let s = structure(&loop_then(tail)).unwrap();
            assert!(s.converged.is_empty(), "{tail:x?}");
            assert_eq!(guarded(&s), 0, "{tail:x?}: {:?}", s.guards);
        }
    }

    #[test]
    fn scalar_branches_stay_uniform() {
        let p = build(
            &[
                0xBF06_0100, // s_cmp_eq_u32 s0, s1
                0xBF85_0001, // s_cbranch_scc1 -> 12
                0x7E02_0280, // v_mov_b32 v1, 0
                S_ENDPGM,    // 12
            ],
            true,
        );
        let s = structure(&p).unwrap();
        let LaneExit::Branch { when, .. } = s.exits[0] else {
            panic!()
        };
        assert!(matches!(s.bools.support(when)[..], [Atom::Uniform(_)]));
        assert_eq!(guarded(&s), 0);
    }

    #[test]
    fn irreducible_loops_are_split() {
        let p = build(
            &[
                0xBF06_0100, // s_cmp_eq_u32 s0, s1
                0xBF85_0001, // s_cbranch_scc1 -> 12, into the loop's middle
                0x8002_8102, // 8: s_add_u32 s2, s2, 1
                0xBF84_FFFE, // 12: s_cbranch_scc0 -> 8
                S_ENDPGM,
            ],
            false,
        );
        // The loop keeps 12 as its header; the entry into 8 gets a copy of it.
        let copy = &p.blocks[4];
        assert_eq!((copy.offset, copy.exit), (8, ir::Exit::Jump(2)));
        assert_eq!(p.blocks[0].exit.successors(), [2, 4]);
        assert_eq!(p.blocks[1].preds, [2]);
        assert!(structure(&p).is_ok());
    }

    fn has_any_opaque(s: &Structured) -> bool {
        let exit_conds = s.exits.iter().filter_map(|e| match *e {
            LaneExit::Branch { when, .. } => Some(when),
            _ => None,
        });
        let guard_conds = s.guards.iter().flatten().flatten().copied();
        let discard_conds = s.discards.values().copied();
        exit_conds
            .chain(guard_conds)
            .chain(discard_conds)
            .any(|b| {
                s.bools
                    .support(b)
                    .iter()
                    .any(|a| matches!(a, Atom::Opaque(..)))
            })
    }

    #[test]
    fn s_cmov_selects_between_lane_masks_without_opaque() {
        // Wave64: s_cmov_b64 s[4:5], vcc (over 0), then branch on it.
        let p = build(
            &[
                0x7D84_0080, // v_cmp_eq_u32_e32 vcc, 0, v0
                0xBE84_0480, // s_mov_b64 s[4:5], 0
                0xBF06_8100, // s_cmp_eq_u32 s0, 1
                0xBE84_066A, // s_cmov_b64 s[4:5], vcc
                0xBE86_2404, // s_and_saveexec_b64 s[6:7], s[4:5]
                0xBF88_0001, // s_cbranch_execz 1
                0x7E02_0281, // v_mov_b32_e32 v1, 1
                S_ENDPGM,
            ],
            true,
        );
        let s = structure(&p).unwrap();
        assert!(!has_any_opaque(&s));
        let LaneExit::Branch { when, .. } = s.exits[0] else {
            panic!("{:?}", s.exits);
        };
        let cmp = p.blocks[0].insts[0].write(Reg::S(VCC)).unwrap();
        let scc = p.blocks[0].insts[2].write(Reg::Scc).unwrap();
        assert_eq!(
            s.bools.support(when),
            vec![Atom::Lane(cmp), Atom::Uniform(scc)]
        );
        assert_eq!(guarded(&s), 0);

        // Wave64: s_cmov_b64 s[4:5], 0 where old dst holds a mask.
        let p = build(
            &[
                0x7D84_0080, // v_cmp_eq_u32_e32 vcc, 0, v0
                0xBE84_046A, // s_mov_b64 s[4:5], vcc
                0xBF06_8100, // s_cmp_eq_u32 s0, 1
                0xBE84_0680, // s_cmov_b64 s[4:5], 0
                0xBE86_2404, // s_and_saveexec_b64 s[6:7], s[4:5]
                0xBF88_0001, // s_cbranch_execz 1
                0x7E02_0281, // v_mov_b32_e32 v1, 1
                S_ENDPGM,
            ],
            true,
        );
        let s = structure(&p).unwrap();
        assert!(!has_any_opaque(&s));
        let cmov_dst = p.blocks[0].insts[3].write(Reg::S(4)).unwrap();
        assert!(s.masks.contains_key(&cmov_dst));
        assert!(s.active.contains(&cmov_dst));

        // Wave64: s_cmov_b64 exec, vcc writes EXEC directly.
        let p = build(
            &[
                0x7D84_0080, // v_cmp_eq_u32_e32 vcc, 0, v0
                0xBF06_8100, // s_cmp_eq_u32 s0, 1
                0xBEFE_066A, // s_cmov_b64 exec, vcc
                0x7E02_0281, // v_mov_b32_e32 v1, 1
                S_ENDPGM,
            ],
            true,
        );
        let s = structure(&p).unwrap();
        assert!(!has_any_opaque(&s));
        let g = s.guards[0][3].expect("guarded by s_cmov_b64 exec");
        let cmp = p.blocks[0].insts[0].write(Reg::S(VCC)).unwrap();
        let scc = p.blocks[0].insts[1].write(Reg::Scc).unwrap();
        assert_eq!(
            s.bools.support(g),
            vec![Atom::Lane(cmp), Atom::Uniform(scc)]
        );

        // Wave32: s_cmov_b32 and s_cmovk_i32.
        for words in [
            vec![
                0x7D84_0080, // v_cmp_eq_u32_e32 vcc_lo, 0, v0
                0xBE84_0380, // s_mov_b32 s4, 0
                0xBF06_8100, // s_cmp_eq_u32 s0, 1
                0xBE84_056A, // s_cmov_b32 s4, vcc_lo
                0xBE86_3C04, // s_and_saveexec_b32 s6, s4
                0xBF88_0001, // s_cbranch_execz 1
                0x7E02_0281, // v_mov_b32_e32 v1, 1
                S_ENDPGM,
            ],
            vec![
                0x7D84_0080, // v_cmp_eq_u32_e32 vcc_lo, 0, v0
                0xBE84_036A, // s_mov_b32 s4, vcc_lo
                0xBF06_8100, // s_cmp_eq_u32 s0, 1
                0xB104_0000, // s_cmovk_i32 s4, 0
                0xBE86_3C04, // s_and_saveexec_b32 s6, s4
                0xBF88_0001, // s_cbranch_execz 1
                0x7E02_0281, // v_mov_b32_e32 v1, 1
                S_ENDPGM,
            ],
        ] {
            let p = build(&words, false);
            let s = structure(&p).unwrap();
            assert!(!has_any_opaque(&s));
            assert_eq!(guarded(&s), 0);
        }
    }

    #[test]
    fn split_32bit_moves_and_constants_resolve_wave64_masks() {
        // Save/restore EXEC with split s_mov_b32 pairs across a divergent branch.
        let p = build(
            &[
                0xBE94_037E, // s_mov_b32 s20, exec_lo
                0xBE95_037F, // s_mov_b32 s21, exec_hi
                0x7D84_0080, // v_cmp_eq_u32_e32 vcc, 0, v0
                0xBE86_246A, // s_and_saveexec_b64 s[6:7], vcc
                0xBF88_0001, // s_cbranch_execz 1
                0x7E02_0281, // v_mov_b32_e32 v1, 1
                0xBEFE_0314, // s_mov_b32 exec_lo, s20
                0xBEFF_0315, // s_mov_b32 exec_hi, s21
                0x7E04_0282, // v_mov_b32_e32 v2, 2
                S_ENDPGM,
            ],
            true,
        );
        let s = structure(&p).unwrap();
        assert!(!has_any_opaque(&s));
        assert_eq!(guarded(&s), 0, "{:?}", s.guards);
        let restored_exec_lo = p.blocks[2].insts[0].write(Reg::S(EXEC)).unwrap();
        assert!(s.masks.contains_key(&restored_exec_lo));
        assert!(s.active.contains(&restored_exec_lo));

        // Split s_mov_b32 of vcc_lo/vcc_hi used by s_and_saveexec_b64.
        let p = build(
            &[
                0x7D84_0080, // v_cmp_eq_u32_e32 vcc, 0, v0
                0xBE94_036A, // s_mov_b32 s20, vcc_lo
                0xBE95_036B, // s_mov_b32 s21, vcc_hi
                0xBE96_2414, // s_and_saveexec_b64 s[22:23], s[20:21]
                0xBF88_0001, // s_cbranch_execz 1
                0x7E02_0281, // v_mov_b32_e32 v1, 1
                S_ENDPGM,
            ],
            true,
        );
        let s = structure(&p).unwrap();
        assert!(!has_any_opaque(&s));
        let LaneExit::Branch { when, .. } = s.exits[0] else {
            panic!("{:?}", s.exits);
        };
        let cmp = p.blocks[0].insts[0].write(Reg::S(VCC)).unwrap();
        assert_eq!(
            s.bools.node(when),
            Some((Atom::Lane(cmp), Bool::TRUE, Bool::FALSE))
        );

        // Split 32-bit zero and all-ones constants.
        for (lo_w, hi_w, expect) in [
            (0xBE94_0380, 0xBE95_0380, Bool::TRUE),  // 0, 0 -> execz always taken
            (0xBE94_03C1, 0xBE95_03C1, Bool::FALSE), // -1, -1 -> execz never taken
        ] {
            let p = build(
                &[
                    lo_w,
                    hi_w,
                    0xBE96_2414, // s_and_saveexec_b64 s[22:23], s[20:21]
                    0xBF88_0001, // s_cbranch_execz 1
                    0x7E02_0281, // v_mov_b32_e32 v1, 1
                    S_ENDPGM,
                ],
                true,
            );
            let s = structure(&p).unwrap();
            assert!(!has_any_opaque(&s));
            let LaneExit::Branch { when, .. } = s.exits[0] else {
                panic!("{:?}", s.exits);
            };
            assert_eq!(when, expect);
        }

        // Split 32-bit asymmetric constant (0, -1) -> Atom::Constant, not Atom::Opaque.
        let p = build(
            &[
                0xBE94_0380, // s_mov_b32 s20, 0
                0xBE95_03C1, // s_mov_b32 s21, -1
                0xBE96_2414, // s_and_saveexec_b64 s[22:23], s[20:21]
                0xBF88_0001, // s_cbranch_execz 1
                0x7E02_0281, // v_mov_b32_e32 v1, 1
                S_ENDPGM,
            ],
            true,
        );
        let s = structure(&p).unwrap();
        assert!(!has_any_opaque(&s));
        let LaneExit::Branch { when, .. } = s.exits[0] else {
            panic!("{:?}", s.exits);
        };
        assert_eq!(
            s.bools.support(when),
            vec![Atom::Constant(0xFFFF_FFFF_0000_0000)]
        );
    }

    #[test]
    fn split_32bit_bitwise_cselect_and_cmov_resolve_wave64_masks() {
        // Matching 32-bit binary bitwise ops on wave64 mask halves.
        for (op_lo, op_hi) in [
            (0x8714_086A, 0x8715_096B), // s_and_b32
            (0x8814_086A, 0x8815_096B), // s_or_b32
            (0x8A14_086A, 0x8A15_096B), // s_andn2_b32
            (0x8914_086A, 0x8915_096B), // s_xor_b32
        ] {
            let p = build(
                &[
                    0x7D84_0080, // v_cmp_eq_u32_e32 vcc, 0, v0
                    0xD4C4_0008,
                    0x0002_0085, // v_cmp_gt_u32_e64 s[8:9], 5, v0
                    op_lo,
                    op_hi,
                    0xBE96_2414, // s_and_saveexec_b64 s[22:23], s[20:21]
                    0xBF88_0001, // s_cbranch_execz 1
                    0x7E02_0281, // v_mov_b32_e32 v1, 1
                    S_ENDPGM,
                ],
                true,
            );
            let s = structure(&p).unwrap();
            assert!(!has_any_opaque(&s), "op {op_lo:#x}/{op_hi:#x}");
            assert_eq!(guarded(&s), 0);
        }

        // Split s_not_b32 + s_or_b32 non-zero test into s_cbranch_scc0.
        let p = build(
            &[
                0x7D84_0080, // v_cmp_eq_u32_e32 vcc, 0, v0
                0xBE94_076A, // s_not_b32 s20, vcc_lo
                0xBE95_076B, // s_not_b32 s21, vcc_hi
                0x8818_1514, // s_or_b32 s24, s20, s21
                0xBF84_0001, // s_cbranch_scc0 1
                0x7E02_0281, // v_mov_b32_e32 v1, 1
                S_ENDPGM,
            ],
            true,
        );
        let s = structure(&p).unwrap();
        assert!(!has_any_opaque(&s));
        let LaneExit::Branch { when, .. } = s.exits[0] else {
            panic!("{:?}", s.exits);
        };
        let cmp = p.blocks[0].insts[0].write(Reg::S(VCC)).unwrap();
        // s_or_b32 sets SCC iff ~vcc != 0; s_cbranch_scc0 taken iff vcc holds.
        assert_eq!(
            s.bools.node(when),
            Some((Atom::Lane(cmp), Bool::FALSE, Bool::TRUE))
        );

        // Split s_cselect_b32 with matching SCC.
        let p = build(
            &[
                0x7D84_0080, // v_cmp_eq_u32_e32 vcc, 0, v0
                0xD4C4_0008,
                0x0002_0085, // v_cmp_gt_u32_e64 s[8:9], 5, v0
                0xBF06_8100, // s_cmp_eq_u32 s0, 1
                0x8514_086A, // s_cselect_b32 s20, vcc_lo, s8
                0x8515_096B, // s_cselect_b32 s21, vcc_hi, s9
                0xBE96_2414, // s_and_saveexec_b64 s[22:23], s[20:21]
                0xBF88_0001, // s_cbranch_execz 1
                0x7E02_0281, // v_mov_b32_e32 v1, 1
                S_ENDPGM,
            ],
            true,
        );
        let s = structure(&p).unwrap();
        assert!(!has_any_opaque(&s));
        assert_eq!(guarded(&s), 0);

        // Split s_cmov_b32 with matching SCC over split 0.
        let p = build(
            &[
                0x7D84_0080, // v_cmp_eq_u32_e32 vcc, 0, v0
                0xBE84_0380, // s_mov_b32 s4, 0
                0xBE85_0380, // s_mov_b32 s5, 0
                0xBF06_8100, // s_cmp_eq_u32 s0, 1
                0xBE84_056A, // s_cmov_b32 s4, vcc_lo
                0xBE85_056B, // s_cmov_b32 s5, vcc_hi
                0xBE86_2404, // s_and_saveexec_b64 s[6:7], s[4:5]
                0xBF88_0001, // s_cbranch_execz 1
                0x7E02_0281, // v_mov_b32_e32 v1, 1
                S_ENDPGM,
            ],
            true,
        );
        let s = structure(&p).unwrap();
        assert!(!has_any_opaque(&s));
        assert_eq!(guarded(&s), 0);
    }

    #[test]
    fn pixel_wqm_discard_and_saveexec_patterns_resolve_cleanly() {
        // WQM + s_andn2_b64 s_live, s_live, vcc; s_cbranch_scc0 .kill_exit
        let p = build(
            &[
                0xBE84_047E, // s_mov_b64 s[4:5], exec
                0xBEFE_0A7E, // s_wqm_b64 exec, exec
                0x7D84_0080, // v_cmp_eq_u32_e32 vcc, 0, v0
                0x8A84_6A04, // s_andn2_b64 s[4:5], s[4:5], vcc
                0xBF84_0003, // s_cbranch_scc0 -> kill_exit (skip 3 words)
                0xBE86_2404, // s_and_saveexec_b64 s[6:7], s[4:5]
                0x7E02_0281, // v_mov_b32_e32 v1, 1
                S_ENDPGM,
                0xF800_0890,
                0x0000_0000, // kill_exit: exp null off, off, off, off done
                S_ENDPGM,
            ],
            true,
        );
        let s = structure(&p).unwrap();
        assert!(!has_any_opaque(&s));
        assert_eq!(s.discards.len(), 1);
        let cmp = p.blocks[0].insts[2].write(Reg::S(VCC)).unwrap();
        assert_eq!(
            s.bools.node(s.discards[&(0, 3)]),
            Some((Atom::Lane(cmp), Bool::FALSE, Bool::TRUE))
        );
        assert!(matches!(
            s.exits[0],
            LaneExit::Branch {
                when: Bool::FALSE,
                ..
            }
        ));

        // WQM + s_andn2_b64 s_live, s_live, exec; s_wqm_b64 exec, s_live; s_cbranch_execz .kill_exit
        let p = build(
            &[
                0xBE84_047E, // s_mov_b64 s[4:5], exec
                0xBEFE_0A7E, // s_wqm_b64 exec, exec
                0x7D84_0080, // v_cmp_eq_u32_e32 vcc, 0, v0
                0xBE86_246A, // s_and_saveexec_b64 s[6:7], vcc
                0x8A84_7E04, // s_andn2_b64 s[4:5], s[4:5], exec
                0xBEFE_0A04, // s_wqm_b64 exec, s[4:5]
                0xBF88_0002, // s_cbranch_execz -> kill_exit (skip 2 words)
                0x7E02_0281, // v_mov_b32_e32 v1, 1
                S_ENDPGM,
                0xF800_0890,
                0x0000_0000, // kill_exit: exp null off, off, off, off done
                S_ENDPGM,
            ],
            true,
        );
        let s = structure(&p).unwrap();
        assert!(!has_any_opaque(&s));
        assert_eq!(s.discards.len(), 1);
        assert!(s.discards.contains_key(&(0, 4)));
        assert!(matches!(
            s.exits[0],
            LaneExit::Branch {
                when: Bool::FALSE,
                ..
            }
        ));

        // s_andn2_saveexec_b64, s_or_saveexec_b64, s_andn1_wrexec_b64, s_andn2_wrexec_b64.
        let p = build(
            &[
                0xBE84_047E, // s_mov_b64 s[4:5], exec
                0x7D84_0080, // v_cmp_eq_u32_e32 vcc, 0, v0
                0xBE86_246A, // s_and_saveexec_b64 s[6:7], vcc
                0xBE86_2706, // s_andn2_saveexec_b64 s[6:7], s[6:7]
                0xBE86_256A, // s_or_saveexec_b64 s[6:7], vcc
                0xBE86_396A, // s_andn1_wrexec_b64 s[6:7], vcc
                0xBE86_3A04, // s_andn2_wrexec_b64 s[6:7], s[4:5]
                0x7E02_0281, // v_mov_b32_e32 v1, 1
                S_ENDPGM,
            ],
            true,
        );
        let s = structure(&p).unwrap();
        assert!(!has_any_opaque(&s));
        for idx in 2..=6 {
            let exec_w = p.blocks[0].insts[idx].write(Reg::S(EXEC)).unwrap();
            assert!(s.masks.contains_key(&exec_w), "inst {idx}");
            assert!(s.active.contains(&exec_w), "inst {idx}");
        }
    }

    #[test]
    fn spilled_wave64_masks_and_partial_spills_resolve_without_opaque() {
        // Direct spill of exec_lo/exec_hi + restore + s_not_b64 + s_cmp_eq_u64 (no EXEC touch on use).
        let p = build(
            &[
                0xD761_0001,
                0x0001_007E, // v_writelane_b32 v1, exec_lo, 0
                0xD761_0001,
                0x0001_027F, // v_writelane_b32 v1, exec_hi, 1
                0xD760_0014,
                0x0001_0101, // v_readlane_b32 s20, v1, 0
                0xD760_0015,
                0x0001_0301, // v_readlane_b32 s21, v1, 1
                0xBE96_0814, // s_not_b64 s[22:23], s[20:21]
                0xBF12_8016, // s_cmp_eq_u64 s[22:23], 0
                0xBF85_0001, // s_cbranch_scc1 1
                0x7E02_0281, // v_mov_b32_e32 v1, 1
                S_ENDPGM,
            ],
            true,
        );
        let s = structure(&p).unwrap();
        assert!(!has_any_opaque(&s));
        // ~TRUE == 0 always holds -> branch taken unconditionally.
        assert!(matches!(
            s.exits[0],
            LaneExit::Branch {
                when: Bool::TRUE,
                ..
            }
        ));

        // Copy before and after spill into EXEC.
        let p = build(
            &[
                0xBE94_037E, // s_mov_b32 s20, exec_lo
                0xBE95_037F, // s_mov_b32 s21, exec_hi
                0xD761_0001,
                0x0001_0014, // v_writelane_b32 v1, s20, 0
                0xD761_0001,
                0x0001_0215, // v_writelane_b32 v1, s21, 1
                0x7D84_0080, // v_cmp_eq_u32_e32 vcc, 0, v0
                0xBE86_246A, // s_and_saveexec_b64 s[6:7], vcc
                0xD760_000A,
                0x0001_0101, // v_readlane_b32 s10, v1, 0
                0xD760_000B,
                0x0001_0301, // v_readlane_b32 s11, v1, 1
                0xBEFE_030A, // s_mov_b32 exec_lo, s10
                0xBEFF_030B, // s_mov_b32 exec_hi, s11
                0x7E04_0282, // v_mov_b32_e32 v2, 2
                S_ENDPGM,
            ],
            true,
        );
        let s = structure(&p).unwrap();
        assert!(!has_any_opaque(&s));
        // The two v_readlane_b32 run while EXEC is narrowed; v_mov_b32 after
        // restoring EXEC via split s_mov_b32 is unguarded.
        assert_eq!(s.guards[0][10], None, "{:?}", s.guards);

        // Partial spill: low half spilled via v_writelane/v_readlane, high half copied via s_mov_b32.
        let p = build(
            &[
                0x7D84_0080, // v_cmp_eq_u32_e32 vcc, 0, v0
                0xD761_0001,
                0x0001_046A, // v_writelane_b32 v1, vcc_lo, 2
                0xBE95_036B, // s_mov_b32 s21, vcc_hi
                0xD760_0014,
                0x0001_0501, // v_readlane_b32 s20, v1, 2
                0xBE96_2414, // s_and_saveexec_b64 s[22:23], s[20:21]
                0xBF88_0001, // s_cbranch_execz 1
                0x7E02_0281, // v_mov_b32_e32 v1, 1
                S_ENDPGM,
            ],
            true,
        );
        let s = structure(&p).unwrap();
        assert!(!has_any_opaque(&s));
        let cmp = p.blocks[0].insts[0].write(Reg::S(VCC)).unwrap();
        let LaneExit::Branch { when, .. } = s.exits[0] else {
            panic!("{:?}", s.exits);
        };
        assert_eq!(
            s.bools.node(when),
            Some((Atom::Lane(cmp), Bool::TRUE, Bool::FALSE))
        );

        // Spilled constant zero mask.
        let p = build(
            &[
                0xD761_0001,
                0x0001_0080, // v_writelane_b32 v1, 0, 0
                0xD761_0001,
                0x0001_0280, // v_writelane_b32 v1, 0, 1
                0xD760_0014,
                0x0001_0101, // v_readlane_b32 s20, v1, 0
                0xD760_0015,
                0x0001_0301, // v_readlane_b32 s21, v1, 1
                0xBE96_2414, // s_and_saveexec_b64 s[22:23], s[20:21]
                0xBF88_0001, // s_cbranch_execz 1
                0x7E02_0281, // v_mov_b32_e32 v1, 1
                S_ENDPGM,
            ],
            true,
        );
        let s = structure(&p).unwrap();
        assert!(!has_any_opaque(&s));
        assert!(matches!(
            s.exits[0],
            LaneExit::Branch {
                when: Bool::TRUE,
                ..
            }
        ));
    }

    #[test]
    fn genuinely_opaque_masks_still_produce_opaque() {
        // 1. Loaded from memory into EXEC.
        let p = build(
            &[
                0xF404_0100,
                0xFA00_0000, // s_load_dwordx2 s[4:5], s[0:1], 0x0
                0xBEFE_0404, // s_mov_b64 exec, s[4:5]
                0x7E02_0281, // v_mov_b32_e32 v1, 1
                S_ENDPGM,
            ],
            true,
        );
        assert!(has_any_opaque(&structure(&p).unwrap()));

        // 2. Shifted mask written to EXEC.
        let p = build(
            &[
                0x7D84_0080, // v_cmp_eq_u32_e32 vcc, 0, v0
                0x8FFE_816A, // s_lshl_b64 exec, vcc, 1
                0x7E02_0281, // v_mov_b32_e32 v1, 1
                S_ENDPGM,
            ],
            true,
        );
        assert!(has_any_opaque(&structure(&p).unwrap()));

        // 3. Duplicated low half (vcc_lo into both s20 and s21).
        let p = build(
            &[
                0x7D84_0080, // v_cmp_eq_u32_e32 vcc, 0, v0
                0xBE94_036A, // s_mov_b32 s20, vcc_lo
                0xBE95_036A, // s_mov_b32 s21, vcc_lo
                0xBE96_2414, // s_and_saveexec_b64 s[22:23], s[20:21]
                0xBF88_0001, // s_cbranch_execz 1
                0x7E02_0281, // v_mov_b32_e32 v1, 1
                S_ENDPGM,
            ],
            true,
        );
        assert!(has_any_opaque(&structure(&p).unwrap()));

        // 4. Mixed mask half + constant half (vcc_lo and 0).
        let p = build(
            &[
                0x7D84_0080, // v_cmp_eq_u32_e32 vcc, 0, v0
                0xBE94_036A, // s_mov_b32 s20, vcc_lo
                0xBE95_0380, // s_mov_b32 s21, 0
                0xBE96_2414, // s_and_saveexec_b64 s[22:23], s[20:21]
                0xBF88_0001, // s_cbranch_execz 1
                0x7E02_0281, // v_mov_b32_e32 v1, 1
                S_ENDPGM,
            ],
            true,
        );
        assert!(has_any_opaque(&structure(&p).unwrap()));

        // 5. Split s_cselect_b32 with DIFFERENT SCCs between lo and hi.
        let p = build(
            &[
                0x7D84_0080, // v_cmp_eq_u32_e32 vcc, 0, v0
                0xD4C4_0008,
                0x0002_0085, // v_cmp_gt_u32_e64 s[8:9], 5, v0
                0xBF06_8100, // s_cmp_eq_u32 s0, 1
                0x8514_086A, // s_cselect_b32 s20, vcc_lo, s8
                0xBF06_8201, // s_cmp_eq_u32 s1, 2 (clobbers SCC!)
                0x8515_096B, // s_cselect_b32 s21, vcc_hi, s9
                0xBE96_2414, // s_and_saveexec_b64 s[22:23], s[20:21]
                0xBF88_0001, // s_cbranch_execz 1
                0x7E02_0281, // v_mov_b32_e32 v1, 1
                S_ENDPGM,
            ],
            true,
        );
        assert!(has_any_opaque(&structure(&p).unwrap()));

        // 6. Split s_and_b32 of loaded scalar pairs.
        let p = build(
            &[
                0xF404_0100,
                0xFA00_0000, // s_load_dwordx2 s[4:5], s[0:1], 0x0
                0xF404_0180,
                0xFA00_0008, // s_load_dwordx2 s[6:7], s[0:1], 0x8
                0x8714_0604, // s_and_b32 s20, s4, s6
                0x8715_0705, // s_and_b32 s21, s5, s7
                0xBEFE_0414, // s_mov_b64 exec, s[20:21]
                0x7E02_0281, // v_mov_b32_e32 v1, 1
                S_ENDPGM,
            ],
            true,
        );
        assert!(has_any_opaque(&structure(&p).unwrap()));
    }

    /// [`Bools::vars`] as it was: lists of the nodes and variables seen.
    fn vars_by_scan(b: &Bools, root: Bool) -> Vec<u32> {
        let (mut seen, mut vars, mut stack) = (Vec::new(), Vec::new(), vec![root]);
        while let Some(n) = stack.pop() {
            let (v, lo, hi) = b.nodes[n.0 as usize];
            if v == TERMINAL || seen.contains(&n) {
                continue;
            }
            seen.push(n);
            if !vars.contains(&v) {
                vars.push(v);
            }
            stack.extend([lo, hi]);
        }
        vars
    }

    /// One variable's cofactor, as `restrict` did before it took several.
    fn restrict_one(
        b: &mut Bools,
        f: Bool,
        v: u32,
        value: bool,
        memo: &mut Map<Bool, Bool>,
    ) -> Bool {
        let (bv, lo, hi) = b.nodes[f.0 as usize];
        if bv == TERMINAL || bv > v {
            return f;
        }
        if bv == v {
            return if value { hi } else { lo };
        }
        if let Some(&r) = memo.get(&f) {
            return r;
        }
        let l = restrict_one(b, lo, v, value, memo);
        let h = restrict_one(b, hi, v, value, memo);
        let r = b.mk(bv, l, h);
        memo.insert(f, r);
        r
    }

    /// [`Bools::given`] as it was: a walk of `f` per decided variable.
    fn given_by_walks(b: &mut Bools, mut f: Bool, known: Bool) -> Bool {
        for v in vars_by_scan(b, f) {
            let x = b.mk(v, Bool::FALSE, Bool::TRUE);
            let nx = b.not(x);
            if b.implies(known, x) {
                f = restrict_one(b, f, v, true, &mut Map::default());
            } else if b.implies(known, nx) {
                f = restrict_one(b, f, v, false, &mut Map::default());
            }
        }
        f
    }

    /// A mask whose atoms all name one register value is that value's lane function on an edge
    /// that brings it (`mask_names_value`): a join it is read as, and no other value's.
    #[test]
    fn a_mask_naming_the_edges_own_value_is_that_value() {
        let mut b = Bools::new();
        let (v, w) = (Value(1), Value(2));
        let phi = b.atom(Atom::Phi(v), 0);
        assert!(mask_names_value(&b, phi, v));
        assert!(!mask_names_value(&b, phi, w));
        // A value no join names keeps its own path.
        let opaque = b.atom(Atom::Opaque(v, v), 0);
        assert!(!mask_names_value(&b, opaque, v));
        // A uniform atom alone names no register value.
        let uniform = b.atom(Atom::Uniform(w), 0);
        assert!(!mask_names_value(&b, uniform, v));
        // A mask that also tests another value is not this value's.
        let other = b.atom(Atom::Phi(w), 1);
        let mixed = b.and(phi, other);
        assert!(!mask_names_value(&b, mixed, v));
        // Two joins of the same value are still its mask.
        let also = b.atom(Atom::Phi(v), 2);
        let either = b.and(phi, also);
        assert!(mask_names_value(&b, either, v));
    }

    /// Atoms `0..n` of a fresh [`Bools`], in variable order.
    fn atoms(n: u64) -> (Bools, Vec<Bool>) {
        let mut b = Bools::new();
        let xs = (0..n).map(|i| b.atom(Atom::Constant(i), 0)).collect();
        (b, xs)
    }

    /// `x[i] == y[i]` for every `i`, with every `x` ordered before every
    /// `y`: the classic order that makes the diagram exponential in `n`.
    fn pairs_equal(b: &mut Bools, xs: &[Bool], n: usize) -> Bool {
        let mut f = Bool::TRUE;
        for i in 0..n {
            let ne = b.xor(xs[i], xs[n + i]);
            let eq = b.not(ne);
            f = b.and(f, eq);
        }
        f
    }

    /// A deterministic mix of ands, ors and xors over `xs`.
    fn mixed(b: &mut Bools, xs: &[Bool], seed: u64, steps: usize) -> Bool {
        let mut s = seed;
        let mut next = || {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (s >> 33) as usize
        };
        let mut f = xs[next() % xs.len()];
        for _ in 0..steps {
            let x = xs[next() % xs.len()];
            let x = if next() % 2 == 0 { b.not(x) } else { x };
            f = match next() % 3 {
                0 => b.and(f, x),
                1 => b.or(f, x),
                _ => b.xor(f, x),
            };
        }
        f
    }

    /// The function of `f` on the assignment `bits` (bit `v`: variable `v`).
    fn value_at(b: &Bools, mut f: Bool, bits: u64) -> bool {
        loop {
            match f {
                Bool::FALSE => return false,
                Bool::TRUE => return true,
                _ => {
                    let (v, lo, hi) = b.nodes[f.0 as usize];
                    f = if bits >> v & 1 == 1 { hi } else { lo };
                }
            }
        }
    }

    #[test]
    fn vars_match_the_scan() {
        let (mut b, xs) = atoms(16);
        let mut fs = vec![Bool::FALSE, Bool::TRUE, xs[3], pairs_equal(&mut b, &xs, 8)];
        for seed in 0..40 {
            fs.push(mixed(&mut b, &xs, seed, 30));
        }
        for f in fs {
            assert_eq!(b.vars(f), vars_by_scan(&b, f));
        }
    }

    #[test]
    fn within_agrees_where_the_care_set_holds_and_is_no_larger() {
        let (mut b, xs) = atoms(12);
        let mut shrunk = 0;
        for seed in 0..200 {
            let f = mixed(&mut b, &xs, seed, 24);
            let care = mixed(&mut b, &xs, seed ^ 0x51ed, 2 + seed as usize % 12);
            let r = b.within(f, care);
            assert!(b.size(r) <= b.size(f), "seed {seed}");
            if r != f {
                shrunk += 1;
            }
            let (fs, rs) = (b.vars(f), b.vars(r));
            assert!(rs.iter().all(|v| fs.contains(v)), "seed {seed}: an atom `f` does not test");
            for bits in 0..1u64 << 12 {
                if value_at(&b, care, bits) {
                    let (rv, fv) = (value_at(&b, r, bits), value_at(&b, f, bits));
                    assert_eq!(rv, fv, "seed {seed}, {bits:b}");
                }
            }
        }
        assert!(shrunk > 50, "{shrunk} of 200 made smaller");
        // No lane, or every lane: `f` as it is.
        let f = mixed(&mut b, &xs, 7, 24);
        assert_eq!(b.within(f, Bool::FALSE), f);
        assert_eq!(b.within(f, Bool::TRUE), f);
        // A select whose condition the care set decides: the arm taken.
        let f = b.ite(xs[0], xs[1], xs[2]);
        assert_eq!(b.within(f, xs[0]), xs[1]);
        let n0 = b.not(xs[0]);
        assert_eq!(b.within(f, n0), xs[2]);
        // A condition with no select is left as it is.
        let g = b.and(xs[0], xs[1]);
        assert_eq!(b.within(g, xs[1]), g);
    }

    #[test]
    fn within_undoes_its_nodes_when_the_table_overflows() {
        let (mut b, xs) = atoms(12);
        let f = mixed(&mut b, &xs, 3, 24);
        let care = mixed(&mut b, &xs, 4, 6);
        let nodes = b.nodes.len();
        // Room for no new node.
        let fill = MAX_NODES - nodes;
        b.nodes.extend(std::iter::repeat_n((TERMINAL, Bool::FALSE, Bool::FALSE), fill));
        let r = b.within(f, care);
        assert!(!b.overflow);
        assert_eq!(b.nodes.len(), MAX_NODES);
        for bits in 0..1u64 << 12 {
            if value_at(&b, care, bits) {
                assert_eq!(value_at(&b, r, bits), value_at(&b, f, bits), "{bits:b}");
            }
        }
    }

    #[test]
    fn given_matches_a_walk_per_variable() {
        let (mut b, xs) = atoms(12);
        for seed in 0..60 {
            let f = mixed(&mut b, &xs, seed, 24);
            let known = mixed(&mut b, &xs, seed ^ 0x9e37, 3);
            let fast = b.given(f, known);
            // Equal functions are equal nodes, so the ids match too.
            assert_eq!(fast, given_by_walks(&mut b, f, known), "seed {seed}");
            // Where `known` holds, the result agrees with `f`.
            for bits in 0..1u64 << 12 {
                if value_at(&b, known, bits) {
                    assert_eq!(value_at(&b, fast, bits), value_at(&b, f, bits));
                }
            }
        }
    }

    /// [`Bools::meet`] (its splits reuse their lists) is exactly whether some assignment of the
    /// atoms meets every condition, for lists of up to four conditions, constants and repeats
    /// among them, asked one after another.
    #[test]
    fn meet_is_whether_some_assignment_meets_every_condition() {
        let (mut b, xs) = atoms(10);
        let mut fs = vec![Bool::FALSE, Bool::TRUE];
        for seed in 0..24 {
            fs.push(mixed(&mut b, &xs, seed, 1 + seed as usize % 12));
        }
        let (mut met, mut refuted) = (0, 0);
        for seed in 0..400u64 {
            let pick = |k: u64| seed.wrapping_mul(0x9e37_79b9).rotate_left(7 * k as u32);
            let all: Vec<(Bool, bool)> = (0..1 + seed % 4)
                .map(|k| (fs[pick(k) as usize % fs.len()], pick(k + 5) % 2 == 0))
                .collect();
            let some = (0..1u64 << 10).any(|bits| {
                all.iter().all(|&(f, holds)| value_at(&b, f, bits) == holds)
            });
            assert_eq!(b.meet(&all), some, "seed {seed}: {all:?}");
            if some { met += 1 } else { refuted += 1 }
        }
        assert!(met > 40 && refuted > 40, "{met} met, {refuted} refuted");
    }

    #[test]
    fn given_replaces_every_decided_atom() {
        let (mut b, xs) = atoms(12);
        let f = pairs_equal(&mut b, &xs, 6);
        // x0..x5 all true: f becomes y0 && .. && y5.
        let mut known = Bool::TRUE;
        let mut ys = Bool::TRUE;
        for i in 0..6 {
            known = b.and(known, xs[i]);
            ys = b.and(ys, xs[6 + i]);
        }
        assert_eq!(b.given(f, known), ys);
        // Nothing decided: unchanged; a contradiction decides nothing useful
        // but must not panic.
        assert_eq!(b.given(f, Bool::TRUE), f);
        let _ = b.given(f, Bool::FALSE);
        assert_eq!(b.given(Bool::TRUE, known), Bool::TRUE);
    }

    #[test]
    #[ignore = "benchmark: cargo test --release -p victory-shader bench_bools -- --ignored --nocapture"]
    fn bench_bools() {
        // Microseconds per call, over at least 3 calls and 50 ms.
        let time = |f: &mut dyn FnMut()| {
            let (t, mut calls) = (std::time::Instant::now(), 0);
            while calls < 3 || t.elapsed().as_millis() < 50 {
                f();
                calls += 1;
            }
            t.elapsed().as_secs_f64() * 1e6 / f64::from(calls)
        };
        for n in [2, 4, 8, 10, 12, 13] {
            let (mut b, xs) = atoms(2 * n as u64);
            let f = pairs_equal(&mut b, &xs, n);
            let count = vars_by_scan(&b, f).len();
            let size = {
                let (mut seen, mut stack) = (Set::default(), vec![f]);
                while let Some(g) = stack.pop() {
                    let (v, lo, hi) = b.nodes[g.0 as usize];
                    if v != TERMINAL && seen.insert(g) {
                        stack.extend([lo, hi]);
                    }
                }
                seen.len()
            };
            // Half the x's known true.
            let mut known = Bool::TRUE;
            for x in &xs[..n / 2] {
                known = b.and(known, *x);
            }
            let (expect, mut got) = (given_by_walks(&mut b, f, known), Bool::FALSE);
            let vars_old = time(&mut || assert_eq!(vars_by_scan(&b, f).len(), count));
            let vars_new = time(&mut || assert_eq!(b.vars(f).len(), count));
            let given_old = time(&mut || got = given_by_walks(&mut b, f, known));
            assert_eq!(got, expect);
            let given_new = time(&mut || got = b.given(f, known));
            assert_eq!(got, expect);
            println!(
                "n={n} nodes={size}: vars {vars_old:.2} -> {vars_new:.2} us ({:.1}x), \
                 given {given_old:.2} -> {given_new:.2} us ({:.1}x)",
                vars_old / vars_new,
                given_old / given_new
            );
        }
    }
}
