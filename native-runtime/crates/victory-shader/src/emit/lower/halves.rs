//! Wave64 on a 32-lane host ([`Options::wave32_host`](crate::emit::Options)):
//! Apple's Metal Shader Converter takes `WaveSize(32)` only, and Apple GPUs
//! run 32-lane SIMD groups.
//!
//! One thread stays one console lane. A console wave of 64 lanes is two host
//! waves of the group (flat ids `64n..64n+31` and `64n+32..64n+63`), and a
//! thread's console lane is its group index modulo 64 (`console_flat`, which
//! also makes the host lane the console's). What stays inside 32 lanes is
//! the host's own: DPP rows and quads, `ds_swizzle` (its masks keep bit 5),
//! `ds_bpermute_b32`, `v_mbcnt`, `v_writelane` and lane-bit tests of masks held as numbers.
//! `v_readfirstlane` reads the console wave's first lane on where both halves
//! arrive together ([`Lower::wide_first_lane`]), and its own half's elsewhere:
//! there the upper half reads its own first lane, not the lower half's.
//!
//! What reaches across the two halves goes through group-shared memory (the
//! `xchg` array, one dword per thread) between two group barriers: a ballot
//! of a mask read as data, `v_readlane_b32` and the reductions and prefixes
//! of whole-wave sections. A ballot is each
//! half's 32 bits, joined; a lane read is a load at the source lane's slot;
//! a reduction is each half's result, combined; a prefix combines the lower
//! half's total with each upper lane's prefix. Lanes the group lacks (a group
//! whose lanes are not a multiple of 64) write no slot: their ballot bits are
//! 0, a missing upper half adds nothing to a reduction, and a lane read of
//! one gives 0.
//!
//! Group barriers need every thread of the group. Such an operation is
//! therefore lowered only in a block every thread of the group runs
//! together, the same number of times ([`in_step`](super::in_step)): once,
//! or in a loop on a count every host wave computes alike. That is a block
//! outside the region of every branch whose condition may differ between the
//! waves ([`branch_regions`]); in a group that is one console wave, a block
//! reached by uniform (SCC) branches alone counts too
//! ([`wave_blocks`](super::wave_blocks)): both halves then arrive together.
//! A block outside any loop that holds one of the title's own `s_barrier`s
//! counts too ([`barrier_blocks`](super::barrier_blocks)): the console's
//! barrier waits for every wave that has not ended, so the title brings every
//! live wave there together, and the host's group barrier for it already
//! relies on that (not past a branch on an SCC from a `v_readfirstlane`,
//! unless of an LDS word read alike in a barrier phase: `barrier_reads`).
//! An SCC computed from a `v_readfirstlane` is not uniform here: each half
//! reads its own first lane. Elsewhere (in a branch of EXEC, a
//! per-lane loop) the translation is refused, and then tried in lockstep
//! (`lockstep.rs`), where in a group of several console waves the two host
//! waves of each sync with each other alone ([`Lower::pair_barrier`]). Cost: two barriers and a
//! shared-memory round trip per such operation, 4 bytes per thread of
//! group-shared memory in all, and `WaveSize(32)` in place of 64.
//!
//! LDS that lanes of one console wave share without a barrier (the console
//! runs the wave in lockstep) gets the group barriers `narrow_waves` adds
//! ([`split_wave_barriers`](super::split_wave_barriers)), or is refused.

use super::{Lower, Why};
use crate::emit::bitcode::{Attr, Bin, Cast, Rmw, Term, V, pred};
use crate::emit::shader::flags;
use crate::emit::wave::Op;
use crate::structure::{LaneExit, Structured};

impl Lower<'_> {
    /// A group barrier with a shared-memory fence in DXIL block `at`, or with
    /// [`pair_sync`](Lower::pair_sync) the two host waves' of this console wave
    /// ([`Self::pair_barrier`]). What is added to `at` afterwards runs after it.
    pub(super) fn xchg_barrier(&mut self, at: usize) {
        if self.pair_sync {
            self.pair_barrier(at);
            return;
        }
        let mode = self.s.m.i32(1 | 8);
        let void = self.s.t.void;
        self.s
            .op(at, "barrier", Attr::NoDuplicate, void, 80, &[mode]);
    }

    /// The exchange slot of this console wave's barrier count: one past the threads' slots.
    fn pair_count(&mut self, at: usize) -> V {
        let lanes: u32 = self.s.threads.map_or(0, |t| t.iter().product());
        let f = self.console_flat();
        let six = self.s.m.i32(6);
        let wave = self.s.m.bin(at, Bin::LShr, f, six);
        let base = self.s.m.i32(lanes.next_multiple_of(64));
        let index = self.s.m.bin(at, Bin::Add, wave, base);
        self.xchg_slot(at, index)
    }

    /// Clears every console wave's barrier count, then a group barrier: in the entry block,
    /// which every thread of the group runs once before anything else.
    pub(super) fn pair_counters(&mut self) {
        let at = self.cur;
        let count = self.pair_count(at);
        let z = self.s.m.i32(0);
        self.s.m.store(at, count, z);
        self.xchg_barrier_group(at);
    }

    fn xchg_barrier_group(&mut self, at: usize) {
        let mode = self.s.m.i32(1 | 8);
        let void = self.s.t.void;
        self.s
            .op(at, "barrier", Attr::NoDuplicate, void, 80, &[mode]);
    }

    /// A barrier between the two host waves of this console wave alone, at the end of DXIL block
    /// `at`: in lockstep each console wave of a group takes its own branches (`lockstep.rs`), so
    /// a group barrier there would wait for threads that never come, while the two halves of one
    /// console wave run the same blocks the same number of times, and so the same sequence of
    /// these barriers. The first lane of each host wave adds its wave's threads to its console
    /// wave's count (`pair_counters`) and waits until the count reaches the next multiple of the
    /// console wave's threads, while the host wave's other lanes wait for it where its branch
    /// ends: the n-th barrier's add returns a count in `[(n - 1) * threads, n * threads)`, because
    /// no host wave passes it before both have come. One atomic add and one poll per host wave,
    /// not per thread: a barrier then cost about a sixth (`PAIR_BUDGET`). Shared-memory fences
    /// before and after order the exchange slots around it. Bounded: past `PAIR_SPINS` tries a
    /// host wave goes on (a broken promise then gives wrong values, not a hung GPU).
    ///
    /// `at` keeps its identity as the code after the barrier (`Module::split_before_end`): what
    /// it held so far moves to a new block, which every branch to `at` then enters.
    pub(super) fn pair_barrier(&mut self, at: usize) {
        debug_assert_ne!(at, self.s.entry, "the entry block cannot be split");
        self.pairs += 1;
        let lanes: u32 = self.s.threads.map_or(0, |t| t.iter().product());
        let (i32t, i1, void) = (self.s.t.i32, self.s.t.i1, self.s.t.void);
        let fence = self.s.m.i32(8);
        self.s
            .op(at, "barrier", Attr::NoDuplicate, void, 80, &[fence]);
        let count = self.pair_count(at);
        let (one, z) = (self.s.m.i32(1), self.s.m.i32(0));
        // The console wave's threads: 64, or what the group's last wave has.
        let threads = if lanes.is_multiple_of(64) {
            self.s.m.i32(64)
        } else {
            let f = self.console_flat();
            let (not63, last) = (self.s.m.i32(!63), self.s.m.i32(lanes & !63));
            let first = self.s.m.bin(at, Bin::And, f, not63);
            let short = self.s.m.cmp(at, pred::EQ, first, last);
            let (part, full) = (self.s.m.i32(lanes % 64), self.s.m.i32(64));
            self.s.m.select(at, short, part, full)
        };
        // The host wave's first lane adds its wave's threads and polls for the rest of it.
        let t = self.s.m.bool(true);
        let (lo, _) = self.host_ballot(at, t);
        let mine = self.s.op(at, "unaryBits.i32", Attr::ReadNone, i32t, 31, &[lo]);
        let first = self.s.op(at, "waveIsFirstLane", Attr::NoUnwind, i1, 110, &[]);
        let head = self.s.m.split_before_end(at);
        for b in self.block.iter_mut().filter(|b| **b == Some(at)) {
            *b = Some(head);
        }
        let (lead, spin, back) = (self.s.m.new_block(), self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(head, Term::CondBr(first, lead, at));
        let old = self.s.m.atomic(lead, Rmw::Add, count, mine);
        let done = self.s.m.bin(lead, Bin::URem, old, threads);
        let base = self.s.m.bin(lead, Bin::Sub, old, done);
        let target = self.s.m.bin(lead, Bin::Add, base, threads);
        self.s.m.terminate(lead, Term::Br(spin));
        let tries = self.s.m.phi(spin, i32t);
        let more = self.s.m.bin(spin, Bin::Add, tries, one);
        self.s.m.set_phi(tries, vec![(z, lead), (more, spin)]);
        let now = self.s.m.atomic(spin, Rmw::Or, count, z);
        let ahead = self.s.m.bin(spin, Bin::Sub, now, target);
        let there = self.s.m.cmp(spin, pred::SGE, ahead, z);
        let limit = self.s.m.i32(super::PAIR_SPINS);
        let out = self.s.m.cmp(spin, pred::IUGE, more, limit);
        let leave = self.s.m.bin(spin, Bin::Or, there, out);
        self.s.m.terminate(spin, Term::CondBr(leave, back, spin));
        self.s.m.terminate(back, Term::Br(at));
        self.s
            .op(at, "barrier", Attr::NoDuplicate, void, 80, &[fence]);
        if let Some(probe) = self.x.pair_spin_probe.filter(|_| self.x.zero_copy_memory) {
            // `Options::pair_spin_probe`: the waits given up and their tries (counted by the host
            // wave's first lane), and every thread through.
            let missed = self.s.m.select(back, there, z, one);
            let (gave_up, took) = (self.s.m.phi(at, i32t), self.s.m.phi(at, i32t));
            self.s.m.set_phi(gave_up, vec![(missed, back), (z, head)]);
            self.s.m.set_phi(took, vec![(more, back), (z, head)]);
            let was = std::mem::replace(&mut self.cur, at);
            let (lo, hi) = (self.s.m.i32(probe as u32), self.s.m.i32((probe >> 32) as u32));
            let (h, off) = self.memory(lo, hi, 8, true, None);
            let (add, iu) = (self.s.m.i32(0), self.s.m.undef(i32t));
            let (umax, four, eight, twelve) =
                (self.s.m.i32(7), self.s.m.i32(4), self.s.m.i32(8), self.s.m.i32(12));
            let next = self.s.m.bin(at, Bin::Add, off, four);
            let third = self.s.m.bin(at, Bin::Add, off, eight);
            let fourth = self.s.m.bin(at, Bin::Add, off, twelve);
            for (op, off, x) in
                [(add, off, gave_up), (add, next, one), (umax, third, took), (add, fourth, took)]
            {
                self.s.op(at, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[h, op, off, iu, iu, x]);
            }
            self.cur = was;
        }
    }

    /// Whether every thread of the group (both halves of a console wave)
    /// reaches IR block `ir` together.
    pub(super) fn exchange_site(&self, ir: usize) -> Result<(), Why> {
        // In a lockstep group of several console waves, not in a loop (`PAIR_LOOP`).
        if self.pair_sync && self.pair_loops[ir] {
            return Err(super::PAIR_LOOP);
        }
        // In lockstep every thread reaches every block together (`lockstep.rs`).
        if self.once[ir] || self.x.st.lockstep {
            return Ok(());
        }
        Err(super::DIVERGENT_EXCHANGE)
    }

    /// Whether an operation in IR block `ir` that reaches across the halves keeps its host
    /// wave's own result instead: `halves` is on only for first-lane reads, and the halves do not
    /// arrive together here. Without those reads the program had no `halves`, and such an
    /// operation gave its host wave's result.
    pub(super) fn host_fallback(&self, ir: usize) -> bool {
        self.exchange_optional && self.exchange_site(ir).is_err()
    }

    /// The group-shared slot `index`.
    pub(super) fn xchg_slot(&mut self, at: usize, index: V) -> V {
        let g = self.s.xchg();
        self.s.m.element(at, g, index)
    }

    /// Whether exchange slot `index`, which holds lanes `index << shift` on, is a thread's, where
    /// the group's lanes are not a multiple of 64 (its last console wave lacks lanes, or a whole
    /// host wave, and no thread writes their slots). `None`: every slot is a thread's.
    fn xchg_written(&mut self, at: usize, index: V, shift: u32) -> Option<V> {
        let lanes: u32 = self.s.threads.map_or(0, |t| t.iter().product());
        if lanes.is_multiple_of(64) {
            return None;
        }
        let k = self.s.m.i32(shift);
        let first = self.s.m.bin(at, Bin::Shl, index, k);
        let n = self.s.m.i32(lanes);
        Some(self.s.m.cmp(at, pred::IULT, first, n))
    }

    /// In a lockstep group of several console waves ([`Lower::pair_sync`]): this host wave's
    /// slot for one value of its own, and its console wave's lower and upper halves' slots: the
    /// half's first lane's, inside the console wave's own 64, where other console waves, which
    /// exchange at other times, do not write (elsewhere slot `flat >> 5`, all at once).
    pub(super) fn pair_slots(&mut self, at: usize) -> (V, V, V) {
        let f = self.console_flat();
        let (not31, not63, k32) = (self.s.m.i32(!31), self.s.m.i32(!63), self.s.m.i32(32));
        let mine = self.s.m.bin(at, Bin::And, f, not31);
        let lo = self.s.m.bin(at, Bin::And, f, not63);
        let hi = self.s.m.bin(at, Bin::Add, lo, k32);
        (mine, lo, hi)
    }

    /// The low and high words of the current host wave's active ballot.
    pub(super) fn host_ballot(&mut self, at: usize, on: V) -> (V, V) {
        let i32t = self.s.t.i32;
        let four = self.s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
        let ballot = self
            .s
            .op(at, "waveActiveBallot", Attr::NoUnwind, four, 116, &[on]);
        self.s.flags |= flags::WAVE_OPS;
        (
            self.s.m.extract(at, ballot, 0),
            self.s.m.extract(at, ballot, 1),
        )
    }

    /// The console's ballot of `on` in DXIL block `at` (IR block `ir`): the
    /// low and high dwords.
    pub(super) fn wide_ballot(&mut self, at: usize, ir: usize, on: V) -> Result<(V, V), Why> {
        let (x, y) = self.host_ballot(at, on);
        if !self.halves || self.host_fallback(ir) {
            return Ok((x, y));
        }
        self.exchange_site(ir)?;
        if self.pair_sync {
            let (mine, lo_at, hi_at) = self.pair_slots(at);
            let slot = self.xchg_slot(at, mine);
            self.s.m.store(at, slot, x);
            self.xchg_barrier(at);
            let (lo_p, hi_p) = (self.xchg_slot(at, lo_at), self.xchg_slot(at, hi_at));
            let (lo, hi) = (self.s.m.load(at, lo_p), self.s.m.load(at, hi_p));
            self.xchg_barrier(at);
            let hi = match self.xchg_written(at, hi_at, 0) {
                Some(there) => {
                    let z = self.s.m.i32(0);
                    self.s.m.select(at, there, hi, z)
                }
                None => hi,
            };
            return Ok((lo, hi));
        }
        let f = self.console_flat();
        let (five, six, one) = (self.s.m.i32(5), self.s.m.i32(6), self.s.m.i32(1));
        let mine = self.s.m.bin(at, Bin::LShr, f, five);
        let slot = self.xchg_slot(at, mine);
        self.s.m.store(at, slot, x);
        self.xchg_barrier(at);
        let pair = self.s.m.bin(at, Bin::LShr, f, six);
        let lo_at = self.s.m.bin(at, Bin::Shl, pair, one);
        let hi_at = self.s.m.bin(at, Bin::Add, lo_at, one);
        let (lo_p, hi_p) = (self.xchg_slot(at, lo_at), self.xchg_slot(at, hi_at));
        let (lo, hi) = (self.s.m.load(at, lo_p), self.s.m.load(at, hi_p));
        self.xchg_barrier(at);
        // A missing upper half has no lanes on.
        let hi = match self.xchg_written(at, hi_at, 5) {
            Some(there) => {
                let z = self.s.m.i32(0);
                self.s.m.select(at, there, hi, z)
            }
            None => hi,
        };
        Ok((lo, hi))
    }

    /// `x` of the console wave's first lane that is `on`, in a wave64 mesh program (whose threads
    /// are console lanes, `lane_index_at`), at a block every thread runs once: each host wave
    /// finds its own first lane on and that lane's `x`; its lane 0 stores the value and its lane 1
    /// whether any lane was on, in their own slots; after a group barrier every thread takes the
    /// lower half's value if any of its lanes was on, else the upper half's. A wave with no lane on
    /// gives the upper half's (undefined on the console).
    pub(super) fn mesh_first_lane(&mut self, x: V, on: V) -> V {
        let at = self.cur;
        let f = self.mesh_thread();
        let (lo, _) = self.host_ballot(at, on);
        let i32t = self.s.t.i32;
        // First set bit (-1 for none); the host wave's own lanes, 32 of them.
        let first = self.s.op(at, "unaryBits.i32", Attr::ReadNone, i32t, 32, &[lo]);
        let k31 = self.s.m.i32(31);
        let src = self.s.m.bin(at, Bin::And, first, k31);
        let value = self.read_lane(x, src);
        let z = self.s.m.i32(0);
        let any = self.s.m.cmp(at, pred::NE, lo, z);
        let (one, zero) = (self.s.m.i32(1), self.s.m.i32(0));
        let any = self.s.m.select(at, any, one, zero);
        // Host lane 0 stores the value, lane 1 the flag: each in its own slot.
        let host_lane = self.s.m.bin(at, Bin::And, f, k31);
        let is_flag = self.s.m.cmp(at, pred::EQ, host_lane, one);
        let mine = self.s.m.select(at, is_flag, any, value);
        let slot = self.xchg_slot(at, f);
        self.s.m.store(at, slot, mine);
        self.xchg_barrier(at);
        let k = self.s.m.i32(!63);
        let base = self.s.m.bin(at, Bin::And, f, k);
        let k32 = self.s.m.i32(32);
        let upper = self.s.m.bin(at, Bin::Add, base, k32);
        let base1 = self.s.m.bin(at, Bin::Add, base, one);
        let (lv, lf, uv) = (self.xchg_slot(at, base), self.xchg_slot(at, base1), self.xchg_slot(at, upper));
        let (lv, lf, uv) = (self.s.m.load(at, lv), self.s.m.load(at, lf), self.s.m.load(at, uv));
        self.xchg_barrier(at);
        self.s.flags |= flags::WAVE_OPS;
        let lower_on = self.s.m.cmp(at, pred::NE, lf, z);
        self.s.m.select(at, lower_on, lv, uv)
    }

    /// `x` of console lane `lane` (the low six bits count).
    pub(super) fn wide_read_lane(&mut self, x: V, lane: V) -> Result<V, Why> {
        self.wide_read_lane_at(self.cur, self.cur_ir, x, lane)
    }

    /// [`Self::wide_read_lane`] in DXIL block `c` (IR block `ir`).
    pub(super) fn wide_read_lane_at(
        &mut self,
        c: usize,
        ir: usize,
        x: V,
        lane: V,
    ) -> Result<V, Why> {
        if !self.host32 {
            return Ok(self.read_lane_at(c, x, lane));
        }
        let (k31, k32, z) = (self.s.m.i32(31), self.s.m.i32(32), self.s.m.i32(0));
        if !self.halves || self.host_fallback(self.cur_ir) {
            // A group of 32 lanes or fewer: no thread holds a lane above 31. (Or the halves do
            // not arrive together where `halves` is only for first-lane reads: as without it.)
            self.s.flags |= flags::WAVE_OPS;
            let low = self.s.m.bin(c, Bin::And, lane, k31);
            let r = self.read_lane_at(c, x, low);
            let there = self.s.m.cmp(c, pred::IULT, lane, k32);
            return Ok(self.s.m.select(c, there, r, z));
        }
        self.exchange_site(ir)?;
        self.s.flags |= flags::WAVE_OPS;
        let f = self.console_flat();
        let slot = self.xchg_slot(c, f);
        self.s.m.store(c, slot, x);
        self.xchg_barrier(c);
        let (k63, not63) = (self.s.m.i32(63), self.s.m.i32(!63));
        let wave = self.s.m.bin(c, Bin::And, f, not63);
        let lane = self.s.m.bin(c, Bin::And, lane, k63);
        let src = self.s.m.bin(c, Bin::Or, wave, lane);
        let p = self.xchg_slot(c, src);
        let r = self.s.m.load(c, p);
        self.xchg_barrier(c);
        // Guess: a lane the group lacks reads as 0 (the console reads whatever its VGPR holds).
        Ok(match self.xchg_written(c, src, 0) {
            Some(there) => self.s.m.select(c, there, r, z),
            None => r,
        })
    }

    /// `v_readfirstlane_b32` of `x` where both host waves of the console wave arrive together
    /// ([`Self::exchange_site`]): `x` in the first lane `on` holds (every lane that runs where
    /// `on` is none) of all 64, or in lane 0 where it holds in none.
    ///
    /// Each half reads its own first lane on (lane 0 of the half where none is). Through the
    /// exchange, every thread then takes the lower half's value if the lower half has a lane on,
    /// else the upper half's: console lane 0 posts its half's value, lane 1 whether its half has a
    /// lane on, and lane 32 its half's value. One round trip, two barriers.
    pub(super) fn wide_first_lane(&mut self, x: V, on: Option<V>) -> V {
        let c = self.cur;
        let on = on.unwrap_or_else(|| self.s.m.bool(true));
        let (lo, hi) = self.host_ballot(c, on);
        let lane = self.lowest_lane(lo, hi);
        let mine = self.read_lane(x, lane);
        let (z, one, k32, k63, not63) = (
            self.s.m.i32(0),
            self.s.m.i32(1),
            self.s.m.i32(32),
            self.s.m.i32(63),
            self.s.m.i32(!63),
        );
        let any = self.s.m.cmp(c, pred::NE, lo, z);
        let any = self.s.m.cast(c, Cast::ZExt, any, self.s.t.i32);
        let f = self.console_flat();
        let me = self.s.m.bin(c, Bin::And, f, k63);
        let is_one = self.s.m.cmp(c, pred::EQ, me, one);
        let post = self.s.m.select(c, is_one, any, mine);
        let slot = self.xchg_slot(c, f);
        self.s.m.store(c, slot, post);
        self.xchg_barrier(c);
        let base = self.s.m.bin(c, Bin::And, f, not63);
        let at1 = self.s.m.bin(c, Bin::Add, base, one);
        let at32 = self.s.m.bin(c, Bin::Add, base, k32);
        let (p_lo, p_any, p_hi) = (
            self.xchg_slot(c, base),
            self.xchg_slot(c, at1),
            self.xchg_slot(c, at32),
        );
        let (r_lo, any_lo, r_hi) = (
            self.s.m.load(c, p_lo),
            self.s.m.load(c, p_any),
            self.s.m.load(c, p_hi),
        );
        self.xchg_barrier(c);
        // An upper half the group lacks has no lane on: the lower half's value (lane 0's where
        // no lane is on).
        let r_hi = match self.xchg_written(c, at32, 0) {
            Some(there) => self.s.m.select(c, there, r_hi, r_lo),
            None => r_hi,
        };
        let lower = self.s.m.cmp(c, pred::NE, any_lo, z);
        self.s.m.select(c, lower, r_lo, r_hi)
    }

    /// The console lane `v_readfirstlane_b32` reads in lockstep (`lockstep.rs`): the lowest bit of
    /// EXEC as `inst` reads it, as a number (0 when none is set).
    pub(super) fn lockstep_first_lane(&mut self, inst: &crate::ir::Inst) -> Result<V, Why> {
        use crate::ir::{EXEC, Reg};
        let word = |l: &mut Self, r: u8| -> Result<V, Why> {
            let v = inst.read(Reg::S(r)).ok_or("EXEC of a first lane read")?;
            let was = std::mem::replace(&mut l.mask_ok, true);
            let x = l.i32_of(v);
            l.mask_ok = was;
            x
        };
        let (lo, hi) = (word(self, EXEC)?, word(self, EXEC + 1)?);
        let c = self.cur;
        let i32t = self.s.t.i32;
        let flo = self.s.op(c, "unaryBits.i32", Attr::ReadNone, i32t, 32, &[lo]);
        let fhi = self.s.op(c, "unaryBits.i32", Attr::ReadNone, i32t, 32, &[hi]);
        let (z, k32, k63) = (self.s.m.i32(0), self.s.m.i32(32), self.s.m.i32(63));
        let fhi = self.s.m.bin(c, Bin::Add, fhi, k32);
        let low = self.s.m.cmp(c, pred::NE, lo, z);
        let r = self.s.m.select(c, low, flo, fhi);
        Ok(self.s.m.bin(c, Bin::And, r, k63))
    }

    /// Extend a host wave's result over the console's 64 lanes. A prefix
    /// also supplies its combining operation and the whole host wave's total.
    pub(super) fn halves_reduce(
        &mut self,
        op: Op,
        r: V,
        prefix: Option<(Bin, V)>,
    ) -> Result<V, Why> {
        let c = self.cur;
        self.exchange_site(self.cur_ir)?;
        let float = matches!(op, Op::AddF | Op::MulF | Op::MinF | Op::MaxF);
        let mine = prefix.map_or(r, |(_, total)| total);
        let bits = if float { self.as_int(mine) } else { mine };
        let f = self.console_flat();
        let (five, six, one) = (self.s.m.i32(5), self.s.m.i32(6), self.s.m.i32(1));
        let half = self.s.m.bin(c, Bin::LShr, f, five);
        let (lo, hi, hi_at, shift) = if self.pair_sync {
            let (mine, lo_at, hi_at) = self.pair_slots(c);
            let slot = self.xchg_slot(c, mine);
            self.s.m.store(c, slot, bits);
            self.xchg_barrier(c);
            let (lo_p, hi_p) = (self.xchg_slot(c, lo_at), self.xchg_slot(c, hi_at));
            let (lo, hi) = (self.s.m.load(c, lo_p), self.s.m.load(c, hi_p));
            self.xchg_barrier(c);
            (lo, hi, hi_at, 0)
        } else {
            let slot = self.xchg_slot(c, half);
            self.s.m.store(c, slot, bits);
            self.xchg_barrier(c);
            let pair = self.s.m.bin(c, Bin::LShr, f, six);
            let lo_at = self.s.m.bin(c, Bin::Shl, pair, one);
            let hi_at = self.s.m.bin(c, Bin::Add, lo_at, one);
            let (lo_p, hi_p) = (self.xchg_slot(c, lo_at), self.xchg_slot(c, hi_at));
            let (lo, hi) = (self.s.m.load(c, lo_p), self.s.m.load(c, hi_p));
            self.xchg_barrier(c);
            (lo, hi, hi_at, 5)
        };
        let (lo, hi) = if float {
            (self.as_float(lo), self.as_float(hi))
        } else {
            (lo, hi)
        };
        if let Some((bin, _)) = prefix {
            // The upper half's lanes also have every lane of the lower below.
            let upper = self.s.m.bin(c, Bin::And, half, one);
            let z = self.s.m.i32(0);
            let is_upper = self.s.m.cmp(c, pred::NE, upper, z);
            let combined = self.s.m.bin(c, bin, lo, r);
            return Ok(self.s.m.select(c, is_upper, combined, r));
        }
        let both = match op {
            Op::AddU | Op::AddF => self.s.m.bin(c, Bin::Add, lo, hi),
            Op::MulF => self.s.m.bin(c, Bin::Mul, lo, hi),
            Op::Or => self.s.m.bin(c, Bin::Or, lo, hi),
            Op::And => self.s.m.bin(c, Bin::And, lo, hi),
            Op::Xor => self.s.m.bin(c, Bin::Xor, lo, hi),
            Op::MinF | Op::MaxF => self.max_min_flushed(op == Op::MaxF, lo, hi),
            Op::MinU | Op::MaxU | Op::MinI | Op::MaxI => {
                let p = match op {
                    Op::MinU => pred::IULT,
                    Op::MaxU => pred::IUGT,
                    Op::MinI => pred::SLT,
                    _ => pred::SGT,
                };
                let t = self.s.m.cmp(c, p, lo, hi);
                self.s.m.select(c, t, lo, hi)
            }
            Op::AddH => return Err("a 16-bit wave reduction across the host's waves"),
        };
        // A missing upper half adds nothing: the lower half's result alone.
        Ok(match self.xchg_written(c, hi_at, shift) {
            Some(there) => self.s.m.select(c, there, both, lo),
            None => both,
        })
    }
}

/// Every branch (by its block) with its region: the blocks reachable from it
/// that do not post-dominate it, which only the lanes taking one side of the
/// branch may run (the branch's own block among them where a cycle leads
/// back to it, a loop's latch). None with an indirect exit.
///
/// The post-dominators are bitsets over the blocks with a virtual exit after
/// every end (a block with no successors post-dominates only itself), then
/// the blocks that do not post-dominate the branch are reached from its two
/// successors.
pub(super) fn branch_regions(st: &Structured) -> Option<Vec<(usize, Vec<bool>)>> {
    let n = st.exits.len();
    let mut succ: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (b, e) in st.exits.iter().enumerate() {
        match *e {
            LaneExit::Jump(t) => succ[b].push(t),
            LaneExit::Branch {
                taken, not_taken, ..
            } => {
                succ[b].push(taken);
                succ[b].push(not_taken);
            }
            LaneExit::End => {}
            LaneExit::Indirect => return None,
        }
    }
    // Post-dominators, as bitsets (a virtual exit after every end).
    let words = n.div_ceil(64);
    let full = vec![u64::MAX; words];
    let mut pdom: Vec<Vec<u64>> = (0..n)
        .map(|b| {
            if succ[b].is_empty() {
                let mut v = vec![0; words];
                v[b / 64] |= 1 << (b % 64);
                v
            } else {
                full.clone()
            }
        })
        .collect();
    let mut changed = true;
    while changed {
        changed = false;
        for b in (0..n).rev() {
            if succ[b].is_empty() {
                continue;
            }
            let mut v = full.clone();
            for &t in &succ[b] {
                for (w, p) in v.iter_mut().zip(&pdom[t]) {
                    *w &= p;
                }
            }
            v[b / 64] |= 1 << (b % 64);
            if v != pdom[b] {
                pdom[b] = v;
                changed = true;
            }
        }
    }
    let mut regions = Vec::new();
    for (d, e) in st.exits.iter().enumerate() {
        if !matches!(e, LaneExit::Branch { .. }) {
            continue;
        }
        let mut seen = vec![false; n];
        let mut stack: Vec<usize> = succ[d].clone();
        while let Some(b) = stack.pop() {
            // The branch's own block is in its region if a cycle leads back
            // to it (a loop's latch): only the lanes going round run it.
            if seen[b] || b != d && pdom[d][b / 64] >> (b % 64) & 1 == 1 {
                continue;
            }
            seen[b] = true;
            stack.extend(succ[b].iter().copied());
        }
        regions.push((d, seen));
    }
    Some(regions)
}
