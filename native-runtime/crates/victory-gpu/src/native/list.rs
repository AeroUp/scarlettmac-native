//! A command list on the native host: the calls a title makes on its list (`SetPipelineState`,
//! `SetComputeRoot*`, `Dispatch`, `CopyBufferRegion`, `ClearRenderTargetView`, `DrawInstanced`, ...)
//! recorded as they arrive and turned into backend passes at submission ([`super::host::NativeHost::execute`]).
//!
//! Title addresses are kept as addresses: they resolve to GPU buffers when the list is submitted, by
//! which time the pool observer has told us about every mapping the title made.

use std::collections::BTreeMap;
use std::rc::Rc;
use victory_backend::backend::{
    RootLayout, RootParam, clamp_dispatch_groups, clamp_draw_counts,
};
use victory_backend::resources::{
    ClearRect, DrawCall, DrawState, GraphicsBackend, HeapKind, Topology, Viewport,
};

/// `(record, pool_generation, resources_epoch)` of a heap entry whose mirror attempt has not completed yet.
type PendingMirror = ([u8; 12], u64, u64);

/// Per-entry bitsets of buffer views written by `NativeHost::mirror` that have not yet materialized
/// a backend `texture_buffer` view (`typed`: all typed and 4-, 8-, or 16-byte structured views;
/// `explicit`: `stride == 0` typed views). Two bits per entry (~10 KiB for a 40,000-entry heap).
#[derive(Default)]
pub struct PendingTyped {
    typed: Vec<u64>,
    explicit: Vec<u64>,
    explicit_count: usize,
}

impl PendingTyped {
    /// Dwords of the two bitsets it keeps (one a 64-entry word).
    pub fn words(&self) -> usize {
        self.typed.len() + self.explicit.len()
    }

    pub fn set(&mut self, index: usize, is_typed: bool, is_explicit: bool) {
        let word = index >> 6;
        if !is_typed && word >= self.typed.len() {
            return;
        }
        if word >= self.typed.len() {
            self.typed.resize(word + 1, 0);
            self.explicit.resize(word + 1, 0);
        }
        let bit = 1u64 << (index & 63);
        if is_typed {
            self.typed[word] |= bit;
        } else {
            self.typed[word] &= !bit;
        }
        let was_explicit = (self.explicit[word] & bit) != 0;
        let now_explicit = is_typed && is_explicit;
        if now_explicit && !was_explicit {
            self.explicit[word] |= bit;
            self.explicit_count += 1;
        } else if !now_explicit && was_explicit {
            self.explicit[word] &= !bit;
            self.explicit_count -= 1;
        }
    }

    pub fn contains(&self, index: usize) -> bool {
        self.typed
            .get(index >> 6)
            .is_some_and(|w| (w >> (index & 63)) & 1 != 0)
    }

    pub fn count(&self) -> usize {
        self.typed.iter().map(|w| w.count_ones() as usize).sum()
    }

    pub fn has_explicit(&self) -> bool {
        self.explicit_count > 0
    }

    pub fn drain_range(&mut self, start: usize, end: usize, out: &mut Vec<usize>) {
        let end = end.min(self.typed.len() * 64);
        if start >= end {
            return;
        }
        let (first_w, last_w) = (start >> 6, (end - 1) >> 6);
        for w in first_w..=last_w {
            let lo = if w == first_w { start & 63 } else { 0 };
            let hi = if w == last_w { ((end - 1) & 63) + 1 } else { 64 };
            let hi_mask = if hi == 64 { u64::MAX } else { (1u64 << hi) - 1 };
            let mask = hi_mask & !((1u64 << lo) - 1);
            let mut bits = self.typed[w] & mask;
            if bits == 0 {
                continue;
            }
            self.typed[w] &= !mask;
            let ex = self.explicit[w] & mask;
            if ex != 0 {
                self.explicit[w] &= !mask;
                self.explicit_count -= ex.count_ones() as usize;
            }
            while bits != 0 {
                let b = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                out.push(w * 64 + b);
            }
        }
    }

    pub fn drain_explicit(&mut self, out: &mut Vec<usize>) {
        if self.explicit_count == 0 {
            return;
        }
        self.explicit_count = 0;
        for (w, slot) in self.explicit.iter_mut().enumerate() {
            let mut bits = std::mem::take(slot);
            if bits == 0 {
                continue;
            }
            self.typed[w] &= !bits;
            while bits != 0 {
                let b = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                out.push(w * 64 + b);
            }
        }
    }
}

/// A heap the title wrote views into: `start` is its descriptor memory (title addresses).
pub struct NativeHeap<B: GraphicsBackend> {
    pub heap: B::Heap,
    pub kind: HeapKind,
    pub start: u64,
    pub count: usize,
    /// View pairs of the pool-offset contract ([`super::addr`]) written into the heap's reserved
    /// entries so far, and the pairs' epoch they were written in.
    pub pairs: std::cell::Cell<(u64, usize)>,
    /// The page table built for this heap (its view indices are the heap's own) and the pool-table
    /// generation it is current for.
    pub table: std::cell::RefCell<Option<(u64, Rc<super::addr::Pages<B>>)>>,
    /// The view-stride table (the translator's root SRV `t255`: a dword an entry, see
    /// `NativeHost::view_strides`), made the first time a shader needs it and kept current by
    /// every mirrored write after that.
    pub strides: std::cell::RefCell<Option<Rc<super::addr::Pages<B>>>>,
    /// The view addresses (the translator's root SRV `t1` of the memory space: four dwords an
    /// entry, see `NativeHost::view_addresses`), made the first time a shader reads them and kept
    /// current by every mirrored write after that.
    pub addresses: std::cell::RefCell<Option<Rc<super::addr::Pages<B>>>>,
    /// The title record (tag, view index, generation) each entry was last mirrored from.
    pub mirrored: std::cell::RefCell<Slots<[u8; 12]>>,
    /// Entries whose last mirror attempt could not complete yet, keyed by `(record, pool_gen, res_gen)`
    /// so unchanged entries are retried only once the pool table or registered resources change.
    pub pending_mirror: std::cell::RefCell<std::collections::HashMap<usize, PendingMirror>>,
    pub images: std::cell::RefCell<Shown>,
    /// With `VICTORY_TRACE_HEAP_SET`: the frame (+1; 0: never) each entry was last inside a table a
    /// draw or dispatch bound (diagnostics).
    pub used: std::cell::RefCell<Vec<u32>>,
    /// Buffer views over title memory no pool run holds, by entry: their range and the signature
    /// of the title's mappings under it when the entry was written ([`super::memory::PoolTable::
    /// signature`]): `Some` for a wrap of the title's own pages, `None` for the null view a gap
    /// left. The host mirrors such an entry again when that changes (`NativeHost::follow_title_pages`).
    pub title_views: std::cell::RefCell<Slots<TitleView>>,
    /// Unmaterialized `texture_buffer` entry bits set by `NativeHost::mirror` and promoted lazily
    /// at draw or dispatch when a bound shader uses DXIL `TypedBuffer` operations.
    pub typed_pending: std::cell::RefCell<PendingTyped>,
}

/// One value a heap slot may hold, kept dense: a heap's entries are numbered `0..count` and a world
/// heap has 112,000 of them (1.28 M across the heaps of the run of 28 November 16:47), so a map
/// from an index to a 12-byte record costs three times what the records do — std's hash table
/// holds the key, the value and a control byte, at most 7/8 full. An `Option<T>` an entry keeps the
/// empty slot in the same vector: 13 bytes for a 12-byte record, and no hashing or allocation per
/// entry beyond the vector's growth.
pub struct Slots<T> {
    values: Vec<Option<T>>,
    /// Entries that hold something (a `len` that does not walk the vector).
    count: usize,
}

impl<T: Copy> Default for Slots<T> {
    fn default() -> Slots<T> {
        Slots { values: Vec::new(), count: 0 }
    }
}

impl<T: Copy> Slots<T> {
    pub fn get(&self, index: usize) -> Option<T> {
        self.values.get(index).copied().flatten()
    }

    pub fn contains(&self, index: usize) -> bool {
        self.values.get(index).is_some_and(Option::is_some)
    }

    pub fn insert(&mut self, index: usize, value: T) {
        if self.values.len() <= index {
            self.values.resize(index + 1, None);
        }
        if self.values[index].replace(value).is_none() {
            self.count += 1;
        }
    }

    pub fn remove(&mut self, index: usize) {
        if let Some(slot) = self.values.get_mut(index)
            && slot.take().is_some()
        {
            self.count -= 1;
        }
    }

    /// Entries that hold something.
    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> usize {
        self.count
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// `(index, value)` for every entry that holds something.
    pub fn iter(&self) -> impl Iterator<Item = (usize, &T)> {
        self.values.iter().enumerate().filter_map(|(i, v)| Some((i, v.as_ref()?)))
    }

    pub fn values(&self) -> impl Iterator<Item = &T> {
        self.values.iter().filter_map(Option::as_ref)
    }

    /// Bytes the vector holds (the report: `host structures`).
    pub fn bytes(&self) -> usize {
        self.values.capacity() * std::mem::size_of::<Option<T>>()
    }
}

/// A heap buffer view over title memory: its address, length and the signature of the mappings
/// under it when written (see [`NativeHeap::title_views`]).
pub type TitleView = (u64, u64, Option<u64>);

/// The title texture each heap entry shows (`of`), and each texture's entries (`entries`; those
/// may be stale: an entry counts only while `of` still names the texture).
#[derive(Default)]
pub struct Shown {
    of: std::collections::HashMap<usize, usize>,
    entries: std::collections::HashMap<usize, Vec<usize>>,
    /// How many entries show each texture now: `entries` keeps the ones that showed it at some
    /// point, so a scan over it would take every entry of a world heap (112,000) to ask what the
    /// heap shows now.
    live: std::collections::HashMap<usize, u32>,
    /// The entries cleared when a texture was released, by its object's address.
    gone: std::collections::HashMap<usize, Vec<usize>>,
}

impl Shown {
    /// Textures some entry showed (`Shown::of`'s size).
    pub fn textures(&self) -> usize {
        self.of.len()
    }

    /// Entries kept per texture ever shown (`Shown::entries`' values, all of them).
    pub fn entries(&self) -> usize {
        self.entries.values().map(Vec::len).sum()
    }
}

/// One fewer entry shows texture `resource`.
fn unshown(live: &mut std::collections::HashMap<usize, u32>, resource: usize) {
    if let Some(n) = live.get_mut(&resource) {
        *n -= 1;
        if *n == 0 {
            live.remove(&resource);
        }
    }
}

impl<B: GraphicsBackend> NativeHeap<B> {
    /// Entry `index` now shows title texture `resource` (`None`: a buffer or a sampler).
    pub fn shows(&self, index: usize, resource: Option<usize>) {
        let Shown { of, entries, live, .. } = &mut *self.images.borrow_mut();
        match resource {
            Some(r) => {
                let was = of.insert(index, r);
                if was != Some(r) {
                    *live.entry(r).or_default() += 1;
                    if let Some(was) = was {
                        unshown(live, was);
                    }
                    entries.entry(r).or_default().push(index);
                }
            }
            None => {
                if let Some(was) = of.remove(&index) {
                    unshown(live, was);
                }
            }
        }
    }

    /// Whether an entry shows title texture `resource`.
    pub fn shows_texture(&self, resource: usize) -> bool {
        self.images.borrow().live.contains_key(&resource)
    }

    /// The textures any entry shows now (a shader that indexes the heap itself may read them all).
    pub fn shown_textures(&self) -> Vec<usize> {
        self.images.borrow().live.keys().copied().collect()
    }

    /// The entries that show title texture `resource`, which they stop showing.
    pub fn take_entries(&self, resource: usize) -> Vec<usize> {
        let Shown { of, entries, live, gone } = &mut *self.images.borrow_mut();
        live.remove(&resource);
        let mut listed = entries.remove(&resource).unwrap_or_default();
        listed.retain(|i| of.get(i) == Some(&resource));
        listed.sort_unstable();
        listed.dedup();
        listed.iter().for_each(|i| {
            of.remove(i);
        });
        if !listed.is_empty() {
            gone.insert(resource, listed.clone());
        }
        listed
    }

    /// The entries [`Self::take_entries`] took when the texture last at `resource` was released,
    /// once: the title has made a texture at that address again.
    pub fn take_gone(&self, resource: usize) -> Vec<usize> {
        self.images.borrow_mut().gone.remove(&resource).unwrap_or_default()
    }
}

/// How a translated title shader's arguments are laid out (`victory_shader::emit::HostShader`):
/// one block of root constants for the user data, then the root constant, shader resource and
/// unordered access views it reads, as addresses. Without it, the title's root parameters go to the
/// shader as they are, in order (shaders compiled for the native host).
#[derive(Clone, Debug, Default)]
pub struct Binding {
    /// Dwords of the user-data block (a multiple of 4).
    pub dwords: usize,
    pub user_data: Vec<victory_shader::emit::UserData>,
    /// Title root parameter indices of the root CBVs, SRVs and UAVs, in this order, with their
    /// kind ([`View`]).
    pub views: Vec<(u8, View)>,
    /// The shader finds title memory through the page table (`t0` of the memory space), which
    /// follows the views in the argument buffer, and the heap's reserved view pairs.
    pub memory: bool,
    /// The shader reads views' title addresses or texture sizes from their descriptors: the
    /// heap's view addresses (`t1` of the memory space) follow the page table, if any.
    pub view_addresses: bool,
    /// The pixel stage's own arguments, when the pipeline has a pixel shader that reads any
    /// (a stage has an argument block of its own; this one is the vertex stage's).
    pub ps: Option<Rc<Binding>>,
    /// Some user data takes the heap index of a view of a root view's buffer (and the address's
    /// offset in it): the heap needs the view pairs.
    pub root_views: bool,
    /// The shader's immediate samplers, as [`RootLayout::static_samplers`] declares them.
    pub static_samplers: Vec<[u32; 10]>,
    /// Minimum descriptor-table entries needed per `RootType::Table` root slot: `(slot, count)`.
    pub table_entries: Vec<(u8, usize)>,
    /// Whether the shader's DXIL uses `TypedBuffer` operations (`bufferLoad`, `bufferStore`, or
    /// `getDimensions` on a `TypedBuffer` handle).
    pub typed_buffers: bool,
    /// Whether the shader both uses `TypedBuffer` operations and indexes
    /// `ResourceDescriptorHeap` directly (`HostShader::heap`).
    pub heap_typed_buffers: bool,
    /// Whether the shader indexes `ResourceDescriptorHeap` itself (`HostShader::heap`): it can
    /// read any entry of the view heap its draw binds, so the texture budget must count every
    /// texture that heap shows as used (`NativeHost::resources_reachable`).
    pub heap: bool,
    /// The pipeline's name (its shaders' hashes), for diagnostics.
    pub name: Rc<str>,
    /// Attributes a vertex shader reads through the input assembler (0: none, its vertices are
    /// its own to fetch, e.g. from views), for diagnostics (`VICTORY_TRACE_GPU_VERTICES`).
    pub vertex_attributes: usize,
}

/// A root view's kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum View {
    Cbv,
    Srv,
    Uav,
}

impl Binding {
    pub fn of(shader: &victory_shader::emit::HostShader) -> Binding {
        let typed_buffers = dxil_uses_typed_buffers(&shader.dxil);
        Binding {
            dwords: shader.user_data_dwords() as usize,
            user_data: shader.user_data.clone(),
            views: shader
                .root_cbvs
                .iter()
                .map(|&r| (r, View::Cbv))
                .chain(shader.root_srvs.iter().map(|&r| (r, View::Srv)))
                .chain(shader.root_uavs.iter().map(|&r| (r, View::Uav)))
                .collect(),
            memory: shader.memory,
            view_addresses: shader.view_addresses,
            ps: None,
            root_views: shader.user_data.iter().any(|u| {
                u.root == victory_shader::RootType::Descriptor
                    && u.dword >= victory_shader::emit::ROOT_SRV_VIEW
            }),
            static_samplers: shader
                .static_samplers
                .iter()
                .map(|s| {
                    // Anisotropic filtering with a point mip filter becomes linear-mip, as on
                    // D3D12 devices without it.
                    let [u, v, w] = s.address;
                    [s.filter_for_host(false), u, v, w, s.mip_lod_bias.to_bits(), s.max_anisotropy, s.comparison, s.border, s.min_lod.to_bits(), s.max_lod.to_bits()]
                })
                .collect(),
            table_entries: shader
                .table_entries
                .iter()
                .map(|&(slot, count)| (slot, count as usize))
                .collect(),
            typed_buffers,
            heap_typed_buffers: typed_buffers && shader.heap,
            heap: shader.heap,
            name: "".into(),
            vertex_attributes: 0,
        }
    }

    /// The root signature the converter lays the argument buffer out by, in the order
    /// `NativeHost::translated_args` fills it: the user-data block, the views, the page table, the
    /// view addresses.
    /// `None` when the shader has no arguments (it takes its own signature, if it has one).
    pub fn layout(&self) -> Option<RootLayout> {
        use victory_shader::emit::{MEMORY_SPACE, ROOT_CBV_SPACE, USER_DATA_SPACE};
        let mut params = Vec::new();
        if self.dwords > 0 {
            params.push(RootParam::Constants {
                register: 0,
                space: USER_DATA_SPACE,
                dwords: self.dwords as u32,
            });
        }
        for &(slot, kind) in &self.views {
            let (register, space) = (u32::from(slot), ROOT_CBV_SPACE);
            params.push(match kind {
                View::Cbv => RootParam::Cbv { register, space },
                View::Srv => RootParam::Srv { register, space },
                View::Uav => RootParam::Uav { register, space },
            });
        }
        if self.memory {
            params.push(RootParam::Srv {
                register: 0,
                space: MEMORY_SPACE,
            });
        }
        if self.view_addresses {
            params.push(RootParam::Srv {
                register: 1,
                space: MEMORY_SPACE,
            });
        }
        (!params.is_empty() || !self.static_samplers.is_empty()).then(|| RootLayout {
            params,
            // Memory no mapped pool holds is read through a view of size 0.
            bounds_checked: true,
            static_samplers: self.static_samplers.clone(),
        })
    }
}

/// Whether a DXBC-wrapped DXIL module emitted by `victory-shader` calls `dx.op.bufferLoad.*`,
/// `dx.op.bufferStore.*`, or `dx.op.getDimensions` on a `TypedBuffer` (`ResourceProperties` kind
/// `10`). Defaults conservatively to `true` on unrecognized or abbreviated bitcode.
fn dxil_uses_typed_buffers(dxil: &[u8]) -> bool {
    dxil_bitcode(dxil)
        .and_then(scan_dxil_typed_buffers)
        .unwrap_or(true)
}

fn dxil_bitcode(dxil: &[u8]) -> Option<&[u8]> {
    if dxil.len() < 32 || &dxil[..4] != b"DXBC" {
        return None;
    }
    let parts = u32::from_le_bytes(dxil[28..32].try_into().ok()?) as usize;
    if 32usize.checked_add(parts.checked_mul(4)?)? > dxil.len() {
        return None;
    }
    for i in 0..parts {
        let off = u32::from_le_bytes(dxil[32 + i * 4..36 + i * 4].try_into().ok()?) as usize;
        let hdr = dxil.get(off..off.checked_add(8)?)?;
        if &hdr[..4] != b"DXIL" {
            continue;
        }
        let part_len = u32::from_le_bytes(hdr[4..8].try_into().ok()?) as usize;
        let part = dxil.get(off + 8..(off + 8).checked_add(part_len)?)?;
        if part.len() < 24 || &part[8..12] != b"DXIL" {
            return None;
        }
        let bc_off = 8usize.checked_add(u32::from_le_bytes(part[16..20].try_into().ok()?) as usize)?;
        let bc_len = u32::from_le_bytes(part[20..24].try_into().ok()?) as usize;
        let bc = part.get(bc_off..bc_off.checked_add(bc_len)?)?;
        return (bc.len() >= 4 && &bc[..4] == b"BC\xC0\xDE" && bc.len().is_multiple_of(4))
            .then(|| &bc[4..]);
    }
    None
}

fn scan_dxil_typed_buffers(bc: &[u8]) -> Option<bool> {
    struct BitReader<'a> {
        words: &'a [u8],
        bit: usize,
    }
    impl BitReader<'_> {
        fn bits(&mut self, width: u32, end: usize) -> Option<u64> {
            let mut left = width as usize;
            if self.bit.checked_add(left)? > end {
                return None;
            }
            let (mut out, mut shift) = (0u64, 0usize);
            while left > 0 {
                let word_idx = self.bit >> 5;
                let bit_in_word = self.bit & 31;
                let bytes: [u8; 4] = self.words.get(word_idx * 4..word_idx * 4 + 4)?.try_into().ok()?;
                let word = u32::from_le_bytes(bytes);
                let take = left.min(32 - bit_in_word);
                let mask = if take == 32 { u64::from(u32::MAX) } else { (1u64 << take) - 1 };
                out |= ((u64::from(word) >> bit_in_word) & mask) << shift;
                self.bit += take;
                shift += take;
                left -= take;
            }
            Some(out)
        }
        fn vbr(&mut self, width: u32, end: usize) -> Option<u64> {
            let step = width - 1;
            let hi = 1u64 << step;
            let (mut out, mut shift) = (0u64, 0u32);
            loop {
                let chunk = self.bits(width, end)?;
                if shift >= 64 {
                    return None;
                }
                out |= (chunk & (hi - 1)) << shift;
                if chunk & hi == 0 {
                    return Some(out);
                }
                shift += step;
            }
        }
        fn align32(&mut self) {
            self.bit = (self.bit + 31) & !31;
        }
    }

    let total_bits = bc.len().checked_mul(8)?;
    let mut r = BitReader { words: bc, bit: 0 };
    if r.bits(2, total_bits)? != 1 || r.vbr(8, total_bits)? != 8 {
        return None;
    }
    let mod_w = r.vbr(4, total_bits)? as u32;
    r.align32();
    let mod_words = r.bits(32, total_bits)? as usize;
    let mod_end = r.bit.checked_add(mod_words.checked_mul(32)?)?;
    if mod_end > total_bits {
        return None;
    }

    let mut props_ty: Option<u64> = None;
    let mut value_base = 0u64;
    let mut has_typed_props = false;
    let mut has_get_dims = false;
    let mut scratch = Vec::new();
    while r.bit < mod_end {
        match r.bits(mod_w, mod_end)? {
            0 => break,
            3 => {
                let code = r.vbr(6, mod_end)?;
                let n = r.vbr(6, mod_end)? as usize;
                for _ in 0..n {
                    r.vbr(6, mod_end)?;
                }
                if code == 7 || code == 8 {
                    value_base += 1;
                }
            }
            1 => {
                let sub_id = r.vbr(8, mod_end)?;
                let sub_w = r.vbr(4, mod_end)? as u32;
                r.align32();
                let sub_words = r.bits(32, mod_end)? as usize;
                let sub_end = r.bit.checked_add(sub_words.checked_mul(32)?)?;
                if sub_end > mod_end {
                    return None;
                }
                match sub_id {
                    // TYPE_BLOCK: locate `dx.types.ResourceProperties`.
                    17 => {
                        let (mut ty_idx, mut is_props_name) = (0u64, false);
                        while r.bit < sub_end {
                            match r.bits(sub_w, sub_end)? {
                                0 => break,
                                3 => {
                                    let code = r.vbr(6, sub_end)?;
                                    let n = r.vbr(6, sub_end)? as usize;
                                    if code == 19 {
                                        scratch.clear();
                                        for _ in 0..n {
                                            scratch.push(r.vbr(6, sub_end)? as u8);
                                        }
                                        is_props_name = scratch == b"dx.types.ResourceProperties";
                                    } else {
                                        for _ in 0..n {
                                            r.vbr(6, sub_end)?;
                                        }
                                        if code != 1 {
                                            if code == 20 && is_props_name {
                                                props_ty = Some(ty_idx);
                                            }
                                            is_props_name = false;
                                            ty_idx += 1;
                                        }
                                    }
                                }
                                _ => return None,
                            }
                        }
                        r.bit = sub_end;
                    }
                    // CONSTANTS_BLOCK: check for `ResourceProperties` with resource kind 10 (`TypedBuffer`).
                    11 => {
                        let mut cur_ty = None;
                        let mut int_low: Vec<Option<u8>> = Vec::new();
                        while r.bit < sub_end {
                            match r.bits(sub_w, sub_end)? {
                                0 => break,
                                3 => {
                                    let code = r.vbr(6, sub_end)?;
                                    let n = r.vbr(6, sub_end)? as usize;
                                    if code == 1 && n >= 1 {
                                        cur_ty = Some(r.vbr(6, sub_end)?);
                                        for _ in 1..n {
                                            r.vbr(6, sub_end)?;
                                        }
                                    } else if code == 4 && n >= 1 {
                                        let raw = r.vbr(6, sub_end)?;
                                        for _ in 1..n {
                                            r.vbr(6, sub_end)?;
                                        }
                                        let val = if raw & 1 == 0 {
                                            (raw >> 1) as i64
                                        } else {
                                            -((raw >> 1) as i64)
                                        };
                                        int_low.push(Some((val as u64 & 0xFF) as u8));
                                    } else if code == 7
                                        && cur_ty == props_ty
                                        && props_ty.is_some()
                                        && n >= 1
                                    {
                                        let id0 = r.vbr(6, sub_end)?;
                                        for _ in 1..n {
                                            r.vbr(6, sub_end)?;
                                        }
                                        if let Some(idx) = id0.checked_sub(value_base)
                                            && int_low.get(idx as usize).copied().flatten()
                                                == Some(10)
                                        {
                                            has_typed_props = true;
                                        }
                                        int_low.push(None);
                                    } else {
                                        for _ in 0..n {
                                            r.vbr(6, sub_end)?;
                                        }
                                        int_low.push(None);
                                    }
                                }
                                _ => return None,
                            }
                        }
                        r.bit = sub_end;
                    }
                    // VALUE_SYMTAB_BLOCK: inspect kept `dx.op.*` declarations.
                    14 => {
                        while r.bit < sub_end {
                            match r.bits(sub_w, sub_end)? {
                                0 => break,
                                3 => {
                                    let code = r.vbr(6, sub_end)?;
                                    let n = r.vbr(6, sub_end)? as usize;
                                    if code == 1 && n >= 1 {
                                        let _val_id = r.vbr(6, sub_end)?;
                                        scratch.clear();
                                        for _ in 1..n {
                                            scratch.push(r.vbr(6, sub_end)? as u8);
                                        }
                                        if scratch.starts_with(b"dx.op.bufferLoad.")
                                            || scratch.starts_with(b"dx.op.bufferStore.")
                                        {
                                            return Some(true);
                                        }
                                        if scratch == b"dx.op.getDimensions" {
                                            has_get_dims = true;
                                        }
                                    } else {
                                        for _ in 0..n {
                                            r.vbr(6, sub_end)?;
                                        }
                                    }
                                }
                                _ => return None,
                            }
                        }
                        r.bit = sub_end;
                    }
                    _ => r.bit = sub_end,
                }
            }
            _ => return None,
        }
    }
    Some(has_get_dims && has_typed_props)
}

/// A compute pipeline and the group size its shader was written with (`numthreads`).
pub struct ComputePso<B: GraphicsBackend> {
    pub pso: B::Pipeline,
    pub threads: [usize; 3],
    pub binding: Option<Binding>,
}

/// One root parameter as the title set it.
pub enum Root<B: GraphicsBackend> {
    Constants(Vec<u32>),
    /// A root SRV, UAV or CBV: a title address.
    View(u64),
    /// A descriptor table: heap and the index of its first entry.
    Table(Rc<NativeHeap<B>>, usize),
}

impl<B: GraphicsBackend> Clone for Root<B> {
    fn clone(&self) -> Self {
        match self {
            Root::Constants(c) => Root::Constants(c.clone()),
            Root::View(a) => Root::View(*a),
            Root::Table(h, i) => Root::Table(h.clone(), *i),
        }
    }
}

type Heaps<B> = (Option<Rc<NativeHeap<B>>>, Option<Rc<NativeHeap<B>>>);

pub struct Targets<B: GraphicsBackend> {
    pub color: Vec<Rc<B::Texture>>,
    pub depth: Option<Rc<B::Texture>>,
}

impl<B: GraphicsBackend> Clone for Targets<B> {
    fn clone(&self) -> Self {
        Targets {
            color: self.color.clone(),
            depth: self.depth.clone(),
        }
    }
}

impl<B: GraphicsBackend> Targets<B> {
    pub(super) fn same(&self, o: &Targets<B>) -> bool {
        self.color.len() == o.color.len()
            && self
                .color
                .iter()
                .zip(&o.color)
                .all(|(a, b)| Rc::ptr_eq(a, b))
            && match (&self.depth, &o.depth) {
                (Some(a), Some(b)) => Rc::ptr_eq(a, b),
                (None, None) => true,
                _ => false,
            }
    }
}

/// Target and independent depth/stencil clear values (`None` preserves a plane).
type DepthClear<T> = (Rc<T>, Option<f32>, Option<u8>);

pub enum Cmd<B: GraphicsBackend> {
    Dispatch {
        pso: Rc<ComputePso<B>>,
        root: Vec<Option<Root<B>>>,
        heaps: Heaps<B>,
        groups: [usize; 3],
        /// The thread counts of a dispatch that gives them (`DispatchX` with thread dimensions),
        /// for the pipeline's lanes to start EXEC by; `u32::MAX` for any other dispatch.
        threads: [u32; 3],
        /// `ExecuteIndirect`: the title address of the group counts, read on the GPU.
        indirect: Option<u64>,
        /// `ExecuteIndirect` with a count buffer: its title address and this record's index.
        count: Option<(u64, u32)>,
    },
    Copy {
        dst: u64,
        src: u64,
        len: usize,
    },
    Fill {
        dst: u64,
        len: usize,
        value: u8,
    },
    CopyTexture {
        src: Rc<B::Texture>,
        src_mip: usize,
        src_slice: usize,
        src_origin: [usize; 3],
        size: [usize; 3],
        dst: Rc<B::Texture>,
        dst_mip: usize,
        dst_slice: usize,
        dst_origin: [usize; 3],
    },
    CopyBufferToTexture {
        src: u64,
        len: usize,
        row_pitch: usize,
        slice_pitch: usize,
        size: [usize; 3],
        dst: Rc<B::Texture>,
        dst_mip: usize,
        dst_slice: usize,
        dst_origin: [usize; 3],
    },
    CopyTextureToBuffer {
        src: Rc<B::Texture>,
        src_mip: usize,
        src_slice: usize,
        src_origin: [usize; 3],
        size: [usize; 3],
        dst: u64,
        len: usize,
        row_pitch: usize,
        slice_pitch: usize,
    },
    Clear {
        color: Option<(Rc<B::Texture>, [f32; 4])>,
        depth: Option<DepthClear<B::Texture>>,
        rects: Option<Rc<[ClearRect]>>,
    },
    Draw {
        pso: Rc<B::RenderPipeline>,
        binding: Option<Rc<Binding>>,
        topology: Topology,
        root: Vec<Option<Root<B>>>,
        heaps: Heaps<B>,
        targets: Targets<B>,
        /// Each bound slot's title address and its view's size in bytes (`u32::MAX`: none given).
        vertex: Vec<(usize, u64, u32)>,
        /// The index buffer's title address, view size in bytes (`u32::MAX`: none given) and
        /// whether its indices are 32 bits.
        index: Option<(u64, u32, bool)>,
        state: DrawState,
        call: DrawCall,
        /// `ExecuteIndirect`: the title address of the argument record, read on the GPU (`call`
        /// gives only its kind).
        indirect: Option<u64>,
        /// `ExecuteIndirect` with a count buffer: its title address and this record's index.
        count: Option<(u64, u32)>,
    },
    /// The ambient stand-in (`crate::ambient`, `VICTORY_AMBIENT=1`): recorded right after the
    /// resolve dispatch, replaces `light`'s texels with one constant shade (R9G9B9E5 words, as
    /// its 32-bit integer view).
    Ambient {
        light: Rc<B::Texture>,
        /// Level, tint r, g, b, then width and height (floats as bits).
        constants: [u32; 6],
    },
}

impl<B: GraphicsBackend> Clone for Cmd<B> {
    fn clone(&self) -> Self {
        match self {
            Cmd::Dispatch {
                pso,
                root,
                heaps,
                groups,
                threads,
                indirect,
                count,
            } => Cmd::Dispatch {
                pso: pso.clone(),
                root: root.clone(),
                heaps: heaps.clone(),
                groups: *groups,
                threads: *threads,
                indirect: *indirect,
                count: *count,
            },
            Cmd::Copy { dst, src, len } => Cmd::Copy {
                dst: *dst,
                src: *src,
                len: *len,
            },
            Cmd::Fill { dst, len, value } => Cmd::Fill {
                dst: *dst,
                len: *len,
                value: *value,
            },
            Cmd::CopyTexture {
                src,
                src_mip,
                src_slice,
                src_origin,
                size,
                dst,
                dst_mip,
                dst_slice,
                dst_origin,
            } => Cmd::CopyTexture {
                src: src.clone(),
                src_mip: *src_mip,
                src_slice: *src_slice,
                src_origin: *src_origin,
                size: *size,
                dst: dst.clone(),
                dst_mip: *dst_mip,
                dst_slice: *dst_slice,
                dst_origin: *dst_origin,
            },
            Cmd::CopyBufferToTexture {
                src,
                len,
                row_pitch,
                slice_pitch,
                size,
                dst,
                dst_mip,
                dst_slice,
                dst_origin,
            } => Cmd::CopyBufferToTexture {
                src: *src,
                len: *len,
                row_pitch: *row_pitch,
                slice_pitch: *slice_pitch,
                size: *size,
                dst: dst.clone(),
                dst_mip: *dst_mip,
                dst_slice: *dst_slice,
                dst_origin: *dst_origin,
            },
            Cmd::CopyTextureToBuffer {
                src,
                src_mip,
                src_slice,
                src_origin,
                size,
                dst,
                len,
                row_pitch,
                slice_pitch,
            } => Cmd::CopyTextureToBuffer {
                src: src.clone(),
                src_mip: *src_mip,
                src_slice: *src_slice,
                src_origin: *src_origin,
                size: *size,
                dst: *dst,
                len: *len,
                row_pitch: *row_pitch,
                slice_pitch: *slice_pitch,
            },
            Cmd::Clear { color, depth, rects } => Cmd::Clear {
                color: color.clone(),
                depth: depth.clone(),
                rects: rects.clone(),
            },
            Cmd::Draw {
                pso,
                binding,
                topology,
                root,
                heaps,
                targets,
                vertex,
                index,
                state,
                call,
                indirect,
                count,
            } => Cmd::Draw {
                pso: pso.clone(),
                binding: binding.clone(),
                topology: *topology,
                root: root.clone(),
                heaps: heaps.clone(),
                targets: targets.clone(),
                vertex: vertex.clone(),
                index: *index,
                state: *state,
                call: *call,
                indirect: *indirect,
                count: *count,
            },
            Cmd::Ambient { light, constants } => Cmd::Ambient {
                light: light.clone(),
                constants: *constants,
            },
        }
    }
}

/// The state a title sets between commands.
struct State<B: GraphicsBackend> {
    compute: Option<Rc<ComputePso<B>>>,
    graphics: Option<(Rc<B::RenderPipeline>, Topology)>,
    graphics_binding: Option<Rc<Binding>>,
    compute_root: Vec<Option<Root<B>>>,
    graphics_root: Vec<Option<Root<B>>>,
    heaps: Heaps<B>,
    targets: Targets<B>,
    /// Each bound slot's title address and its view's size in bytes (`u32::MAX`: none given).
    vertex: BTreeMap<usize, (u64, u32)>,
    /// The index buffer's title address, view size in bytes (`u32::MAX`: none given) and width.
    index: Option<(u64, u32, bool)>,
    draw: DrawState,
}

pub struct NativeList<B: GraphicsBackend> {
    pub(super) cmds: Vec<Cmd<B>>,
    /// Pass-trace lines (`VICTORY_TRACE_PASSES`), each with the command count when it was recorded;
    /// empty unless the trace's window is open.
    pub(super) notes: Vec<(usize, String)>,
    state: State<B>,
}

fn set<B: GraphicsBackend>(root: &mut Vec<Option<Root<B>>>, slot: usize, value: Root<B>) {
    if root.len() <= slot {
        root.resize_with(slot + 1, || None);
    }
    root[slot] = Some(value);
}

impl<B: GraphicsBackend> Default for NativeList<B> {
    fn default() -> Self {
        NativeList {
            cmds: Vec::new(),
            notes: Vec::new(),
            state: State {
                compute: None,
                graphics: None,
                graphics_binding: None,
                compute_root: Vec::new(),
                graphics_root: Vec::new(),
                heaps: (None, None),
                targets: Targets {
                    color: Vec::new(),
                    depth: None,
                },
                vertex: BTreeMap::new(),
                index: None,
                draw: DrawState::default(),
            },
        }
    }
}

impl<B: GraphicsBackend> NativeList<B> {
    /// The graphics root parameters and binding the next draw takes (for traces).
    #[cfg(target_os = "macos")]
    pub(super) fn graphics_args(&self) -> (&[Option<Root<B>>], Option<&Binding>) {
        (&self.state.graphics_root, self.state.graphics_binding.as_deref())
    }

    /// The compute root parameters the next dispatch takes (for traces).
    #[cfg(target_os = "macos")]
    pub(super) fn compute_args(&self) -> &[Option<Root<B>>] {
        &self.state.compute_root
    }

    /// The binding of the compute pipeline the next dispatch takes (for traces: with it a
    /// dispatch's tables are read to the entries its shader names, as a draw's are).
    #[cfg(target_os = "macos")]
    pub(super) fn compute_binding(&self) -> Option<&Binding> {
        self.state.compute.as_ref().and_then(|pso| pso.binding.as_ref())
    }

    /// The resource heap the next dispatch takes (for traces).
    #[cfg(target_os = "macos")]
    pub(super) fn compute_heap(&self) -> Option<&NativeHeap<B>> {
        self.state.heaps.0.as_deref()
    }

    /// `Reset`: forget everything recorded and set.
    pub fn reset(&mut self) {
        *self = NativeList::default();
    }

    pub fn is_empty(&self) -> bool {
        self.cmds.is_empty()
    }

    /// What was recorded so far as a list of its own, leaving this one empty with its state kept
    /// (the title goes on recording after a wait with the pipeline and root arguments it had set).
    pub fn cut(&mut self) -> NativeList<B> {
        NativeList {
            cmds: std::mem::take(&mut self.cmds),
            notes: std::mem::take(&mut self.notes),
            ..NativeList::default()
        }
    }

    /// A copy of the recorded commands (a title may reset and re-record a list it submitted).
    pub fn snapshot(&self) -> NativeList<B> {
        NativeList {
            cmds: self.cmds.clone(),
            notes: self.notes.clone(),
            ..NativeList::default()
        }
    }

    /// A write of `value`'s low `bytes` (little endian) at title address `at`, in order with the
    /// rest of the list on the GPU (bottom-of-pipe value writes): byte fills.
    pub fn write_value(&mut self, at: u64, value: u64, bytes: usize) {
        for (i, b) in value.to_le_bytes().iter().take(bytes).enumerate() {
            self.fill(at + i as u64, 1, *b);
        }
    }

    /// `SetDescriptorHeaps`.
    pub fn set_heaps(
        &mut self,
        resource: Option<&Rc<NativeHeap<B>>>,
        sampler: Option<&Rc<NativeHeap<B>>>,
    ) {
        self.state.heaps = (resource.cloned(), sampler.cloned());
    }

    pub fn set_compute_pipeline(&mut self, pso: &Rc<ComputePso<B>>) {
        self.state.compute = Some(pso.clone());
    }

    pub fn set_graphics_pipeline(&mut self, pso: &Rc<B::RenderPipeline>, topology: Topology) {
        self.state.graphics = Some((pso.clone(), topology));
        self.state.graphics_binding = None;
    }

    /// The argument layout of the graphics pipeline set last (a translated title shader's).
    pub fn set_graphics_binding(&mut self, binding: Option<Rc<Binding>>) {
        self.state.graphics_binding = binding;
    }

    /// `SetComputeRoot32BitConstants` (the whole parameter).
    /// The compute root arguments bound so far (for a dropped dispatch's replay).
    pub fn compute_root(&self) -> &[Option<Root<B>>] {
        &self.state.compute_root
    }

    pub fn set_compute_root_constants(&mut self, slot: usize, words: &[u32]) {
        set(
            &mut self.state.compute_root,
            slot,
            Root::Constants(words.to_vec()),
        );
    }

    /// `SetComputeRoot32BitConstant(s)` / `SetGraphicsRoot32BitConstant(s)` at `offset` words into
    /// the parameter: the words before it keep what was set (zero if nothing was).
    pub fn set_root_constants_at(&mut self, compute: bool, slot: usize, offset: usize, words: &[u32]) {
        let root = if compute {
            &mut self.state.compute_root
        } else {
            &mut self.state.graphics_root
        };
        let mut all = match root.get(slot) {
            Some(Some(Root::Constants(c))) => c.clone(),
            _ => Vec::new(),
        };
        if all.len() < offset + words.len() {
            all.resize(offset + words.len(), 0);
        }
        all[offset..offset + words.len()].copy_from_slice(words);
        set(root, slot, Root::Constants(all));
    }

    /// `SetComputeRootShaderResourceView` / `UnorderedAccessView` / `ConstantBufferView`.
    pub fn set_compute_root_view(&mut self, slot: usize, address: u64) {
        set(&mut self.state.compute_root, slot, Root::View(address));
    }

    /// `SetComputeRootDescriptorTable`.
    pub fn set_compute_root_table(&mut self, slot: usize, heap: &Rc<NativeHeap<B>>, index: usize) {
        set(
            &mut self.state.compute_root,
            slot,
            Root::Table(heap.clone(), index),
        );
    }

    pub fn set_graphics_root_constants(&mut self, slot: usize, words: &[u32]) {
        set(
            &mut self.state.graphics_root,
            slot,
            Root::Constants(words.to_vec()),
        );
    }

    pub fn set_graphics_root_view(&mut self, slot: usize, address: u64) {
        set(&mut self.state.graphics_root, slot, Root::View(address));
    }

    pub fn set_graphics_root_table(&mut self, slot: usize, heap: &Rc<NativeHeap<B>>, index: usize) {
        set(
            &mut self.state.graphics_root,
            slot,
            Root::Table(heap.clone(), index),
        );
    }

    /// `Dispatch`. Needs the compute pipeline set.
    pub fn dispatch(&mut self, x: u32, y: u32, z: u32) -> Result<(), String> {
        self.dispatch_from([x as usize, y as usize, z as usize], [u32::MAX; 3], None, None)
    }

    /// `DispatchX` with thread counts, of a pipeline translated for them
    /// (`victory_shader::emit::Options::thread_counts`): whole groups, rounded up, whose threads
    /// past the counts start with EXEC off.
    pub fn dispatch_threads(&mut self, threads: [u32; 3]) -> Result<(), String> {
        let per = self.state.compute.as_ref().ok_or("dispatch without a compute pipeline")?.threads;
        let groups = groups(threads, per);
        self.dispatch_from(groups, threads, None, None)
    }

    /// One dispatch of `ExecuteIndirect`: its group counts are the three words at title address
    /// `record`, read on the GPU.
    pub fn dispatch_indirect(&mut self, record: u64) -> Result<(), String> {
        self.dispatch_from([0; 3], [u32::MAX; 3], Some(record), None)
    }

    /// Record `index` of an `ExecuteIndirect` of dispatches with a count buffer at title address
    /// `count`: it runs only if `index` is below the count, read on the GPU when it runs.
    pub fn dispatch_indirect_counted(
        &mut self,
        record: u64,
        count: u64,
        index: u32,
    ) -> Result<(), String> {
        self.dispatch_from([0; 3], [u32::MAX; 3], Some(record), Some((count, index)))
    }

    fn dispatch_from(
        &mut self,
        groups: [usize; 3],
        threads: [u32; 3],
        indirect: Option<u64>,
        count: Option<(u64, u32)>,
    ) -> Result<(), String> {
        let pso = self
            .state
            .compute
            .clone()
            .ok_or("dispatch without a compute pipeline")?;
        if indirect.is_none() && groups.contains(&0) {
            return Ok(());
        }
        // A direct dispatch's groups are the title's; a record read on the GPU is caught by the
        // backend's gate. Either way, one past the cap is clamped before it can hang the GPU.
        let groups = if indirect.is_none() {
            let ran = clamp_dispatch_groups(groups);
            if ran != groups {
                note_clamped(
                    "dispatch",
                    groups.map(|n| n as u64),
                    ran.map(|n| n as u64),
                );
            }
            ran
        } else {
            groups
        };
        self.cmds.push(Cmd::Dispatch {
            pso,
            root: self.state.compute_root.clone(),
            heaps: self.state.heaps.clone(),
            groups,
            threads,
            indirect,
            count,
        });
        Ok(())
    }

    /// The ambient stand-in's pass after a dispatch (`crate::ambient`): replace `light`'s image
    /// with one constant shade. The caller has found the image in the resolve's descriptor table.
    pub fn ambient(&mut self, light: &Rc<B::Texture>, constants: [u32; 6]) {
        self.cmds.push(Cmd::Ambient {
            light: light.clone(),
            constants,
        });
    }

    /// `CopyBufferRegion` between title addresses. Runs on the GPU, in order with the rest.
    pub fn copy_buffer_region(&mut self, dst: u64, src: u64, len: usize) {
        if len > 0 {
            self.cmds.push(Cmd::Copy { dst, src, len });
        }
    }

    /// A byte fill of title memory (the console's `FillMemoryX`).
    pub fn fill(&mut self, dst: u64, len: usize, value: u8) {
        if len > 0 {
            self.cmds.push(Cmd::Fill { dst, len, value });
        }
    }

    /// Texture-to-texture region copy, ordered on the GPU with the rest of the list.
    #[allow(clippy::too_many_arguments)]
    pub fn copy_texture_region(
        &mut self,
        src: &Rc<B::Texture>,
        src_mip: usize,
        src_slice: usize,
        src_origin: [usize; 3],
        size: [usize; 3],
        dst: &Rc<B::Texture>,
        dst_mip: usize,
        dst_slice: usize,
        dst_origin: [usize; 3],
    ) {
        if size.contains(&0) {
            return;
        }
        self.cmds.push(Cmd::CopyTexture {
            src: src.clone(),
            src_mip,
            src_slice,
            src_origin,
            size,
            dst: dst.clone(),
            dst_mip,
            dst_slice,
            dst_origin,
        });
    }

    /// Linear buffer footprint to texture region copy, ordered on the GPU.
    #[allow(clippy::too_many_arguments)]
    pub fn copy_buffer_to_texture(
        &mut self,
        src: u64,
        len: usize,
        row_pitch: usize,
        slice_pitch: usize,
        size: [usize; 3],
        dst: &Rc<B::Texture>,
        dst_mip: usize,
        dst_slice: usize,
        dst_origin: [usize; 3],
    ) {
        if len == 0 || size.contains(&0) {
            return;
        }
        self.cmds.push(Cmd::CopyBufferToTexture {
            src,
            len,
            row_pitch,
            slice_pitch,
            size,
            dst: dst.clone(),
            dst_mip,
            dst_slice,
            dst_origin,
        });
    }

    /// Texture region to linear buffer footprint copy, ordered on the GPU.
    #[allow(clippy::too_many_arguments)]
    pub fn copy_texture_to_buffer(
        &mut self,
        src: &Rc<B::Texture>,
        src_mip: usize,
        src_slice: usize,
        src_origin: [usize; 3],
        size: [usize; 3],
        dst: u64,
        len: usize,
        row_pitch: usize,
        slice_pitch: usize,
    ) {
        if len == 0 || size.contains(&0) {
            return;
        }
        self.cmds.push(Cmd::CopyTextureToBuffer {
            src: src.clone(),
            src_mip,
            src_slice,
            src_origin,
            size,
            dst,
            len,
            row_pitch,
            slice_pitch,
        });
    }

    /// `OMSetRenderTargets`.
    pub fn set_render_targets(&mut self, color: &[Rc<B::Texture>], depth: Option<&Rc<B::Texture>>) {
        self.state.targets = Targets {
            color: color.to_vec(),
            depth: depth.cloned(),
        };
    }

    #[cfg(all(test, target_os = "macos"))]
    pub(super) fn color_targets(&self) -> &[Rc<B::Texture>] {
        &self.state.targets.color
    }

    #[cfg(all(test, target_os = "macos"))]
    pub(super) fn depth_target(&self) -> Option<&Rc<B::Texture>> {
        self.state.targets.depth.as_ref()
    }

    /// `ClearRenderTargetView`. shortcut: each clear is a render pass of its own (load action
    /// clear); folding it into the following draws' pass saves one pass per clear.
    pub fn clear_render_target(&mut self, target: &Rc<B::Texture>, color: [f32; 4]) {
        self.cmds.push(Cmd::Clear {
            color: Some((target.clone(), color)),
            depth: None,
            rects: None,
        });
    }

    pub fn clear_render_target_rects(
        &mut self,
        target: &Rc<B::Texture>,
        color: [f32; 4],
        rects: &[ClearRect],
    ) {
        self.cmds.push(Cmd::Clear {
            color: Some((target.clone(), color)),
            depth: None,
            rects: Some(Rc::from(rects)),
        });
    }

    pub fn clear_depth(&mut self, target: &Rc<B::Texture>, depth: f32) {
        self.clear_depth_stencil(target, Some(depth), None);
    }

    /// Clear only the requested planes; absent values preserve their contents.
    pub fn clear_depth_stencil(
        &mut self,
        target: &Rc<B::Texture>,
        depth: Option<f32>,
        stencil: Option<u8>,
    ) {
        if depth.is_some() || stencil.is_some() {
            self.cmds.push(Cmd::Clear {
                color: None,
                depth: Some((target.clone(), depth, stencil)),
                rects: None,
            });
        }
    }

    /// `RSSetViewports` (the first viewport; the host draws into one).
    pub fn set_viewport(&mut self, viewport: Option<Viewport>) {
        self.state.draw.viewport = viewport;
    }

    /// `RSSetScissorRects` (the first rectangle): left, top, right, bottom.
    pub fn set_scissor(&mut self, rect: Option<[i32; 4]>) {
        self.state.draw.scissor = rect;
    }

    /// `OMSetStencilRef`.
    pub fn set_stencil_ref(&mut self, reference: u32) {
        self.state.draw.stencil_ref = reference;
    }

    /// `OMSetBlendFactor`.
    pub fn set_blend_factor(&mut self, factor: [f32; 4]) {
        self.state.draw.blend_factor = factor;
    }

    /// The descriptor heaps the list has bound (`SetDescriptorHeaps`): resource, sampler.
    pub fn bound_heaps(&self) -> (Option<Rc<NativeHeap<B>>>, Option<Rc<NativeHeap<B>>>) {
        (self.state.heaps.0.clone(), self.state.heaps.1.clone())
    }

    /// `IASetVertexBuffers` for one slot: the title address of its data and the view's size (the
    /// stride is the pipeline's).
    pub fn set_vertex_buffer(&mut self, slot: usize, address: u64) {
        self.set_vertex_buffer_view(slot, address, u32::MAX);
    }

    /// [`Self::set_vertex_buffer`] with the view's size in bytes, which resolves the whole range
    /// (a title buffer's pages are often mapped elsewhere in its pool). A null address or an empty
    /// view unbinds the slot, as D3D12's `IASetVertexBuffers` does.
    pub fn set_vertex_buffer_view(&mut self, slot: usize, address: u64, size: u32) {
        if address == 0 || size == 0 {
            self.state.vertex.remove(&slot);
        } else {
            self.state.vertex.insert(slot, (address, size));
        }
    }

    /// The address bound as vertex buffer `slot`, if any (for the target trace).
    pub fn vertex_buffer_address(&self, slot: usize) -> Option<u64> {
        self.state.vertex.get(&slot).map(|&(a, _)| a)
    }

    /// Each bound vertex buffer slot's title address and view size, for a trace of a draw's data.
    pub fn vertex_views(&self) -> Vec<(usize, u64, u32)> {
        self.state.vertex.iter().map(|(&slot, &(a, size))| (slot, a, size)).collect()
    }

    /// The bound index buffer's title address, view size and whether the host reads its indices as
    /// 32 bits, for a trace of a draw's data.
    pub fn index_view(&self) -> Option<(u64, u32, bool)> {
        self.state.index
    }

    pub fn set_index_buffer(&mut self, address: u64, wide: bool) {
        self.set_index_buffer_view(address, u32::MAX, wide);
    }

    /// [`Self::set_index_buffer`] with the view's size in bytes. A null address or an empty view
    /// clears the binding (D3D12's `IASetIndexBuffer`).
    pub fn set_index_buffer_view(&mut self, address: u64, size: u32, wide: bool) {
        if address == 0 || size == 0 {
            self.state.index = None;
        } else {
            self.state.index = Some((address, size, wide));
        }
    }

    pub fn clear_index_buffer(&mut self) {
        self.state.index = None;
    }

    fn draw_call(&mut self, call: DrawCall) -> Result<(), String> {
        let empty = match call {
            DrawCall::Arrays { vertex_count, instance_count, .. } => {
                vertex_count == 0 || instance_count == 0
            }
            DrawCall::Indexed { index_count, instance_count, .. } => {
                index_count == 0 || instance_count == 0
            }
            DrawCall::Mesh { groups } => groups.contains(&0),
            DrawCall::Rects => false,
        };
        if empty {
            self.state
                .graphics
                .as_ref()
                .ok_or("draw without a graphics pipeline")?;
            return Ok(());
        }
        self.draw_from(call, None, None)
    }

    /// One draw of `ExecuteIndirect`: its counts are the record at title address `record`
    /// (`D3D12_DRAW_INDEXED_ARGUMENTS` when `indexed`, else `D3D12_DRAW_ARGUMENTS`), read on the GPU.
    pub fn draw_indirect(&mut self, record: u64, indexed: bool) -> Result<(), String> {
        self.draw_indirect_from(record, indexed, None)
    }

    /// Record `index` of an `ExecuteIndirect` of draws with a count buffer at title address
    /// `count`: it draws only if `index` is below the count, read on the GPU when it runs.
    pub fn draw_indirect_counted(
        &mut self,
        record: u64,
        indexed: bool,
        count: u64,
        index: u32,
    ) -> Result<(), String> {
        self.draw_indirect_from(record, indexed, Some((count, index)))
    }

    /// One rectangle-list draw of `ExecuteIndirect` (`DrawCall::Rects`): the record at title
    /// address `record`, with `count` as [`Self::draw_indirect_counted`]'s.
    pub fn draw_rects_indirect(&mut self, record: u64, count: Option<(u64, u32)>) -> Result<(), String> {
        self.draw_from(DrawCall::Rects, Some(record), count)
    }

    fn draw_indirect_from(
        &mut self,
        record: u64,
        indexed: bool,
        count: Option<(u64, u32)>,
    ) -> Result<(), String> {
        let call = if indexed {
            DrawCall::Indexed {
                index_count: 0,
                instance_count: 0,
                first_index: 0,
                base_vertex: 0,
                first_instance: 0,
                wide: self
                    .state
                    .index
                    .ok_or("indexed draw without an index buffer")?
                    .2,
            }
        } else {
            DrawCall::Arrays {
                vertex_count: 0,
                instance_count: 0,
                first_vertex: 0,
                first_instance: 0,
            }
        };
        self.draw_from(call, Some(record), count)
    }

    fn draw_from(
        &mut self,
        call: DrawCall,
        indirect: Option<u64>,
        count: Option<(u64, u32)>,
    ) -> Result<(), String> {
        let (pso, topology) = self
            .state
            .graphics
            .clone()
            .ok_or("draw without a graphics pipeline")?;
        let call = clamp_draw_call(call);
        self.cmds.push(Cmd::Draw {
            pso,
            binding: self.state.graphics_binding.clone(),
            topology,
            root: self.state.graphics_root.clone(),
            heaps: self.state.heaps.clone(),
            targets: self.state.targets.clone(),
            vertex: self.state.vertex.iter().map(|(&slot, &(addr, size))| (slot, addr, size)).collect(),
            index: self.state.index,
            state: self.state.draw,
            call,
            indirect,
            count,
        });
        Ok(())
    }

    pub fn draw_instanced(
        &mut self,
        vertices: u32,
        instances: u32,
        first_vertex: u32,
        first_instance: u32,
    ) -> Result<(), String> {
        self.draw_call(DrawCall::Arrays {
            vertex_count: vertices,
            instance_count: instances,
            first_vertex,
            first_instance,
        })
    }

    /// `DispatchMesh` of a mesh pipeline.
    pub fn dispatch_mesh(&mut self, x: u32, y: u32, z: u32) -> Result<(), String> {
        self.draw_call(DrawCall::Mesh { groups: [x, y, z] })
    }

    /// One `DispatchMesh` of `ExecuteIndirect`: its group counts are the record at title address
    /// `record`, read on the GPU; with `count`, only if the record's index is below the count.
    pub fn dispatch_mesh_indirect(&mut self, record: u64, count: Option<(u64, u32)>) -> Result<(), String> {
        self.draw_from(DrawCall::Mesh { groups: [0; 3] }, Some(record), count)
    }

    pub fn draw_indexed_instanced(
        &mut self,
        indices: u32,
        instances: u32,
        first_index: u32,
        base_vertex: i32,
        first_instance: u32,
    ) -> Result<(), String> {
        let wide = self
            .state
            .index
            .ok_or("indexed draw without an index buffer")?
            .2;
        self.draw_call(DrawCall::Indexed {
            index_count: indices,
            instance_count: instances,
            first_index,
            base_vertex,
            first_instance,
            wide,
        })
    }
}

/// The groups that hold `threads` threads of a program of `per` threads a group: whole groups,
/// rounded up (a dispatch counted in threads: `DispatchX` with flag 0x20, whose lanes past the
/// counts then start with EXEC off, [`super::builder`]).
fn groups(threads: [u32; 3], per: [usize; 3]) -> [usize; 3] {
    std::array::from_fn(|d| (threads[d] as usize).div_ceil(per[d].max(1)))
}

/// Logs a count the host cut before it reached the GPU, the first few of each kind: a count past
/// the caps is garbage or a record a culling pass never finished, and the line says what it asked
/// for beside what runs -- nothing at all when a count is past its cap, or a clamped product when
/// only the product was ("runs nothing" only where that is what happens).
fn note_clamped(what: &'static str, asked: [u64; 3], ran: [u64; 3]) {
    static SEEN: std::sync::Mutex<Vec<&'static str>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.iter().filter(|s| **s == what).count() < 4 {
        seen.push(what);
        let nothing = (asked[0] != 0 && ran[0] == 0) || (asked[1] != 0 && ran[1] == 0);
        tracing::warn!(
            what,
            asked = ?asked,
            ran = ?ran,
            "{}",
            if nothing {
                "native host runs nothing for a draw or dispatch past its cap"
            } else {
                "native host clamps a draw or dispatch past its cap"
            }
        );
    }
}

/// `call` with any count past a cap of
/// [`victory_backend::backend::MAX_DRAW_COUNTS`] (or
/// [`victory_backend::backend::MAX_DRAW_INSTANCES`], or a mesh dispatch's groups past
/// [`victory_backend::backend::MAX_DISPATCH_GROUPS`]) cut before it reaches the GPU. The caller's
/// counts are what the title asked for; a garbage record asks for billions, which would hang the
/// GPU, so a count past its cap runs nothing and only a product past a cap runs clamped.
fn clamp_draw_call(call: DrawCall) -> DrawCall {
    match call {
        DrawCall::Arrays {
            vertex_count,
            instance_count,
            first_vertex,
            first_instance,
        } => {
            let (ran_vertices, ran_instances) = clamp_draw_counts(vertex_count, instance_count);
            if (ran_vertices, ran_instances) != (vertex_count, instance_count) {
                note_clamped(
                    "draw",
                    [u64::from(vertex_count), u64::from(instance_count), 0],
                    [u64::from(ran_vertices), u64::from(ran_instances), 0],
                );
            }
            DrawCall::Arrays {
                vertex_count: ran_vertices,
                instance_count: ran_instances,
                first_vertex,
                first_instance,
            }
        }
        DrawCall::Indexed {
            index_count,
            instance_count,
            first_index,
            base_vertex,
            first_instance,
            wide,
        } => {
            let (ran_indices, ran_instances) = clamp_draw_counts(index_count, instance_count);
            if (ran_indices, ran_instances) != (index_count, instance_count) {
                note_clamped(
                    "indexed draw",
                    [u64::from(index_count), u64::from(instance_count), 0],
                    [u64::from(ran_indices), u64::from(ran_instances), 0],
                );
            }
            DrawCall::Indexed {
                index_count: ran_indices,
                instance_count: ran_instances,
                first_index,
                base_vertex,
                first_instance,
                wide,
            }
        }
        DrawCall::Mesh { groups } => {
            let asked = groups.map(|n| n as usize);
            let ran = clamp_dispatch_groups(asked).map(|n| n as u32);
            if ran != groups {
                note_clamped(
                    "mesh dispatch",
                    groups.map(u64::from),
                    ran.map(u64::from),
                );
            }
            DrawCall::Mesh { groups: ran }
        }
        DrawCall::Rects => DrawCall::Rects,
    }
}

#[cfg(test)]
mod tests {
    use super::{Slots, clamp_draw_call, groups};

    /// A heap's records are kept in a slot vector, not a map: a slot holds a record or nothing,
    /// the count is the number that hold one, and the bytes are the vector's own — a 12-byte
    /// record in 13 bytes an entry, where std's hash table charged about 40.
    #[test]
    fn a_slots_record_per_heap_slot_costs_what_it_holds() {
        let mut records: Slots<[u8; 12]> = Slots::default();
        assert!(records.is_empty() && records.len() == 0);
        records.insert(3, [1; 12]);
        assert!(records.contains(3) && !records.contains(2) && !records.contains(9));
        assert_eq!(records.get(3), Some([1; 12]));
        assert_eq!((records.len(), records.iter().count(), records.values().count()), (1, 1, 1));
        // Inserting over a slot that holds one counts once.
        records.insert(3, [2; 12]);
        assert_eq!((records.len(), records.get(3)), (1, Some([2; 12])));
        // A second entry grows the vector to it, and removing empties it without shrinking.
        records.insert(40, [3; 12]);
        assert_eq!(records.len(), 2);
        assert_eq!(records.iter().map(|(i, ..)| i).collect::<Vec<_>>(), [3, 40]);
        records.remove(3);
        assert!(!records.contains(3) && records.len() == 1);
        records.remove(3);
        assert_eq!(records.len(), 1, "removing an empty slot changes nothing");
        records.remove(1000);
        assert_eq!(records.len(), 1, "nor does removing past the vector");
        // The vector holds `Option<[u8; 12]>` slots: 13 bytes for each index up to the last one.
        assert_eq!(std::mem::size_of::<Option<[u8; 12]>>(), 13);
        assert!(records.bytes() >= 41 * 13);
        assert!(records.bytes() < 41 * 40, "a third of what a map of the same entries costs");
    }
    use victory_backend::backend::{MAX_DRAW_COUNTS, MAX_DRAW_INSTANCES};
    use victory_backend::resources::DrawCall;

    /// Dispatches counted in threads run in whole groups, rounded up, in each dimension.
    #[test]
    fn a_dispatch_counted_in_threads_is_grouped_up() {
        assert_eq!(groups([64, 1, 1], [64, 1, 1]), [1, 1, 1]);
        assert_eq!(groups([70, 1, 1], [64, 1, 1]), [2, 1, 1]);
        assert_eq!(groups([1, 1, 1], [64, 1, 1]), [1, 1, 1], "one thread still runs a group");
        assert_eq!(groups([0, 5, 9], [8, 4, 2]), [0, 2, 5]);
    }

    /// A draw recorded with a count read from garbage reaches the GPU running nothing, as an
    /// indirect one is by the backend's gate: the record a run of this branch found 167 s in held
    /// the bits of two floats and ran 4,194,304 vertices of a clamped count, and the GPU faulted a
    /// second later.
    #[test]
    fn a_draw_past_a_cap_is_recorded_running_nothing() {
        let record = [3_220_697_921, 1_057_576_440];
        let DrawCall::Arrays { vertex_count, instance_count, first_vertex, first_instance } =
            clamp_draw_call(DrawCall::Arrays {
                vertex_count: record[0],
                instance_count: record[1],
                first_vertex: 7,
                first_instance: 9,
            })
        else {
            panic!("an array draw stays one")
        };
        assert_eq!((vertex_count, instance_count), (0, 0), "garbage runs nothing");
        // The offsets are the title's; only the counts are cut.
        assert_eq!((first_vertex, first_instance), (7, 9));
        let DrawCall::Indexed { index_count, instance_count, first_index, base_vertex, first_instance, wide } =
            clamp_draw_call(DrawCall::Indexed {
                index_count: record[0],
                instance_count: record[1],
                first_index: 3,
                base_vertex: -2,
                first_instance: 4,
                wide: true,
            })
        else {
            panic!("an indexed draw stays one")
        };
        assert_eq!((index_count, instance_count), (0, 0));
        assert_eq!((first_index, base_vertex, first_instance, wide), (3, -2, 4, true));
        // One count past its own cap is enough, either of them.
        for (vertices, instances) in [(MAX_DRAW_COUNTS as u32 + 1, 1), (36, MAX_DRAW_INSTANCES as u32 + 1)] {
            let DrawCall::Arrays { vertex_count, instance_count, .. } =
                clamp_draw_call(DrawCall::Arrays {
                    vertex_count: vertices,
                    instance_count: instances,
                    first_vertex: 0,
                    first_instance: 0,
                })
            else {
                panic!("an array draw stays one")
            };
            assert_eq!((vertex_count, instance_count), (0, 0), "{vertices} x {instances}");
        }
    }

    /// A draw within both caps reaches the GPU unchanged.
    #[test]
    fn a_draw_within_the_caps_is_recorded_as_it_asks() {
        let DrawCall::Arrays { vertex_count, instance_count, first_vertex, first_instance } =
            clamp_draw_call(DrawCall::Arrays {
                vertex_count: 36,
                instance_count: 1_024,
                first_vertex: 12,
                first_instance: 3,
            })
        else {
            panic!("an array draw stays one")
        };
        assert_eq!((vertex_count, instance_count), (36, 1_024));
        assert_eq!((first_vertex, first_instance), (12, 3));
    }

    /// A draw within both caps whose product is past the cap is still drawn, clamped.
    #[test]
    fn a_draw_whose_product_is_past_the_cap_is_recorded_clamped() {
        let DrawCall::Indexed { index_count, instance_count, .. } = clamp_draw_call(DrawCall::Indexed {
            index_count: 1_000,
            instance_count: 8_000,
            first_index: 3,
            base_vertex: -2,
            first_instance: 4,
            wide: true,
        }) else {
            panic!("an indexed draw stays one")
        };
        assert_eq!(index_count, 1_000);
        assert_eq!(instance_count as u64, MAX_DRAW_COUNTS / 1_000);
    }
}
