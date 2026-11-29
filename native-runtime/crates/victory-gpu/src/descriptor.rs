//! Descriptor heaps: zeroed memory, with handles that are plain addresses
//! (CPU and GPU alike, as on the console).
//!
//! Descriptor sizes: views 32 bytes and samplers 16, the size of RDNA 2's
//! image and sampler descriptors, so a title that copies descriptors itself
//! moves whole ones. Render target and depth views are ours alone; 128 bytes
//! leaves room for whatever stride a title assumes.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use crate::object::{self, DESCRIPTOR_HEAP, E_INVALIDARG, HRESULT, Iid, Object, Table, This, guid};
use crate::resource::{Memory, PAGEABLE_IIDS};

#[cfg(windows)]
pub(crate) mod host;
// Also built for tests, which run where `host` cannot.
#[cfg(any(windows, test))]
mod paged;

const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x8efb471d,
        0x616c,
        0x4f49,
        [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapDesc {
    kind: u32,
    count: u32,
    flags: u32,
    nodes: u32,
}

/// Newer titles (Grand Theft Auto VI) pass the description followed by
/// memory of their own for the descriptors: an address and its size in
/// bytes, or a null address to have the heap allocate (inferred from the
/// title's call sites; older titles pass the plain description).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Placement {
    address: u64,
    size: u64,
}

#[repr(C)]
pub(crate) struct Heap {
    object: Object,
    desc: HeapDesc,
    /// The first descriptor: in `memory`, or in the title's own memory.
    pub(crate) start: u64,
    memory: Option<Memory>,
    /// Shader-visible view and sampler heaps get a host heap with the same
    /// descriptor order when a draw first uses them (decision 0007, step
    /// 3); slots written before wait in `pending`.
    #[cfg(windows)]
    host: std::sync::OnceLock<Option<host::HostHeap>>,
    #[cfg(windows)]
    pending: std::sync::Mutex<Vec<u32>>,
    /// A shader-visible heap in the title's memory, tracked: the title also
    /// copies descriptors into it itself, as bytes (`sync_heaps`).
    #[cfg(windows)]
    written: Option<crate::watch::Tracked>,
}

pub(crate) fn heap<'a>(this: This) -> &'a Heap {
    // SAFETY: called from descriptor heap methods only.
    unsafe { &*this.cast::<Heap>() }
}

impl Heap {
    /// Whether this is a sampler heap.
    pub(crate) fn samplers(&self) -> bool {
        self.desc.kind == SAMPLERS
    }

    /// The host heap, made on first use from what the title wrote so far.
    /// Made late because a host view heap the size of Grand Theft Auto VI's
    /// costs over 100 MB of commit, which its boot needs for its page pool.
    #[cfg(windows)]
    pub(crate) fn host(&self) -> Option<&host::HostHeap> {
        if let Some(h) = self.host.get() {
            return h.as_ref();
        }
        if self.desc.flags & SHADER_VISIBLE == 0 || !matches!(self.desc.kind, VIEWS_KIND | SAMPLERS)
        {
            return None;
        }
        // Submissions held off while a view heap is made and filled
        // (`Host::quiet`), from before `pending` is taken: `mirror` waits
        // for that with `SHADER_HEAPS` read-held.
        let _quiet = (self.desc.kind == VIEWS_KIND)
            .then(|| crate::host::host()?.quiet())
            .flatten();
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        // A recorder can take the fast path as soon as the OnceLock is
        // initialized. Publish only after replaying the queued writes.
        self.host
            .get_or_init(|| {
                let step = u64::from(increment(self.desc.kind)?);
                let h = host::HostHeap::new(self.samplers(), self.desc.count)?;
                for i in pending.drain(..) {
                    h.mirror(i, self.start + u64::from(i) * step, false);
                }
                Some(h)
            })
            .as_ref()
    }

    /// The descriptor index of `handle` in this heap, if it lies in it.
    pub(crate) fn index(&self, handle: u64) -> Option<u32> {
        let step = u64::from(increment(self.desc.kind)?);
        let at = handle.checked_sub(self.start)?;
        let index = at / step;
        (index < u64::from(self.desc.count)).then_some(index as u32)
    }
}

const VIEWS_KIND: u32 = 0;
const SAMPLERS: u32 = 1;
const SHADER_VISIBLE: u32 = 1;

/// Shader-visible heaps by address range, for mirroring descriptor writes:
/// start, end, heap. Read-locked by everything but making and dropping a
/// heap: title threads writing views (`mirror`) no longer wait for a
/// submission's heap sync or the views it makes (45-140 ms a frame in the
/// world); the host heaps serialize their slots themselves.
#[cfg(windows)]
static SHADER_HEAPS: std::sync::RwLock<Vec<(u64, u64, usize)>> = std::sync::RwLock::new(Vec::new());

/// Makes the host descriptor for what the title wrote at `handle`, if it
/// is in a shader-visible heap. Keeps `SHADER_HEAPS` locked for the duration
/// so `Heap::drop` cannot free the heap concurrently.
#[cfg(windows)]
fn mirror(handle: u64) {
    #[cfg(feature = "diagnostics")]
    let waited = crate::watch::Timed(std::time::Instant::now(), crate::copystat::C::MirrorWaitUs);
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    #[cfg(feature = "diagnostics")]
    drop(waited);
    let Some(&(_, _, at)) = heaps
        .iter()
        .find(|&&(start, end, _)| (start..end).contains(&handle))
    else {
        return;
    };
    // SAFETY: registered heaps stay alive until `Heap::drop`, which takes
    // the `SHADER_HEAPS` lock we hold here.
    let heap = unsafe { &*(at as *const Heap) };
    let Some(index) = heap.index(handle) else {
        return;
    };
    let mut pending = heap.pending.lock().unwrap_or_else(|e| e.into_inner());
    match heap.host.get() {
        None => pending.push(index),
        Some(host) => {
            drop(pending);
            if let Some(host) = host {
                host.mirror(index, handle, false);
            }
        }
    }
}

/// Mirrors what the title wrote into its shader-visible heaps without a
/// call: Grand Theft Auto VI copies descriptors (our records) into its heap
/// as bytes, so only a change of its memory shows them. Each slot of a page
/// written since the last sync is made again if its record changed (in the
/// world 1,300-14,400 slots a frame, against a few hundred views made by
/// calls). Called before each submission: shaders take descriptors from the
/// heap at indices in their data, where a slot never mirrored reads nothing.
#[cfg(windows)]
pub(crate) fn sync_heaps() {
    // Held throughout: a heap is not dropped while its slots are made.
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    for &(start, _, at) in heaps.iter() {
        // SAFETY: registered heaps are live (removed when dropped).
        let heap = unsafe { &*(at as *const Heap) };
        let (Some(Some(host)), Some(written), Some(step)) =
            (heap.host.get(), &heap.written, increment(heap.desc.kind))
        else {
            continue;
        };
        let step = u64::from(step);
        for (from, to) in written.take(start as usize, usize::MAX) {
            // By page: one with nothing mapped (the title unmaps heap pages
            // too) holds no records.
            let page_size = crate::watch::PAGE;
            for page in (from & !(page_size - 1)..to).step_by(page_size) {
                let (page, end) = (page.max(from), (page + page_size).min(to));
                if !crate::host::read_into(page as *const u8, &mut [0u8; 4]) {
                    continue;
                }
                let (first, last) = ((page as u64 - start) / step, (end as u64 - start).div_ceil(step));
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(
                    crate::copystat::C::SyncSlots,
                    last.min(u64::from(heap.desc.count)).saturating_sub(first),
                );
                host.sync_slots(first as u32, last.min(u64::from(heap.desc.count)) as u32, start, step);
            }
        }
    }
}

/// Makes the views of slots `slots` that were left null (textures the title
/// placed itself, textures given up) in every shader-visible view heap, now
/// that shaders read them (`crate::shadow::take_reads`), and stamps what
/// they view as used (`crate::resource::evict`).
#[cfg(windows)]
pub(crate) fn make_read(slots: &[u32]) {
    // The placed textures those slots view are made first, without the
    // heaps' lock, which every title thread writing a view waits on (making
    // a texture takes up to milliseconds; title threads waited 1-6 s a frame,
    // runs evict2, noevict1). They are never released, so they outlive it;
    // the lock is held only to look the slots up and to make the views.
    let placed: Vec<View> = {
        let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
        heaps
            .iter()
            // SAFETY: registered heaps are live (removed when dropped).
            .map(|&(_, _, at)| unsafe { &*(at as *const Heap) })
            .filter(|heap| heap.desc.kind == VIEWS_KIND)
            .filter_map(|heap| heap.host.get()?.as_ref().map(|host| (heap, host)))
            .flat_map(|(heap, host)| slots.iter().filter(|&&i| i < heap.desc.count).filter_map(|&i| host.unmade_placed(i)))
            .collect()
    };
    #[cfg(test)]
    tests::while_making(slots);
    // Several at a time (each a committed texture; hundreds in a new shot,
    // 7 % of the submitting thread when made one by one, run evict5).
    crate::texture::in_parallel(placed.len(), |i| {
        let _ = host::placed_texture(&placed[i]);
    });
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    for &(start, _, at) in heaps.iter() {
        // SAFETY: registered heaps are live (removed when dropped).
        let heap = unsafe { &*(at as *const Heap) };
        let (Some(Some(host)), Some(step)) = (heap.host.get(), increment(heap.desc.kind)) else {
            continue;
        };
        if heap.desc.kind != VIEWS_KIND {
            continue;
        }
        for &i in slots.iter().filter(|&&i| i < heap.desc.count) {
            host.mirror(i, start + u64::from(i) * u64::from(step), true);
            host.stamp_read(i);
        }
    }
}

/// The host textures (raw pointers) that slots `slots` of the
/// shader-visible view heaps view.
#[cfg(windows)]
pub(crate) fn read_textures(slots: &[u32]) -> std::collections::HashSet<usize> {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    let mut textures = std::collections::HashSet::new();
    for &(_, _, at) in heaps.iter() {
        // SAFETY: registered heaps are live (removed when dropped).
        let heap = unsafe { &*(at as *const Heap) };
        if let (Some(Some(host)), VIEWS_KIND) = (heap.host.get(), heap.desc.kind) {
            textures.extend(host.textures_at(slots));
        }
    }
    textures
}

/// Every shader-visible view heap's slots viewing one of the host textures
/// `textures` (raw pointers) are left null, made again when read
/// (`crate::resource::evict` gives those textures up).
#[cfg(windows)]
pub(crate) fn evict(textures: &std::collections::HashSet<usize>) {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    for &(_, _, at) in heaps.iter() {
        // SAFETY: registered heaps are live (removed when dropped).
        let heap = unsafe { &*(at as *const Heap) };
        if let (Some(Some(host)), VIEWS_KIND) = (heap.host.get(), heap.desc.kind) {
            host.evict(textures);
        }
    }
}

/// Gives back dynamic slots of the host heap behind the title heap at
/// `heap`, if that heap still exists.
#[cfg(windows)]
pub(crate) fn release_dynamic(heap: usize, first: u32, n: u32) {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    if heaps.iter().any(|&(_, _, h)| h == heap)
        // SAFETY: registered heaps are live (removed when dropped).
        && let Some(Some(host)) = unsafe { &*(heap as *const Heap) }.host.get()
    {
        host.release(first, n);
    }
}

/// Runs `f` on the host heap behind the title heap at `heap` while that
/// heap cannot be released; None if it is gone or has no host heap.
#[cfg(windows)]
pub(crate) fn with_host<R>(heap: usize, f: impl FnOnce(&host::HostHeap) -> R) -> Option<R> {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    if !heaps.iter().any(|&(_, _, h)| h == heap) {
        return None;
    }
    // SAFETY: registered heaps are live (removed when dropped, which waits
    // for the lock we hold).
    let host = unsafe { &*(heap as *const Heap) }.host.get()?.as_ref()?;
    Some(f(host))
}

#[cfg(windows)]
impl Drop for Heap {
    fn drop(&mut self) {
        let at = std::ptr::from_ref::<Heap>(self) as usize;
        let mut heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
        heaps.retain(|&(_, _, h)| h != at);
    }
}

/// Bytes per descriptor, by heap type (views, samplers, render targets,
/// depth).
pub(crate) fn increment(kind: u32) -> Option<u32> {
    [32, 16, 128, 128].get(kind as usize).copied()
}

/// Device method.
pub(crate) extern "system" fn increment_size(_: This, kind: u32) -> u32 {
    increment(kind).unwrap_or(0)
}

/// What our render target views hold: the resource and the view
/// description, turned into a host view when a command uses them.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct RtvRecord {
    tag: u32,
    described: u32,
    pub(crate) resource: This,
    desc: [u32; 6],
}
const RTV_TAG: u32 = u32::from_le_bytes(*b"vRTV");
const _: () = assert!(size_of::<RtvRecord>() <= 112);

impl RtvRecord {
    /// The mip and array range a depth-stencil clear covers: a null description clears the whole
    /// base mip, else the view's mip and `(first slice, count)`.
    #[cfg(target_os = "macos")]
    pub(crate) fn native_dsv_range(
        &self,
        layers: u32,
        mips: usize,
        samples: u32,
    ) -> Option<(usize, usize, usize)> {
        if samples != 1 {
            return None;
        }
        if self.described == 0 {
            return Some((0, 0, layers.max(1) as usize));
        }
        let (mip, first, count) = match self.desc {
            // D3D12_DSV_DIMENSION_TEXTURE1D / TEXTURE1DARRAY.
            [_, 1, mip, ..] => (mip, 0, 1),
            [_, 2, mip, first, count, _] => (mip, first, count),
            // TEXTURE2D / TEXTURE2DARRAY.
            [_, 3, mip, ..] => (mip, 0, 1),
            [_, 4, mip, first, count, _] => (mip, first, count),
            _ => return None,
        };
        let count = count.max(1).min(layers);
        (first.saturating_add(count) <= layers && (mip as usize) < mips)
            .then_some((mip as usize, first as usize, count as usize))
    }

    /// The format the view names (0: the resource's own).
    #[cfg(target_os = "macos")]
    pub(crate) fn format(&self) -> u32 {
        if self.described == 0 { 0 } else { self.desc[0] }
    }

    /// The description words as the title recorded them (all zero without a description), for
    /// the target trace: word 1 is the view dimension.
    #[cfg(target_os = "macos")]
    pub(crate) fn words(&self) -> ([u32; 6], bool) {
        (self.desc, self.described != 0)
    }

    /// The mip and array slice a depth attachment view selects. D3D12's depth-stencil view
    /// dimensions number the 2D forms one lower than render-target views do (`TEXTURE2D` 3,
    /// `TEXTURE2DARRAY` 4), so this is not [`Self::native_rtv_subresource`].
    #[cfg(target_os = "macos")]
    pub(crate) fn native_dsv_subresource(
        &self,
        dimension: victory_formats::texture::Dimension,
        layers: u32,
        mips: usize,
        samples: u32,
    ) -> Option<(usize, usize)> {
        use victory_formats::texture::Dimension::{Tex1d, Tex2d};

        if self.described == 0 {
            return Some((0, 0));
        }
        if samples != 1 {
            return None;
        }
        let (mip, slice) = match self.desc {
            // D3D12_DSV_DIMENSION_TEXTURE1D / TEXTURE1DARRAY.
            [_, 1, mip, ..] if dimension == Tex1d => (mip, 0),
            [_, 2, mip, slice, 1, _] if dimension == Tex1d => (mip, slice),
            // TEXTURE2D / TEXTURE2DARRAY.
            [_, 3, mip, ..] if dimension == Tex2d => (mip, 0),
            [_, 4, mip, slice, 1, _] if dimension == Tex2d => (mip, slice),
            _ => return None,
        };
        (slice < layers && (mip as usize) < mips).then_some((mip as usize, slice as usize))
    }

    /// The mip and slice a native color attachment can represent. A null description keeps
    /// the existing base attachment. Explicit views must select a single supported subresource.
    #[cfg(target_os = "macos")]
    pub(crate) fn native_rtv_subresource(
        &self,
        dimension: victory_formats::texture::Dimension,
        layers: u32,
        mips: usize,
        samples: u32,
    ) -> Option<(usize, usize)> {
        use victory_formats::texture::Dimension::{Tex1d, Tex2d, Tex3d};

        if self.described == 0 {
            return Some((0, 0));
        }
        if samples != 1 {
            return None;
        }
        let (mip, slice) = match self.desc {
            // D3D12_RTV_DIMENSION_TEXTURE1D / TEXTURE1DARRAY.
            [_, 2, mip, ..] if dimension == Tex1d => (mip, 0),
            [_, 3, mip, slice, 1, _] if dimension == Tex1d => (mip, slice),
            // TEXTURE2D / TEXTURE2DARRAY. The native attachment uses plane zero.
            [_, 4, mip, 0, ..] if dimension == Tex2d => (mip, 0),
            [_, 5, mip, slice, 1, 0] if dimension == Tex2d => (mip, slice),
            // A 3D RTV based at mip 0 and W slice 0 keeps the existing base-plane attachment.
            [_, 8, 0, 0, size, _]
                if dimension == Tex3d && (size == u32::MAX || (1..=layers).contains(&size)) =>
            {
                (0, 0)
            }
            _ => return None,
        };
        (slice < layers && (mip as usize) < mips).then_some((mip as usize, slice as usize))
    }

    /// The view description in the host's type (the same layout).
    #[cfg(windows)]
    pub(crate) fn desc(
        &self,
    ) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_RENDER_TARGET_VIEW_DESC> {
        const TEXTURE_2D: u32 = 4;
        self.host_desc(TEXTURE_2D)
    }

    /// The depth view description in the host's type (the same layout).
    #[cfg(windows)]
    pub(crate) fn depth_desc(
        &self,
    ) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_DEPTH_STENCIL_VIEW_DESC> {
        const TEXTURE_2D: u32 = 3;
        self.host_desc(TEXTURE_2D)
    }

    /// The description words as a host type, the format as the host has it.
    /// Without one, a typeless host copy gets a 2D view (`dimension`) in
    /// the title's format, which the host needs spelled out.
    #[cfg(windows)]
    fn host_desc<T>(&self, dimension: u32) -> Option<T> {
        assert!(size_of::<T>() <= size_of::<[u32; 6]>());
        let mut words = if self.described != 0 {
            self.desc
        } else {
            [
                crate::resource::view_format(self.resource)?,
                dimension,
                0,
                0,
                0,
                0,
            ]
        };
        words[0] = crate::resource::pc_format(words[0]);
        // SAFETY: both host view descriptions are 24 bytes in this layout.
        Some(unsafe { (&raw const words).cast::<T>().read_unaligned() })
    }
}

/// Device method: records the view at `handle` (descriptor memory).
pub(crate) extern "system" fn create_rtv(
    _: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    if handle == 0 {
        return;
    }
    // SAFETY: the title passes a description or null.
    let described = unsafe { desc.as_ref() };
    let record = RtvRecord {
        tag: RTV_TAG,
        described: u32::from(described.is_some()),
        resource,
        desc: described.copied().unwrap_or_default(),
    };
    // SAFETY: the handle is a descriptor slot, at least 112 bytes.
    unsafe { (handle as *mut RtvRecord).write_unaligned(record) };
}

/// Device method: a depth view, recorded as render target views are.
pub(crate) extern "system" fn create_dsv(
    this: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    create_rtv(this, resource, desc, handle);
    if handle != 0 {
        // SAFETY: just written by `create_rtv`.
        unsafe { (handle as *mut u32).write_unaligned(DSV_TAG) };
    }
}
const DSV_TAG: u32 = u32::from_le_bytes(*b"vDSV");

/// A shader view or sampler as the title described it (descriptions in the
/// host's layout, kept as words), for the host to build its own from.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum View {
    /// Constant buffer: GPU address and size.
    Constant(u64, u32),
    /// Shader resource: resource, description (none: the resource's own).
    Shader(usize, Option<[u32; 10]>),
    /// Unordered access: resource, counter resource, description.
    Unordered(usize, usize, Option<[u32; 10]>),
    Sampler([u32; 13]),
    /// The console's own sampler description: flags, filters per axis,
    /// addressing, LOD and anisotropy settings, border color, then
    /// console-only tuning words.
    ConsoleSampler([u32; 27]),
    /// A view of memory without a resource object: whether it is unordered
    /// access, the resource description, then the view's (the plain one
    /// followed by the memory address and console fields).
    Placed(bool, [u32; 14], [u32; 16]),
}

/// Every distinct view in use; a descriptor holds a tag, an index into it
/// and the entry's generation, which survive titles copying descriptors as
/// bytes. A view of a resource lives as long as the resource: when the
/// title releases it, its entries are freed for reuse under a new
/// generation, so descriptors (and host slots made from them) naming the
/// old one go stale instead of naming whatever is made at the same address
/// next.
/// shortcut: views without a resource object (constant buffers, memory
/// views, samplers) are kept for the run; they are bounded by the title's
/// memory and sampler states.
struct Views {
    /// Each entry's view and generation.
    list: Vec<(View, u32)>,
    index: std::collections::BTreeMap<View, u32>,
    /// Entries naming each resource.
    by_resource: std::collections::BTreeMap<usize, Vec<u32>>,
    free: Vec<u32>,
    /// `VICTORY_VIEW_GC`: the cleanup pass each entry was last recorded in.
    touched: Vec<u32>,
    /// The cleanup pass under way (0 before the first).
    pass: u32,
    /// For each entry, the generation it had when the cleanup last freed it (0: never): a
    /// record still holding that generation is a stale read the cleanup caused
    /// (`STALE_COLLECTED`). A dword an entry, as `touched`: entries are reused, so it is
    /// no longer than `list`.
    collected: Vec<u32>,
}

static VIEWS: std::sync::Mutex<Views> = std::sync::Mutex::new(Views {
    list: Vec::new(),
    index: std::collections::BTreeMap::new(),
    by_resource: std::collections::BTreeMap::new(),
    free: Vec::new(),
    touched: Vec::new(),
    pass: 0,
    collected: Vec::new(),
});
const VIEW_TAG: u32 = u32::from_le_bytes(*b"vVIE");

impl View {
    /// The resource objects the view names.
    fn resources(&self) -> [usize; 2] {
        match *self {
            View::Shader(r, _) => [r, 0],
            View::Unordered(r, counter, _) => [r, counter],
            _ => [0, 0],
        }
    }
}

pub(crate) fn record(handle: u64, view: View) {
    if handle == 0 {
        return;
    }
    let mut views = VIEWS.lock().unwrap_or_else(|e| e.into_inner());
    let i = match views.index.get(&view) {
        Some(&i) => i,
        None => {
            let i = match views.free.pop() {
                Some(i) => {
                    views.list[i as usize].0 = view.clone();
                    i
                }
                None => {
                    views.list.push((view.clone(), 1));
                    views.list.len() as u32 - 1
                }
            };
            for r in view.resources().into_iter().filter(|&r| r != 0) {
                views.by_resource.entry(r).or_default().push(i);
            }
            views.index.insert(view, i);
            i
        }
    };
    let pass = views.pass;
    if views.touched.len() <= i as usize {
        views.touched.resize(i as usize + 1, 0);
    }
    views.touched[i as usize] = pass;
    let generation = views.list[i as usize].1;
    #[cfg(target_os = "macos")]
    view_gc::start();
    // SAFETY: the handle is a descriptor slot, at least 16 bytes.
    unsafe { (handle as *mut [u32; 3]).write_unaligned([VIEW_TAG, i, generation]) };
    drop(views);
    #[cfg(windows)]
    mirror(handle);
    #[cfg(target_os = "macos")]
    crate::native::glue::mirror(handle);
}

/// A shader-visible heap's descriptor memory: its start, whether it holds samplers, and its
/// descriptor count (`None` for other heap types).
#[cfg(target_os = "macos")]
pub(crate) fn span(this: This) -> Option<(u64, bool, usize)> {
    let h = heap(this);
    matches!(h.desc.kind, VIEWS_KIND | SAMPLERS).then(|| (h.start, h.samplers(), h.desc.count as usize))
}

/// The title released `resource`: the views naming it go stale.
pub(crate) fn forget(resource: usize) {
    let mut views = VIEWS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(entries) = views.by_resource.remove(&resource) else {
        return;
    };
    for i in entries {
        let (view, generation) = views.list[i as usize].clone();
        // Entries freed through a view's other resource may hold another
        // view by now.
        if views.index.get(&view) != Some(&i) || !view.resources().contains(&resource) {
            continue;
        }
        views.index.remove(&view);
        views.list[i as usize].1 = generation.wrapping_add(1).max(1);
        // The view's other resource (a counter) keeps a stale entry, which
        // `forget` of that resource skips.
        views.free.push(i);
    }
}

/// The view of entry `i` if `generation` is still its own.
#[cfg(windows)]
fn view_at(i: u32, generation: u32) -> Option<View> {
    let views = VIEWS.lock().unwrap_or_else(|e| e.into_inner());
    let (view, current) = views.list.get(i as usize)?;
    if *current != generation {
        stale_read(&views, i, generation);
    }
    (*current == generation).then(|| view.clone())
}

/// For each record (tag, index, generation): whether it names a view that
/// is current, as [`view_at`] would find it (one lock for them all).
fn views_current(records: &[[u32; 3]]) -> Vec<bool> {
    let views = VIEWS.lock().unwrap_or_else(|e| e.into_inner());
    records
        .iter()
        .map(|&[tag, i, generation]| {
            tag == VIEW_TAG && views.list.get(i as usize).is_some_and(|(_, current)| *current == generation)
        })
        .collect()
}

/// The view recorded at `handle`, if one is (and its resource is alive).
pub(crate) fn view(handle: u64) -> Option<View> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    view_of(unsafe { (handle as *const [u8; 12]).read_unaligned() })
}

/// The record at `handle` (its first 12 bytes) and the view it names, read once: what a mirror
/// decodes is then what it marks as mirrored, without a second read of the slot.
pub(crate) fn record_and_view(handle: u64) -> ([u8; 12], Option<View>) {
    if handle == 0 {
        return ([0; 12], None);
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let record = unsafe { (handle as *const [u8; 12]).read_unaligned() };
    (record, view_of(record))
}

/// The view a descriptor record (its first 12 bytes, as [`view`] reads them at a handle) names,
/// if it names one that is current.
pub(crate) fn view_of(record: [u8; 12]) -> Option<View> {
    let word = |i: usize| u32::from_le_bytes(record[4 * i..][..4].try_into().expect("4 bytes"));
    let [tag, i, generation] = [word(0), word(1), word(2)];
    let views = VIEWS.lock().unwrap_or_else(|e| e.into_inner());
    let (view, current) = views.list.get(i as usize)?;
    if tag == VIEW_TAG && *current != generation {
        stale_read(&views, i, generation);
    }
    (tag == VIEW_TAG && *current == generation).then(|| view.clone())
}

/// Counts a record naming an entry the cleanup freed (`VICTORY_VIEW_GC`).
fn stale_read(views: &Views, i: u32, generation: u32) {
    if generation != 0 && views.collected.get(i as usize) == Some(&generation) {
        STALE_COLLECTED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Records read after the cleanup freed the entry they name (`VICTORY_VIEW_GC`).
static STALE_COLLECTED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A description of `N` words, if the title passes one.
fn words<const N: usize>(desc: *const [u32; N]) -> Option<[u32; N]> {
    // SAFETY: the title passes a description or null.
    (!desc.is_null()).then(|| unsafe { desc.read_unaligned() })
}

/// Device method.
pub(crate) extern "system" fn create_cbv(_: This, desc: *const [u32; 4], handle: u64) {
    if let Some([lo, hi, size, _]) = words(desc) {
        let address = u64::from(lo) | u64::from(hi) << 32;
        record(handle, View::Constant(address, size));
    }
}

/// Device method.
pub(crate) extern "system" fn create_srv(
    _: This,
    resource: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    record(handle, View::Shader(resource as usize, words(desc)));
}

/// Device method.
pub(crate) extern "system" fn create_uav(
    _: This,
    resource: This,
    counter: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    let view = View::Unordered(resource as usize, counter as usize, words(desc));
    record(handle, view);
}

/// Device methods 0x230 and 0x238: shader resource and unordered access
/// views of memory the title placed itself, `(resource desc, view desc,
/// handle)`.
pub(crate) extern "system" fn create_placed_srv(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    if let (Some(resource), Some(desc)) = (words(resource), words(desc)) {
        record(handle, View::Placed(false, resource, desc));
    }
}

pub(crate) extern "system" fn create_placed_uav(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    if let (Some(resource), Some(desc)) = (words(resource), words(desc)) {
        record(handle, View::Placed(true, resource, desc));
    }
}

/// Device method.
pub(crate) extern "system" fn create_sampler(_: This, desc: *const [u32; 13], handle: u64) {
    if let Some(desc) = words(desc) {
        record(handle, View::Sampler(desc));
    }
}

/// Device method 0x1e8.
pub(crate) extern "system" fn create_sampler_x(_: This, desc: *const [u32; 27], handle: u64) {
    if let Some(desc) = words(desc) {
        record(handle, View::ConsoleSampler(desc));
    }
}

/// Device method: `count` descriptors of `kind` from `src` to `dst`.
pub(crate) extern "system" fn copy_simple(_: This, count: u32, dst: u64, src: u64, kind: u32) {
    let Some(step) = increment(kind).map(u64::from) else {
        return;
    };
    let len = u64::from(count) * step;
    if dst != 0 && src != 0 {
        // SAFETY: both ranges are descriptor slots the title owns.
        unsafe { std::ptr::copy(src as *const u8, dst as *mut u8, len as usize) };
        #[cfg(windows)]
        for i in 0..u64::from(count) {
            mirror(dst + i * step);
        }
        #[cfg(target_os = "macos")]
        for i in 0..u64::from(count) {
            crate::native::glue::mirror(dst + i * step);
        }
    }
}

/// Device method: ranges of descriptors (start and count each) gathered
/// from the sources and scattered to the destinations, in order.
#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "system" fn copy(
    _: This,
    dst_ranges: u32,
    dst_starts: *const u64,
    dst_sizes: *const u32,
    src_ranges: u32,
    src_starts: *const u64,
    src_sizes: *const u32,
    kind: u32,
) {
    let Some(step) = increment(kind) else {
        return;
    };
    // Each range as (start, count); a null size array means one descriptor
    // per range.
    let ranges = |n: u32, starts: *const u64, sizes: *const u32| -> Vec<(u64, u32)> {
        (0..n as usize)
            .map(|i| {
                // SAFETY: the title passes `n` starts and sizes (or null sizes).
                unsafe {
                    (
                        *starts.add(i),
                        if sizes.is_null() { 1 } else { *sizes.add(i) },
                    )
                }
            })
            .collect()
    };
    if dst_starts.is_null() || src_starts.is_null() {
        return;
    }
    let src = ranges(src_ranges, src_starts, src_sizes);
    let mut dst = ranges(dst_ranges, dst_starts, dst_sizes).into_iter();
    let (mut to, mut room) = dst.next().unwrap_or((0, 0));
    for (mut from, mut left) in src {
        while left > 0 {
            while room == 0 {
                let Some(next) = dst.next() else { return };
                (to, room) = next;
            }
            let n = left.min(room);
            copy_simple(std::ptr::null(), n, to, from, kind);
            let bytes = u64::from(n) * u64::from(step);
            (to, from, room, left) = (to + bytes, from + bytes, room - n, left - n);
        }
    }
}

/// The view recorded at `handle`, if one is.
pub(crate) fn rtv_record(handle: u64) -> Option<RtvRecord> {
    tagged_record(handle, RTV_TAG)
}

/// The depth view recorded at `handle`, if one is.
pub(crate) fn dsv_record(handle: u64) -> Option<RtvRecord> {
    tagged_record(handle, DSV_TAG)
}

fn tagged_record(handle: u64, tag: u32) -> Option<RtvRecord> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let record = unsafe { (handle as *const RtvRecord).read_unaligned() };
    (record.tag == tag).then_some(record)
}

/// Device method.
pub(crate) extern "system" fn create_heap(
    _: This,
    desc_ptr: *const HeapDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc_ptr.as_ref() }) else {
        return E_INVALIDARG;
    };
    let Some(size) = increment(desc.kind).map(|i| u64::from(i) * u64::from(desc.count.max(1)))
    else {
        return E_INVALIDARG;
    };
    // SAFETY: read only as a hint: a title that passes the plain
    // description has its own stack or data after it.
    let placement = unsafe { desc_ptr.add(1).cast::<Placement>().read_unaligned() };
    // shortcut: a placement is recognised by its size matching the count,
    // since the plain and extended descriptions share the slot and the
    // interface version; find the flag that tells them apart if a title
    // trips over this.
    let placed = placement.address != 0 && placement.size == size;
    tracing::debug!(?desc, placed, "descriptor heap");
    let (start, memory) = if placed {
        if placement.address.checked_add(size).is_none() {
            return E_INVALIDARG;
        }
        (placement.address, None)
    } else {
        match Memory::zeroed(size, 64) {
            Ok(memory) => (memory.address(), Some(memory)),
            Err(hr) => return hr,
        }
    };
    let visible = desc.flags & SHADER_VISIBLE != 0 && matches!(desc.kind, VIEWS_KIND | SAMPLERS);
    #[cfg(target_os = "macos")]
    if matches!(desc.kind, VIEWS_KIND | SAMPLERS)
        && let Some(step) = increment(desc.kind)
    {
        view_gc::heap_made(start, start + size, u64::from(step));
    }
    let heap = Box::new(Heap {
        object: Object::new(&FUNCTIONS),
        desc,
        start,
        memory,
        #[cfg(windows)]
        host: std::sync::OnceLock::new(),
        #[cfg(windows)]
        pending: Default::default(),
        #[cfg(windows)]
        written: (placed && visible)
            .then(|| crate::watch::track(start as usize, size as usize, true))
            .flatten(),
    });
    #[cfg(windows)]
    if visible {
        let at = std::ptr::from_ref::<Heap>(&heap) as usize;
        let mut heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
        heaps.push((start, start + size, at));
    }
    #[cfg(target_os = "macos")]
    if visible {
        crate::native::glue::heap_created(start, desc.kind == SAMPLERS, desc.count as usize);
    }
    #[cfg(not(any(windows, target_os = "macos")))]
    let _ = visible;
    object::hand_out(DESCRIPTOR_HEAP, heap, iid, &HEAP_IIDS, out)
}

/// A shader-visible view (or sampler) heap of `count` descriptors the heap allocates.
#[cfg(all(test, target_os = "macos"))]
pub(crate) fn test_heap(samplers: bool, count: u32) -> This {
    /// What newer titles pass: the description, then (no) memory of their own.
    #[repr(C)]
    struct Extended(HeapDesc, Placement);
    let extended = Extended(
        HeapDesc {
            kind: u32::from(samplers),
            count,
            flags: SHADER_VISIBLE,
            nodes: 0,
        },
        Placement {
            address: 0,
            size: 0,
        },
    );
    let mut out = std::ptr::null();
    assert_eq!(
        create_heap(std::ptr::null(), &extended.0, &HEAP_IIDS[0], &mut out),
        crate::object::S_OK
    );
    out
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &HEAP_IIDS).then_some(this);
    object::answer(DESCRIPTOR_HEAP, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    #[cfg(target_os = "macos")]
    if !this.is_null()
        && object::refs(this) == 1
        && let Some((start, ..)) = span(this)
    {
        view_gc::heap_gone(start);
        crate::native::glue::heap_released(start);
    }
    object::release_boxed::<Heap>(this)
}
extern "system" fn desc(this: This, out: *mut HeapDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(heap(this).desc) };
    }
}
/// The same address for the CPU and the GPU start.
extern "system" fn start(this: This) -> u64 {
    heap(this).start
}

/// IUnknown 3, object 4, device child 1, heap 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<DESCRIPTOR_HEAP, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = desc as *const (); // 0x40
    f[9] = start as *const (); // 0x48 CPU
    f[10] = start as *const (); // 0x50 GPU
    Table::new(f)
};

/// A texture view's console image descriptor dwords 0-3 as far as it goes: dword 0 the
/// title address of the texture's memory in 256-byte units (bits 39-8, as the hardware's
/// descriptor holds it), width - 1 and height - 1 of the resource's level 0 (dword 1 bits
/// 30-31, dword 2 bits 0-13 and 14-29), dword 3 an identity swizzle, the view's first and
/// last level (bits 12-15, 16-19) and the image type (bits 28-31). `None` for buffers and
/// samplers.
// shortcut: the format and tiling fields read 0 (no translated shader reads them: the
// shader refuses such reads where it can tell), and the swizzle is the identity whatever
// the view's component mapping.
pub(crate) fn texture_words(view: &View) -> Option<[u32; 4]> {
    let (resource, desc, unordered, address) = match view {
        View::Shader(r, desc) => {
            let (words, memory) = crate::resource::texture_words_source(*r as crate::object::This)?;
            (words, *desc, false, memory)
        }
        View::Unordered(r, _, desc) => {
            let (words, memory) = crate::resource::texture_words_source(*r as crate::object::This)?;
            (words, *desc, true, memory)
        }
        // A placed view names its memory in the view's own words 10 and 11.
        View::Placed(unordered, resource, desc) if resource[0] != 1 => {
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            (*resource, desc[..10].try_into().ok(), *unordered, address)
        }
        _ => return None,
    };
    Some(image_words(&resource, desc.as_ref(), unordered, address))
}

/// [`texture_words`] of a texture at title address `address` (dword 0, in 256-byte units)
/// of resource description `resource` (as words) through a view of description `desc`
/// (none: the resource's own).
pub(crate) fn image_words(
    resource: &[u32; 14],
    desc: Option<&[u32; 10]>,
    unordered: bool,
    address: u64,
) -> [u32; 4] {
    let width = u64::from(resource[4]) | u64::from(resource[5]) << 32;
    let height = resource[6];
    let (depth, mips) = (resource[7] & 0xFFFF, resource[7] >> 16);
    let (samples, dimension) = (resource[9], resource[0]);
    // Mip count 0: the whole chain.
    let deepest = if dimension == 4 { depth } else { 1 };
    let chain = 64 - (width.max(u64::from(height)).max(u64::from(deepest)) | 1).leading_zeros();
    let mips = if mips == 0 { chain } else { mips };
    // Image types: 8 1D, 9 2D, 10 3D, 11 cube, 12 1D array, 13 2D array,
    // 14 2D MSAA, 15 2D MSAA array.
    let (ty, first, count) = match desc {
        // Shader and unordered view dimensions number alike up to 3D (8).
        Some(d) => {
            let ty = [0, 0, 8, 12, 9, 13, 14, 15, 10, 11, 11].get(d[1] as usize).copied().unwrap_or(0);
            match (unordered, d[1]) {
                (_, 6 | 7) => (ty, 0, 1),
                // An unordered view's one level is its word 2 (`MipSlice`:
                // its union starts at byte 8); word 4 is an array's size or
                // a 3D view's depth. A shader view's first level and count
                // are words 4 and 5 (its union starts at byte 16).
                (true, _) => (ty, d[2], 1),
                (false, _) => (ty, d[4], if d[5] == u32::MAX { mips.saturating_sub(d[4]) } else { d[5] }),
            }
        }
        None => {
            let array = depth > 1;
            let ty = match dimension {
                2 if array => 12,
                2 => 8,
                3 if samples > 1 => 14 + u32::from(array),
                3 => 9 + 4 * u32::from(array),
                _ => 10,
            };
            (ty, 0, if unordered { 1 } else { mips })
        }
    };
    let (w, h) = (width.saturating_sub(1) as u32, height.saturating_sub(1));
    let last = first + count.max(1) - 1;
    [
        (address >> 8) as u32,
        (w & 3) << 30,
        (w >> 2 & 0x3FFF) | (h & 0xFFFF) << 14,
        0xFAC | (first & 0xF) << 12 | (last & 0xF) << 16 | ty << 28,
    ]
}

#[cfg(test)]
pub(crate) mod tests {
    /// A texture view's console descriptor words are the image words of its object's description
    /// and memory, for a shader view as for an unordered one, and the object's layout is worked
    /// out once however many times they are asked for: every heap entry mirror asks, and laying
    /// the texture out at each one was about half of a mirror's time in a world frame.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_texture_views_words_lay_its_texture_out_once() {
        use super::{View, image_words, texture_words};
        use crate::resource::{LAYOUTS_ASKED, LAYOUTS_WORKED_OUT};
        let memory = Box::leak(vec![0u8; 0x2_0000].into_boxed_slice());
        let address = memory.as_ptr() as u64;
        let res = crate::resource::test_texture_at(address, (64, 32), 4, 28, 0, 0);
        let info = crate::resource::texture_info(res).expect("a known layout");
        let desc = crate::resource::texture_desc(res).expect("a texture");
        let mut srv = [0u32; 10];
        (srv[0], srv[1], srv[4], srv[5]) = (28, 4, 1, 2);
        let mut uav = [0u32; 10];
        (uav[0], uav[1], uav[2]) = (28, 4, 3);
        let shader = View::Shader(res as usize, Some(srv));
        let unordered = View::Unordered(res as usize, 0, Some(uav));
        let memory = info.memory as usize as u64;
        let (srv_words, uav_words) =
            (image_words(&desc, Some(&srv), false, memory), image_words(&desc, Some(&uav), true, memory));
        assert_eq!(memory, address);
        LAYOUTS_ASKED.with(|n| n.set(0));
        LAYOUTS_WORKED_OUT.with(|n| n.set(0));
        for _ in 0..100 {
            assert_eq!(texture_words(&shader), Some(srv_words));
            assert_eq!(texture_words(&unordered), Some(uav_words));
        }
        assert_eq!(texture_words(&View::Shader(0, Some(srv))), None, "no object: no words");
        assert_eq!(LAYOUTS_ASKED.with(|n| n.get()), 200);
        assert_eq!(LAYOUTS_WORKED_OUT.with(|n| n.get()), 1, "one layout for the object, not one a call");
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn native_rtv_preserves_base_3d_views_and_checks_explicit_shapes() {
        use super::{RTV_TAG, RtvRecord};
        use victory_formats::texture::Dimension::{Tex1d, Tex2d, Tex3d};

        let explicit = |desc| RtvRecord {
            tag: RTV_TAG,
            described: 1,
            resource: std::ptr::null(),
            desc,
        };
        let whole_volume = explicit([28, 8, 0, 0, u32::MAX, 0]);
        assert_eq!(whole_volume.native_rtv_subresource(Tex3d, 4, 2, 1), Some((0, 0)));
        let base_volume = explicit([28, 8, 0, 0, 4, 0]);
        assert_eq!(base_volume.native_rtv_subresource(Tex3d, 4, 2, 1), Some((0, 0)));
        assert_eq!(base_volume.native_rtv_subresource(Tex3d, 3, 2, 1), None);
        let nonbase_volume = explicit([28, 8, 0, 1, 1, 0]);
        assert_eq!(nonbase_volume.native_rtv_subresource(Tex3d, 4, 2, 1), None);
        let array_1d = explicit([28, 3, 1, 1, 1, 0]);
        assert_eq!(array_1d.native_rtv_subresource(Tex1d, 2, 2, 1), Some((1, 1)));
        assert_eq!(array_1d.native_rtv_subresource(Tex2d, 2, 2, 1), None);
        let texture_2d = explicit([28, 4, 1, 0, 0, 0]);
        assert_eq!(texture_2d.native_rtv_subresource(Tex2d, 1, 2, 4), None);
        assert_eq!(texture_2d.native_rtv_subresource(Tex2d, 2, 2, 1), Some((1, 0)));
    }

    /// Depth-stencil views number their dimensions one lower than render-target views, and a
    /// view of one array slice selects that slice; this is what the cascades' and light faces'
    /// per-slice bindings and clears depend on.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_depth_view_selects_its_own_slice_and_clear_range() {
        use super::{DSV_TAG, RtvRecord};
        use victory_formats::texture::Dimension::{Tex1d, Tex2d, Tex3d};

        let explicit = |desc| RtvRecord {
            tag: DSV_TAG,
            described: 1,
            resource: std::ptr::null(),
            desc,
        };
        // D3D12_DSV_DIMENSION_TEXTURE2D is 3 and TEXTURE2DARRAY is 4.
        let slice = explicit([53, 4, 0, 3, 1, 0]);
        assert_eq!(slice.native_dsv_subresource(Tex2d, 6, 1, 1), Some((0, 3)));
        assert_eq!(slice.native_dsv_range(6, 1, 1), Some((0, 3, 1)));
        assert_eq!(slice.native_dsv_subresource(Tex2d, 6, 1, 4), None, "multisampled");
        assert_eq!(slice.native_dsv_subresource(Tex2d, 3, 1, 1), None, "past the array");
        assert_eq!(slice.native_dsv_subresource(Tex3d, 6, 1, 1), None, "not a 2D resource");
        // A 2D view numbers 3 (render-target views use 4): mip 1 of layer 0.
        let mip = explicit([53, 3, 1, 0, 0, 0]);
        assert_eq!(mip.native_dsv_subresource(Tex2d, 4, 2, 1), Some((1, 0)));
        assert_eq!(mip.native_dsv_subresource(Tex2d, 4, 1, 1), None, "past the mips");
        // A null description is the whole base mip: a clear covers every layer.
        let base = super::RtvRecord { tag: DSV_TAG, described: 0, resource: std::ptr::null(), desc: [0; 6] };
        assert_eq!(base.native_dsv_subresource(Tex2d, 6, 1, 1), Some((0, 0)));
        assert_eq!(base.native_dsv_range(6, 1, 1), Some((0, 0, 6)));
        // An array view with a count clears that range; one past the texture does not.
        let three = explicit([53, 4, 0, 1, 3, 0]);
        assert_eq!(three.native_dsv_range(6, 1, 1), Some((0, 1, 3)));
        assert_eq!(three.native_dsv_range(3, 1, 1), None);
        // 1D forms number 1 and 2.
        assert_eq!(explicit([53, 1, 0, 0, 0, 0]).native_dsv_subresource(Tex1d, 1, 1, 1), Some((0, 0)));
        assert_eq!(explicit([53, 2, 0, 1, 1, 0]).native_dsv_range(2, 1, 1), Some((0, 1, 1)));
    }

    /// Work to run while `make_read` makes the textures of a read slot (the
    /// slot), outside the heaps' lock.
    pub(crate) static WHILE_MAKING: std::sync::Mutex<Option<(u32, Work)>> = std::sync::Mutex::new(None);

    /// The work [`WHILE_MAKING`] runs.
    pub(crate) type Work = Box<dyn FnOnce() + Send>;

    pub(crate) fn while_making(slots: &[u32]) {
        let mut hook = WHILE_MAKING.lock().unwrap_or_else(|e| e.into_inner());
        if hook.as_ref().is_some_and(|(slot, _)| slots.contains(slot))
            && let Some((_, work)) = hook.take()
        {
            drop(hook);
            work();
        }
    }

    use super::*;
    use crate::object::{S_OK, slot};

    /// The size fields programs read through an image descriptor: a shader
    /// view's first level is word 4 (`MostDetailedMip`), an unordered view's
    /// is word 2 (`MipSlice`). Word 4 of a UAV is an array's `ArraySize` or
    /// a 3D view's `WSize`, never its level.
    #[test]
    fn an_unordered_view_takes_its_level_from_mip_slice() {
        // 600x400, ten mips: resource words as `create_texture` keeps them.
        let texture: [u32; 14] = [3, 0, 0, 0, 600, 0, 400, 10 << 16, 28, 1, 0, 0x100, 0, 0];
        // Dword 0 is the address in 256-byte units: bits 39-8 of it.
        assert_eq!(
            image_words(&texture, None, false, 0x1234_5600)[0],
            0x0012_3456,
            "an image's base address"
        );
        let mut view = [0u32; 10];
        view[1] = 4; // 2D
        view[4] = 1; // MostDetailedMip
        view[5] = u32::MAX; // every mip from there
        assert_eq!(
            image_words(&texture, Some(&view), false, 0)[3],
            0xFAC | 1 << 12 | 9 << 16 | 9 << 28
        );
        // An unordered view of level 3: that level alone.
        let uav = [0, 4, 3, 0, 0, 0, 0, 0, 0, 0];
        assert_eq!(
            image_words(&texture, Some(&uav), true, 0)[3],
            0xFAC | 3 << 12 | 3 << 16 | 9 << 28
        );
        // An unordered view of level 2 of six array slices: word 4 is the
        // slice count, not the level.
        let array: [u32; 14] = [3, 0, 0, 0, 600, 0, 400, 6 | 4 << 16, 28, 1, 0, 0x100, 0, 0];
        let uav = [0, 5, 2, 1, 6, 0, 0, 0, 0, 0];
        assert_eq!(
            image_words(&array, Some(&uav), true, 0)[3],
            0xFAC | 2 << 12 | 2 << 16 | 13 << 28
        );
    }

    /// What newer titles pass; tests use it throughout, so that reading the
    /// placement stays inside the value.
    #[repr(C)]
    struct Extended(HeapDesc, Placement);

    fn create(desc: HeapDesc, placement: Placement, out: &mut This) -> HRESULT {
        let extended = Extended(desc, placement);
        create_heap(std::ptr::null(), &extended.0, &HEAP_IIDS[0], out)
    }

    #[test]
    fn heaps_hold_count_descriptors_from_their_start() {
        let null = std::ptr::null();
        let desc = HeapDesc {
            kind: 0,
            count: 1000,
            flags: 1,
            nodes: 0,
        };
        let none = Placement {
            address: 0,
            size: 0,
        };
        let mut h = null;
        assert_eq!(create(desc, none, &mut h), S_OK);
        let cpu = slot::<extern "system" fn(This) -> u64>(h, 0x48)(h);
        assert_eq!(cpu % 64, 0);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x50)(h), cpu);
        assert_eq!(increment_size(null, 0), 32);
        // SAFETY: the heap holds 1000 descriptors of 32 bytes.
        unsafe { (cpu as *mut u8).add(999 * 32 + 31).write(1) };
        assert_eq!(increment_size(null, 9), 0);
        let bad = HeapDesc { kind: 9, ..desc };
        assert_eq!(create(bad, none, &mut h), E_INVALIDARG);
    }

    #[test]
    fn views_survive_copies() {
        let null = std::ptr::null();
        let mut heap = vec![0u64; 4 * 8]; // four 32-byte slots
        let at = |i: usize| heap.as_ptr() as u64 + 32 * i as u64;
        let (s0, s1, s2, s3) = (at(0), at(1), at(2), at(3));
        create_cbv(null, &[0x1000, 1, 256, 0], s0);
        assert_eq!(view(s0), Some(View::Constant(0x1_0000_1000, 256)));
        create_srv(null, null, std::ptr::null(), s1);
        assert_eq!(view(s1), Some(View::Shader(0, None)));
        // The same view twice is one entry.
        create_srv(null, null, std::ptr::null(), s2);
        // SAFETY: both slots are in `heap`.
        assert_eq!(unsafe { *(s1 as *const [u32; 3]) }, unsafe {
            *(s2 as *const [u32; 3])
        });
        // Two ranges of one into one range of two.
        let (dst, dst_n, src, src_n) = ([s2], [2u32], [s0, s1], [1u32, 1]);
        copy(
            null,
            1,
            dst.as_ptr(),
            dst_n.as_ptr(),
            2,
            src.as_ptr(),
            src_n.as_ptr(),
            0,
        );
        assert_eq!(view(s2), view(s0));
        assert_eq!(view(s3), view(s1));
        assert_eq!(view(at(0) + 8), None);
        heap[0] = 0;
    }

    /// A released resource's views go stale; the same view of a new
    /// resource at the same address is a new record.
    #[test]
    fn views_die_with_their_resource() {
        let null = std::ptr::null();
        let slots = [0u64; 2 * 4];
        let (a, b) = (slots.as_ptr() as u64, slots.as_ptr() as u64 + 32);
        let resource = 0x7777_0000usize as This;
        create_srv(null, resource, std::ptr::null(), a);
        assert_eq!(view(a), Some(View::Shader(0x7777_0000, None)));
        forget(0x7777_0000);
        assert_eq!(view(a), None, "stale after release");
        create_srv(null, resource, std::ptr::null(), b);
        assert_eq!(view(b), Some(View::Shader(0x7777_0000, None)));
        // SAFETY: both slots are in `slots`.
        let (old, new) = unsafe { (*(a as *const [u32; 3]), *(b as *const [u32; 3])) };
        assert_ne!(old, new, "a new generation");
    }

    /// A record the title copies into its shader-visible heap as bytes (no
    /// call) is made on the host at the next sync, and only then.
    #[cfg(windows)]
    #[test]
    fn records_copied_as_bytes_are_made_at_the_next_sync() {
        let memory = crate::watch::tests::pool(1);
        let desc = HeapDesc {
            kind: SAMPLERS,
            count: 64,
            flags: SHADER_VISIBLE,
            nodes: 1,
        };
        let mut h = std::ptr::null();
        let placement = Placement {
            address: memory as u64,
            size: 64 * 16,
        };
        assert_eq!(create(desc, placement, &mut h), S_OK);
        if let Some(host) = heap(h).host() {
            // Our record, written where no heap sees it, then copied in.
            let mut elsewhere = [0u64; 2];
            let at = elsewhere.as_mut_ptr() as u64;
            create_sampler(std::ptr::null(), &[21, 3, 3, 3, 0, 1, 0, 0, 0, 0, 0, 0x7f7f_ffff, 0], at);
            let slot = memory as u64 + 5 * 16;
            // SAFETY: 16 bytes of each, ours; the heap's page is guarded
            // (our handler opens it).
            unsafe { std::ptr::copy_nonoverlapping(at as *const u8, slot as *mut u8, 16) };
            assert!(!host.made(5));
            sync_heaps();
            assert!(host.made(5), "made at the sync");
        }
        slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
        crate::watch::tests::free(memory);
    }

    /// Grand Theft Auto VI places its shader-visible heap in its own memory
    /// and checks that the heap starts there.
    #[test]
    fn placed_heaps_start_at_the_title_memory() {
        let mut memory = vec![0u8; 64 * 32];
        let address = memory.as_mut_ptr() as u64;
        let desc = HeapDesc {
            kind: 0,
            count: 64,
            flags: 1,
            nodes: 1,
        };
        let mut h = std::ptr::null();
        assert_eq!(
            create(
                desc,
                Placement {
                    address,
                    size: 64 * 32
                },
                &mut h
            ),
            S_OK
        );
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x48)(h), address);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x50)(h), address);
        // Unregister the placed heap while its backing memory is still live.
        assert_eq!(slot::<extern "system" fn(This) -> u32>(h, 0x10)(h), 0);

        // A size that does not match the count is not a placement.
        assert_eq!(create(desc, Placement { address, size: 7 }, &mut h), S_OK);
        assert_ne!(slot::<extern "system" fn(This) -> u64>(h, 0x48)(h), address);
        assert_eq!(slot::<extern "system" fn(This) -> u32>(h, 0x10)(h), 0);
    }
}

/// `VICTORY_VIEW_GC=1` (off by default): frees view entries without a resource object (constant
/// buffers, memory views, samplers) once no descriptor heap holds a record naming them. Those
/// were kept for the run (`Views`), and the world makes about 1,200 new ones a second, so the
/// registry grew by about 2 MB a second. Every few seconds a pass reads the records in every view
/// and sampler heap the title made, off the lock, and frees an entry that neither of the last two
/// passes found and nothing recorded since. A freed entry takes a new generation, as `forget`
/// gives one: a record still naming it reads as no view, not as another one, and is counted
/// (`STALE_COLLECTED`), so a run says whether the title kept a record where the passes do not
/// look (its own memory, a copy in flight).
#[cfg(target_os = "macos")]
mod view_gc {
    use super::{VIEW_TAG, VIEWS};
    use std::sync::Mutex;
    use std::sync::atomic::Ordering;

    /// Every view and sampler heap the title made: start, end, record step.
    static HEAPS: Mutex<Vec<(u64, u64, u64)>> = Mutex::new(Vec::new());
    const EVERY: std::time::Duration = std::time::Duration::from_secs(5);

    fn on() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var("VICTORY_VIEW_GC").is_ok_and(|v| v.trim() == "1"))
    }

    pub(super) fn heap_made(start: u64, end: u64, step: u64) {
        HEAPS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((start, end, step));
    }

    pub(super) fn heap_gone(start: u64) {
        HEAPS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|h| h.0 != start);
    }

    pub(super) fn start() {
        static STARTED: std::sync::Once = std::sync::Once::new();
        if !on() {
            return;
        }
        STARTED.call_once(|| {
            let _ = std::thread::Builder::new()
                .name("victory view gc".into())
                .spawn(|| {
                    let mut seen_before = std::collections::HashSet::new();
                    loop {
                        std::thread::sleep(EVERY);
                        seen_before = pass(&seen_before);
                    }
                });
        });
    }

    /// The entries named by a record in any heap now.
    fn named() -> std::collections::HashSet<u32> {
        let heaps = HEAPS.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let mut found = std::collections::HashSet::new();
        let mut buf = vec![0u8; 1 << 16];
        for (start, end, step) in heaps {
            let mut at = start;
            while at < end {
                let n = ((end - at) as usize).min(buf.len());
                let n = n - n % step as usize;
                if n == 0 || !crate::native::safe_read(at as *const u8, &mut buf[..n]) {
                    at += n.max(step as usize) as u64;
                    continue;
                }
                for rec in buf[..n].chunks_exact(step as usize) {
                    let w =
                        |k: usize| u32::from_le_bytes(rec[4 * k..4 * k + 4].try_into().unwrap());
                    if w(0) == VIEW_TAG {
                        found.insert(w(1));
                    }
                }
                at += n as u64;
            }
        }
        found
    }

    /// What a pass knows of an entry.
    #[derive(Clone, Copy)]
    pub(super) struct Entry {
        /// It names no resource object (`View::resources`).
        pub resource_less: bool,
        /// A record in a heap names it, in this pass or the one before.
        pub named: bool,
        /// It is the entry its view is found under (not freed already).
        pub live: bool,
        /// The pass it was last recorded in.
        pub touched: Option<u32>,
    }

    /// Whether pass `this_pass` frees the entry: one without a resource, that no heap names
    /// in two passes, still live, and not recorded in this pass or the one before.
    pub(super) fn collectable(e: Entry, this_pass: u32) -> bool {
        e.resource_less
            && !e.named
            && e.live
            && e.touched.is_none_or(|t| t.wrapping_add(1) < this_pass)
    }

    /// One pass; returns the entries it found, for the next.
    fn pass(seen_before: &std::collections::HashSet<u32>) -> std::collections::HashSet<u32> {
        let this_pass = {
            let mut v = VIEWS.lock().unwrap_or_else(|e| e.into_inner());
            v.pass = v.pass.wrapping_add(1);
            v.pass
        };
        let seen = named();
        // The registry is looked through a stretch of entries at a time, the lock let go
        // between stretches: one hold for the whole of it (some 300,000 entries in the
        // world) would be the long hold of `VIEWS` this cleanup is there to spare the
        // title's threads. An entry recorded meanwhile is stamped with this pass
        // (`touched`), which keeps it, and one added past the end is looked at when the
        // walk gets there.
        const STRETCH: u32 = 2048;
        let (mut freed, mut kept, mut longest) = (0u32, 0u32, std::time::Duration::ZERO);
        let mut at = 0u32;
        loop {
            let mut v = VIEWS.lock().unwrap_or_else(|e| e.into_inner());
            let held = std::time::Instant::now();
            let end = (v.list.len() as u32).min(at.saturating_add(STRETCH));
            if at >= end {
                break;
            }
            for i in at..end {
                let (view, generation) = &v.list[i as usize];
                let entry = Entry {
                    resource_less: view.resources() == [0, 0],
                    named: seen.contains(&i) || seen_before.contains(&i),
                    live: v.index.get(view) == Some(&i),
                    touched: v.touched.get(i as usize).copied(),
                };
                if !collectable(entry, this_pass) {
                    kept += 1;
                    continue;
                }
                let (view, generation) = (view.clone(), *generation);
                v.index.remove(&view);
                let next = generation.wrapping_add(1).max(1);
                v.list[i as usize] = (super::View::Constant(0, 0), next);
                if v.collected.len() <= i as usize {
                    v.collected.resize(i as usize + 1, 0);
                }
                v.collected[i as usize] = generation;
                v.free.push(i);
                freed += 1;
            }
            at = end;
            drop(v);
            longest = longest.max(held.elapsed());
        }
        let (live, total) = {
            let v = VIEWS.lock().unwrap_or_else(|e| e.into_inner());
            (v.index.len(), v.list.len())
        };
        tracing::info!(
            freed,
            kept,
            live,
            total,
            named = seen.len(),
            stale_reads = super::STALE_COLLECTED.load(Ordering::Relaxed),
            longest_hold_us = longest.as_micros() as u64,
            "view registry cleanup"
        );
        seen
    }
}

#[cfg(all(test, target_os = "macos"))]
mod view_gc_tests {
    use super::view_gc::{Entry, collectable};

    /// The cleanup frees only an entry without a resource that no heap named in two passes and
    /// nothing recorded in this pass or the one before.
    #[test]
    fn the_cleanup_frees_only_unnamed_untouched_resource_less_entries() {
        let free = Entry {
            resource_less: true,
            named: false,
            live: true,
            touched: Some(3),
        };
        assert!(collectable(free, 5));
        // Recorded in this pass or the one before: kept.
        assert!(!collectable(
            Entry {
                touched: Some(5),
                ..free
            },
            5
        ));
        assert!(!collectable(
            Entry {
                touched: Some(4),
                ..free
            },
            5
        ));
        // Named by a heap record: kept.
        assert!(!collectable(
            Entry {
                named: true,
                ..free
            },
            5
        ));
        // A view of a resource lives as long as the resource (`forget`): kept.
        assert!(!collectable(
            Entry {
                resource_less: false,
                ..free
            },
            5
        ));
        // Freed already (its view is found under another entry, or not at all): kept.
        assert!(!collectable(
            Entry {
                live: false,
                ..free
            },
            5
        ));
        // Never stamped: free once unnamed.
        assert!(collectable(
            Entry {
                touched: None,
                ..free
            },
            1
        ));
    }

    /// A record naming an entry the cleanup freed reads as no view, and is counted.
    #[test]
    fn a_record_of_a_freed_entry_reads_as_none_and_is_counted() {
        let mut views = super::Views {
            list: vec![(super::View::Constant(0, 0), 8)],
            index: Default::default(),
            by_resource: Default::default(),
            free: vec![0],
            touched: vec![0],
            pass: 2,
            collected: vec![7],
        };
        let before = super::STALE_COLLECTED.load(std::sync::atomic::Ordering::Relaxed);
        super::stale_read(&views, 0, 7);
        assert_eq!(
            super::STALE_COLLECTED.load(std::sync::atomic::Ordering::Relaxed),
            before + 1
        );
        // Another generation (a `forget`, not the cleanup) is not counted.
        views.collected.clear();
        super::stale_read(&views, 0, 7);
        assert_eq!(
            super::STALE_COLLECTED.load(std::sync::atomic::Ordering::Relaxed),
            before + 1
        );
    }
}
