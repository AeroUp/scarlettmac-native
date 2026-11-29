//! `VICTORY_TRACE_SAMPLED=1`: what the textures a submission's tables name hold when it is
//! encoded, summed over a second and logged once a second (`sampled textures:`). Off unless set.
//!
//! Each texture view a draw's or dispatch's table names is put in one state
//! ([`super::textures::SampledState`]): no copy (left pending under the budget, given up, or never
//! made), made but not uploaded, uploaded blank, made without its first levels, read partly,
//! a mip chain whose top level was all zeros, uploaded whole, sampled from title memory, or the
//! GPU's own. The line counts views (each named view of each submission), distinct textures and
//! their bytes in each state, with the formats of the states a draw reads as zeros or blurry. It
//! also counts the views whose description asks for a minimum LOD clamp or a first mip past 0
//! (which the host's heap entries do not carry), the view dimensions, and the cube views by state
//! and format.

use std::collections::{BTreeMap, HashMap, HashSet};

use super::textures::{SampledState, TextureInfo};

pub(super) fn enabled() -> bool {
    env_set!("VICTORY_TRACE_SAMPLED")
}

/// A view's description fields the trace reads: dimension, first mip, mip count, and the
/// minimum LOD clamp (0 where the dimension has none).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct ViewFields {
    pub dimension: u32,
    pub first_mip: u32,
    pub mips: u32,
    pub min_lod: f32,
}

/// [`ViewFields`] of a shader-resource view description (D3D12 `D3D12_SHADER_RESOURCE_VIEW_DESC`
/// as words: format, dimension, component mapping, padding, then the dimension's union).
pub(super) fn srv_fields(d: &[u32]) -> Option<ViewFields> {
    let dimension = *d.get(1)?;
    // Where the dimension's union keeps the minimum LOD clamp (public D3D12 layouts).
    let clamp_at = match dimension {
        2 | 8 | 9 => Some(6),  // 1D, 3D, cube: first mip, mips, clamp
        4 => Some(7),          // 2D: first mip, mips, plane, clamp
        3 | 10 => Some(8),     // 1D array, cube array: first mip, mips, first, count, clamp
        5 => Some(9),          // 2D array: first mip, mips, first, count, plane, clamp
        _ => None,             // buffer, multisampled
    };
    let clamp_at = clamp_at?;
    Some(ViewFields {
        dimension,
        first_mip: *d.get(4)?,
        mips: *d.get(5)?,
        min_lod: f32::from_bits(*d.get(clamp_at)?),
    })
}

#[derive(Default)]
struct Class {
    views: u64,
    keys: HashSet<usize>,
    bytes: u64,
    formats: BTreeMap<u32, u64>,
}

#[derive(Default)]
pub(super) struct Window {
    since: Option<std::time::Instant>,
    submissions: u64,
    classes: BTreeMap<&'static str, Class>,
    trimmed_levels: BTreeMap<usize, u64>,
    clamped: u64,
    clamp_values: BTreeMap<u32, u64>,
    first_mip: u64,
    dimensions: BTreeMap<(u32, u32), u64>,
    swizzles: BTreeMap<u32, u64>,
    /// Cube and cube-array views by the state and format of their textures.
    cubes: BTreeMap<(&'static str, u32), u64>,
    not_addressable: u64,
    seen_bytes: HashMap<usize, u64>,
    /// [`super::host::NativeHost::indexed_heap_figures`]: the heap-indexing work summed over the
    /// submissions, the rest (states, not events) their largest.
    indexed: [usize; 5],
}

impl Window {
    /// Counts one named texture view.
    pub(super) fn note(&mut self, key: usize, state: SampledState, info: Option<&TextureInfo>, view: Option<ViewFields>) {
        let c = self.classes.entry(state.name()).or_default();
        c.views += 1;
        if c.keys.insert(key) {
            if let Some(i) = info {
                c.bytes += i.size as u64;
                *self.seen_bytes.entry(key).or_default() = i.size as u64;
            }
        }
        if let Some(i) = info {
            if !matches!(state, SampledState::Uploaded | SampledState::Written | SampledState::ZeroCopy) {
                *c.formats.entry(i.format).or_default() += 1;
            }
            *self.swizzles.entry(i.layout.desc.swizzle.0).or_default() += 1;
            if !i.layout.addressable() {
                self.not_addressable += 1;
            }
        }
        if let SampledState::Trimmed(n) = state {
            *self.trimmed_levels.entry(n).or_default() += 1;
        }
        if let Some(v) = view {
            if v.min_lod > 0.0 {
                self.clamped += 1;
                *self.clamp_values.entry(v.min_lod.to_bits()).or_default() += 1;
            }
            if v.first_mip > 0 {
                self.first_mip += 1;
            }
            let texture_dim = info.map_or(0, |i| match i.dimension {
                victory_formats::texture::Dimension::Tex3d => 3,
                _ if i.depth_or_layers > 1 => 22,
                _ => 2,
            });
            *self.dimensions.entry((v.dimension, texture_dim)).or_default() += 1;
            if matches!(v.dimension, 9 | 10) {
                *self.cubes.entry((state.name(), info.map_or(0, |i| i.format))).or_default() += 1;
            }
        }
    }

    /// Ends one submission (`indexed`: its heap-indexing figures); logs and starts again once a
    /// second has gone by.
    pub(super) fn submitted(&mut self, indexed: [usize; 5]) {
        self.submissions += 1;
        self.indexed[0] += indexed[0];
        for (most, n) in self.indexed.iter_mut().zip(indexed).skip(1) {
            *most = (*most).max(n);
        }
        let since = *self.since.get_or_insert_with(std::time::Instant::now);
        if since.elapsed().as_secs() < 1 {
            return;
        }
        let classes: Vec<String> = self
            .classes
            .iter()
            .map(|(name, c)| format!("{name} {} views {} textures {} MiB", c.views, c.keys.len(), c.bytes >> 20))
            .collect();
        let formats: Vec<String> = self
            .classes
            .iter()
            .filter(|(_, c)| !c.formats.is_empty())
            .map(|(name, c)| format!("{name} {:?}", c.formats))
            .collect();
        let clamps: Vec<(f32, u64)> = self.clamp_values.iter().take(8).map(|(&b, &n)| (f32::from_bits(b), n)).collect();
        tracing::info!(
            frame = crate::queue::presented(),
            submissions = self.submissions,
            classes = ?classes,
            formats = ?formats,
            trimmed_levels = ?self.trimmed_levels,
            min_lod_clamped = self.clamped,
            min_lod_values = ?clamps,
            first_mip_past_0 = self.first_mip,
            view_and_texture_dimensions = ?self.dimensions,
            swizzles = ?self.swizzles,
            cube_views = ?self.cubes,
            not_addressable = self.not_addressable,
            heap_indexing_work = self.indexed[0],
            indexed_heap_textures = self.indexed[1],
            indexed_heap_cleared_entries = self.indexed[2],
            indexed_heap_cleared_textures = self.indexed[3],
            indexed_heap_cleared_evicted = self.indexed[4],
            "sampled textures: the views the submissions' tables named, by what their textures held at encoding (views, distinct textures, MiB)"
        );
        *self = Window { since: Some(std::time::Instant::now()), ..Default::default() };
    }
}

thread_local! {
    pub(super) static WINDOW: std::cell::RefCell<Window> = std::cell::RefCell::new(Window::default());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn srv_fields_read_the_clamp_where_each_dimension_keeps_it() {
        let clamp = 2.5f32.to_bits();
        // 2D: format, dimension 4, mapping, pad, first mip 1, mips 3, plane 0, clamp.
        let d = [71, 4, 5768, 0, 1, 3, 0, clamp, 0, 0];
        assert_eq!(srv_fields(&d), Some(ViewFields { dimension: 4, first_mip: 1, mips: 3, min_lod: 2.5 }));
        // 2D array: first mip, mips, first slice, slices, plane, clamp.
        let d = [71, 5, 5768, 0, 0, 9, 0, 6, 0, clamp];
        assert_eq!(srv_fields(&d).map(|f| f.min_lod), Some(2.5));
        // Cube: first mip, mips, clamp.
        let d = [71, 9, 5768, 0, 0, 9, clamp, 0, 0, 0];
        assert_eq!(srv_fields(&d).map(|f| f.min_lod), Some(2.5));
        // A buffer has none.
        assert_eq!(srv_fields(&[0, 1, 5768, 0, 0, 0, 16, 4, 0, 0]), None);
    }
}

/// Notes every texture view the tables of `lists` name, in the state it is in now, and ends the
/// submission ([`Window::submitted`]).
pub(super) fn note_submission<'a, B: victory_backend::resources::PresentBackend + 'a>(
    t: &super::title::Title<B>,
    lists: impl Iterator<Item = &'a super::list::NativeList<B>>,
) {
    use crate::descriptor::View;
    let lists: Vec<&super::list::NativeList<B>> = lists.collect();
    let indexed = t.host.indexed_heap_figures(lists.iter().copied());
    let mut named: Vec<(usize, Option<ViewFields>, Option<TextureInfo>)> = Vec::new();
    t.host.for_each_named_view(lists.iter().copied(), |view| match view {
        View::Shader(r, d) => {
            named.push((*r, d.as_ref().and_then(|d| srv_fields(d)), None));
        }
        View::Placed(false, res, d) if res[0] > 1 => {
            let address = u64::from(d[10]) | u64::from(d[11]) << 32;
            let key = super::textures::placed_key(address, res);
            named.push((key, srv_fields(&d[..10]), crate::resource::placed_info(address, res)));
        }
        _ => {}
    });
    WINDOW.with(|w| {
        let mut w = w.borrow_mut();
        for (key, view, placed) in named {
            let (state, info) = t.sampled_state(key);
            let info = info.or(placed).or_else(|| crate::resource::texture_info(key as crate::object::This));
            // Buffers and keys the host knows nothing of are not textures.
            if state == SampledState::Unknown && info.is_none() {
                continue;
            }
            w.note(key, state, info.as_ref(), view);
        }
        w.submitted(indexed);
    });
}
