//! Pipelines earlier runs made, for `victory translate --cache --pipelines` on a Mac: the warm
//! step compiles them into Metal's pipeline archive before a run, where a compile takes 20 to
//! 52 s and keeps a pipeline put off for whole runs.
//!
//! A record is a pipeline's **stages** (the container hashes its shaders were translated from) and,
//! for a render or mesh pipeline, the state `create_render_pipeline_within` takes: its attributes
//! and streams (formats, slots, offsets, strides), colour and depth formats, depth test, cull,
//! blend and write masks, dual source, stencil and raster. The warm translates the containers (the
//! same pass already did) and makes the host pipeline the run would. Metal's archive is keyed by
//! the pipeline's content and its file is per GPU, beside the per-build translation folders, so an
//! unchanged pipeline is a hit on the next run.
//!
//! The file is `<cache>/native-shaders/pipelines.txt`, one line each: `compute <hash>` or
//! `render vs=<hash> ps=<hash|-> attrs=... streams=... color=... depth=... dt=... cull=...
//! cs=... dual=... st=... raster=...`. Enums are indices into the fixed lists below (their `Debug`
//! names, read back by name at the warm: no number is assigned by hand).

use std::io::Write;
use std::path::{Path, PathBuf};

use victory_backend::resources::{
    Blend, BlendFactor, BlendOp, ColorState, Compare, Cull, Format, Raster, RenderPipelineDesc,
    StencilFace, StencilOp, StencilState, VertexAttr, VertexFormat, VertexStream,
};

const FORMATS: &[Format] = &[Format::Rgba8Unorm, Format::Rgba8UnormSrgb, Format::Bgra8Unorm, Format::Bgra8UnormSrgb, Format::Rgba16Float, Format::R32Float, Format::D32Float, Format::D32FloatS8, Format::Bc1, Format::Bc2, Format::Bc3, Format::Bc4, Format::Bc5, Format::Bc6h, Format::Bc7, Format::R8Unorm, Format::A8Unorm, Format::R16Unorm, Format::Rgba32Float, Format::Rg32Float, Format::Rgb10a2Unorm, Format::Rg11b10Float, Format::Rgba8Uint, Format::Rg16Float, Format::Rg16Unorm, Format::R32Uint, Format::R8Uint, Format::Rgb9e5Float, Format::Bc7Srgb, Format::Rgba32Uint, Format::Rgba16Unorm, Format::Rgba16Snorm, Format::Rg32Uint, Format::Rg16Uint, Format::Rg8Unorm, Format::Rg8Uint, Format::Rg8Snorm, Format::R16Float, Format::R16Uint, Format::D16Unorm, Format::Bc1Srgb, Format::Bc3Srgb, Format::Bgr5a1Unorm, Format::Abgr4Unorm, Format::Bc6hSigned, Format::Rgba16Uint, Format::Rgba8Snorm, Format::Rg16Snorm, Format::R16Snorm, Format::R8Snorm, Format::Rgb10a2Uint, Format::X32Stencil8];
const VERTEX_FORMATS: &[VertexFormat] = &[VertexFormat::Float, VertexFormat::Float2, VertexFormat::Float3, VertexFormat::Float4, VertexFormat::Uint, VertexFormat::Uint2, VertexFormat::Uint3, VertexFormat::Uint4, VertexFormat::Sint, VertexFormat::Sint2, VertexFormat::Sint3, VertexFormat::Sint4, VertexFormat::Half, VertexFormat::Half2, VertexFormat::Half4, VertexFormat::Unorm16, VertexFormat::Unorm16x2, VertexFormat::Unorm16x4, VertexFormat::Snorm16, VertexFormat::Snorm16x2, VertexFormat::Snorm16x4, VertexFormat::Uint16, VertexFormat::Uint16x2, VertexFormat::Uint16x4, VertexFormat::Sint16, VertexFormat::Sint16x2, VertexFormat::Sint16x4, VertexFormat::Unorm8, VertexFormat::Unorm8x2, VertexFormat::Unorm8x4, VertexFormat::Snorm8, VertexFormat::Snorm8x2, VertexFormat::Snorm8x4, VertexFormat::Uint8, VertexFormat::Uint8x2, VertexFormat::Uint8x4, VertexFormat::Sint8, VertexFormat::Sint8x2, VertexFormat::Sint8x4, VertexFormat::Unorm1010102, VertexFormat::Snorm1010102, VertexFormat::FloatRG11B10];
const CULLS: &[Cull] = &[Cull::None, Cull::Front, Cull::Back];
const COMPARES: &[Compare] = &[Compare::Never, Compare::Less, Compare::Equal, Compare::LessEqual, Compare::Greater, Compare::NotEqual, Compare::GreaterEqual, Compare::Always];
const BLEND_FACTORS: &[BlendFactor] = &[BlendFactor::Zero, BlendFactor::One, BlendFactor::SrcColor, BlendFactor::InvSrcColor, BlendFactor::SrcAlpha, BlendFactor::InvSrcAlpha, BlendFactor::DestAlpha, BlendFactor::InvDestAlpha, BlendFactor::DestColor, BlendFactor::InvDestColor, BlendFactor::SrcAlphaSat, BlendFactor::Constant, BlendFactor::InvConstant, BlendFactor::Src1Color, BlendFactor::InvSrc1Color, BlendFactor::Src1Alpha, BlendFactor::InvSrc1Alpha];
const BLEND_OPS: &[BlendOp] = &[BlendOp::Add, BlendOp::Subtract, BlendOp::ReverseSubtract, BlendOp::Min, BlendOp::Max];
const STENCIL_OPS: &[StencilOp] = &[StencilOp::Keep, StencilOp::Zero, StencilOp::Replace, StencilOp::IncrementClamp, StencilOp::DecrementClamp, StencilOp::Invert, StencilOp::IncrementWrap, StencilOp::DecrementWrap];


/// The file recorded pipelines are kept in, beside the containers (`prewarm::kept_dir`'s parent):
/// it names containers, not translations, so it outlives a changed translator.
pub fn record_file() -> Option<PathBuf> {
    Some(crate::shader_cache::first_binds_file()?.parent()?.join("pipelines.txt"))
}

fn compute_line(hash: &str) -> String {
    format!("compute {hash}")
}

/// A value's index in `list` (its `Debug` name finds it: no number is assigned by hand).
fn code<V: Copy + std::fmt::Debug>(list: &[V], v: V) -> usize {
    let name = format!("{v:?}");
    list.iter().position(|x| format!("{x:?}") == name).unwrap_or(0)
}

fn pick<V: Copy>(list: &[V], i: usize) -> Option<V> {
    list.get(i).copied()
}

fn codes<V: Copy + std::fmt::Debug>(list: &[V], vs: &[V]) -> String {
    vs.iter().map(|&v| code(list, v).to_string()).collect::<Vec<_>>().join(",")
}

fn decode_codes<V: Copy>(list: &[V], text: &str) -> Option<Vec<V>> {
    if text.is_empty() {
        return Some(Vec::new());
    }
    text.split(',').map(|t| pick(list, t.trim().parse().ok()?)).collect()
}

/// Records compute pipeline `hash` once (its compute stage's container hash).
pub fn record_compute(hash: &str) {
    record_line_once(&compute_line(hash));
}

/// A render pipeline's record line: its stage hashes and the state the host made it from, as text
/// the warm reads back.
fn render_line(vs: &str, ps: Option<&str>, d: &RenderPipelineDesc<'_>) -> String {
    let attrs = d
        .attributes
        .iter()
        .map(|a| format!("{},{},{}", code(VERTEX_FORMATS, a.format), a.slot, a.offset))
        .collect::<Vec<_>>()
        .join(";");
    let streams = d
        .streams
        .iter()
        .map(|s| format!("{},{},{}", s.slot, s.stride, u8::from(s.per_instance)))
        .collect::<Vec<_>>()
        .join(";");
    let color = codes(FORMATS, d.color);
    let depth = d.depth.map(|f| code(FORMATS, f).to_string()).unwrap_or_else(|| "-".into());
    let dt = d
        .depth_test
        .map(|(w, c)| format!("{},{}", u8::from(w), code(COMPARES, c)))
        .unwrap_or_else(|| "-".into());
    let cull = code(CULLS, d.cull);
    let cs = d
        .color_state
        .iter()
        .map(|t| {
            let blend = t.blend.map(|b| {
                format!(
                    "{},{},{},{},{},{}",
                    code(BLEND_FACTORS, b.src),
                    code(BLEND_FACTORS, b.dst),
                    code(BLEND_OPS, b.op),
                    code(BLEND_FACTORS, b.src_alpha),
                    code(BLEND_FACTORS, b.dst_alpha),
                    code(BLEND_OPS, b.op_alpha)
                )
            });
            format!("{},{}", blend.unwrap_or_else(|| "-".into()), t.write_mask)
        })
        .collect::<Vec<_>>()
        .join(";");
    let st = d
        .stencil
        .map(|s| {
            let face = |f: &StencilFace| {
                format!(
                    "{},{},{},{}",
                    code(STENCIL_OPS, f.fail),
                    code(STENCIL_OPS, f.depth_fail),
                    code(STENCIL_OPS, f.pass),
                    code(COMPARES, f.compare)
                )
            };
            format!("{},{},{},{}", s.read_mask, s.write_mask, face(&s.front), face(&s.back))
        })
        .unwrap_or_else(|| "-".into());
    let r = d.raster;
    format!(
        "render vs={vs} ps={} attrs={attrs} streams={streams} color={color} depth={depth} dt={dt} \
         cull={cull} cs={cs} dual={} st={st} raster={},{},{},{:?},{:?},{:?}",
        ps.unwrap_or("-"),
        u8::from(d.dual_source),
        u8::from(r.front_ccw),
        u8::from(r.wireframe),
        u8::from(r.depth_clip),
        r.depth_bias.0,
        r.depth_bias.1,
        r.depth_bias.2
    )
}

/// Records a render (or mesh: no vertex attributes) pipeline once.
pub fn record_render(vs: &str, ps: Option<&str>, d: &RenderPipelineDesc<'_>) {
    // A guessed pipeline's layout comes from its draw, not from a state the warm can rebuild: only
    // a described pipeline (its stage hashes known) is recorded.
    if !is_hash(vs) {
        return;
    }
    record_line_once(&render_line(vs, ps.filter(|p| is_hash(p)), d));
}

/// Appends `line` once (the file is read once per process; a killed run's half line is skipped by
/// the readers).
fn record_line_once(line: &str) {
    use std::sync::Mutex;
    static SEEN: Mutex<Option<std::collections::HashSet<String>>> = Mutex::new(None);
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let seen = seen.get_or_insert_with(|| {
        let mut set = std::collections::HashSet::new();
        if let Some(path) = record_file() {
            if let Ok(text) = std::fs::read_to_string(&path) {
                for l in text.lines() {
                    set.insert(l.trim().to_owned());
                }
            }
        }
        set
    });
    if !seen.insert(line.to_owned()) {
        return;
    }
    let Some(path) = record_file() else { return };
    let _ = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .and_then(|mut f| f.write_all(format!("{line}\n").as_bytes()));
}

/// The compute pipeline hashes in `file`, in order, deduplicated.
pub fn records(file: &Path) -> Vec<String> {
    let Ok(text) = std::fs::read_to_string(file) else {
        return Vec::new();
    };
    let mut seen = std::collections::HashSet::new();
    text.lines()
        .filter_map(|l| l.trim().strip_prefix("compute "))
        .map(str::trim)
        .filter(|h| is_hash(h))
        .filter(|h| seen.insert((*h).to_owned()))
        .map(str::to_owned)
        .collect()
}

fn is_hash(h: &str) -> bool {
    h.len() == 16 && h.bytes().all(|b| b.is_ascii_hexdigit())
}

/// One render pipeline's record, as [`record_render`] wrote it: values are indices into the lists
/// above, and the warm builds the pipeline from them.
#[derive(Clone, Debug, PartialEq)]
pub struct RenderRecord {
    pub vs: String,
    pub ps: Option<String>,
    pub attrs: Vec<(usize, usize, usize)>,
    pub streams: Vec<(usize, usize, bool)>,
    pub color: Vec<usize>,
    pub depth: Option<usize>,
    pub depth_test: Option<(bool, usize)>,
    pub cull: usize,
    /// Per target: the blend scales and ops (six values) or `None`, and the write mask.
    pub color_state: Vec<(Option<[usize; 6]>, usize)>,
    pub dual: bool,
    /// Read mask, write mask, then the front and the back face: fail, depth fail, pass, compare.
    pub stencil: Option<[usize; 10]>,
    pub raster: (bool, bool, bool, f32, f32, f32),
}

/// The render pipeline records in `file`: a line that does not parse is skipped (a half-written
/// one from a killed run), and the same record twice is kept once.
pub fn renders(file: &Path) -> Vec<RenderRecord> {
    let Ok(text) = std::fs::read_to_string(file) else {
        return Vec::new();
    };
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    for line in text.lines() {
        let Some(r) = parse_render(line.trim()) else { continue };
        let key = format!("{r:?}");
        if seen.insert(key) {
            out.push(r);
        }
    }
    out
}

fn field<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    line.split_whitespace()
        .find_map(|kv| kv.strip_prefix(key)?.strip_prefix('='))
}

fn parse_render(line: &str) -> Option<RenderRecord> {
    let rest = line.strip_prefix("render ")?;
    let vs = field(rest, "vs")?;
    if !is_hash(vs) {
        return None;
    }
    let ps = field(rest, "ps").filter(|p| is_hash(p)).map(str::to_owned);
    let ints = |text: &str| -> Option<Vec<usize>> {
        if text.is_empty() {
            return Some(Vec::new());
        }
        text.split(',').map(|t| t.trim().parse::<usize>().ok()).collect()
    };
    let mut attrs = Vec::new();
    for t in field(rest, "attrs")?.split(';').filter(|t| !t.is_empty()) {
        let v = ints(t)?;
        if v.len() != 3 {
            return None;
        }
        attrs.push((v[0], v[1], v[2]));
    }
    let mut streams = Vec::new();
    for t in field(rest, "streams")?.split(';').filter(|t| !t.is_empty()) {
        let v = ints(t)?;
        if v.len() != 3 {
            return None;
        }
        streams.push((v[0], v[1], v[2] != 0));
    }
    let color = ints(field(rest, "color")?)?;
    let depth = match field(rest, "depth")? {
        "-" => None,
        d => Some(d.parse().ok()?),
    };
    let depth_test = match field(rest, "dt")? {
        "-" => None,
        t => {
            let v = ints(t)?;
            (v.len() == 2).then(|| (v[0] != 0, v[1]))
        }
    };
    let cull = field(rest, "cull")?.parse().ok()?;
    let mut color_state = Vec::new();
    for t in field(rest, "cs")?.split(';').filter(|t| !t.is_empty()) {
        // The blend's six codes then the mask: the last comma is the mask's.
        let (blend, mask) = t.rsplit_once(',')?;
        let blend = if blend == "-" {
            None
        } else {
            let v = ints(blend)?;
            if v.len() != 6 {
                return None;
            }
            Some([v[0], v[1], v[2], v[3], v[4], v[5]])
        };
        color_state.push((blend, mask.parse().ok()?));
    }
    let dual = field(rest, "dual")? != "0";
    let stencil = match field(rest, "st")? {
        "-" => None,
        t => {
            let v = ints(t)?;
            if v.len() != 10 {
                return None;
            }
            let mut a = [0usize; 10];
            a.copy_from_slice(&v);
            Some(a)
        }
    };
    let r = field(rest, "raster")?.split(',').collect::<Vec<_>>();
    if r.len() != 6 {
        return None;
    }
    let bit = |s: &str| s == "1";
    // A code one of the lists does not hold is a record from another build (an enum changed):
    // skipped, rather than making a different pipeline.
    let known = attrs.iter().all(|&(f, _, _)| f < VERTEX_FORMATS.len())
        && color.iter().all(|&i| i < FORMATS.len())
        && depth.is_none_or(|i| i < FORMATS.len())
        && depth_test.is_none_or(|(_, c)| c < COMPARES.len())
        && cull < CULLS.len()
        && color_state.iter().all(|(b, m)| {
            *m < 16
                && b.is_none_or(|b| {
                    b[0] < BLEND_FACTORS.len()
                        && b[1] < BLEND_FACTORS.len()
                        && b[2] < BLEND_OPS.len()
                        && b[3] < BLEND_FACTORS.len()
                        && b[4] < BLEND_FACTORS.len()
                        && b[5] < BLEND_OPS.len()
                })
        })
        && stencil.is_none_or(|s| {
            s[0] < 256
                && s[1] < 256
                && s[2] < STENCIL_OPS.len()
                && s[3] < STENCIL_OPS.len()
                && s[4] < STENCIL_OPS.len()
                && s[5] < COMPARES.len()
                && s[6] < STENCIL_OPS.len()
                && s[7] < STENCIL_OPS.len()
                && s[8] < STENCIL_OPS.len()
                && s[9] < COMPARES.len()
        });
    if !known {
        return None;
    }
    Some(RenderRecord {
        vs: vs.to_owned(),
        ps,
        attrs,
        streams,
        color,
        depth,
        depth_test,
        cull,
        color_state,
        dual,
        stencil,
        raster: (bit(r[0]), bit(r[1]), bit(r[2]), r[3].parse().ok()?, r[4].parse().ok()?, r[5].parse().ok()?),
    })
}

/// What `RenderRecord` needs to make the pipeline: the DXIL and layouts of its stages, and the
/// typed state.
pub struct RenderDesc {
    pub vs: Vec<u8>,
    pub ps: Option<Vec<u8>>,
    pub vs_layout: Option<victory_backend::backend::RootLayout>,
    pub ps_layout: Option<victory_backend::backend::RootLayout>,
    pub attributes: Vec<VertexAttr>,
    pub streams: Vec<VertexStream>,
    pub color: Vec<Format>,
    pub depth: Option<Format>,
    pub depth_test: Option<(bool, Compare)>,
    pub cull: Cull,
    pub color_state: Vec<ColorState>,
    pub dual_source: bool,
    pub stencil: Option<StencilState>,
    pub raster: Raster,
}

impl RenderRecord {
    /// The typed pipeline from its record, with the translated stages' DXIL; `None` when a code in
    /// the record is not one the run's lists know (a changed enum order: the record is skipped).
    pub fn desc(&self, vs: Vec<u8>, ps: Option<Vec<u8>>, vs_layout: Option<victory_backend::backend::RootLayout>, ps_layout: Option<victory_backend::backend::RootLayout>) -> Option<RenderDesc> {
        let attributes = self
            .attrs
            .iter()
            .map(|&(f, s, o)| Some(VertexAttr { format: pick(VERTEX_FORMATS, f)?, slot: s, offset: o }))
            .collect::<Option<Vec<_>>>()?;
        let streams = self
            .streams
            .iter()
            .map(|&(s, stride, per)| Some(VertexStream { slot: s, stride, per_instance: per }))
            .collect::<Option<Vec<_>>>()?;
        let color = self.color.iter().map(|&i| pick(FORMATS, i)).collect::<Option<Vec<_>>>()?;
        let depth = match self.depth {
            Some(i) => Some(pick(FORMATS, i)?),
            None => None,
        };
        let depth_test = match self.depth_test {
            Some((w, c)) => Some((w, pick(COMPARES, c)?)),
            None => None,
        };
        let color_state = self
            .color_state
            .iter()
            .map(|&(blend, mask)| {
                let blend = match blend {
                    Some(b) => Some(Blend {
                        src: pick(BLEND_FACTORS, b[0])?,
                        dst: pick(BLEND_FACTORS, b[1])?,
                        op: pick(BLEND_OPS, b[2])?,
                        src_alpha: pick(BLEND_FACTORS, b[3])?,
                        dst_alpha: pick(BLEND_FACTORS, b[4])?,
                        op_alpha: pick(BLEND_OPS, b[5])?,
                    }),
                    None => None,
                };
                Some(ColorState { blend, write_mask: mask as u8 })
            })
            .collect::<Option<Vec<_>>>()?;
        let stencil = match self.stencil {
            Some(s) => Some(StencilState {
                read_mask: s[0] as u8,
                write_mask: s[1] as u8,
                front: StencilFace {
                    fail: pick(STENCIL_OPS, s[2])?,
                    depth_fail: pick(STENCIL_OPS, s[3])?,
                    pass: pick(STENCIL_OPS, s[4])?,
                    compare: pick(COMPARES, s[5])?,
                },
                back: StencilFace {
                    fail: pick(STENCIL_OPS, s[6])?,
                    depth_fail: pick(STENCIL_OPS, s[7])?,
                    pass: pick(STENCIL_OPS, s[8])?,
                    compare: pick(COMPARES, s[9])?,
                },
            }),
            None => None,
        };
        Some(RenderDesc {
            vs,
            ps,
            vs_layout,
            ps_layout,
            attributes,
            streams,
            color,
            depth,
            depth_test,
            cull: pick(CULLS, self.cull)?,
            color_state,
            dual_source: self.dual,
            stencil,
            raster: Raster {
                front_ccw: self.raster.0,
                wireframe: self.raster.1,
                depth_clip: self.raster.2,
                depth_bias: (self.raster.3, self.raster.4, self.raster.5),
            },
        })
    }
}

/// [`warm`] over a Metal device of this process: the warm step's entry point.
#[cfg(target_os = "macos")]
pub fn warm_pipelines(
    containers: &Path,
    computes: Vec<String>,
    renders: Vec<RenderRecord>,
) -> Result<(usize, usize, Vec<String>), String> {
    let metal = victory_metal::metal::Metal::new()?;
    let r = warm::warm(&metal, containers, computes, renders);
    // Dropped here, which writes the archive back.
    drop(metal);
    Ok(r)
}

#[cfg(target_os = "macos")]
mod warm {
    use super::*;
    use std::time::{Duration, Instant};
    use victory_backend::backend::ComputeBackend;
    use victory_backend::resources::GraphicsBackend;

    /// How long the whole warm may take, and how long one compile may be outstanding before it
    /// is given up on (a compile that hangs would hold the warm for ever).
    const WARM_LIMIT: Duration = Duration::from_secs(1800);
    const COMPILE_LIMIT: Duration = Duration::from_secs(300);

    struct Pending {
        hash: String,
        started: Instant,
        kind: Kind,
    }

    enum Kind {
        Compute { dxil: Vec<u8>, layout: Option<victory_backend::backend::RootLayout> },
        Render(Box<RenderDesc>),
    }

    /// Compiles the recorded pipelines whose containers are in `containers` into `metal`'s
    /// pipeline archive. Every compile is started with a zero wait, so Metal compiles them side by
    /// side, and the list is walked again until each is done, refused or past [`COMPILE_LIMIT`].
    pub fn warm(
        metal: &victory_metal::metal::Metal,
        containers: &Path,
        computes: Vec<String>,
        renders: Vec<RenderRecord>,
    ) -> (usize, usize, Vec<String>) {
        let mut reasons = Vec::new();
        let mut waiting = Vec::new();
        let total = computes.len() + renders.len();
        let translate = |hash: &str| -> Result<victory_shader::emit::HostShader, String> {
            let container = std::fs::read(containers.join(hash))
                .map_err(|_| format!("{hash}: no container kept"))?;
            crate::native::shaders::translate(&container)
        };
        for hash in computes {
            match translate(&hash) {
                Ok(shader) => {
                    let layout = crate::native::list::Binding::of(&shader).layout();
                    waiting.push(Pending {
                        hash,
                        started: Instant::now(),
                        kind: Kind::Compute { dxil: shader.dxil.clone(), layout },
                    });
                }
                Err(e) => reasons.push(format!("{hash}: {e}")),
            }
        }
        for record in renders {
            let vs = match translate(&record.vs) {
                Ok(s) => s,
                Err(e) => {
                    reasons.push(e);
                    continue;
                }
            };
            let ps = match record.ps.as_deref().map(&translate).transpose() {
                Ok(p) => p,
                Err(e) => {
                    reasons.push(e);
                    continue;
                }
            };
            let vs_layout = crate::native::list::Binding::of(&vs).layout();
            let ps_layout = ps.as_ref().and_then(|p| crate::native::list::Binding::of(p).layout());
            let (ps_dxil, ps_layout) = (ps.map(|p| p.dxil.clone()), ps_layout);
            match record.desc(vs.dxil.clone(), ps_dxil, vs_layout, ps_layout) {
                Some(desc) => waiting.push(Pending {
                    hash: record.ps.clone().unwrap_or_else(|| record.vs.clone()),
                    started: Instant::now(),
                    kind: Kind::Render(Box::new(desc)),
                }),
                None => reasons.push(format!("{}: a format or state the lists do not know", record.vs)),
            }
        }
        let began = Instant::now();
        let mut made = 0usize;
        while !waiting.is_empty() && began.elapsed() < WARM_LIMIT {
            let mut still = Vec::new();
            for p in waiting {
                let attempt = match &p.kind {
                    Kind::Compute { dxil, layout } => metal
                        .create_compute_pipeline_within(dxil, layout.as_ref(), Duration::ZERO)
                        .map(|m| m.map(|_| ())),
                    Kind::Render(d) => metal
                        .create_render_pipeline_within(
                            &RenderPipelineDesc {
                                vs: &d.vs,
                                ps: d.ps.as_deref(),
                                vs_layout: d.vs_layout.as_ref(),
                                ps_layout: d.ps_layout.as_ref(),
                                attributes: &d.attributes,
                                streams: &d.streams,
                                color: &d.color,
                                depth: d.depth,
                                depth_test: d.depth_test,
                                cull: d.cull,
                                color_state: &d.color_state,
                                dual_source: d.dual_source,
                                stencil: d.stencil,
                                raster: d.raster,
                            },
                            Duration::ZERO,
                        )
                        .map(|m| m.map(|_| ())),
                };
                match attempt {
                    Ok(Some(())) => made += 1,
                    Ok(None) if p.started.elapsed() < COMPILE_LIMIT => still.push(p),
                    Ok(None) => reasons.push(format!("{}: still compiling after {COMPILE_LIMIT:?}", p.hash)),
                    Err(e) => reasons.push(format!("{}: {e}", p.hash)),
                }
            }
            waiting = still;
            if !waiting.is_empty() {
                std::thread::sleep(Duration::from_millis(20));
            }
        }
        for p in &waiting {
            reasons.push(format!("{}: not compiled within {WARM_LIMIT:?}", p.hash));
        }
        (made, total.saturating_sub(made), reasons)
    }
}

#[cfg(test)]
mod tests {
    use super::{compute_line, record_compute, records, renders};

    /// A record is one `compute <hash>` line, written once, and a half-written or foreign line is
    /// skipped; the warm step reads back exactly the pipelines the run made.
    #[test]
    fn recorded_pipelines_are_read_back_once_each() {
        let dir = std::env::temp_dir().join(format!("victory-pipelines-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("pipelines.txt");
        let mut text = String::new();
        for h in ["0123456789abcdef", "0123456789abcdef", "fedcba9876543210"] {
            text.push_str(&compute_line(h));
            text.push('\n');
        }
        text.push_str("render vs=0123\n");
        text.push_str("compute 0123\n");
        std::fs::write(&file, text).unwrap();
        assert_eq!(records(&file), ["0123456789abcdef", "fedcba9876543210"]);
        assert!(records(&dir.join("none.txt")).is_empty());
        assert!(renders(&file).is_empty(), "a half-written render line is skipped");
        let _ = record_compute;
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A render pipeline's record reads back as the same state: the formats, the blend, the depth
    /// test, the stencil and the raster, and a record whose code is not one the lists hold is
    /// skipped rather than making a different pipeline.
    #[test]
    fn a_render_pipeline_record_reads_back_as_its_state() {
        use super::*;
        let d = RenderPipelineDesc {
            vs: &[1],
            ps: Some(&[2]),
            vs_layout: None,
            ps_layout: None,
            attributes: &[
                VertexAttr { format: VertexFormat::Float3, slot: 0, offset: 0 },
                VertexAttr { format: VertexFormat::Unorm8x4, slot: 0, offset: 12 },
            ],
            streams: &[VertexStream { slot: 0, stride: 32, per_instance: false }],
            color: &[Format::Rgba16Float, Format::Rgba8Unorm],
            depth: Some(Format::D32Float),
            depth_test: Some((true, Compare::LessEqual)),
            cull: Cull::Back,
            color_state: &[
                ColorState {
                    blend: Some(Blend {
                        src: BlendFactor::SrcAlpha,
                        dst: BlendFactor::InvSrcAlpha,
                        op: BlendOp::Add,
                        src_alpha: BlendFactor::One,
                        dst_alpha: BlendFactor::Zero,
                        op_alpha: BlendOp::Max,
                    }),
                    write_mask: 0x7,
                },
                ColorState::default(),
            ],
            dual_source: true,
            stencil: Some(StencilState {
                read_mask: 0xff,
                write_mask: 0x1,
                front: StencilFace { fail: StencilOp::Keep, depth_fail: StencilOp::Replace, pass: StencilOp::IncrementClamp, compare: Compare::Greater },
                back: StencilFace { fail: StencilOp::Zero, depth_fail: StencilOp::Keep, pass: StencilOp::DecrementClamp, compare: Compare::NotEqual },
            }),
            raster: Raster { front_ccw: true, wireframe: false, depth_clip: true, depth_bias: (1.5, -2.0, 3.25) },
        };
        // Through the real recorder and reader, in a cache folder of this test's own.
        let dir = std::env::temp_dir().join(format!("victory-render-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // `record_render` goes through `record_file`, which needs the shader cache; write the
        // line with the same formatter by recording into a file of our own.
        let text = super::render_line("0123456789abcdef", Some("fedcba9876543210"), &d);
        std::fs::write(dir.join("pipelines.txt"), &text).unwrap();
        let got = renders(&dir.join("pipelines.txt"));
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].vs, "0123456789abcdef");
        assert_eq!(got[0].ps.as_deref(), Some("fedcba9876543210"));
        assert_eq!(got[0].color.len(), 2);
        assert_eq!(got[0].color_state[0].1, 0x7);
        assert_eq!(got[0].raster.5, 3.25);
        assert_eq!(got[0].stencil.unwrap()[2], code(STENCIL_OPS, StencilOp::Keep));
        let back = got[0].desc(vec![1], Some(vec![2]), None, None).expect("a known state");
        assert_eq!(back.color, [Format::Rgba16Float, Format::Rgba8Unorm]);
        assert_eq!(back.depth_test, Some((true, Compare::LessEqual)));
        assert_eq!(back.cull, Cull::Back);
        assert_eq!(back.streams[0].stride, 32);
        assert_eq!(back.raster.depth_bias, (1.5, -2.0, 3.25));
        assert!(back.stencil.is_some());
        // A code one of the lists does not hold skips the record.
        let bad = text.replace("cull=2", "cull=9");
        std::fs::write(dir.join("bad.txt"), bad).unwrap();
        assert!(renders(&dir.join("bad.txt")).is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(all(test, target_os = "macos"))]
mod warm_tests {
    /// The warm step compiles a recorded compute pipeline's container into Metal's archive: the
    /// container is translated (the pass the warm reads) and the pipeline made, so a run finds it
    /// in the archive instead of compiling it for 20 to 52 s mid-frame.
    #[test]
    fn a_recorded_compute_pipeline_is_compiled_by_the_warm() {
        if !std::path::Path::new(victory_metal::msc::DEFAULT_DYLIB).exists()
            && std::env::var_os("VICTORY_MSC_DYLIB").is_none()
        {
            eprintln!("skipped: Metal Shader Converter not installed");
            return;
        }
        let container = crate::pipeline::test_compute_container(&[0xBF81_0000], &[], 7);
        let hash = blake3::hash(&container).to_hex()[..16].to_owned();
        let dir = std::env::temp_dir().join(format!("victory-warm-{}", std::process::id()));
        let containers = dir.join("containers");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&containers).unwrap();
        std::fs::write(containers.join(&hash), &container).unwrap();
        let _ = victory_metal::disk::use_dir(dir.join("metal"));
        let (made, lost, reasons) = super::warm_pipelines(&containers, vec![hash], Vec::new()).unwrap();
        assert_eq!((made, lost), (1, 0), "{reasons:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
