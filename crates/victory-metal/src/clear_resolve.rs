//! Rectangle clears and ResolveSubresource planning.

#[cfg(windows)]
mod encode;
#[cfg(any(windows, test))]
mod view_cache;
#[cfg(windows)]
pub use encode::ClearResolve;
#[cfg(windows)]
pub use view_cache::{
    ResolveCacheStats, drain as drain_resolve_cache, forget_parent as forget_resolve_views,
    stats as resolve_cache_stats,
};

#[derive(Clone, Copy, Debug)]
pub enum ClearValue {
    Color([f32; 4]),
    DepthStencil {
        depth: Option<f32>,
        stencil: Option<u8>,
    },
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
struct RenderKey {
    color_format: u32,
    depth_format: u32,
    stencil_format: u32,
    samples: u8,
    fragment: Option<&'static str>,
}

/// What a rectangle clear draws with.
#[derive(Debug, PartialEq, Eq)]
struct ClearKey {
    render: RenderKey,
    /// Depth and stencil writes, for a depth/stencil clear.
    depth_stencil: Option<(bool, bool)>,
}

/// Colour formats the warm-up builds clear pipelines for: RGBA8 and BGRA8
/// (and their sRGB forms), RGB10A2, RGBA16Float and RG11B10Float.
const WARM_COLORS: [u32; 7] = [70, 71, 80, 81, 90, 115, 92];
/// Depth32Float and Depth32Float_Stencil8.
const WARM_DEPTHS: [u32; 2] = [252, 260];
const WARM_SAMPLES: [u8; 2] = [1, 4];

/// What `ClearResolve::warm` builds when the backend starts.
#[derive(Default)]
struct WarmPlan {
    render: Vec<RenderKey>,
    depth_stencil: Vec<(bool, bool)>,
    compute: Vec<&'static str>,
}

impl WarmPlan {
    fn common() -> Self {
        let mut plan = Self::default();
        let mut add = |key: Option<ClearKey>| {
            let Some(key) = key else { return };
            if !plan.render.contains(&key.render) {
                plan.render.push(key.render);
            }
            if let Some(ds) = key.depth_stencil
                && !plan.depth_stencil.contains(&ds)
            {
                plan.depth_stencil.push(ds);
            }
        };
        for format in WARM_COLORS {
            for samples in WARM_SAMPLES {
                add(clear_key(format, samples, ClearValue::Color([0.0; 4])).ok().flatten());
            }
        }
        for format in WARM_DEPTHS {
            for samples in WARM_SAMPLES {
                for (depth, stencil) in [(Some(1.0), None), (Some(1.0), Some(0)), (None, Some(0))] {
                    let value = ClearValue::DepthStencil { depth, stencil };
                    add(clear_key(format, samples, value).ok().flatten());
                }
            }
            add(Some(ClearKey { render: resolve_depth_key(format), depth_stencil: Some((true, false)) }));
        }
        plan.compute = [ColorKind::Float, ColorKind::Uint, ColorKind::Sint].map(resolve_function).into();
        plan
    }
}

/// The pipeline key and depth/stencil writes of a rectangle clear of a
/// `format` target (`None`: nothing to clear).
fn clear_key(format: u32, samples: u8, value: ClearValue) -> Result<Option<ClearKey>, String> {
    let planes = depth_planes(format);
    let mut render = RenderKey {
        color_format: 0,
        depth_format: 0,
        stencil_format: 0,
        samples,
        fragment: None,
    };
    let depth_stencil = match value {
        ClearValue::Color(_) => {
            if planes != [false; 2] {
                return Err("color clear requires a color attachment".into());
            }
            render.color_format = format;
            render.fragment = Some(match color_kind(format) {
                ColorKind::Float => "clear_fs_float",
                ColorKind::Uint => "clear_fs_uint",
                ColorKind::Sint => "clear_fs_sint",
            });
            None
        }
        ClearValue::DepthStencil { depth, stencil } => {
            let depth = depth.is_some() && planes[0];
            let stencil = stencil.is_some() && planes[1];
            if !depth && !stencil {
                return Ok(None);
            }
            // Both planes of a packed target are attached, cleared or not.
            render.depth_format = if planes[0] { format } else { 0 };
            render.stencil_format = if planes[1] { format } else { 0 };
            render.fragment = depth.then_some("clear_fs_depth");
            Some((depth, stencil))
        }
    };
    Ok(Some(ClearKey { render, depth_stencil }))
}

/// The depth resolve's pipeline: a packed target keeps its stencil attached.
fn resolve_depth_key(format: u32) -> RenderKey {
    RenderKey {
        color_format: 0,
        depth_format: format,
        stencil_format: if depth_planes(format)[1] { format } else { 0 },
        samples: 1,
        fragment: Some("resolve_depth_fs"),
    }
}

fn resolve_function(kind: ColorKind) -> &'static str {
    match kind {
        ColorKind::Float => "resolve_avg_float",
        ColorKind::Uint => "resolve_sample0_uint",
        ColorKind::Sint => "resolve_sample0_sint",
    }
}

/// A D3D12 rectangle with an exclusive right and bottom edge.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ClearRect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClearScissor {
    x: u32,
    y: u32,
    width: u32,
    height: u32,
}

impl ClearScissor {
    /// Whether the rectangle covers a `width` x `height` subresource whole.
    pub fn covers(&self, [width, height]: [u32; 2]) -> bool {
        self.x == 0 && self.y == 0 && self.width >= width && self.height >= height
    }
}

pub fn clear_scissors(rects: &[ClearRect], [width, height]: [u32; 2]) -> Vec<ClearScissor> {
    rects
        .iter()
        .filter_map(|r| {
            let x = (r.left.max(0) as u32).min(width);
            let y = (r.top.max(0) as u32).min(height);
            let right = (r.right.max(0) as u32).min(width);
            let bottom = (r.bottom.max(0) as u32).min(height);
            (right > x && bottom > y).then(|| ClearScissor {
                x,
                y,
                width: right - x,
                height: bottom - y,
            })
        })
        .collect()
}

#[derive(Clone, Copy, Debug)]
pub struct ResolveTexture {
    pub size: [u32; 2],
    pub mips: u32,
    pub slices: u32,
    pub samples: u32,
    pub format: u32,
    pub renderable: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ColorKind {
    Float,
    Uint,
    Sint,
}

fn color_kind(format: u32) -> ColorKind {
    match format {
        // Metal R, RG, RGBA and RGB10A2 unsigned integer formats.
        13 | 23 | 33 | 53 | 63 | 73 | 91 | 103 | 113 | 123 => ColorKind::Uint,
        14 | 24 | 34 | 54 | 64 | 74 | 104 | 114 | 124 => ColorKind::Sint,
        _ => ColorKind::Float,
    }
}

fn depth_planes(format: u32) -> [bool; 2] {
    // Depth16, Depth32, Depth24_Stencil8, Depth32_Stencil8, and stencil views.
    match format {
        250 | 252 => [true, false],
        255 | 260 => [true, true],
        253 | 261 | 262 => [false, true],
        _ => [false, false],
    }
}

fn resolve_color_bytes(format: u32) -> Option<u8> {
    // Uncompressed MSAA color formats, grouped by Metal view width.
    match format {
        1 | 10..=14 => Some(1),
        20 | 22..=25 | 30..=34 | 40..=43 => Some(2),
        53..=55 | 60 | 62..=65 | 70..=74 | 80..=81 | 90..=94 => Some(4),
        103..=105 | 110 | 112..=115 => Some(8),
        123..=125 => Some(16),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ResolvePath {
    Depth,
    Hardware,
    HardwareThenBlit,
    ComputeThenBlit(ColorKind),
}

/// A validated resolve of the overlapping area of two 2D subresources.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResolvePlan {
    src_slice: u16,
    dst_level: u16,
    dst_slice: u16,
    src_size: [u32; 2],
    dst_size: [u32; 2],
    extent: [u32; 2],
    format: u32,
    path: ResolvePath,
}

impl ResolvePlan {
    pub fn new(
        src: ResolveTexture,
        src_sub: u32,
        dst: ResolveTexture,
        dst_sub: u32,
        format: u32,
    ) -> Option<Self> {
        if src.samples <= 1
            || dst.samples != 1
            || src.mips != 1
            || !src.renderable
            || src.size.contains(&0)
            || dst.size.contains(&0)
        {
            return None;
        }
        let (_, src_slice) = subresource(src, src_sub)?;
        let (dst_level, dst_slice) = subresource(dst, dst_sub)?;
        let dst_size = dst
            .size
            .map(|axis| axis.checked_shr(dst_level.into()).unwrap_or(0).max(1));
        let extent = std::array::from_fn(|axis| src.size[axis].min(dst_size[axis]));
        let path = if depth_planes(format)[0] {
            if src.format != format || dst.format != format || !dst.renderable {
                return None;
            }
            ResolvePath::Depth
        } else {
            let width = resolve_color_bytes(format)?;
            if resolve_color_bytes(src.format) != Some(width)
                || resolve_color_bytes(dst.format) != Some(width)
            {
                return None;
            }
            match color_kind(format) {
                // Apple7 cannot resolve R32Float, RG32Float, or RGBA32Float in hardware.
                ColorKind::Float if !matches!(format, 55 | 105 | 125) => {
                    if src.size == dst_size && dst.renderable {
                        ResolvePath::Hardware
                    } else {
                        ResolvePath::HardwareThenBlit
                    }
                }
                kind => ResolvePath::ComputeThenBlit(kind),
            }
        };
        Some(Self {
            src_slice,
            dst_level,
            dst_slice,
            src_size: src.size,
            dst_size,
            extent,
            format,
            path,
        })
    }

    pub fn src_slice(&self) -> u16 {
        self.src_slice
    }

    pub fn dst_subresource(&self) -> (u16, u16) {
        (self.dst_level, self.dst_slice)
    }

    /// Depth planes needed for the resolve. A partial resolve loads destination
    /// depth, and a packed depth/stencil target always preserves its stencil.
    pub fn depth_reads(&self) -> Option<[bool; 2]> {
        (self.path == ResolvePath::Depth)
            .then(|| [self.extent != self.dst_size, depth_planes(self.format)[1]])
    }

    pub fn encoders(&self) -> usize {
        match self.path {
            ResolvePath::Depth | ResolvePath::Hardware => 1,
            ResolvePath::HardwareThenBlit | ResolvePath::ComputeThenBlit(_) => 2,
        }
    }
}

fn subresource(texture: ResolveTexture, index: u32) -> Option<(u16, u16)> {
    let slice = index.checked_div(texture.mips)?;
    if slice >= texture.slices {
        return None;
    }
    Some((
        u16::try_from(index % texture.mips).ok()?,
        u16::try_from(slice).ok()?,
    ))
}

#[cfg(test)]
mod tests;
