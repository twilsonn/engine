//! Volumetric clouds, spread over frames (Bauer, "Creating the Atmospheric
//! World of Red Dead Redemption 2", SIGGRAPH 2019, slides 51-56).
//!
//! Marching the cloud layer for every sky pixel every frame cost ~2.6 ms at
//! 720p. Instead, before the scene pass:
//!
//! 1. `cloud_march` marches half the pixels of a quarter-resolution grid
//!    (W/2 x H/2), a checkerboard that alternates every frame, so each grid
//!    pixel gets a fresh ray every two frames (RDR2's sampling). Its ray lands
//!    on each of the grid pixel's four screen pixels in turn (`vc_sub_px`), so
//!    each screen pixel gets one every eight frames, at a blue-noise point in
//!    it and a blue-noise start offset along the march, new every frame. The
//!    old scheme marched one pixel of each 4x4 block a frame: fresh every
//!    sixteen frames, with fifteen in sixteen of the screen history or a
//!    stretch of samples 4 pixels apart (blocky edges, trails and flicker).
//! 2. `cloud_resolve` updates a full-resolution history (ping-pong). RDR2
//!    keeps it at the quarter resolution it marches at; upscaled, that capped
//!    the error above the bar in every view but midday (results/T3.md). Each
//!    pixel fetches (bicubic) where its cloud was last frame, the wind's drift
//!    included, at its own cloud's distance, and compares it with a box of
//!    this frame's rays nearby at that distance, in a tonemapped YCoCg space.
//!    The pixel a ray landed on averages it in as a running mean of the rays
//!    its history holds; the others keep their history unless it lies well
//!    outside the box. A pixel with no history starts from this frame's
//!    rays, read 4-tap (RDR2's upscale, depth-aware: `vc_estimate`). The
//!    history keeps each pixel's cloud distance beside it, so near and far
//!    clouds (a plane in the layer) never blend.
//!
//! The sky pass then samples the resolved texture (bicubic) instead of
//! marching. All three are entry points of the procedural sky shader, so
//! they share its uniforms, LUTs and noise (group 0); this module owns group
//! 1, the temporal targets.
//!
//! 3. `cloud_shadow` marches the clouds' transmittance toward the sun into a
//!    top-down map round the camera ([`CloudShadowMap`]), and
//!    `cloud_shadow_blur` blurs it (RDR2 slide 56) into the map the ground's
//!    cloud shadow reads (lighting group 1).
//!
//! Geometry still draws over the clouds, as it does over the sky: clouds in
//! front of buildings need the scene's depth, which is a later step.

use super::lazy_pipeline::LazyRenderPipeline;
use super::Renderer;

/// rgb = light scattered toward the camera, a = transmittance.
const COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Distance to the cloud (m), for reprojection: f32, as it reaches 30 km.
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;
/// The fresh samples a history pixel holds (`vc_conf`), 0 up to
/// 1 / BLEND - 1: f16 keeps the fractions the decay leaves.
const CONFIDENCE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R16Float;
/// Weight of a fresh sample in a history that agrees with its neighbourhood,
/// while the view holds still: a running mean of up to 15 rays, some 120
/// frames at a ray every eight frames a pixel. A pixel's per-frame change is
/// this weight times its ray's noise, so it sets the flicker: at 1/8, sunset
/// flicker 0.100, at 1/16 0.070, at 1/32 0.053. But each frame's drift
/// resamples the history, which softens it the longer it lives (midday error
/// 0.35 / 0.46 / 0.53), and below 1/16 an f16 history stalls (an update
/// under half its step rounds away).
const BLEND: f32 = 1.0 / 16.0;
/// The same weight once the history moves on screen (a turning camera): each
/// fetch then resamples it, and a slow weight trailed dark smears behind
/// clouds. Turning error at 0.2 / 0.3 / 0.5 / 1: 0.89 / 0.78 / 0.68 / 0.69,
/// the flicker while turning lowest at 0.5.
const BLEND_MOVING: f32 = 0.5;

/// `CloudTemporal` in the procedural sky shader.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct CloudTemporalUniforms {
    pub(super) prev_right: [f32; 4],
    pub(super) prev_up: [f32; 4],
    pub(super) prev_forward: [f32; 4],
    /// x = frame index, y = 1 when the history is usable, z = blend weight
    /// while still, w = blend weight while the history moves.
    pub(super) params: [f32; 4],
    /// xy = how far the wind carried the clouds since the history's frame
    /// ([`drift_step`]), zw unused.
    pub(super) drift: [f32; 4],
}

/// Texels a side of the cloud shadow map (`CLOUD_SHADOW_SIZE` in the sky
/// shader).
pub(super) const SHADOW_MAP_SIZE: u32 = 256;
/// Metres of the band's base the map spans (`CLOUD_SHADOW_EXTENT`): 31 m a
/// texel, finer than the clouds' noise (78 m), and 4 km of shadow each way.
pub(super) const SHADOW_MAP_EXTENT: f32 = 8000.0;
/// Transmittance toward the sun, 1 = no cloud.
const SHADOW_MAP_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R16Float;
/// The band's base is 40% of its thickness below the deck height
/// (`vc_base` in the sky shader).
const BAND_BELOW_DECK: f32 = 0.4;

/// Profiler label of the shadow map's blur pass.
const SHADOW_BLUR_LABEL: &str = "cloud_shadow_blur";

/// Blurs the marched shadow map into the one the ground reads (RDR2 slide
/// 56): a 5x5 binomial, [1 4 6 4 1] / 16 each way, from 3x3 bilinear taps.
/// Unblurred, a shadow's edge was a staircase of 31 m texels, and the
/// texels along it flickered as the clouds drifted through them.
const SHADOW_BLUR_WGSL: &str = "
@group(0) @binding(0) var src_map: texture_2d<f32>;
@group(0) @binding(1) var src_samp: sampler;

// Texels 1 and 2 to a side (weights 4 and 1) as one bilinear tap between them.
const BLUR_TAP: f32 = 1.2;
const BLUR_SIDE: f32 = 0.3125;
const BLUR_MIDDLE: f32 = 0.375;

@vertex
fn blur_vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let xy = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(xy * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn blur_fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let texel = 1.0 / vec2<f32>(textureDimensions(src_map));
    let uv = pos.xy * texel;
    let w = vec3<f32>(BLUR_SIDE, BLUR_MIDDLE, BLUR_SIDE);
    var sum = 0.0;
    for (var y = 0; y < 3; y = y + 1) {
        for (var x = 0; x < 3; x = x + 1) {
            let o = vec2<f32>(f32(x - 1), f32(y - 1)) * BLUR_TAP;
            sum = sum + w[x] * w[y] * textureSampleLevel(src_map, src_samp, uv + o * texel, 0.0).r;
        }
    }
    return vec4<f32>(sum, 0.0, 0.0, 1.0);
}
";

/// The clouds' shadow on the ground: their transmittance toward the sun, per
/// point of the band's base, round the camera. Drawn each frame the
/// volumetric clouds are, into `raw_view`, then blurred into `view`; the
/// lighting group binds `view`, so it lives as long as the renderer and
/// starts out clear (1 everywhere).
pub(super) struct CloudShadowMap {
    /// Kept for their views.
    _textures: [wgpu::Texture; 2],
    pub(super) view: wgpu::TextureView,
    /// What `cloud_shadow_fs` marches, before the blur.
    raw_view: wgpu::TextureView,
    /// Linear, clamped: the ground fades the shadow out before the edge.
    pub(super) sampler: wgpu::Sampler,
    blur_pipeline: wgpu::RenderPipeline,
    /// Binds `raw_view` for the blur.
    blur_bind_group: wgpu::BindGroup,
    /// World xz of the map's centre on the band's base, this frame.
    pub(super) origin: [f32; 2],
}

impl CloudShadowMap {
    pub(super) fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let size = wgpu::Extent3d { width: SHADOW_MAP_SIZE, height: SHADOW_MAP_SIZE, depth_or_array_layers: 1 };
        let map = |label: &'static str| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: SHADOW_MAP_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            })
        };
        let texture = map("cloud_shadow_map");
        let raw = map("cloud_shadow_map_raw");
        let one = half::f16::from_f32(1.0).to_le_bytes();
        let clear: Vec<u8> = one.iter().copied().cycle().take((SHADOW_MAP_SIZE * SHADOW_MAP_SIZE * 2) as usize).collect();
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &clear,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(SHADOW_MAP_SIZE * 2),
                rows_per_image: Some(SHADOW_MAP_SIZE),
            },
            size,
        );
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let raw_view = raw.create_view(&wgpu::TextureViewDescriptor::default());
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("cloud_shadow_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cloud_shadow_blur_shader"),
            source: wgpu::ShaderSource::Wgsl(SHADOW_BLUR_WGSL.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cloud_shadow_blur_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let blur_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cloud_shadow_blur_bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&raw_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&sampler) },
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cloud_shadow_blur_layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let blur_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("cloud_shadow_blur_pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("blur_vs"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("blur_fs"),
                targets: &[Some(SHADOW_MAP_FORMAT.into())],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        Self {
            _textures: [texture, raw],
            view,
            raw_view,
            sampler,
            blur_pipeline,
            blur_bind_group,
            origin: [0.0; 2],
        }
    }

    /// Blur the map just marched into `raw_view` into `view`.
    fn blur(&self, encoder: &mut wgpu::CommandEncoder, profiler: &mut crate::profiler::Profiler) {
        profiler.begin(SHADOW_BLUR_LABEL);
        {
            let ts = profiler.pass_timestamp_writes(SHADOW_BLUR_LABEL);
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(SHADOW_BLUR_LABEL),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::WHITE), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: ts,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.blur_pipeline);
            pass.set_bind_group(0, &self.blur_bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
        profiler.end(SHADOW_BLUR_LABEL);
    }
}

/// The map's centre for a camera at `cam` under a sun toward `sun`: where
/// the camera's sun ray crosses the band's base at `base_y`, so the ground in
/// view sits in its middle. Snapped to whole texels: a map that slid with the
/// camera would resample the clouds at new points each frame and its shadows
/// would shimmer. A sun on the horizon (no shadow anyway) keeps it over the
/// camera.
pub(super) fn shadow_map_origin(cam: [f32; 3], sun: [f32; 3], base_y: f32) -> [f32; 2] {
    let (mut x, mut z) = (cam[0], cam[2]);
    if sun[1] > 0.02 {
        let t = (base_y - cam[1]) / sun[1];
        x += sun[0] * t;
        z += sun[2] * t;
    }
    let texel = SHADOW_MAP_EXTENT / SHADOW_MAP_SIZE as f32;
    [(x / texel).round() * texel, (z / texel).round() * texel]
}

struct Targets {
    /// The history's size.
    size: (u32, u32),
    /// The march target's: a quarter of the history's width and half its height, or all of it
    /// for the reference ([`march_size`]).
    march_size: (u32, u32),
    /// Kept alive for their views.
    _textures: Vec<wgpu::Texture>,
    raw_view: wgpu::TextureView,
    raw_depth_view: wgpu::TextureView,
    history_views: [wgpu::TextureView; 2],
    /// Each history's sample count, written beside it.
    confidence_views: [wgpu::TextureView; 2],
    /// Each history's distance to its cloud (m, 0 = none), for the
    /// depth-aware box and upscale.
    depth_views: [wgpu::TextureView; 2],
    /// `bind_groups[i]` binds history `i` as `vc_hist` (and its count as
    /// `vc_conf`): the resolve reads
    /// the one it does not write, the sky the one just written.
    bind_groups: [wgpu::BindGroup; 2],
}

pub(super) struct VolumetricClouds {
    pub(super) bgl: wgpu::BindGroupLayout,
    uniform_buffer: wgpu::Buffer,
    sampler: wgpu::Sampler,
    march_pipeline: LazyRenderPipeline,
    resolve_pipeline: LazyRenderPipeline,
    shadow_pipeline: LazyRenderPipeline,
    targets: Option<Targets>,
    /// 1x1 targets for TAA's group 1 before the clouds have any (TAA then
    /// ignores them: `TaaParams::flags.z` is 0).
    placeholder: Option<Targets>,
    frame: u32,
    /// The history written this frame (0 or 1).
    current: usize,
    /// The history holds the clouds of the camera in `prev_basis`.
    history_valid: bool,
    prev_basis: [[f32; 4]; 3],
    /// The cloud time (`wind.w`) the history was drawn at.
    prev_cloud_time: f32,
}

/// `SkyUniforms::quality` for a quality level: x = 1 high, 0 low. Anything
/// from 0.5 up is high; not a number (a bad value from script) is high, the
/// default, rather than silently the cheap march.
pub(super) fn quality_uniform(level: f32) -> [f32; 4] {
    let high = level.is_nan() || level >= 0.5;
    [if high { 1.0 } else { 0.0 }, 0.0, 0.0, 0.0]
}

/// The volumetric clouds' shape and lighting constants, live-tunable
/// (`Renderer::set_cloud_tuning`, a dev panel's sliders) and sent in
/// `SkyUniforms::tune`. The defaults are the values the march was tuned
/// with when they were shader constants, so an untouched tuning draws the
/// same picture.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct CloudTuning {
    /// Extinction per metre at density 1 (cumulus).
    pub(super) sigma: f32,
    /// How far the detail noise moves the edge (high quality; low keeps
    /// its own narrower erosion).
    pub(super) erode: f32,
    /// How far past the height LUT's softness the shape noise may erode.
    pub(super) erosion_gain: f32,
    /// Shape-noise tiles per 1/featureScale metres.
    pub(super) shape_freq: f32,
    /// Detail-noise tiles per 1/featureScale metres.
    pub(super) detail_freq: f32,
    /// Crease darkening: the sky light dims by exp(-density above x ao).
    pub(super) ao: f32,
    /// Octaves apart two cloud distances must be to count as different
    /// layers of cloud in the history (`vc_same_layer`).
    pub(super) layer_spread: f32,
    /// Sunlight on the clouds, relative to the flat deck's lit white.
    pub(super) sun: f32,
    /// Multiplier on the sky light that reaches the clouds' shaded side.
    pub(super) ambient: f32,
}

/// Texels a side of the shape and detail noise (cloud_noise.rs;
/// `VC_SHAPE_TEXELS` / `VC_DETAIL_TEXELS` in the shader).
const SHAPE_TEXELS: f32 = 128.0;
const DETAIL_TEXELS: f32 = 64.0;

impl Default for CloudTuning {
    fn default() -> Self {
        Self {
            sigma: 0.07,
            erode: 0.5,
            erosion_gain: 2.0,
            shape_freq: 1.0,
            detail_freq: 4.0,
            ao: 0.4,
            layer_spread: 0.5,
            sun: 4.8,
            ambient: 1.0,
        }
    }
}

impl CloudTuning {
    /// From [sigma, erode, erosion gain, shape freq, detail freq, ao, layer
    /// spread, sun, ambient]. A value that is not finite keeps its default
    /// (a bad slider from script must not blank the sky); negatives are 0,
    /// and the noise frequencies stay above 0 (the march divides by them).
    pub(super) fn new(v: [f32; 9]) -> Self {
        let d = Self::default();
        let pick = |x: f32, default: f32, floor: f32| if x.is_finite() { x.max(floor) } else { default };
        Self {
            sigma: pick(v[0], d.sigma, 0.0),
            erode: pick(v[1], d.erode, 0.0),
            erosion_gain: pick(v[2], d.erosion_gain, 0.0),
            shape_freq: pick(v[3], d.shape_freq, 1e-3),
            detail_freq: pick(v[4], d.detail_freq, 1e-3),
            ao: pick(v[5], d.ao, 0.0),
            layer_spread: pick(v[6], d.layer_spread, 0.0),
            sun: pick(v[7], d.sun, 0.0),
            ambient: pick(v[8], d.ambient, 0.0),
        }
    }

    /// `SkyUniforms::tune`: [sigma, erode, erosion gain, ambient], [shape
    /// freq, detail freq, log2(shape freq x its texels), the same for the
    /// detail], [ao, layer spread, sun, 0]. The mip biases are taken here,
    /// exactly, as the shader folded them from its constants before.
    pub(super) fn uniform(&self) -> [[f32; 4]; 3] {
        [
            [self.sigma, self.erode, self.erosion_gain, self.ambient],
            [
                self.shape_freq,
                self.detail_freq,
                (self.shape_freq * SHAPE_TEXELS).log2(),
                (self.detail_freq * DETAIL_TEXELS).log2(),
            ],
            [self.ao, self.layer_spread, self.sun, 0.0],
        ]
    }
}

/// The history's size for a `w` x `h` render: the render's, rounded up to a
/// multiple of four, so the quarter-resolution grid the march samples (half
/// a side) and its checkerboard (half the grid's width) cover exactly the
/// same screen as the history.
pub(super) fn history_size(w: u32, h: u32) -> (u32, u32) {
    (w.div_ceil(4).max(1) * 4, h.div_ceil(4).max(1) * 4)
}

/// The most rays a reference pixel may take (`VC_MAX_REFERENCE_RAYS` in
/// the shader): at 64 a 1280x720 reference frame takes about a second.
pub(super) const MAX_REFERENCE_RAYS: u32 = 64;

/// The march target's size for a history of `size`: half the width of the
/// quarter-resolution grid (half the history a side), one grid pixel of each
/// pair along a row, a checkerboard that alternates every frame
/// (`vc_checker_px`); or the whole history when the reference marches every
/// pixel (`reference_rays` > 0).
pub(super) fn march_size(size: (u32, u32), reference_rays: f32) -> (u32, u32) {
    if reference_rays > 0.0 {
        size
    } else {
        ((size.0 / 4).max(1), (size.1 / 2).max(1))
    }
}

/// The history's and the march's sizes for a `w` x `h` render.
pub(super) fn target_sizes(w: u32, h: u32, reference_rays: f32) -> ((u32, u32), (u32, u32)) {
    let size = history_size(w, h);
    (size, march_size(size, reference_rays))
}

/// `SkyUniforms::quality.w` for a requested reference ray count: whole,
/// 0 (off) up to [`MAX_REFERENCE_RAYS`]. Not a number is off.
pub(super) fn reference_rays(rays: f32) -> f32 {
    if rays.is_nan() {
        return 0.0;
    }
    rays.round().clamp(0.0, MAX_REFERENCE_RAYS as f32)
}

/// A fixed cloud time from a setter's argument: seconds from 0 up; anything
/// else (negative, not a number) gives the clock back.
pub(super) fn fixed_cloud_time(seconds: f32) -> Option<f32> {
    (seconds.is_finite() && seconds >= 0.0).then_some(seconds)
}

/// The time the clouds drift by (`wind.w`): the fixed one if set, else
/// the renderer's clock.
pub(super) fn cloud_time(fixed: Option<f32>, clock: f32) -> f32 {
    fixed.unwrap_or(clock)
}

/// How far the wind carried the cloud field (world x, z in m) between cloud
/// times `prev_t` and `t`: `cloud_drift` in clouds.wgsl at `t` minus at
/// `prev_t`, with its default heading when no wind is set. The resolve
/// moves its reprojected point back by this, so a drifting cloud finds its
/// own history instead of the sky it covered last frame (a trail). Taken in
/// f64 from the times, as the f32 offsets themselves reach tens of km.
pub(super) fn drift_step(wind_xy: [f32; 2], speed: f32, prev_t: f32, t: f32) -> [f32; 2] {
    let (mut x, mut z) = (wind_xy[0] as f64, wind_xy[1] as f64);
    if x * x + z * z < 1e-6 {
        (x, z) = (1.0, 0.25);
    }
    let len = (x * x + z * z).sqrt();
    let d = speed as f64 * (t as f64 - prev_t as f64) / len;
    [(x * d) as f32, (z * d) as f32]
}

impl VolumetricClouds {
    /// `shader` is the procedural sky module, `sky_bgl` its group 0.
    pub(super) fn new(
        device: &wgpu::Device,
        shader: &wgpu::ShaderModule,
        sky_bgl: &wgpu::BindGroupLayout,
    ) -> Self {
        let tex = |binding: u32, filterable: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("volumetric_clouds_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                tex(1, true),
                tex(2, false),
                tex(3, true),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                tex(5, true),
                tex(6, false),
            ],
        });
        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("volumetric_clouds_uniforms"),
            size: std::mem::size_of::<CloudTemporalUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("volumetric_clouds_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        // The march reads only group 0: its targets are the raw textures
        // that group 1 binds for sampling.
        let march_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cloud_march_pl"),
            bind_group_layouts: &[Some(sky_bgl)],
            immediate_size: 0,
        });
        let resolve_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cloud_resolve_pl"),
            bind_group_layouts: &[Some(sky_bgl), Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = |label: &'static str,
                        layout: &wgpu::PipelineLayout,
                        entry: &'static str,
                        targets: &[Option<wgpu::ColorTargetState>]| {
            LazyRenderPipeline::new(
                device,
                &wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(layout),
                    vertex: wgpu::VertexState {
                        module: shader,
                        entry_point: Some("sky_vs"),
                        buffers: &[],
                        compilation_options: Default::default(),
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: shader,
                        entry_point: Some(entry),
                        targets,
                        compilation_options: Default::default(),
                    }),
                    primitive: wgpu::PrimitiveState::default(),
                    depth_stencil: None,
                    multisample: wgpu::MultisampleState::default(),
                    multiview_mask: None,
                    cache: None,
                },
            )
        };
        let target = |format| {
            Some(wgpu::ColorTargetState {
                format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })
        };
        let march_pipeline = pipeline(
            "cloud_march_pipeline",
            &march_layout,
            "cloud_march_fs",
            &[target(COLOR_FORMAT), target(DEPTH_FORMAT)],
        );
        let resolve_pipeline = pipeline(
            "cloud_resolve_pipeline",
            &resolve_layout,
            "cloud_resolve_fs",
            &[target(COLOR_FORMAT), target(CONFIDENCE_FORMAT), target(DEPTH_FORMAT)],
        );
        // Reads only group 0, like the march.
        let shadow_pipeline = pipeline(
            "cloud_shadow_pipeline",
            &march_layout,
            "cloud_shadow_fs",
            &[target(SHADOW_MAP_FORMAT)],
        );
        let mut clouds = Self {
            bgl,
            uniform_buffer,
            sampler,
            march_pipeline,
            resolve_pipeline,
            shadow_pipeline,
            targets: None,
            placeholder: None,
            frame: 0,
            current: 0,
            history_valid: false,
            prev_basis: [[0.0; 4]; 3],
            prev_cloud_time: 0.0,
        };
        clouds.placeholder = Some(clouds.create_targets(device, (1, 1), (1, 1)));
        clouds
    }

    /// (Re)create the targets: the histories at `size`, the march's at
    /// `march_size`. A new size drops the history.
    fn ensure_targets(&mut self, device: &wgpu::Device, size: (u32, u32), march_size: (u32, u32)) {
        if self.targets.as_ref().is_some_and(|t| t.size == size && t.march_size == march_size) {
            return;
        }
        self.targets = Some(self.create_targets(device, size, march_size));
        self.history_valid = false;
    }

    fn create_targets(&self, device: &wgpu::Device, size: (u32, u32), march_size: (u32, u32)) -> Targets {
        let make = |label: &'static str, format, (width, height): (u32, u32)| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
        };
        let raw = make("cloud_march_color", COLOR_FORMAT, march_size);
        let raw_depth = make("cloud_march_depth", DEPTH_FORMAT, march_size);
        let history = [
            make("cloud_history_0", COLOR_FORMAT, size),
            make("cloud_history_1", COLOR_FORMAT, size),
        ];
        let view = |t: &wgpu::Texture| t.create_view(&wgpu::TextureViewDescriptor::default());
        let raw_view = view(&raw);
        let raw_depth_view = view(&raw_depth);
        let history_views = [view(&history[0]), view(&history[1])];
        let confidence = [
            make("cloud_confidence_0", CONFIDENCE_FORMAT, size),
            make("cloud_confidence_1", CONFIDENCE_FORMAT, size),
        ];
        let confidence_views = [view(&confidence[0]), view(&confidence[1])];
        let depth = [
            make("cloud_history_depth_0", DEPTH_FORMAT, size),
            make("cloud_history_depth_1", DEPTH_FORMAT, size),
        ];
        let depth_views = [view(&depth[0]), view(&depth[1])];
        let bind_group = |hist: &wgpu::TextureView, conf: &wgpu::TextureView, hist_depth: &wgpu::TextureView| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("volumetric_clouds_bg"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.uniform_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&raw_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&raw_depth_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(hist),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(conf),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::TextureView(hist_depth),
                    },
                ],
            })
        };
        let bind_groups = [
            bind_group(&history_views[0], &confidence_views[0], &depth_views[0]),
            bind_group(&history_views[1], &confidence_views[1], &depth_views[1]),
        ];
        let [h0, h1] = history;
        let [c0, c1] = confidence;
        let [d0, d1] = depth;
        Targets {
            size,
            march_size,
            _textures: vec![raw, raw_depth, h0, h1, c0, c1, d0, d1],
            raw_view,
            raw_depth_view,
            history_views,
            confidence_views,
            depth_views,
            bind_groups,
        }
    }

    /// The march's jitter sequence position, for `SkyUniforms.intensity.w`
    /// (the march binds only group 0). Wrapped so it stays exact in an f32.
    pub(super) fn frame_index(&self) -> f32 {
        (self.frame % 1024) as f32
    }

    /// Group 1 for the sky pass: this frame's resolved clouds. Exists once
    /// the procedural sky has been prepared (`prepare_volumetric_clouds`).
    pub(super) fn sky_bind_group(&self) -> Option<&wgpu::BindGroup> {
        self.targets.as_ref().map(|t| &t.bind_groups[self.current])
    }

    /// Group 1 for TAA, which reads this frame's resolved clouds to leave
    /// their pixels alone: the sky's, or a placeholder before there is one.
    pub(super) fn taa_bind_group(&self) -> &wgpu::BindGroup {
        self.sky_bind_group().unwrap_or_else(|| {
            &self.placeholder.as_ref().expect("placeholder made in new").bind_groups[0]
        })
    }
}

impl Renderer {
    /// The clouds' shadow map is drawn this frame: the volumetric clouds are
    /// on, and so is the procedural sky that draws them.
    fn cloud_shadow_map_drawn(&self) -> bool {
        self.procedural_sky_enabled && self.volumetric_clouds[0] > 0.5
    }

    /// The clouds were resolved this frame (`prepare_volumetric_clouds` runs
    /// whenever the procedural sky does), so TAA's group 1 holds them and
    /// TAA leaves their pixels alone (`TaaParams::flags.z`).
    pub(super) fn taa_reads_clouds(&self) -> bool {
        self.procedural_sky_enabled && self.volumetric_clouds[0] > 0.5
    }

    /// Centre the clouds' shadow map on the ground in view and tell the
    /// lighting where it is (`Lighting::cloud_shadow`, `cloud_shadow_origin`).
    /// Once a frame, after the camera and the sun are set and before the
    /// lighting is uploaded.
    pub(super) fn place_cloud_shadow_map(&mut self) {
        let base = self.cloud_params[1] - BAND_BELOW_DECK * self.volumetric_clouds[1];
        let origin = shadow_map_origin(self.current_camera_pos, self.sun_direction, base);
        self.cloud_shadow_map.origin = origin;
        let drawn = if self.cloud_shadow_map_drawn() { 1.0 } else { 0.0 };
        self.lighting_uniforms.cloud_shadow = [drawn, base, 1.0 / SHADOW_MAP_EXTENT, 0.0];
        self.lighting_uniforms.cloud_shadow_origin = [origin[0], origin[1], 0.0, 0.0];
    }

    /// Before the scene pass, with the procedural sky on: march and resolve
    /// the volumetric clouds, and make group 1 ready for the sky. With the
    /// clouds off only a 1x1 placeholder is kept, so the sky pipeline's
    /// layout is still satisfied.
    pub(super) fn prepare_volumetric_clouds(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        profiler: &mut crate::profiler::Profiler,
    ) {
        let on = self.volumetric_clouds[0] > 0.5;
        let (pw, ph) = self.pipeline_size();
        let reference = self.volumetric_cloud_reference;
        let (size, march) = if on { target_sizes(pw, ph, reference) } else { ((1, 1), (1, 1)) };
        let device = self.device.clone();
        self.volumetric.ensure_targets(&device, size, march);
        if !on {
            self.volumetric.history_valid = false;
            return;
        }
        // Advanced first: the sky pass writes the sky's uniforms again later
        // in the frame, and queued writes all land before the frame runs, so
        // the march sees that later write's frame index. Both must match the
        // resolve's.
        self.volumetric.frame = self.volumetric.frame.wrapping_add(1);
        // The march reads the sky's uniforms.
        self.write_procedural_sky_uniforms(self.lighting_uniforms.camera_pos[3]);
        let basis = self.procedural_sky_basis();

        let cloud_time = self.lighting_uniforms.wind[3];
        let vc = &mut self.volumetric;
        let step = drift_step(
            [self.lighting_uniforms.wind[0], self.lighting_uniforms.wind[1]],
            self.cloud_params[3],
            vc.prev_cloud_time,
            cloud_time,
        );
        // Split views draw several cameras a frame into one history: no
        // reprojection is right for all of them, so each frame stands alone.
        let history_valid = vc.history_valid && self.split.count < 2;
        let uniforms = CloudTemporalUniforms {
            prev_right: vc.prev_basis[0],
            prev_up: vc.prev_basis[1],
            prev_forward: vc.prev_basis[2],
            params: [
                vc.frame_index(),
                if history_valid { 1.0 } else { 0.0 },
                BLEND,
                BLEND_MOVING,
            ],
            drift: [step[0], step[1], 0.0, 0.0],
        };
        self.queue
            .write_buffer(&vc.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));
        vc.current = 1 - vc.current;
        let targets = vc.targets.as_ref().expect("cloud targets were just ensured");

        let attachment = |view| {
            Some(wgpu::RenderPassColorAttachment {
                view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })
        };

        profiler.begin("cloud_march");
        {
            let ts = profiler.pass_timestamp_writes("cloud_march");
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("cloud_march"),
                color_attachments: &[
                    attachment(&targets.raw_view),
                    attachment(&targets.raw_depth_view),
                ],
                depth_stencil_attachment: None,
                timestamp_writes: ts,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&vc.march_pipeline);
            pass.set_bind_group(0, &self.procedural_sky_bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
        profiler.end("cloud_march");

        profiler.begin("cloud_resolve");
        {
            let ts = profiler.pass_timestamp_writes("cloud_resolve");
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("cloud_resolve"),
                color_attachments: &[
                    attachment(&targets.history_views[vc.current]),
                    attachment(&targets.confidence_views[vc.current]),
                    attachment(&targets.depth_views[vc.current]),
                ],
                depth_stencil_attachment: None,
                timestamp_writes: ts,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&vc.resolve_pipeline);
            pass.set_bind_group(0, &self.procedural_sky_bind_group, &[]);
            // Reads the other history: the one written last frame.
            pass.set_bind_group(1, &targets.bind_groups[1 - vc.current], &[]);
            pass.draw(0..3, 0..1);
        }
        profiler.end("cloud_resolve");

        // Its centre was placed with this frame's lighting
        // (`place_cloud_shadow_map`) and reached the sky's uniforms above.
        profiler.begin("cloud_shadow");
        {
            let ts = profiler.pass_timestamp_writes("cloud_shadow");
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("cloud_shadow"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.cloud_shadow_map.raw_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::WHITE),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: ts,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&vc.shadow_pipeline);
            pass.set_bind_group(0, &self.procedural_sky_bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
        profiler.end("cloud_shadow");
        self.cloud_shadow_map.blur(encoder, profiler);

        vc.prev_basis = basis;
        vc.prev_cloud_time = cloud_time;
        // The reference writes no history worth keeping: leaving it starts
        // the normal march afresh.
        vc.history_valid = reference <= 0.0;
    }

    /// Start the clouds' history afresh next frame, as after a cut: a dev
    /// panel's slider changes the clouds faster than the history (an eighth
    /// of each fresh sample) catches up, which smears the change over
    /// half a second.
    pub fn reset_cloud_history(&mut self) {
        self.volumetric.history_valid = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cloud_tuning_defaults_are_the_constants_the_march_was_tuned_with() {
        // The picture before the tuning moved into the uniform: extinction
        // 0.07/m, detail erosion 0.5, erosion gain 2, shape noise a tile per
        // 1/featureScale, detail 4 tiles, crease darkening 0.4, layers half
        // an octave apart, sun 4.8, ambient as cloud_terms gives it.
        let t = CloudTuning::default();
        assert_eq!(
            [t.sigma, t.erode, t.erosion_gain, t.shape_freq, t.detail_freq, t.ao, t.layer_spread, t.sun, t.ambient],
            [0.07, 0.5, 2.0, 1.0, 4.0, 0.4, 0.5, 4.8, 1.0]
        );
        let u = t.uniform();
        assert_eq!(u[0], [0.07, 0.5, 2.0, 1.0]);
        // The noise's mip bias is log2(tiles x texels), exact on the CPU:
        // the shader's constant log2(128) and log2(256) were folded too.
        assert_eq!(u[1], [1.0, 4.0, 7.0, 8.0]);
        assert_eq!(u[2], [0.4, 0.5, 4.8, 0.0]);
    }

    #[test]
    fn cloud_tuning_keeps_the_default_for_a_bad_value_and_floors_the_rest() {
        let t = CloudTuning::new([f32::NAN, -1.0, 3.0, 0.0, 8.0, f32::INFINITY, -0.5, 2.0, 0.5]);
        let d = CloudTuning::default();
        assert_eq!(t.sigma, d.sigma, "NaN keeps the default");
        assert_eq!(t.erode, 0.0, "negative erosion is none");
        assert_eq!(t.erosion_gain, 3.0);
        assert!(t.shape_freq > 0.0, "a zero frequency would divide by zero");
        assert_eq!(t.detail_freq, 8.0);
        assert_eq!(t.ao, d.ao, "infinity keeps the default");
        assert_eq!(t.layer_spread, 0.0);
        assert_eq!([t.sun, t.ambient], [2.0, 0.5]);
        assert_eq!(t.uniform()[1][3], (8.0f32 * 64.0).log2());
    }

    #[test]
    fn the_march_reads_its_tuning_from_the_uniform() {
        let src = super::super::shaders::PROCEDURAL_SKY_SHADER_WGSL;
        for gone in ["const VC_SIGMA", "const VC_ERODE:", "const VC_EROSION_GAIN", "const VC_SHAPE_FREQ",
            "const VC_DETAIL_FREQ", "const VC_AO:", "const VC_LAYER_SPREAD", "const VC_SUN:"] {
            assert!(!src.contains(gone), "{gone} is the uniform's now");
        }
        assert!(src.contains("tune: array<vec4<f32>, 3>,"), "SkyUniforms carries the tuning");
        assert!(shader_fn("vc_same_layer").contains("vc_layer_spread()"));
        assert!(shader_fn("vc_light_depth").contains("vc_sigma()"));
        assert!(shader_fn("vc_march_ray").contains("vc_sun()"));
        assert!(shader_fn("vc_march_ray").contains("vc_ambient()"));
        // The coarse probe dilates as far as the detail can add.
        assert!(shader_fn("vc_probe_margin").contains("vc_erode() * VC_ERODE_MEAN"));
    }

    #[test]
    fn the_history_is_the_render_rounded_to_four_and_never_zero() {
        // Full resolution, a multiple of four so the quarter-resolution
        // grid (half a side) and its checkerboard march (half its width)
        // cover it exactly.
        assert_eq!(history_size(2560, 1440), (2560, 1440));
        assert_eq!(history_size(1281, 721), (1284, 724));
        assert_eq!(history_size(1, 1), (4, 4));
        assert_eq!(history_size(0, 0), (4, 4));
    }

    #[test]
    fn the_march_covers_half_the_quarter_resolution_grid_a_frame() {
        // The grid is half the history a side; the march half its width.
        assert_eq!(march_size((1280, 720), 0.0), (320, 360));
        assert_eq!(march_size((4, 4), 0.0), (1, 2));
    }

    /// CPU copy of `vc_checker_px`, to check the pattern's coverage.
    fn checker_px(m: (i32, i32), frame: i32) -> (i32, i32) {
        (m.0 * 2 + ((m.1 + frame) & 1), m.1)
    }

    #[test]
    fn every_history_pixel_is_marched_once_every_two_frames() {
        let (w, h) = (8, 6);
        for frame in 0..4 {
            let mut seen = vec![0; (w * h) as usize];
            for my in 0..h {
                for mx in 0..w / 2 {
                    let (x, y) = checker_px((mx, my), frame);
                    assert!(x < w);
                    seen[(y * w + x) as usize] += 1;
                    // The resolve's test for a fresh pixel agrees.
                    assert_eq!((x + y + frame) & 1, 0);
                }
            }
            // Half the pixels a frame, a checkerboard; the other half the next.
            for y in 0..h {
                for x in 0..w {
                    assert_eq!(seen[(y * w + x) as usize], ((x + y + frame) & 1 == 0) as i32, "{x},{y} f{frame}");
                }
            }
        }
        let src = super::super::shaders::PROCEDURAL_SKY_SHADER_WGSL;
        assert!(shader_fn("vc_checker_px").contains("vec2<i32>(m.x * 2 + ((m.y + f) & 1), m.y)"));
        assert!(shader_fn("vc_fresh").contains("((px.x + px.y + i32(frame)) & 1) == 0"));
        assert!(shader_fn("cloud_march_fs").contains("vc_checker_px(vec2<i32>(in.clip_pos.xy), u.intensity.w)"));
        assert!(shader_fn("cloud_resolve_fs").contains("vc_fresh(q, vc_t.params.x)"));
        // On its successive fresh frames a grid pixel's ray lands on each of
        // its four screen pixels in turn: every screen pixel of the history
        // gets one ray every eight frames.
        let order = [(0, 0), (1, 1), (1, 0), (0, 1)];
        let mut hits = vec![0; (4 * w * h) as usize];
        for frame in 0..8 {
            for my in 0..h {
                for mx in 0..w / 2 {
                    let (x, y) = checker_px((mx, my), frame);
                    let o = order[((frame >> 1) & 3) as usize];
                    hits[((2 * y + o.1) * 2 * w + 2 * x + o.0) as usize] += 1;
                }
            }
        }
        assert!(hits.iter().all(|&n| n == 1), "{hits:?}");
        assert!(shader_fn("vc_sub_px").contains("vec2<i32>(0, 0), vec2<i32>(1, 1), vec2<i32>(1, 0), vec2<i32>(0, 1)"));
        assert!(shader_fn("vc_sub_px").contains("order[(u32(frame) >> 1u) & 3u]"));
        assert!(shader_fn("cloud_march_fs").contains("let p = q * 2 + vc_sub_px(u.intensity.w);"));
        assert!(shader_fn("cloud_resolve_fs").contains("all((px & vec2<i32>(1)) == vc_sub_px(vc_t.params.x))"), "the resolve finds the pixel the ray landed on");
        // Nothing of the one-in-sixteen scheme is left.
        assert!(!src.contains("vc_block_offset"));
        assert!(!src.contains("vc_subpixel_jitter"));
    }

    #[test]
    fn each_ray_takes_fresh_blue_noise_for_its_start_and_its_place_in_the_pixel() {
        let march = shader_fn("cloud_march_fs");
        // Three decorrelated reads of the tile at the history pixel: the
        // start offset and the sub-pixel x, y, each stepped per frame by a
        // low-discrepancy sequence.
        assert_eq!(march.matches("vc_blue_noise(p").count(), 3, "at the screen pixel the ray lands on");
        assert!(march.contains("fract(bn.x + f * 0.618034)"));
        assert!(march.contains("fract(bn.yz + f * vec2<f32>(0.7548777, 0.5698403))"));
        // Far rays keep a still start offset (Nubis 2023): the per-pixel
        // offset is a fixed pattern their history then holds steady.
        let m = shader_fn("vc_march");
        assert!(m.contains("select(jitter, still_jitter, t0 > VC_STILL_JITTER_FROM"));
    }

    #[test]
    fn near_and_far_clouds_never_share_a_box_or_an_upscale_tap() {
        // A plane's wing-tip cloud in front of a distant deck: the history's
        // box and the upscale only mix samples at a similar distance (sky,
        // depth 0, goes with any).
        let layer = shader_fn("vc_same_layer");
        assert!(layer.contains("a <= 0.0 || b <= 0.0"));
        assert!(layer.contains("abs(log2(a / b)) < vc_layer_spread()"));
        let resolve = shader_fn("cloud_resolve_fs");
        assert!(resolve.contains("vc_same_layer(r.depth, ref_depth)"), "the box is depth aware");
        let est = shader_fn("vc_estimate");
        assert!(est.contains("vc_same_layer(t.depth, d_ref)"), "the 4-tap estimate is depth aware");
        // The history keeps its depth for both.
        let src = super::super::shaders::PROCEDURAL_SKY_SHADER_WGSL;
        assert!(src.contains("@group(1) @binding(6) var vc_hist_depth: texture_2d<f32>;"));
        assert!(resolve.contains("-> VcResolveOut"));
        assert!(src.contains("@location(2) depth: f32,"));
    }

    #[test]
    fn the_history_is_half_float_and_filterable() {
        // Full resolution: 32-bit (needed only below a 1/16 still weight)
        // would double the resolve's and the sky's reads, and is not
        // filterable everywhere.
        assert_eq!(COLOR_FORMAT, wgpu::TextureFormat::Rgba16Float);
        assert!(BLEND >= 1.0 / 16.0, "f16 keeps updates of 1/{} of the value", (1.0 / BLEND) as u32);
        assert!(shader_fn("vc_sample_history").contains("vc_sample_catmull_rom(vc_hist"));
    }

    #[test]
    fn the_estimate_is_rdr2s_four_tap_and_not_dithered() {
        // This frame's quarter-resolution rays, read 4-tap (RDR2's upscale,
        // the cheaper; a dithered pick flickered 4-6x more), a grid pixel
        // not marched this frame filled from its four marched sides.
        let est = shader_fn("vc_estimate");
        assert_eq!(est.matches("vc_grid_ray(").count(), 1);
        assert!(est.contains("for (var k = 0; k < 4; k = k + 1)"));
        // Read where this frame's rays landed, not at the grid pixels' centres.
        assert!(est.contains("let sp = vec2<f32>(px - vc_sub_px(frame)) * 0.5;"));
        assert!(!est.contains("vc_pixel_noise"));
        assert!(shader_fn("vc_grid_ray").contains("if (vc_fresh(q, frame))"));
        let resolve = shader_fn("cloud_resolve_fs");
        assert!(resolve.contains("vc_estimate(px, mmax, vc_t.params.x)"));
        // The sky reads the full-resolution history, bicubic.
        assert!(shader_fn("sky_fs").contains("c = vc_sample_history(vc_ndc_to_uv(in.ndc));"));
        assert!(!super::super::shaders::PROCEDURAL_SKY_SHADER_WGSL.contains("fn vc_upscale("));
    }

    #[test]
    fn a_pixel_without_a_ray_keeps_its_history_even_while_moving() {
        // The estimate is one frame of quarter-resolution rays: leaning a
        // moving history on it added their noise (turning error 0.68 ->
        // 1.82). It starts pixels that have no history.
        let resolve = shader_fn("cloud_resolve_fs");
        assert!(resolve.contains("return VcResolveOut(kept, n, kept_depth);"));
        assert!(resolve.contains("return VcResolveOut(cur, select(0.0, 1.0, fresh), cur_depth);"));
    }

    #[test]
    fn a_pixel_reprojects_at_its_own_clouds_distance() {
        // The closest depth around (TAA's trick) moved a far cloud beside a
        // near one with the near one; each pixel now uses its own: its fresh
        // sample's, else its history's.
        let resolve = shader_fn("cloud_resolve_fs");
        assert!(resolve.contains("textureLoad(vc_hist_depth, vc_uv_px(uv0, hsize), 0).r"));
        assert!(resolve.contains("let uv = vc_reproject(cam, dir, ref_depth);"));
    }

    /// The body of WGSL function `name` in the procedural sky shader.
    fn shader_fn(name: &str) -> &'static str {
        let src = super::super::shaders::PROCEDURAL_SKY_SHADER_WGSL;
        let start = src
            .find(&format!("fn {name}("))
            .unwrap_or_else(|| panic!("procedural sky declares {name}"));
        let end = src[start..].find("\n}\n").map_or(src.len(), |e| start + e);
        &src[start..end]
    }

    #[test]
    fn history_is_read_bicubic_by_the_resolve() {
        // Through the clamped fetch: an unclamped one rang into dark rims
        // and coloured fringes at partly covered edges.
        assert!(shader_fn("vc_sample_history").contains("vc_sample_catmull_rom(vc_hist"));
        assert!(shader_fn("sky_fs").contains("vc_sample_history("));
        assert!(shader_fn("cloud_resolve_fs").contains("vc_sample_history("));
        assert!(!shader_fn("cloud_resolve_fs").contains("textureSampleLevel(vc_hist"));
    }

    #[test]
    fn a_still_history_averages_a_round_of_the_jitter() {
        // Eight sub-pixel points, one per refresh: a weight above 1/8 leaves
        // an edge pixel swinging with its last few samples.
        assert!(BLEND <= 1.0 / 8.0, "still blend {BLEND} averages at least eight samples");
        assert!(BLEND_MOVING > BLEND, "a moving history blends faster");
        let resolve = shader_fn("cloud_resolve_fs");
        assert!(resolve.contains("let moving = smoothstep(0.1, 0.5, moved);"));
        assert!(
            resolve.contains("mix(1.0 / vc_t.params.z - 1.0, 1.0 / vc_t.params.w - 1.0, moving)"),
            "the resolve picks the weight from how far the history moved"
        );
    }

    #[test]
    fn sky_with_no_history_starts_from_this_frames_samples_and_counts_none_or_one() {
        // A fresh pixel starts from its own ray (one sample), a stale one
        // from the fresh pixels beside it (none): the next fresh sample is
        // then averaged in as one of n + 1.
        let resolve = shader_fn("cloud_resolve_fs");
        assert!(resolve.contains("return VcResolveOut(cur, select(0.0, 1.0, fresh), cur_depth);"));
    }

    #[test]
    fn the_sky_is_jittered_and_writes_its_own_motion() {
        let sky = shader_fn("sky_fs");
        assert!(sky.contains("var ndc = in.ndc + u.weather.zw;"), "the sky takes the TAA jitter");
        // A pixel with cloud does not, sky behind included: TAA leaves it as
        // drawn (below), so a jitter there would wobble it every frame (the
        // sun's disk behind a thin cloud flickered).
        assert!(sky.contains("vc_sample_history(vc_ndc_to_uv(in.ndc))"), "clouds unjittered");
        assert!(sky.contains("if (c.a < VC_TAA_CLEAR) { ndc = in.ndc; }"));
        assert!(!sky.contains("vc_sample_history(vc_ndc_to_uv(ndc))"));
        // Sky and TAA agree on what a cloud pixel is.
        let src = super::super::shaders::PROCEDURAL_SKY_SHADER_WGSL;
        let taa = super::super::shaders::TAA_SHADER_WGSL;
        assert!(src.contains("const VC_TAA_CLEAR: f32 = 0.99;"));
        assert!(taa.contains("const TAA_CLOUD_CLEAR: f32 = 0.99;"));
        assert!(sky.contains("out.velocity = vc_sky_velocity(in.ndc);"));
        let taa = super::super::shaders::TAA_SHADER_WGSL;
        assert!(taa.contains("if (u.flags.x > 0.5) {"), "TAA reprojects the sky by its velocity");
        assert_eq!(
            taa.matches("if (u.flags.y > 0.5 && depth < 0.9999) {").count(),
            2,
            "both TAA entry points pass geometry through in sky-only mode"
        );
    }

    #[test]
    fn taa_leaves_cloud_pixels_to_the_clouds_own_history() {
        // The clouds' history already averages them over time; TAA's
        // second history on top trailed them and slowed their settling.
        let taa = super::super::shaders::TAA_SHADER_WGSL;
        assert!(taa.contains("@group(1) @binding(3) var cloud_hist: texture_2d<f32>;"));
        assert!(taa.contains("@group(1) @binding(4) var cloud_samp: sampler;"));
        assert_eq!(
            taa.matches("if (taa_cloud_pixel(in.uv, depth)) {\n        return taa_passthrough(in.uv, depth);").count(),
            2,
            "both TAA entry points pass cloud pixels through"
        );
        let owns = &taa[taa.find("fn taa_cloud_pixel(").expect("TAA declares taa_cloud_pixel")..];
        let owns = &owns[..owns.find("\n}\n").unwrap()];
        assert!(owns.contains("u.flags.z < 0.5"), "only while the clouds are resolved this frame");
        assert!(owns.contains("depth < 0.9999"), "sky pixels only");
        assert!(owns.contains("textureSampleLevel(cloud_hist, cloud_samp, uv, 0.0).a < TAA_CLOUD_CLEAR"));
        // The pipelines read the history through the clouds' own group 1.
        let module = wgpu::naga::front::wgsl::parse_str(taa).expect("TAA parses");
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("TAA validates");
    }

    #[test]
    fn stale_pixels_are_not_snapped_into_the_box() {
        // The edge flicker: the three pixels without a fresh sample returned
        // the clamped history outright.
        let resolve = shader_fn("cloud_resolve_fs");
        assert!(!resolve.contains("return clipped;"));
        assert!(resolve.contains("vc_box_distance("));
    }

    #[test]
    fn the_shadow_map_sits_where_the_cameras_sun_ray_meets_the_band() {
        let texel = SHADOW_MAP_EXTENT / SHADOW_MAP_SIZE as f32;
        // Sun overhead: straight above the camera, on a whole texel.
        let o = shadow_map_origin([100.0, 5.0, -40.0], [0.0, 1.0, 0.0], 1120.0);
        assert_eq!(o, [(100.0 / texel).round() * texel, (-40.0 / texel).round() * texel]);
        // Sun 45 degrees up toward +x: the base (1115 m up) is 1115 m that way.
        let s = std::f32::consts::FRAC_1_SQRT_2;
        let o = shadow_map_origin([0.0, 5.0, 0.0], [s, s, 0.0], 1120.0);
        assert!((o[0] - 1115.0).abs() <= texel * 0.5 + 1e-3, "{o:?}");
        assert_eq!(o[1], 0.0);
        // Moving the camera less than half a texel leaves it in place.
        assert_eq!(
            shadow_map_origin([1.0, 5.0, 2.0], [0.0, 1.0, 0.0], 1120.0),
            shadow_map_origin([3.0, 5.0, -4.0], [0.0, 1.0, 0.0], 1120.0)
        );
    }

    #[test]
    fn the_shadow_map_shader_matches_its_texture_and_the_band() {
        let src = super::super::shaders::PROCEDURAL_SKY_SHADER_WGSL;
        assert!(src.contains(&format!("const CLOUD_SHADOW_SIZE: f32 = {}.0;", SHADOW_MAP_SIZE)));
        assert!(src.contains(&format!("const CLOUD_SHADOW_EXTENT: f32 = {:.1};", SHADOW_MAP_EXTENT)));
        assert!(shader_fn("vc_base").contains(&format!("u.cloud.y - {BAND_BELOW_DECK} * u.volume.y")));
        // The clouds' own density, centred on the uniforms' map centre.
        let shadow = shader_fn("cloud_shadow_fs");
        assert!(shadow.contains("vc_density(") && shadow.contains("u.displace.zw"));
    }

    #[test]
    fn the_ground_reads_the_shadow_map_blurred() {
        // RDR2 slide 56: the shadow map is blurred before the ground reads
        // it, so a shadow's edge is soft and steady, not a texel staircase.
        let module = wgpu::naga::front::wgsl::parse_str(SHADOW_BLUR_WGSL).expect("the shadow blur parses");
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .expect("the shadow blur validates");
        // A 5x5 binomial ([1 4 6 4 1] / 16 each way) from 3x3 bilinear taps:
        // the side tap sits between texels 1 and 2, its weight split 4:1.
        assert!(SHADOW_BLUR_WGSL.contains("const BLUR_TAP: f32 = 1.2;"));
        assert!(SHADOW_BLUR_WGSL.contains("const BLUR_SIDE: f32 = 0.3125;"));
        assert!(SHADOW_BLUR_WGSL.contains("const BLUR_MIDDLE: f32 = 0.375;"));
        let (tap, side) = (1.2f32, 0.3125f32);
        let near = side * (2.0 - tap);
        let far = side * (tap - 1.0);
        for (got, want) in [(far, 1.0), (near, 4.0), (0.375, 6.0)] {
            assert!((got - want / 16.0).abs() < 1e-6, "{got} vs {want}/16");
        }
        // The march writes a raw map, the blur the one the lighting binds.
        assert_eq!(SHADOW_BLUR_LABEL, "cloud_shadow_blur");
    }

    #[test]
    fn quality_is_high_or_low() {
        assert_eq!(quality_uniform(1.0)[0], 1.0);
        assert_eq!(quality_uniform(0.0)[0], 0.0);
        assert_eq!(quality_uniform(0.49)[0], 0.0);
        assert_eq!(quality_uniform(7.0)[0], 1.0);
        assert_eq!(quality_uniform(-3.0)[0], 0.0);
        assert_eq!(quality_uniform(f32::NAN)[0], 1.0);
    }

    #[test]
    fn low_quality_skips_the_costly_terms() {
        // The quality switch must reach the march: detail in the light
        // steps and the crease probe only when high.
        let march = shader_fn("vc_march");
        assert!(march.contains("let high = vc_high_quality();"));
        assert!(march.contains("vc_light_depth(p, sun_dir, cover, high, footprint)"));
        assert!(shader_fn("vc_light_depth").contains("high && j < VC_LIGHT_DETAIL"));
        assert!(march.contains("if (high) {"));
    }

    #[test]
    fn the_light_march_is_a_cone_of_six_that_never_rises_above_the_sun_ray() {
        // Nubis 2017: samples spread round the light's path average the
        // density there, so each ray's light carries less noise than samples
        // on one line. With the sun just under the horizon the lit part of a
        // belly is a skin a few metres thick: a sample lifted above the sun
        // ray lands deep in the deck and turned the sunset undersides dark
        // (results/T4-fix.md), so the cone's offsets never point up.
        let src = super::super::shaders::PROCEDURAL_SKY_SHADER_WGSL;
        assert!(src.contains("const VC_LIGHT_STEPS: i32 = 6;"));
        let light = shader_fn("vc_light_depth");
        assert!(light.contains("VC_LIGHT_CONE"), "the samples spread across a cone");
        assert!(light.contains("let cone_v = select(cone_v0, -cone_v0, cone_v0.y > 0.0);"), "cone_v points down");
        assert!(light.contains("max(k.y, 0.0)"), "offsets that would rise are laid level");
        // No long sample past the cone: it doubled the light's reach and
        // darkened the low-sun bellies further.
        assert!(!light.contains("VC_LIGHT_FINAL"));
        // The same cone every frame: no frame counter, blue noise or jitter
        // moves it (a moving light sample flickered the sunlit rims).
        for moving in ["u.intensity.w", "vc_blue_noise", "jitter"] {
            assert!(!light.contains(moving), "the cone does not read {moving}");
        }
        let march = shader_fn("vc_march");
        assert!(march.contains("vc_light_depth("));
        assert!(!march.contains("ls = ls * VC_LIGHT_GROWTH;"), "the line of steps is gone from the march");
    }

    #[test]
    fn the_light_march_stops_once_the_sun_is_gone() {
        // Past VC_LIGHT_OPAQUE even the multiple-scattering octave that
        // reaches furthest is dark: the remaining samples cannot change it.
        let light = shader_fn("vc_light_depth");
        assert!(light.contains("if (od > VC_LIGHT_OPAQUE) { break; }"));
    }

    #[test]
    fn every_light_sample_reads_the_noise() {
        // Samples from the maps alone followed the smooth coverage map, and
        // the grey undersides showed its level lines as contour rings.
        let light = shader_fn("vc_light_depth");
        assert!(light.contains("let ld = vc_density(lp, cover, with_detail, 0.0, footprint + 1.0, 0.0);"));
        assert!(!light.contains("vc_map_density"));
        assert!(!super::super::shaders::PROCEDURAL_SKY_SHADER_WGSL.contains("fn vc_map_density("));
    }

    #[test]
    fn detail_erodes_the_shape_before_its_edge() {
        // Eroding after the edge only touched the thin rim below density 1.
        let density = shader_fn("vc_density");
        assert!(density.contains("surface = surface - (erode - VC_ERODE_MEAN)"));
        assert!(!density.contains("d = vc_remap(d, erode"));
    }

    #[test]
    fn sky_dither_is_hashed_and_relative() {
        // A fixed dither from a hash linear in x and y striped the dark
        // dusk sky diagonally once exposure lifted it.
        let sky = shader_fn("sky_fs");
        assert!(sky.contains("vc_pixel_noise(vec2<u32>(in.clip_pos.xy))"));
        assert!(sky.contains("radiance * (1.0 + dither"));
        assert!(!sky.contains("31337u"));
    }

    #[test]
    fn light_steps_are_not_jittered() {
        // A jittered first light step (longer than the light's mean free
        // path) made sunlit rims flash from frame to frame.
        let light = shader_fn("vc_light_depth");
        assert!(light.contains("let mid = lt + ls * 0.5;"));
        assert!(!light.contains("light_jitter"));
    }

    #[test]
    fn the_band_is_flat_and_drawn_to_a_radius_round_the_camera() {
        // The user's choice (T5): no planet curvature, no 4 km span cut;
        // every ray is bounded by VC_DRAW_RADIUS of horizontal distance
        // (cloud_layer_tests.rs checks the geometry and the fade), so a
        // camera inside or above the band (a plane) is bounded alike.
        let src = super::super::shaders::PROCEDURAL_SKY_SHADER_WGSL;
        assert!(!src.contains("VC_PLANET_R") && !src.contains("vc_shell_"), "a flat band");
        assert!(!src.contains("VC_MAX_SPAN"), "no cut of a ray's stretch of slab");
        let march = shader_fn("vc_march");
        assert!(march.contains("vc_layer_span(cam, dir, base, top, VC_DRAW_RADIUS)"));
        assert!(march.contains("vc_draw_fade(t * flat)"), "extinction fades by horizontal distance");
        assert!(shader_fn("vc_density").contains("(p.y - vc_base()) / thick"));
        // The overcast fill past the drawn range ramps over the same radius.
        assert!(shader_fn("vc_march_ray").contains("1.0 - vc_draw_fade(fill_radius)"));
    }

    #[test]
    fn far_clouds_take_the_skys_aerial_perspective_not_a_fade() {
        // Hillaire 2016 sec 5.9.1: at the clouds' mean distance, from the
        // sky's own LUTs; the gaussian VC_FADE and the horizon fade are gone.
        let src = super::super::shaders::PROCEDURAL_SKY_SHADER_WGSL;
        assert!(!src.contains("VC_FADE"));
        let ray = shader_fn("vc_march_ray");
        assert!(ray.contains("vc_aerial(") && !ray.contains("smoothstep(0.0, 0.04, dir.y)"));
        let aerial = shader_fn("vc_aerial");
        assert!(aerial.contains("sample_transmittance(") && aerial.contains("sky_view_lut"));
    }

    // CPU copies of the shader's vc_to_clip, vc_from_clip and clip, to check
    // the formulas themselves.
    fn luma(c: [f32; 3]) -> f32 {
        0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
    }

    fn to_clip(c: [f32; 4]) -> [f32; 4] {
        let l = luma([c[0], c[1], c[2]]);
        let t = [c[0] / (1.0 + l), c[1] / (1.0 + l), c[2] / (1.0 + l)];
        [
            0.25 * t[0] + 0.5 * t[1] + 0.25 * t[2],
            0.5 * t[0] - 0.5 * t[2],
            -0.25 * t[0] + 0.5 * t[1] - 0.25 * t[2],
            c[3],
        ]
    }

    fn from_clip(v: [f32; 4]) -> [f32; 4] {
        let t = [v[0] + v[1] - v[2], v[0] + v[2], v[0] - v[1] - v[2]].map(|x| x.max(0.0));
        let k = 1.0 / (1.0 - luma(t)).max(1e-3);
        [t[0] * k, t[1] * k, t[2] * k, v[3]]
    }

    fn clip(h: [f32; 4], centre: [f32; 4], extent: [f32; 4]) -> ([f32; 4], f32) {
        let m = (0..4)
            .map(|i| (h[i] - centre[i]).abs() / extent[i].max(1e-4))
            .fold(0.0, f32::max);
        let s = m.max(1.0);
        (std::array::from_fn(|i| centre[i] + (h[i] - centre[i]) / s), m)
    }

    #[test]
    fn clip_space_round_trips_hdr_cloud_light() {
        // A shaded belly, a lit top and a sun-facing rim ~10x brighter.
        for c in [[0.3, 0.35, 0.45, 0.6], [2.4, 2.2, 1.9, 0.1], [24.0, 18.0, 11.0, 0.4]] {
            let back = from_clip(to_clip(c));
            for i in 0..4 {
                assert!((back[i] - c[i]).abs() <= 1e-3 * c[i].max(1.0), "{c:?} -> {back:?}");
            }
        }
        // Tonemapped, the rim is no longer ten times the body.
        let (body, rim) = (to_clip([2.4, 2.2, 1.9, 0.1]), to_clip([24.0, 18.0, 11.0, 0.4]));
        assert!(rim[0] / body[0] < 1.6);
    }

    #[test]
    fn clip_keeps_a_history_inside_and_pulls_one_outside_to_the_box() {
        let centre = [0.4, 0.0, 0.0, 0.5];
        let extent = [0.1, 0.05, 0.05, 0.2];
        let inside = [0.45, 0.01, -0.02, 0.6];
        let (kept, m) = clip(inside, centre, extent);
        assert!(m <= 1.0);
        assert_eq!(kept, inside);
        let outside = [0.4, 0.0, 0.0, 1.1]; // three half-widths out in alpha
        let (pulled, m) = clip(outside, centre, extent);
        assert!((m - 3.0).abs() < 1e-5);
        assert!((pulled[3] - 0.7).abs() < 1e-5, "lands on the box: {pulled:?}");
    }

    #[test]
    fn temporal_uniforms_match_the_shader_struct() {
        let module = wgpu::naga::front::wgsl::parse_str(
            super::super::shaders::PROCEDURAL_SKY_SHADER_WGSL,
        )
            .expect("procedural sky parses");
        let (_, ty) = module
            .types
            .iter()
            .find(|(_, ty)| ty.name.as_deref() == Some("CloudTemporal"))
            .expect("procedural sky declares CloudTemporal");
        assert_eq!(
            ty.inner.size(module.to_ctx()) as usize,
            std::mem::size_of::<CloudTemporalUniforms>()
        );
    }

    #[test]
    fn the_drift_step_is_how_far_the_wind_carried_the_clouds_since_last_frame() {
        // Wind (3, 4) at 8 m/s for half a second: 4 m along (0.6, 0.8).
        let step = drift_step([3.0, 4.0], 8.0, 10.0, 10.5);
        assert!((step[0] - 2.4).abs() < 1e-4 && (step[1] - 3.2).abs() < 1e-4, "{step:?}");
        // No wind set: the shader's default heading (1, 0.25).
        let step = drift_step([0.0, 0.0], 8.0, 0.0, 1.0);
        let n = (1.0f32 + 0.0625).sqrt();
        assert!((step[0] - 8.0 / n).abs() < 1e-4 && (step[1] - 2.0 / n).abs() < 1e-4, "{step:?}");
        // Exact a frame's step even an hour into the clock, where
        // differencing two f32 drift offsets loses centimetres.
        let step = drift_step([1.0, 0.0], 8.0, 3600.0, 3600.0 + 1.0 / 60.0);
        assert!((step[0] - 8.0 / 60.0).abs() < 1e-3, "{step:?}");
        // A held clock (a paused fixed time): no step.
        assert_eq!(drift_step([1.0, 0.0], 8.0, 5.0, 5.0), [0.0, 0.0]);
    }

    #[test]
    fn the_history_is_fetched_where_the_wind_had_the_cloud_last_frame() {
        // Reprojecting the camera's move alone fetched the sky a drifting
        // cloud had not yet covered: trails behind every cloud.
        let reproject = shader_fn("vc_reproject");
        assert!(
            reproject.contains("let world = cam + dir * dist - vec3<f32>(vc_t.drift.x, 0.0, vc_t.drift.y);"),
            "the reprojected point steps back by the drift"
        );
        assert!(reproject.contains("let v = world - vec3<f32>(vc_t.prev_right.w, vc_t.prev_up.w, vc_t.prev_forward.w);"));
        assert!(shader_fn("cloud_resolve_fs").contains("vc_reproject(cam, dir, ref_depth)"));
    }

    #[test]
    fn a_still_history_is_kept_through_the_samples_noise() {
        // With the drift in the reprojection a still view's history is
        // right; rejecting it at the moving tolerance along bright rims let
        // the fresh samples' noise through as flicker once TAA stopped
        // filtering the clouds (horizon flicker 0.076 -> 0.098).
        let resolve = shader_fn("cloud_resolve_fs");
        assert!(resolve.contains("let tol = mix(VC_TOL_STILL, 1.0, moving);"));
        assert!(super::super::shaders::PROCEDURAL_SKY_SHADER_WGSL.contains("const VC_TOL_STILL: f32 = "));
        assert!(resolve.contains("let reject = smoothstep(2.25 * tol, 4.5 * tol, m);"), "stale and fresh pixels");
        assert!(resolve.contains("let fast = smoothstep(3.0 * tol, 6.0 * tol, m);"));
    }

    #[test]
    fn a_pixel_blends_by_how_many_fresh_samples_its_history_holds() {
        // An instantaneous `moved` test dropped back to the slow weight the
        // frame a turn ended, so the sky it had just uncovered (seeded from a
        // blur) took some 130 frames to settle. The history now carries its
        // sample count, and a fresh sample is averaged in as one of n + 1.
        let src = super::super::shaders::PROCEDURAL_SKY_SHADER_WGSL;
        assert!(src.contains("@group(1) @binding(5) var vc_conf: texture_2d<f32>;"));
        let resolve = shader_fn("cloud_resolve_fs");
        assert!(resolve.contains("-> VcResolveOut"), "writes colour and sample count");
        assert!(resolve.contains("textureSampleLevel(vc_conf, vc_samp, uv, 0.0).r"));
        assert!(resolve.contains("max(1.0 / (n + 1.0), vc_t.params.z)"), "a running mean down to the still weight");
        // Moving caps the count where the old moving weight was.
        assert!(resolve.contains("min(n, mix(1.0 / vc_t.params.z - 1.0, 1.0 / vc_t.params.w - 1.0, moving))"));
        // Only a history far outside the box loses its count.
        assert!(resolve.contains("n = n * (1.0 - fast);"));
    }

    #[test]
    fn the_reference_marches_every_pixel_of_the_history() {
        assert_eq!(target_sizes(1280, 720, 0.0), ((1280, 720), (320, 360)));
        assert_eq!(target_sizes(1280, 720, 16.0), ((1280, 720), (1280, 720)));
        assert_eq!(target_sizes(1281, 721, 16.0), ((1284, 724), (1284, 724)));
    }

    #[test]
    fn reference_rays_are_a_whole_count_from_zero_to_the_cap() {
        assert_eq!(reference_rays(0.0), 0.0);
        assert_eq!(reference_rays(16.4), 16.0);
        assert_eq!(reference_rays(-3.0), 0.0);
        assert_eq!(reference_rays(f32::NAN), 0.0);
        assert_eq!(reference_rays(1.0e6), MAX_REFERENCE_RAYS as f32);
    }

    #[test]
    fn the_reference_shows_its_own_rays_without_history() {
        let march = shader_fn("cloud_march_fs");
        assert!(march.contains("let rays = u32(u.quality.w);"), "the ray count comes from the uniforms");
        assert!(march.contains("if (rays > 0u) {"), "the reference path is taken only when asked");
        let resolve = shader_fn("cloud_resolve_fs");
        assert!(
            resolve.contains("if (u.quality.w > 0.5) { return VcResolveOut(textureLoad(vc_raw, px, 0), 0.0, textureLoad(vc_raw_depth, px, 0).r); }"),
            "the reference skips the history"
        );
        let src = super::super::shaders::PROCEDURAL_SKY_SHADER_WGSL;
        assert!(src.contains(&format!("const VC_MAX_REFERENCE_RAYS: u32 = {}u;", MAX_REFERENCE_RAYS)));
    }

    #[test]
    fn a_fixed_cloud_time_replaces_the_clock_until_cleared() {
        assert_eq!(fixed_cloud_time(4.0), Some(4.0));
        assert_eq!(fixed_cloud_time(0.0), Some(0.0));
        assert_eq!(fixed_cloud_time(-1.0), None);
        assert_eq!(fixed_cloud_time(f32::NAN), None);
        assert_eq!(cloud_time(Some(4.0), 99.0), 4.0);
        assert_eq!(cloud_time(None, 99.0), 99.0);
    }
}
