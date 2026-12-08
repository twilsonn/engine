//! Volumetric clouds, spread over frames.
//!
//! Marching the cloud layer for every sky pixel every frame cost ~2.6 ms at
//! 720p and left a fine grain from the per-pixel step jitter. Instead, before
//! the scene pass:
//!
//! 1. `cloud_march` marches one pixel of each 2x2 block of a half-resolution
//!    history, a different one each frame: 1/16 of the screen's pixels per
//!    frame, with a jitter that also changes every frame. Marching the whole
//!    half-resolution target took 2.3 ms of GPU at 1080p.
//! 2. `cloud_resolve` updates the history (ping-pong, half resolution): each
//!    pixel fetches (bicubic) where its cloud was last frame and compares it
//!    with a box around this frame's samples nearby, in a tonemapped YCoCg
//!    space. The freshly marched pixel blends its new sample in; the other
//!    three keep their history unless it lies well outside the box. The
//!    grain averages out over a few updates of each pixel.
//!
//!    Two earlier choices made the clouds flicker and smear. Clamping the
//!    three stale pixels into the box every frame snapped cloud edges to
//!    whatever this frame's jittered samples happened to hit; and a bilinear
//!    history fetch, repeated every frame for ~20 frames, blurred the clouds
//!    whenever the camera moved.
//!
//! The sky pass then samples the resolved texture (bicubic) instead of
//! marching. Both passes are entry points of the procedural sky shader, so
//! they share its uniforms, LUTs and noise (group 0); this module owns group
//! 1, the temporal targets.
//!
//! Geometry still draws over the clouds, as it does over the sky: clouds in
//! front of buildings need the scene's depth, which is a later step.

use super::lazy_pipeline::LazyRenderPipeline;
use super::Renderer;

/// rgb = light scattered toward the camera, a = transmittance.
const COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Distance to the cloud (m), for reprojection: f32, as it reaches 30 km.
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;
/// Weight of a fresh sample in a history that agrees with its neighbourhood.
/// Each pixel gets one every four frames, so this averages about six of them
/// (some twenty-five frames), enough to smooth the march's jitter. The
/// resolve raises it toward 1 where the history disagrees, which keeps that
/// from ghosting.
const BLEND: f32 = 0.15;

/// `CloudTemporal` in the procedural sky shader.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct CloudTemporalUniforms {
    pub(super) prev_right: [f32; 4],
    pub(super) prev_up: [f32; 4],
    pub(super) prev_forward: [f32; 4],
    /// x = frame index, y = 1 when the history is usable, z = blend weight.
    pub(super) params: [f32; 4],
}

struct Targets {
    /// The history's size; the march target is half of it.
    size: (u32, u32),
    /// Kept alive for their views.
    _textures: Vec<wgpu::Texture>,
    raw_view: wgpu::TextureView,
    raw_depth_view: wgpu::TextureView,
    history_views: [wgpu::TextureView; 2],
    /// `bind_groups[i]` binds history `i` as `vc_hist`: the resolve reads
    /// the one it does not write, the sky the one just written.
    bind_groups: [wgpu::BindGroup; 2],
}

pub(super) struct VolumetricClouds {
    pub(super) bgl: wgpu::BindGroupLayout,
    uniform_buffer: wgpu::Buffer,
    sampler: wgpu::Sampler,
    march_pipeline: LazyRenderPipeline,
    resolve_pipeline: LazyRenderPipeline,
    targets: Option<Targets>,
    frame: u32,
    /// The history written this frame (0 or 1).
    current: usize,
    /// The history holds the clouds of the camera in `prev_basis`.
    history_valid: bool,
    prev_basis: [[f32; 4]; 3],
}

/// `SkyUniforms::quality` for a quality level: x = 1 high, 0 low. Anything
/// from 0.5 up is high; not a number (a bad value from script) is high, the
/// default, rather than silently the cheap march.
pub(super) fn quality_uniform(level: f32) -> [f32; 4] {
    let high = level.is_nan() || level >= 0.5;
    [if high { 1.0 } else { 0.0 }, 0.0, 0.0, 0.0]
}

/// The history's size for a `w` x `h` render: about half, and even, so the
/// march target (half of it) covers exactly the same screen as the history.
pub(super) fn half_size(w: u32, h: u32) -> (u32, u32) {
    (w.div_ceil(4).max(1) * 2, h.div_ceil(4).max(1) * 2)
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
            &[target(COLOR_FORMAT)],
        );
        Self {
            bgl,
            uniform_buffer,
            sampler,
            march_pipeline,
            resolve_pipeline,
            targets: None,
            frame: 0,
            current: 0,
            history_valid: false,
            prev_basis: [[0.0; 4]; 3],
        }
    }

    /// (Re)create the targets at `size`. A new size drops the history.
    fn ensure_targets(&mut self, device: &wgpu::Device, size: (u32, u32)) {
        if self.targets.as_ref().is_some_and(|t| t.size == size) {
            return;
        }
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
        let march_size = ((size.0 / 2).max(1), (size.1 / 2).max(1));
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
        let bind_group = |hist: &wgpu::TextureView| {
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
                ],
            })
        };
        let bind_groups = [bind_group(&history_views[0]), bind_group(&history_views[1])];
        let [h0, h1] = history;
        self.targets = Some(Targets {
            size,
            _textures: vec![raw, raw_depth, h0, h1],
            raw_view,
            raw_depth_view,
            history_views,
            bind_groups,
        });
        self.history_valid = false;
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
}

impl Renderer {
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
        let size = if on { half_size(pw, ph) } else { (1, 1) };
        let device = self.device.clone();
        self.volumetric.ensure_targets(&device, size);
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

        let vc = &mut self.volumetric;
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
                0.0,
            ],
        };
        self.queue
            .write_buffer(&vc.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));
        vc.current = 1 - vc.current;
        let targets = vc.targets.as_ref().expect("cloud targets were just ensured");

        profiler.begin("cloud_march");
        {
            let ts = profiler.pass_timestamp_writes("cloud_march");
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
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &targets.history_views[vc.current],
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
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

        vc.prev_basis = basis;
        vc.history_valid = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn history_size_is_even_and_never_zero() {
        assert_eq!(half_size(1920, 1080), (960, 540));
        assert_eq!(half_size(1281, 721), (642, 362));
        assert_eq!(half_size(1, 1), (2, 2));
        assert_eq!(half_size(0, 0), (2, 2));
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
    fn history_is_read_bicubic_by_the_resolve_and_the_sky() {
        // Both through the clamped fetch: the sky's unclamped one rang into
        // dark rims and coloured fringes at partly covered edges.
        assert!(shader_fn("vc_sample_history").contains("vc_sample_catmull_rom(vc_hist"));
        assert!(shader_fn("cloud_resolve_fs").contains("vc_sample_history("));
        assert!(shader_fn("sky_fs").contains("vc_sample_history("));
        assert!(!shader_fn("cloud_resolve_fs").contains("textureSampleLevel(vc_hist"));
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
        assert!(march.contains("high && j < VC_LIGHT_DETAIL"));
        assert!(march.contains("if (high) {"));
    }

    #[test]
    fn detail_erodes_the_shape_before_its_edge() {
        // Eroding after the edge only touched the thin rim below density 1.
        let density = shader_fn("vc_density");
        assert!(density.contains("surface = surface - (erode - VC_ERODE_MEAN)"));
        assert!(!density.contains("d = vc_remap(d, erode"));
    }

    #[test]
    fn march_samples_spread_over_the_pixel() {
        // Sampling every history pixel at its centre made each one all cloud
        // or all sky: a staircase on every edge. Each pixel enters the
        // pattern at its own point, or rows streak.
        assert!(shader_fn("cloud_march_fs").contains("vc_subpixel_jitter(u.intensity.w, start)"));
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
        let march = shader_fn("vc_march");
        assert!(march.contains("lt + ls * 0.5"));
        assert!(!march.contains("light_jitter"));
    }

    #[test]
    fn distant_clouds_fade_on_a_gaussian() {
        // exp(-d / 16 km) left clouds 10 km out at half strength, where the
        // march's noise shows most; the gaussian keeps near ones crisp.
        assert!(shader_fn("cloud_march_fs").contains("exp(-fade * fade)"));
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
}
