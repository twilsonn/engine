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
//!    pixel fetches where its cloud was last frame and clips that to this
//!    frame's samples around it; the freshly marched pixel blends its new
//!    sample in, the other three keep the history. The grain averages out
//!    over a few updates of each pixel.
//!
//! The sky pass then samples the resolved texture (bilinear) instead of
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
/// Weight of a fresh sample in the history. Each pixel gets one every four
/// frames, so this averages about five of them (twenty frames), enough to
/// smooth the march's jitter; the clipping keeps it from ghosting.
const BLEND: f32 = 0.2;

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
