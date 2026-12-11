//! In-game previews of the cloud maps the sky reads (`draw_cloud_texture`):
//! a dev panel shows the coverage, displacement, height LUT and weather
//! strip as they change. Each preview is drawn into a texture of its screen
//! size with a small render pass (channel picked, data shown as is), and
//! that texture is drawn as an ordinary 2D quad, so it layers with the rest
//! of the 2D batch (panel behind it, labels over it).
//!
//! Nothing is created until a game draws one; a frame that draws none
//! records no pass.

use super::cloud_maps::{COVERAGE, DISPLACEMENT, HEIGHT_LUT};
use super::material_indirection::{TextureColorSpace, TextureSemantic};
use super::Renderer;

/// What `draw_cloud_texture` can show.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum PreviewSource {
    Coverage = 0,
    Displacement = 1,
    /// The whole LUT: a column per weather type, the cloud base at the bottom.
    HeightLut = 2,
    /// The weather's mixed column the clouds read, the base at the bottom.
    WeatherStrip = 3,
}

impl PreviewSource {
    pub(super) fn from_code(v: f64) -> Option<Self> {
        match v {
            v if v == 0.0 => Some(Self::Coverage),
            v if v == 1.0 => Some(Self::Displacement),
            v if v == 2.0 => Some(Self::HeightLut),
            v if v == 3.0 => Some(Self::WeatherStrip),
            _ => None,
        }
    }

    /// Small maps whose texels should stay crisp, drawn base-down.
    fn is_profile(self) -> bool {
        matches!(self, Self::HeightLut | Self::WeatherStrip)
    }
}

/// Channel codes: 0 = RGB as stored, 1..4 = R, G, B, A alone as grey.
pub(super) const MAX_CHANNEL: u32 = 4;

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct PreviewUniform {
    /// x: 1 = nearest texel and base at the bottom (LUT, strip); y: channel.
    mode: [u32; 4],
}

struct Slot {
    source: PreviewSource,
    channel: u32,
    /// Index in the 2D texture registry the quad draws.
    texture_idx: u32,
    size: (u32, u32),
    view: wgpu::TextureView,
    uniform: wgpu::Buffer,
    bind_group: Option<wgpu::BindGroup>,
}

pub(super) struct CloudPreviews {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    slots: Vec<Slot>,
    /// Slots drawn this frame, rendered before the 2D pass.
    pending: Vec<usize>,
}

/// The preview targets: sRGB storage of the value's sRGB decode, so the 2D
/// pass (which samples it, then writes an sRGB swapchain) puts the data
/// value itself on screen, as an image viewer shows a non-colour PNG.
const TARGET_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

const PREVIEW_WGSL: &str = r#"
struct U { mode: vec4<u32> }
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var<uniform> u: U;

struct V { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> }

@vertex
fn vs(@builtin(vertex_index) i: u32) -> V {
    let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    var o: V;
    o.pos = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    o.uv = uv;
    return o;
}

fn to_linear(c: f32) -> f32 {
    return select(pow((c + 0.055) / 1.055, 2.4), c / 12.92, c <= 0.04045);
}

@fragment
fn fs(v: V) -> @location(0) vec4<f32> {
    // Sampled in uniform control flow (mip by the screen footprint), then
    // replaced by the nearest texel for the small profile maps.
    var c = textureSample(src, samp, v.uv);
    if (u.mode.x == 1u) {
        let dims = vec2<f32>(textureDimensions(src));
        let uv = vec2<f32>(v.uv.x, 1.0 - v.uv.y);
        let t = min(vec2<u32>(uv * dims), vec2<u32>(dims) - 1u);
        c = textureLoad(src, t, 0);
    }
    var rgb = c.rgb;
    switch u.mode.y {
        case 1u: { rgb = vec3<f32>(c.r); }
        case 2u: { rgb = vec3<f32>(c.g); }
        case 3u: { rgb = vec3<f32>(c.b); }
        case 4u: { rgb = vec3<f32>(c.a); }
        default: {}
    }
    rgb = clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(to_linear(rgb.r), to_linear(rgb.g), to_linear(rgb.b), 1.0);
}
"#;

impl CloudPreviews {
    fn new(device: &wgpu::Device) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cloud_preview_bgl"),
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
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cloud_preview"),
            source: wgpu::ShaderSource::Wgsl(PREVIEW_WGSL.into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cloud_preview_layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("cloud_preview"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: TARGET_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        // The maps tile, so the wide ones wrap; trilinear across their mips.
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("cloud_preview"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        Self {
            pipeline,
            layout,
            sampler,
            slots: Vec::new(),
            pending: Vec::new(),
        }
    }

    pub(super) fn begin_frame(&mut self) {
        self.pending.clear();
    }

    /// Render this frame's previews into their textures (before the 2D pass
    /// that draws them).
    pub(super) fn record(&self, encoder: &mut wgpu::CommandEncoder) {
        for &i in &self.pending {
            let slot = &self.slots[i];
            let Some(bind_group) = slot.bind_group.as_ref() else {
                continue;
            };
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("cloud_preview"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &slot.view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
    }
}

/// A draw size in whole pixels, 1 to 2048 a side.
pub(super) fn preview_size(w: f64, h: f64) -> Option<(u32, u32)> {
    if !(w.is_finite() && h.is_finite()) || w < 1.0 || h < 1.0 {
        return None;
    }
    Some(((w.round() as u32).min(2048), (h.round() as u32).min(2048)))
}

impl Renderer {
    /// Draw one of the cloud maps the sky reads into the screen rect
    /// (`x`, `y`, `w`, `h`, 2D coordinates) as part of the 2D batch:
    /// `source` 0 coverage, 1 displacement, 2 height LUT (a column per
    /// weather type, base at the bottom), 3 the weather's mixed strip;
    /// `channel` 0 RGB as stored, 1..4 R, G, B or A alone as grey. Shows the
    /// live maps once a game has built them (`cloud_map_gen.rs`), else the
    /// bound ones; always the current state. Why not, when an argument is
    /// out of range.
    pub fn draw_cloud_texture(
        &mut self,
        source: f64,
        channel: f64,
        x: f64,
        y: f64,
        w: f64,
        h: f64,
    ) -> Result<(), String> {
        let source = PreviewSource::from_code(source)
            .ok_or_else(|| format!("source {source}: expected 0 to 3"))?;
        if !(channel >= 0.0 && channel <= MAX_CHANNEL as f64 && channel.fract() == 0.0) {
            return Err(format!("channel {channel}: expected 0 (RGB) to 4 (A)"));
        }
        let channel = channel as u32;
        let size =
            preview_size(w, h).ok_or_else(|| format!("size {w} x {h}: expected at least 1 x 1"))?;
        if self.cloud_previews.is_none() {
            self.cloud_previews = Some(CloudPreviews::new(&self.device));
        }
        let slot = self.preview_slot(source, channel, size);

        // Fields, not `live_cloud_map_views`: the previews are borrowed below.
        let live = self
            .cloud_map_gen
            .as_ref()
            .filter(|g| g.built())
            .map(|g| [&g.coverage_view, &g.lut_view, &g.displacement_view]);
        let view = match source {
            PreviewSource::Coverage => {
                live.map_or(self.cloud_maps.preview_view(COVERAGE), |l| l[0])
            }
            PreviewSource::HeightLut => {
                live.map_or(self.cloud_maps.preview_view(HEIGHT_LUT), |l| l[1])
            }
            PreviewSource::Displacement => {
                live.map_or(self.cloud_maps.preview_view(DISPLACEMENT), |l| l[2])
            }
            PreviewSource::WeatherStrip => self.cloud_maps.strip_view(),
        };
        let previews = self.cloud_previews.as_mut().expect("made above");
        let s = &previews.slots[slot];
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cloud_preview_bg"),
            layout: &previews.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&previews.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: s.uniform.as_entire_binding(),
                },
            ],
        });
        previews.slots[slot].bind_group = Some(bind_group);
        if !previews.pending.contains(&slot) {
            previews.pending.push(slot);
        }
        let texture_idx = previews.slots[slot].texture_idx;
        self.draw_textured_quad(
            x as f32,
            y as f32,
            w as f32,
            h as f32,
            0.0,
            0.0,
            1.0,
            1.0,
            [1.0; 4],
            texture_idx,
        );
        Ok(())
    }

    /// The preview slot for (`source`, `channel`), its target `size`:
    /// made, or resized, as needed.
    fn preview_slot(&mut self, source: PreviewSource, channel: u32, size: (u32, u32)) -> usize {
        let previews = self.cloud_previews.as_ref().expect("made by the caller");
        let found = previews
            .slots
            .iter()
            .position(|s| s.source == source && s.channel == channel);
        if let Some(i) = found {
            if previews.slots[i].size == size {
                return i;
            }
        }
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("cloud_preview"),
            size: wgpu::Extent3d {
                width: size.0,
                height: size.1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: TARGET_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group_2d = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cloud_preview_2d"),
            layout: &self.texture_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });
        let global_id = self.material_system.indirection.register_texture(
            super::material_indirection::ResidentTexture {
                view: view.clone(),
                width: size.0,
                height: size.1,
                mip_count: 1,
                color_space: TextureColorSpace::Srgb,
                semantic: TextureSemantic::General,
                hardware_srgb_decode: true,
                global_2d: true,
            },
        );
        let texture_idx = match found {
            Some(i) => {
                // Resized: replace its registry entry in place.
                let idx = self.cloud_previews.as_ref().expect("made").slots[i].texture_idx as usize;
                if let Some(old) = self.global_texture_ids.get(idx).copied() {
                    self.material_system
                        .indirection
                        .retire_texture(&self.queue, old);
                }
                self.textures[idx] = texture;
                self.texture_bind_groups[idx] = bind_group_2d;
                self.texture_sizes[idx] = size;
                self.global_texture_ids[idx] = global_id;
                idx as u32
            }
            None => {
                let idx = self.texture_bind_groups.len() as u32;
                self.textures.push(texture);
                self.texture_bind_groups.push(bind_group_2d);
                self.texture_sizes.push(size);
                self.global_texture_ids.push(global_id);
                idx
            }
        };
        let uniform = PreviewUniform {
            mode: [source.is_profile() as u32, channel, 0, 0],
        };
        let buffer = wgpu::util::DeviceExt::create_buffer_init(
            &self.device,
            &wgpu::util::BufferInitDescriptor {
                label: Some("cloud_preview_mode"),
                contents: bytemuck::bytes_of(&uniform),
                usage: wgpu::BufferUsages::UNIFORM,
            },
        );
        let slot = Slot {
            source,
            channel,
            texture_idx,
            size,
            view,
            uniform: buffer,
            bind_group: None,
        };
        let previews = self.cloud_previews.as_mut().expect("made");
        match found {
            Some(i) => {
                previews.slots[i] = slot;
                i
            }
            None => {
                previews.slots.push(slot);
                previews.slots.len() - 1
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sources_and_sizes_are_checked() {
        assert_eq!(PreviewSource::from_code(0.0), Some(PreviewSource::Coverage));
        assert_eq!(
            PreviewSource::from_code(3.0),
            Some(PreviewSource::WeatherStrip)
        );
        assert_eq!(PreviewSource::from_code(4.0), None);
        assert_eq!(PreviewSource::from_code(1.5), None);
        assert_eq!(preview_size(200.4, 128.6), Some((200, 129)));
        assert_eq!(preview_size(0.5, 10.0), None);
        assert_eq!(preview_size(f64::NAN, 10.0), None);
        assert_eq!(preview_size(5000.0, 10.0), Some((2048, 10)));
    }

    #[test]
    fn the_shader_parses() {
        let module = naga::front::wgsl::parse_str(PREVIEW_WGSL)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(PREVIEW_WGSL)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{e:?}"));
    }
}
