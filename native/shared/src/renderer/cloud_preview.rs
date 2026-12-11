//! In-game previews of the cloud maps the sky reads (`draw_cloud_texture`)
//! and of a z-slice of its 3D noise (`draw_cloud_noise_slice`): a dev panel
//! shows the coverage, displacement, height LUT, weather strip and the
//! shape, detail and warp noise as they change. Each preview is drawn into a texture of its screen
//! size with a small render pass (channel picked, data shown as is), and
//! that texture is drawn as an ordinary 2D quad, so it layers with the rest
//! of the 2D batch (panel behind it, labels over it).
//!
//! Nothing is created until a game draws one; a frame that draws none
//! records no pass.

use super::cloud_map_gen::CloudMapGen;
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
    /// A z-slice of the 3D noise (`draw_cloud_noise_slice`).
    Shape = 4,
    Detail = 5,
    Warp = 6,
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

    /// `draw_cloud_noise_slice`'s sources: 0 shape, 1 detail, 2 warp.
    pub(super) fn volume_from_code(v: f64) -> Option<Self> {
        match v {
            v if v == 0.0 => Some(Self::Shape),
            v if v == 1.0 => Some(Self::Detail),
            v if v == 2.0 => Some(Self::Warp),
            _ => None,
        }
    }

    /// Index into `CloudNoise::volumes`, for the 3D sources.
    fn volume(self) -> Option<usize> {
        match self {
            Self::Shape => Some(0),
            Self::Detail => Some(1),
            Self::Warp => Some(2),
            _ => None,
        }
    }
}

/// Channel codes: 0 = RGB as stored, 1..4 = R, G, B, A alone as grey.
pub(super) const MAX_CHANNEL: u32 = 4;

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct PreviewUniform {
    /// x: 1 = nearest texel and base at the bottom (LUT, strip); y: channel;
    /// z: the 3D noise's z-slice (texel index).
    mode: [u32; 4],
}

/// The texel slice at `slice` (0 the first, 1 the last) of a `depth`-deep
/// volume. Why not, when `slice` is outside 0..1.
pub(super) fn slice_index(slice: f64, depth: u32) -> Option<u32> {
    if !(slice >= 0.0 && slice <= 1.0) {
        return None;
    }
    Some(((slice * depth as f64) as u32).min(depth - 1))
}

/// A slot's bind group over its source texture, kept between draws and made
/// again only when the source view changes (the live maps are built, other
/// maps are bound, the slot is resized).
#[derive(Default)]
struct SourceBinding {
    /// The view `group` binds; held, so its id cannot be reused meanwhile.
    view: Option<wgpu::TextureView>,
    group: Option<wgpu::BindGroup>,
}

impl SourceBinding {
    /// Bind `view`: `make` a group over it unless the one held already is.
    fn bind(&mut self, view: &wgpu::TextureView, make: impl FnOnce() -> wgpu::BindGroup) {
        if self.group.is_some() && self.view.as_ref() == Some(view) {
            return;
        }
        self.group = Some(make());
        self.view = Some(view.clone());
    }

    fn group(&self) -> Option<&wgpu::BindGroup> {
        self.group.as_ref()
    }
}

struct Slot {
    source: PreviewSource,
    channel: u32,
    /// Index in the 2D texture registry the quad draws.
    texture_idx: u32,
    size: (u32, u32),
    view: wgpu::TextureView,
    uniform: wgpu::Buffer,
    binding: SourceBinding,
}

pub(super) struct CloudPreviews {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    /// The same over a 3D texture's slice (`PREVIEW_VOLUME_WGSL`).
    volume_pipeline: wgpu::RenderPipeline,
    volume_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    slots: Vec<Slot>,
    /// Slots drawn this frame, rendered before the 2D pass.
    pending: Vec<usize>,
}

/// The preview targets: sRGB storage of the value's sRGB decode, so the 2D
/// pass (which samples it, then writes an sRGB swapchain) puts the data
/// value itself on screen, as an image viewer shows a non-colour PNG.
const TARGET_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

/// What both preview shaders share: the uniform, a full-screen triangle,
/// and the channel pick written out as the 2D pass expects it (see
/// TARGET_FORMAT).
macro_rules! preview_common_wgsl {
    () => {
        r#"
struct U { mode: vec4<u32> }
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

// Channel u.mode.y of `c` (0 RGB as stored, 1..4 R, G, B, A as grey),
// clamped, stored so the 2D pass shows the value itself.
fn shown(c: vec4<f32>) -> vec4<f32> {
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
"#
    };
}

/// A 2D cloud map, sampled (or texel for texel for the profile maps).
const PREVIEW_WGSL: &str = concat!(
    preview_common_wgsl!(),
    r#"
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;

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
    return shown(c);
}
"#
);

/// A 3D noise texture's slice, texel for texel (level 0), the channel picked.
const PREVIEW_VOLUME_WGSL: &str = concat!(
    preview_common_wgsl!(),
    r#"
@group(0) @binding(0) var src: texture_3d<f32>;

@fragment
fn fs(v: V) -> @location(0) vec4<f32> {
    let dims = textureDimensions(src, 0);
    let t = min(vec2<u32>(v.uv * vec2<f32>(dims.xy)), dims.xy - 1u);
    return shown(textureLoad(src, vec3<u32>(t, min(u.mode.z, dims.z - 1u)), 0));
}
"#
);

fn preview_pipeline(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::BindGroupLayout,
    source: &str,
) -> wgpu::RenderPipeline {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(layout)],
        immediate_size: 0,
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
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
    })
}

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
        let pipeline = preview_pipeline(device, "cloud_preview", &layout, PREVIEW_WGSL);
        let volume_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cloud_preview_volume_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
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
        let volume_pipeline =
            preview_pipeline(device, "cloud_preview_volume", &volume_layout, PREVIEW_VOLUME_WGSL);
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
            volume_pipeline,
            volume_layout,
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
            let Some(bind_group) = slot.binding.group() else {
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
            pass.set_pipeline(if slot.source.volume().is_some() {
                &self.volume_pipeline
            } else {
                &self.pipeline
            });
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

        let live = CloudMapGen::live(&self.cloud_map_gen).map(|g| [&g.coverage_view, &g.lut_view, &g.displacement_view]);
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
            PreviewSource::Shape | PreviewSource::Detail | PreviewSource::Warp => {
                unreachable!("from_code makes the 2D sources only")
            }
        };
        let previews = self.cloud_previews.as_mut().expect("made above");
        let device = &self.device;
        let CloudPreviews { slots, layout, sampler, pending, .. } = previews;
        let s = &mut slots[slot];
        let uniform = &s.uniform;
        s.binding.bind(view, || {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("cloud_preview_bg"),
                layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: uniform.as_entire_binding(),
                    },
                ],
            })
        });
        if !pending.contains(&slot) {
            pending.push(slot);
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

    /// Draw z-slice `slice` (0 the first, 1 the last; the nearest texel
    /// slice) of one of the clouds' 3D noise textures into the screen rect,
    /// texel for texel at level 0, as part of the 2D batch: `source` 0
    /// shape (128³), 1 detail, 2 warp (64³); `channel` as
    /// `draw_cloud_texture`. Always the current noise. Why not, when an
    /// argument is out of range.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_cloud_noise_slice(
        &mut self,
        source: f64,
        channel: f64,
        slice: f64,
        x: f64,
        y: f64,
        w: f64,
        h: f64,
    ) -> Result<(), String> {
        let source = PreviewSource::volume_from_code(source)
            .ok_or_else(|| format!("source {source}: expected 0 (shape), 1 (detail) or 2 (warp)"))?;
        if !(channel >= 0.0 && channel <= MAX_CHANNEL as f64 && channel.fract() == 0.0) {
            return Err(format!("channel {channel}: expected 0 (RGB) to 4 (A)"));
        }
        let volume = source.volume().expect("a 3D source");
        let depth = super::cloud_noise::VOLUME_SIZES[volume];
        let z = slice_index(slice, depth).ok_or_else(|| format!("slice {slice}: expected 0 to 1"))?;
        let channel = channel as u32;
        let size =
            preview_size(w, h).ok_or_else(|| format!("size {w} x {h}: expected at least 1 x 1"))?;
        if self.cloud_previews.is_none() {
            self.cloud_previews = Some(CloudPreviews::new(&self.device));
        }
        let slot = self.preview_slot(source, channel, size);
        let view = [
            &self.cloud_noise.shape_view,
            &self.cloud_noise.detail_view,
            &self.cloud_noise.warp_view,
        ][volume];
        let previews = self.cloud_previews.as_mut().expect("made above");
        let s = &previews.slots[slot];
        let uniform = PreviewUniform { mode: [0, channel, z, 0] };
        self.queue.write_buffer(&s.uniform, 0, bytemuck::bytes_of(&uniform));
        let device = &self.device;
        let CloudPreviews { slots, volume_layout, pending, .. } = previews;
        let s = &mut slots[slot];
        let uniform = &s.uniform;
        s.binding.bind(view, || {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("cloud_preview_volume_bg"),
                layout: volume_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: uniform.as_entire_binding(),
                    },
                ],
            })
        });
        if !pending.contains(&slot) {
            pending.push(slot);
        }
        let texture_idx = previews.slots[slot].texture_idx;
        self.draw_textured_quad(
            x as f32, y as f32, w as f32, h as f32, 0.0, 0.0, 1.0, 1.0, [1.0; 4], texture_idx,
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
                // A noise slice rewrites its slice each draw.
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            },
        );
        let slot = Slot {
            source,
            channel,
            texture_idx,
            size,
            view,
            uniform: buffer,
            binding: SourceBinding::default(),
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
    fn the_shaders_parse() {
        for src in [PREVIEW_WGSL, PREVIEW_VOLUME_WGSL] {
            let module = naga::front::wgsl::parse_str(src)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{e:?}"));
        }
    }

    #[test]
    fn a_slot_makes_its_bind_group_again_only_when_its_source_view_changes() {
        // draw_cloud_texture runs every frame the panel shows: one bind
        // group per source texture, not one per draw.
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::all(),
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let Some(device) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
            .ok()
            .and_then(|a| pollster::block_on(a.request_device(&wgpu::DeviceDescriptor::default())).ok())
            .map(|(d, _)| d)
        else {
            eprintln!("skip: no GPU adapter in this environment");
            return;
        };
        let view = || {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: None,
                    size: wgpu::Extent3d { width: 4, height: 4, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &[] });
        let (a, b) = (view(), view());
        let mut made = 0;
        let mut binding = SourceBinding::default();
        for v in [&a, &a, &a.clone(), &b, &b, &a] {
            binding.bind(v, || {
                made += 1;
                device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &layout, entries: &[] })
            });
            assert!(binding.group().is_some());
        }
        assert_eq!(made, 3, "a, then b, then a again");
    }

    #[test]
    fn noise_slices_pick_the_nearest_texel_slice() {
        assert_eq!(PreviewSource::volume_from_code(0.0), Some(PreviewSource::Shape));
        assert_eq!(PreviewSource::volume_from_code(2.0), Some(PreviewSource::Warp));
        assert_eq!(PreviewSource::volume_from_code(3.0), None);
        assert_eq!(slice_index(0.0, 128), Some(0));
        assert_eq!(slice_index(0.5, 128), Some(64));
        assert_eq!(slice_index(1.0, 64), Some(63));
        assert_eq!(slice_index(0.999, 64), Some(63));
        assert_eq!(slice_index(1.01, 64), None);
        assert_eq!(slice_index(f64::NAN, 64), None);
    }
}
