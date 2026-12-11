//! The 2D maps of Red Dead Redemption 2's cloud model (Bauer, SIGGRAPH 2019
//! Advances, slides 14-17), loaded from a game's baked files and bound to the
//! procedural sky next to the 3D noise (group 0, bindings 9 to 11):
//!
//! - coverage: two cloud layers' coverage over the ground, R and G; it tiles.
//! - height LUT: one column per weather type, one row per altitude in the
//!   cloud band (row 0 = its base); R/G = each layer's threshold offset,
//!   B = noise erosion softness. The sky does not bind the LUT itself but a
//!   one-column strip mixed from its columns by the weather's weights
//!   (`CloudMaps::set_weather_mix`), as RDR2 copies the active weather's
//!   column into a 1 x 128 strip so weather changes can blend (slide 16).
//! - displacement: offsets for the 3D noise lookup, centred on 0.5; it tiles.
//!
//! The volumetric clouds take their whole shape from these maps
//! (`vc_density` in shaders/env.rs). The flat deck and the ground's cloud
//! shadows still use the procedural field.
//!
//! The game owns their lifetime: it loads each map (`CloudMaps::load`), binds
//! a set (`Renderer::set_cloud_maps`) and unloads them when it is done. Until
//! a set is bound, placeholders are: no coverage, a LUT that removes both
//! layers and no displacement, so a game that loads none draws no volumetric
//! clouds. The bind group holds its own reference to each texture, so a map
//! unloaded while bound stays alive until the next bind.

use super::cloud_noise::CloudNoise;

/// `format` codes of `bloom_load_cloud_map`, as the baked `.json` names them.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum RawFormat {
    /// "rg16unorm": the coverage map.
    Rg16Unorm,
    /// "rgba8unorm": the LUT and displacement map.
    Rgba8Unorm,
}

impl RawFormat {
    pub(super) fn from_code(code: u32) -> Option<Self> {
        match code {
            1 => Some(Self::Rg16Unorm),
            2 => Some(Self::Rgba8Unorm),
            _ => None,
        }
    }

    fn channels(self) -> usize {
        match self {
            Self::Rg16Unorm => 2,
            Self::Rgba8Unorm => 4,
        }
    }

    /// `Rg16Unorm` needs the TEXTURE_FORMAT_16BIT_NORM feature, which the
    /// renderer does not ask for; a half float keeps 11 bits of a 0..1
    /// coverage, more than the bake's smooth fields need.
    fn gpu_format(self) -> wgpu::TextureFormat {
        match self {
            Self::Rg16Unorm => wgpu::TextureFormat::Rg16Float,
            Self::Rgba8Unorm => wgpu::TextureFormat::Rgba8Unorm,
        }
    }
}

/// A baked `.raw` (texels in row order, x fastest, little-endian, no header)
/// as linear 0..1 channels, after checking it holds exactly `w` x `h` texels.
pub(super) fn decode(bytes: &[u8], format: RawFormat, w: u32, h: u32) -> Result<Vec<f32>, String> {
    if w == 0 || h == 0 || w > 8192 || h > 8192 {
        return Err(format!("size {w} x {h} is out of range (1 to 8192)"));
    }
    let texels = w as usize * h as usize;
    // Both formats are 4 bytes a texel.
    let expected = texels * 4;
    if bytes.len() != expected {
        return Err(format!(
            "{} bytes, expected {expected} for {w} x {h} {format:?}",
            bytes.len()
        ));
    }
    Ok(match format {
        RawFormat::Rg16Unorm => bytes
            .chunks_exact(2)
            .map(|b| u16::from_le_bytes([b[0], b[1]]) as f32 / 65535.0)
            .collect(),
        RawFormat::Rgba8Unorm => bytes.iter().map(|&b| b as f32 / 255.0).collect(),
    })
}

/// The mip levels of a `w` x `h` image, level 0 first. Only a map whose
/// sides are both powers of two (the tiling ones) gets a chain: halving it
/// is an exact 2x2 average that never wraps. Others (the LUT, read at level
/// 0 only) get level 0 alone.
pub(super) fn mip_chain(level0: Vec<f32>, w: u32, h: u32, channels: usize) -> Vec<(u32, u32, Vec<f32>)> {
    let mut levels = vec![(w, h, level0)];
    if !(w.is_power_of_two() && h.is_power_of_two()) {
        return levels;
    }
    loop {
        let (sw, sh, src) = levels.last().expect("level 0 is there");
        let (sw, sh) = (*sw, *sh);
        if sw == 1 && sh == 1 {
            return levels;
        }
        let (dw, dh) = ((sw / 2).max(1), (sh / 2).max(1));
        let mut dst = vec![0.0f32; dw as usize * dh as usize * channels];
        for y in 0..dh {
            for x in 0..dw {
                for c in 0..channels {
                    let mut sum = 0.0;
                    for (ox, oy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                        // A side already at 1 texel repeats it.
                        let sx = (x * 2 + ox).min(sw - 1);
                        let sy = (y * 2 + oy).min(sh - 1);
                        sum += src[(sy as usize * sw as usize + sx as usize) * channels + c];
                    }
                    dst[(y as usize * dw as usize + x as usize) * channels + c] = sum * 0.25;
                }
            }
        }
        levels.push((dw, dh, dst));
    }
}

/// Linear 0..1 channels in the GPU format's bytes.
pub(super) fn encode(format: RawFormat, texels: &[f32]) -> Vec<u8> {
    match format {
        RawFormat::Rg16Unorm => texels
            .iter()
            .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
            .collect(),
        RawFormat::Rgba8Unorm => texels
            .iter()
            .map(|&v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
            .collect(),
    }
}

struct CloudMap {
    /// Kept for its view.
    _texture: wgpu::Texture,
    view: wgpu::TextureView,
    /// Level 0 on the CPU, for a map narrow enough to be a height LUT: the
    /// weather strip is mixed from it. None for the wide (tiling) maps.
    lut: Option<LutTexels>,
}

/// A height LUT's texels: `width` columns of `height` rows, RGBA, x fastest.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct LutTexels {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) texels: Vec<f32>,
}

/// The most weather columns a height LUT may have, and so the most weights
/// `set_weather_mix` takes. RDR2's atlas has a column per weather type; a
/// wider map is a tiling one and keeps no CPU copy.
pub(super) const MAX_LUT_COLUMNS: usize = 4;

/// The weights until the game sets its own: the LUT's first column alone.
pub(super) const DEFAULT_WEATHER_MIX: [f32; MAX_LUT_COLUMNS] = [1.0, 0.0, 0.0, 0.0];

/// The weights `set_weather_mix` keeps: each finite and at least 0, summing
/// to 1. None when none is above 0 (there is nothing to mix).
pub(super) fn weather_mix_weights(w: [f32; MAX_LUT_COLUMNS]) -> Option<[f32; MAX_LUT_COLUMNS]> {
    let w = w.map(|v| if v.is_finite() { v.max(0.0) } else { 0.0 });
    let sum: f32 = w.iter().sum();
    if sum <= 0.0 {
        return None;
    }
    Some(w.map(|v| v / sum))
}

/// The weather strip: one column of `lut.height` rows, RGBA, mixed from
/// the LUT's columns by their weights. A weight on a column the LUT does
/// not have is dropped and the rest renormalized; with none left the strip
/// is the first column.
///
/// The layer offsets (R, G) crossfade rather than average: each column's
/// offset is raised by 1 - min(1, 2w), so its layers grow in over the first
/// half of its weight and are whole from 0.5 up, and the strip takes the
/// lowest offset of any column. Halfway between two weathers both are
/// there. An average (RDR2's lerp of the strip) puts two columns whose
/// layers sit at different heights at 0.5 everywhere midway, which with the
/// coverage thresholds is an empty sky: the old clouds dissolve before the
/// new ones form. The softness (B) and A are the weighted average.
pub(super) fn mix_strip(lut: &LutTexels, weights: [f32; MAX_LUT_COLUMNS]) -> Vec<f32> {
    let columns = (lut.width as usize).min(MAX_LUT_COLUMNS);
    let mut w = [0.0f32; MAX_LUT_COLUMNS];
    w[..columns].copy_from_slice(&weights[..columns]);
    let w = weather_mix_weights(w).unwrap_or(DEFAULT_WEATHER_MIX);
    let width = lut.width as usize;
    let mut strip = vec![0.0f32; lut.height as usize * 4];
    for row in 0..lut.height as usize {
        let out = &mut strip[row * 4..][..4];
        out[0] = 1.0;
        out[1] = 1.0;
        for (column, &weight) in w.iter().enumerate().take(columns) {
            if weight == 0.0 {
                continue;
            }
            let texel = &lut.texels[(row * width + column) * 4..][..4];
            let fade = 1.0 - (2.0 * weight).min(1.0);
            for c in 0..2 {
                out[c] = out[c].min(texel[c] + fade);
            }
            for c in 2..4 {
                out[c] += texel[c] * weight;
            }
        }
    }
    strip
}

/// The span of the cloud band, as fractions of its height (0 = base, 1 =
/// top), where `strip` lets either layer through: a LUT offset of 1 removes
/// a layer (the shader fades it out over the last `CLOUD_LAYER_FADE`), and
/// the strip is read linearly between row centres, so the span reaches to
/// the next row past each end. `[1, 0]` (empty) when no row has a layer.
/// The march and the cloud shadow pass clip to it: a thin weather layer high
/// in a deep band is then reached at low angles, and no step is spent in air
/// the weather leaves empty.
pub(super) fn active_band(strip: &[f32]) -> [f32; 2] {
    let rows = strip.len() / 4;
    let has_layer = |row: usize| strip[row * 4] < 1.0 || strip[row * 4 + 1] < 1.0;
    let first = (0..rows).find(|&r| has_layer(r));
    let last = (0..rows).rev().find(|&r| has_layer(r));
    match (first, last) {
        (Some(_), Some(_)) if rows == 1 => [0.0, 1.0],
        (Some(first), Some(last)) => {
            let top = (rows - 1) as f32;
            [first.saturating_sub(1) as f32 / top, (last + 1).min(rows - 1) as f32 / top]
        }
        _ => [1.0, 0.0],
    }
}

/// The strip's GPU format: a blend between two 8-bit columns needs more
/// than 8 bits, or a 20-second weather change moves the thresholds in
/// visible steps.
const STRIP_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

struct Strip {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    height: u32,
}

fn create_strip(device: &wgpu::Device, height: u32) -> Strip {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("cloud_weather_strip"),
        size: wgpu::Extent3d { width: 1, height, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: STRIP_FORMAT,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    Strip { texture, view, height }
}

fn write_strip(queue: &wgpu::Queue, strip: &Strip, texels: &[f32]) {
    let bytes: Vec<u8> = texels.iter().flat_map(|&v| half::f16::from_f32(v).to_le_bytes()).collect();
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &strip.texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &bytes,
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(8), rows_per_image: Some(strip.height) },
        wgpu::Extent3d { width: 1, height: strip.height, depth_or_array_layers: 1 },
    );
}

fn upload(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    format: RawFormat,
    w: u32,
    h: u32,
    level0: Vec<f32>,
) -> CloudMap {
    let lut = (format == RawFormat::Rgba8Unorm && w as usize <= MAX_LUT_COLUMNS)
        .then(|| LutTexels { width: w, height: h, texels: level0.clone() });
    let levels = mip_chain(level0, w, h, format.channels());
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: levels.len() as u32,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: format.gpu_format(),
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    for (level, (lw, lh, data)) in levels.iter().enumerate() {
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: level as u32,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &encode(format, data),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                // Both GPU formats are 4 bytes a texel.
                bytes_per_row: Some(lw * 4),
                rows_per_image: Some(*lh),
            },
            wgpu::Extent3d { width: *lw, height: *lh, depth_or_array_layers: 1 },
        );
    }
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    CloudMap { _texture: texture, view, lut }
}

/// Which binding a map is bound to.
pub(super) const COVERAGE: usize = 0;
pub(super) const HEIGHT_LUT: usize = 1;
pub(super) const DISPLACEMENT: usize = 2;

pub(super) struct CloudMaps {
    maps: std::collections::HashMap<u32, CloudMap>,
    next_id: u32,
    /// Coverage, LUT, displacement: bound where the game has bound none.
    placeholders: [CloudMap; 3],
    /// Handles bound to coverage, LUT and displacement; 0 = placeholder.
    bound: [u32; 3],
    /// The bound LUT's texels, copied at bind so the strip can be remixed
    /// after the game unloads the map. The placeholder's when none is bound.
    bound_lut: LutTexels,
    /// The weather's weights per LUT column.
    weights: [f32; MAX_LUT_COLUMNS],
    /// What binding 10 reads: `bound_lut` mixed by `weights`.
    strip: Strip,
    /// `active_band` of the strip.
    active: [f32; 2],
    /// The live height LUT (`cloud_map_gen.rs`): mixed into the strip in
    /// place of the bound map's once a game has built one.
    live_lut: Option<LutTexels>,
}

/// The LUT bound where the game has bound none: one row that removes both
/// layers.
fn placeholder_lut() -> LutTexels {
    LutTexels { width: 1, height: 1, texels: vec![1.0, 1.0, 1.0, 1.0] }
}

impl CloudMaps {
    pub(super) fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let one = |label, format, texel: Vec<f32>| upload(device, queue, label, format, 1, 1, texel);
        let bound_lut = placeholder_lut();
        let strip = create_strip(device, bound_lut.height);
        let texels = mix_strip(&bound_lut, DEFAULT_WEATHER_MIX);
        write_strip(queue, &strip, &texels);
        Self {
            active: active_band(&texels),
            maps: std::collections::HashMap::new(),
            next_id: 1,
            placeholders: [
                one("cloud_coverage_placeholder", RawFormat::Rg16Unorm, vec![0.0, 0.0]),
                one("cloud_height_lut_placeholder", RawFormat::Rgba8Unorm, vec![1.0, 1.0, 1.0, 1.0]),
                one("cloud_displacement_placeholder", RawFormat::Rgba8Unorm, vec![0.5, 0.5, 0.5, 1.0]),
            ],
            bound: [0; 3],
            bound_lut,
            weights: DEFAULT_WEATHER_MIX,
            strip,
            live_lut: None,
        }
    }

    /// Upload a map from its `.raw` bytes; its handle (never 0), or why not.
    pub(super) fn load(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        label: &str,
        bytes: &[u8],
        format_code: u32,
        w: u32,
        h: u32,
    ) -> Result<u32, String> {
        let format = RawFormat::from_code(format_code)
            .ok_or_else(|| format!("unknown format code {format_code} (1 = rg16unorm, 2 = rgba8unorm)"))?;
        let level0 = decode(bytes, format, w, h)?;
        let id = self.next_id;
        self.next_id += 1;
        self.maps.insert(id, upload(device, queue, label, format, w, h, level0));
        Ok(id)
    }

    /// False when `id` is not a loaded map.
    pub(super) fn unload(&mut self, id: u32) -> bool {
        self.maps.remove(&id).is_some()
    }

    /// Choose the maps the next bind group binds (0 = placeholder), and mix
    /// the new LUT's strip with the current weights.
    pub(super) fn set_bound(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        coverage: u32,
        height_lut: u32,
        displacement: u32,
    ) -> Result<(), String> {
        for (name, id) in [("coverage", coverage), ("height LUT", height_lut), ("displacement", displacement)] {
            if id != 0 && !self.maps.contains_key(&id) {
                return Err(format!("{name} handle {id} is not a loaded cloud map"));
            }
        }
        let lut = if height_lut == 0 {
            placeholder_lut()
        } else {
            self.maps[&height_lut].lut.clone().ok_or_else(|| {
                format!("height LUT handle {height_lut} is not a LUT: it must be rgba8unorm and at most {MAX_LUT_COLUMNS} columns wide")
            })?
        };
        self.bound = [coverage, height_lut, displacement];
        let lut = self.live_lut.clone().unwrap_or(lut);
        self.use_lut(device, queue, lut);
        Ok(())
    }

    /// Mix the strip from `lut` from now on; a strip of another height is a
    /// new texture, so the caller rebuilds the bind group.
    fn use_lut(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, lut: LutTexels) {
        if lut.height != self.strip.height {
            self.strip = create_strip(device, lut.height);
        }
        self.bound_lut = lut;
        self.remix(queue);
    }

    /// The live height LUT, in place of the bound one from now on (and
    /// across later binds). The caller rebuilds the bind group.
    pub(super) fn set_live_lut(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        lut: LutTexels,
    ) {
        self.live_lut = Some(lut.clone());
        self.use_lut(device, queue, lut);
    }

    /// What a texture preview shows of the bound maps (`cloud_preview.rs`):
    /// coverage, the height LUT (the bound map's, all its columns), the
    /// displacement, and the weather strip.
    pub(super) fn preview_view(&self, slot: usize) -> &wgpu::TextureView {
        if slot == HEIGHT_LUT {
            return match self.maps.get(&self.bound[slot]) {
                Some(map) => &map.view,
                None => &self.placeholders[slot].view,
            };
        }
        self.view(slot)
    }

    pub(super) fn strip_view(&self) -> &wgpu::TextureView {
        &self.strip.view
    }

    fn remix(&mut self, queue: &wgpu::Queue) {
        let texels = mix_strip(&self.bound_lut, self.weights);
        self.active = active_band(&texels);
        write_strip(queue, &self.strip, &texels);
    }

    /// Where in the cloud band the weather has any layer: `active_band`.
    pub(super) fn active_band(&self) -> [f32; 2] {
        self.active
    }

    /// Mix the LUT's columns by `weights` (one per column, normalized; a
    /// column the LUT lacks is dropped) into the strip the sky reads. The
    /// strip keeps its size, so the bind group stays valid.
    pub(super) fn set_weather_mix(&mut self, queue: &wgpu::Queue, weights: [f32; MAX_LUT_COLUMNS]) -> Result<(), String> {
        self.weights = weather_mix_weights(weights)
            .ok_or_else(|| format!("weather weights {weights:?} have none above 0"))?;
        self.remix(queue);
        Ok(())
    }

    fn view(&self, slot: usize) -> &wgpu::TextureView {
        if slot == HEIGHT_LUT {
            return &self.strip.view;
        }
        match self.maps.get(&self.bound[slot]) {
            Some(map) => &map.view,
            // Unbound, or unloaded since it was bound.
            None => &self.placeholders[slot].view,
        }
    }
}

/// Everything the procedural sky's group 0 binds; built at startup and again
/// whenever the game binds other cloud maps.
pub(super) struct ProceduralSkyBindings<'a> {
    pub(super) uniforms: &'a wgpu::Buffer,
    pub(super) sky_view_lut: &'a wgpu::TextureView,
    pub(super) lut_sampler: &'a wgpu::Sampler,
    pub(super) sun: &'a wgpu::Buffer,
    pub(super) transmittance: &'a wgpu::TextureView,
    pub(super) noise: &'a CloudNoise,
    pub(super) maps: &'a CloudMaps,
    /// Live coverage and displacement (`cloud_map_gen.rs`), bound in place
    /// of the maps' own when a game has built them.
    pub(super) live: Option<(&'a wgpu::TextureView, &'a wgpu::TextureView)>,
}

pub(super) fn procedural_sky_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    b: &ProceduralSkyBindings,
) -> wgpu::BindGroup {
    let view = |binding, view| wgpu::BindGroupEntry { binding, resource: wgpu::BindingResource::TextureView(view) };
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("procedural_sky_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: b.uniforms.as_entire_binding() },
            view(1, b.sky_view_lut),
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(b.lut_sampler) },
            wgpu::BindGroupEntry { binding: 3, resource: b.sun.as_entire_binding() },
            view(4, b.transmittance),
            view(5, &b.noise.shape_view),
            view(6, &b.noise.detail_view),
            wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::Sampler(&b.noise.sampler) },
            view(8, &b.noise.warp_view),
            view(9, b.live.map_or(b.maps.view(COVERAGE), |l| l.0)),
            view(10, b.maps.view(HEIGHT_LUT)),
            view(11, b.live.map_or(b.maps.view(DISPLACEMENT), |l| l.1)),
            view(12, &b.noise.blue_noise_view),
        ],
    })
}

/// RDR2's g_CloudShape until the game sets its own: layer 1 starts at
/// coverage 0.5 and is full at 0.8 (the baked map's median is about 0.57),
/// layer 2 is off.
pub(super) const DEFAULT_CLOUD_SHAPE: [f32; 4] = [0.5, 0.8, 1.0, 1.0];

/// `SkyUniforms::shape` from [layer 1 start, full, layer 2 start, full]:
/// a non-finite value keeps its default, and a layer's `full` is never
/// below its `start` (the shader divides by the gap, guarded, but a
/// reversed pair would turn the layer inside out).
pub(super) fn cloud_shape_uniform(v: [f32; 4]) -> [f32; 4] {
    let mut out = [0.0; 4];
    for i in 0..4 {
        out[i] = if v[i].is_finite() { v[i] } else { DEFAULT_CLOUD_SHAPE[i] };
    }
    out[1] = out[1].max(out[0]);
    out[3] = out[3].max(out[2]);
    out
}

/// The layout entries of bindings 9 to 11: plain filterable 2D textures.
pub(super) fn layout_entries() -> [wgpu::BindGroupLayoutEntry; 3] {
    [9, 10, 11].map(|binding| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_reads_rg16_little_endian_as_unit_range() {
        // One texel: R = 0xffff, G = 0x8000.
        let texels = decode(&[0xff, 0xff, 0x00, 0x80], RawFormat::Rg16Unorm, 1, 1).unwrap();
        assert_eq!(texels.len(), 2);
        assert_eq!(texels[0], 1.0);
        assert!((texels[1] - 0.5).abs() < 1e-4);
    }

    #[test]
    fn decode_rejects_a_file_of_the_wrong_size() {
        let err = decode(&[0; 12], RawFormat::Rgba8Unorm, 2, 2).unwrap_err();
        assert!(err.contains("12 bytes") && err.contains("expected 16"), "{err}");
        assert!(decode(&[], RawFormat::Rgba8Unorm, 0, 4).is_err());
    }

    #[test]
    fn half_float_keeps_coverage_to_eleven_bits() {
        for i in 0..=1000 {
            let v = i as f32 / 1000.0;
            let back = half::f16::from_le_bytes(encode(RawFormat::Rg16Unorm, &[v])[..2].try_into().unwrap()).to_f32();
            assert!((back - v).abs() <= 1.0 / 2048.0, "{v} came back as {back}");
        }
    }

    #[test]
    fn tiling_maps_get_a_full_chain_of_exact_averages() {
        // 4 x 2, one channel.
        let levels = mip_chain(vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], 4, 2, 1);
        let sizes: Vec<_> = levels.iter().map(|(w, h, _)| (*w, *h)).collect();
        assert_eq!(sizes, [(4, 2), (2, 1), (1, 1)]);
        assert_eq!(levels[1].2, [2.5, 4.5]);
        assert_eq!(levels[2].2, [3.5]);
    }

    #[test]
    fn cloud_shape_keeps_each_layer_in_order_and_finite() {
        assert_eq!(cloud_shape_uniform([0.4, 0.7, 0.9, 1.0]), [0.4, 0.7, 0.9, 1.0]);
        // Reversed: full is raised to start.
        assert_eq!(cloud_shape_uniform([0.6, 0.3, 1.0, 0.5]), [0.6, 0.6, 1.0, 1.0]);
        let shape = cloud_shape_uniform([f32::NAN, f32::INFINITY, 0.2, 0.3]);
        assert_eq!(shape, [DEFAULT_CLOUD_SHAPE[0], DEFAULT_CLOUD_SHAPE[1], 0.2, 0.3]);
    }

    fn two_column_lut() -> LutTexels {
        // Two rows, all channels alike. Row 0: column 0 has its layers (0),
        // column 1 none (1). Row 1: column 0 none, column 1 has them (0.2).
        let texel = |v: f32| [v; 4];
        LutTexels {
            width: 2,
            height: 2,
            texels: [texel(0.0), texel(1.0), texel(1.0), texel(0.2)].concat(),
        }
    }

    fn assert_close(got: &[f32], want: &[f32]) {
        assert_eq!(got.len(), want.len());
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() < 1e-6, "got {got:?}, want {want:?}");
        }
    }

    #[test]
    fn one_weather_alone_is_its_column() {
        let lut = two_column_lut();
        assert_eq!(mix_strip(&lut, [1.0, 0.0, 0.0, 0.0]), [[0.0; 4], [1.0; 4]].concat());
        assert_eq!(mix_strip(&lut, [0.0, 1.0, 0.0, 0.0]), [[1.0; 4], [0.2; 4]].concat());
    }

    #[test]
    fn halfway_both_weathers_keep_their_layers() {
        let lut = two_column_lut();
        // Layers: each column's own, whole. Softness and A: the average.
        assert_close(&mix_strip(&lut, [0.5, 0.5, 0.0, 0.0]), &[0.0, 0.0, 0.5, 0.5, 0.2, 0.2, 0.6, 0.6]);
        // A quarter in, the new weather's layers are half grown and the
        // old one's still whole.
        assert_close(&mix_strip(&lut, [0.75, 0.25, 0.0, 0.0]), &[0.0, 0.0, 0.25, 0.25, 0.7, 0.7, 0.8, 0.8]);
        // Weights are normalized.
        assert_eq!(mix_strip(&lut, [3.0, 3.0, 0.0, 0.0]), mix_strip(&lut, [0.5, 0.5, 0.0, 0.0]));
    }

    #[test]
    fn a_weight_on_a_missing_column_is_dropped() {
        let lut = two_column_lut();
        // Column 2 does not exist: what is left is column 1 alone.
        assert_eq!(mix_strip(&lut, [0.0, 0.5, 0.5, 0.0]), mix_strip(&lut, [0.0, 1.0, 0.0, 0.0]));
        // Nothing left: the first column.
        assert_eq!(mix_strip(&lut, [0.0, 0.0, 0.0, 1.0]), mix_strip(&lut, DEFAULT_WEATHER_MIX));
    }

    #[test]
    fn the_active_band_reaches_one_row_past_the_layers() {
        // 5 rows (h = 0, 0.25 .. 1); a layer in rows 2 and 3 only (R or G).
        let row = |r: f32, g: f32| [r, g, 0.5, 1.0];
        let strip = [row(1.0, 1.0), row(1.0, 1.0), row(0.3, 1.0), row(1.0, 0.9), row(1.0, 1.0)].concat();
        assert_eq!(active_band(&strip), [0.25, 1.0]);
        // At the ends: clamped.
        let strip = [row(0.0, 1.0), row(1.0, 1.0), row(1.0, 1.0), row(1.0, 1.0), row(1.0, 1.0)].concat();
        assert_eq!(active_band(&strip), [0.0, 0.25]);
        // Nothing: empty.
        let none = [row(1.0, 1.0); 5].concat();
        let [lo, hi] = active_band(&none);
        assert!(hi < lo);
        // One row: all or nothing.
        assert_eq!(active_band(&row(0.5, 1.0)), [0.0, 1.0]);
        let [lo, hi] = active_band(&row(1.0, 1.0));
        assert!(hi < lo);
    }

    #[test]
    fn weather_weights_must_have_one_above_zero() {
        assert_eq!(weather_mix_weights([0.0; 4]), None);
        assert_eq!(weather_mix_weights([-1.0, f32::NAN, 0.0, 0.0]), None);
        assert_eq!(weather_mix_weights([2.0, -1.0, f32::INFINITY, 2.0]), Some([0.5, 0.0, 0.0, 0.5]));
    }

    #[test]
    fn the_lut_gets_no_chain() {
        let levels = mip_chain(vec![0.0; 3 * 128 * 4], 3, 128, 4);
        assert_eq!(levels.len(), 1);
    }
}
