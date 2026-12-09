//! Tileable 3D noise for the volumetric cloud layer, baked once on the CPU.
//!
//! The volume's coverage still comes from the one 2D cloud field in
//! `shaders/common/clouds.wgsl` (so the ground's cloud shadows keep matching
//! the clouds overhead); these textures only give each column its 3D shape:
//!
//! - shape, 128³ RGBA8: R = Perlin-Worley (billowy, connected), G/B/A =
//!   Worley fBm at three frequencies, used to erode R into puffs.
//! - detail, 64³ RGBA8: R/G/B = Worley fBm at three higher frequencies, for
//!   the wisps and small billows in a cloud's outer band. A is unused. At
//!   32³ its finest octave had one texel per cell, which came out as mush.
//! - warp, 64³ RGBA8: four independent Perlin fBm channels. RGB shift where
//!   the shape and detail are read (a domain warp), so clouds stop looking
//!   like the same smooth blob repeated; A varies each cloud's height.
//!
//! Both tile in every axis, so the shader samples them with a repeat sampler.
//!
//! Each carries a full mip chain. Without one, a distant cloud (near the
//! horizon a pixel spans hundreds of metres, a shape texel ~40 m) read the
//! noise far below its frequency, and the march's per-frame jitter turned
//! that aliasing into sparkle along the edges. The shader picks the level
//! from the pixel's footprint (`vc_density` in shaders/env.rs).
//! Baked on the CPU, split over threads, because the result is testable here
//! and it costs a few tens of milliseconds once at startup.
//!
//! Also a 64² blue-noise tile (R8, no mips) for the march's per-pixel ray
//! offset; see `blue_noise`.

pub(super) const SHAPE_SIZE: u32 = 128;
pub(super) const DETAIL_SIZE: u32 = 64;
pub(super) const WARP_SIZE: u32 = 64;
pub(super) const BLUE_NOISE_SIZE: u32 = 64;

/// A 32-bit integer hash (PCG output permutation) of three lattice
/// coordinates: the noise is a pure function of position.
fn hash3(x: i32, y: i32, z: i32, seed: u32) -> u32 {
    let mut h = (x as u32)
        .wrapping_mul(0x8da6_b343)
        ^ (y as u32).wrapping_mul(0xd816_3841)
        ^ (z as u32).wrapping_mul(0xcb1a_b31f)
        ^ seed.wrapping_mul(0x1656_67b1);
    h = h.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let word = ((h >> ((h >> 28) + 4)) ^ h).wrapping_mul(277_803_737);
    (word >> 22) ^ word
}

fn unit(h: u32) -> f32 {
    (h & 0x00ff_ffff) as f32 / 16_777_216.0
}

fn wrap(i: i32, period: i32) -> i32 {
    i.rem_euclid(period)
}

fn fade(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// Gradient noise at `p` (lattice units) that repeats every `period` cells.
/// Roughly -1..1.
fn perlin(p: [f32; 3], period: i32, seed: u32) -> f32 {
    let i = [p[0].floor() as i32, p[1].floor() as i32, p[2].floor() as i32];
    let f = [p[0] - i[0] as f32, p[1] - i[1] as f32, p[2] - i[2] as f32];
    let grad = |dx: i32, dy: i32, dz: i32| -> f32 {
        let h = hash3(wrap(i[0] + dx, period), wrap(i[1] + dy, period), wrap(i[2] + dz, period), seed);
        // One of the 12 cube-edge gradients.
        let (gx, gy, gz) = match h % 12 {
            0 => (1.0, 1.0, 0.0),
            1 => (-1.0, 1.0, 0.0),
            2 => (1.0, -1.0, 0.0),
            3 => (-1.0, -1.0, 0.0),
            4 => (1.0, 0.0, 1.0),
            5 => (-1.0, 0.0, 1.0),
            6 => (1.0, 0.0, -1.0),
            7 => (-1.0, 0.0, -1.0),
            8 => (0.0, 1.0, 1.0),
            9 => (0.0, -1.0, 1.0),
            10 => (0.0, 1.0, -1.0),
            _ => (0.0, -1.0, -1.0),
        };
        gx * (f[0] - dx as f32) + gy * (f[1] - dy as f32) + gz * (f[2] - dz as f32)
    };
    let u = [fade(f[0]), fade(f[1]), fade(f[2])];
    let x00 = lerp(grad(0, 0, 0), grad(1, 0, 0), u[0]);
    let x10 = lerp(grad(0, 1, 0), grad(1, 1, 0), u[0]);
    let x01 = lerp(grad(0, 0, 1), grad(1, 0, 1), u[0]);
    let x11 = lerp(grad(0, 1, 1), grad(1, 1, 1), u[0]);
    lerp(lerp(x00, x10, u[1]), lerp(x01, x11, u[1]), u[2])
}

/// Inverted cellular noise: 1 at a feature point, falling to 0 a cell away.
/// One jittered point per cell, `cells` cells per tile.
fn worley(p: [f32; 3], cells: i32, seed: u32) -> f32 {
    let i = [p[0].floor() as i32, p[1].floor() as i32, p[2].floor() as i32];
    let mut best = f32::MAX;
    for dz in -1..=1 {
        for dy in -1..=1 {
            for dx in -1..=1 {
                let c = [i[0] + dx, i[1] + dy, i[2] + dz];
                let h = hash3(wrap(c[0], cells), wrap(c[1], cells), wrap(c[2], cells), seed);
                let q = [
                    c[0] as f32 + unit(h),
                    c[1] as f32 + unit(hash3(h as i32, 1, 0, seed)),
                    c[2] as f32 + unit(hash3(h as i32, 2, 0, seed)),
                ];
                let d = (q[0] - p[0]).powi(2) + (q[1] - p[1]).powi(2) + (q[2] - p[2]).powi(2);
                best = best.min(d);
            }
        }
    }
    (1.0 - best.sqrt()).clamp(0.0, 1.0)
}

/// Worley fBm over three octaves starting at `cells` cells per tile, at
/// `t` (0..1 tile coordinates).
fn worley_fbm(t: [f32; 3], cells: i32, seed: u32) -> f32 {
    let mut v = 0.0;
    for (octave, weight) in [(1, 0.625), (2, 0.25), (4, 0.125)] {
        let n = cells * octave;
        let s = n as f32;
        v += weight * worley([t[0] * s, t[1] * s, t[2] * s], n, seed.wrapping_add(octave as u32));
    }
    v
}

/// Perlin fBm, stretched over 0..1, starting at `period` cells per tile.
fn perlin_fbm(t: [f32; 3], period: i32, seed: u32) -> f32 {
    let mut v = 0.0;
    let mut amp = 0.5;
    let mut total = 0.0;
    for octave in 0..4 {
        let n = period << octave;
        let s = n as f32;
        v += amp * perlin([t[0] * s, t[1] * s, t[2] * s], n, seed.wrapping_add(octave));
        total += amp;
        amp *= 0.5;
    }
    // Gradient fBm stays within about ±0.35 of its middle; stretch it so
    // the Perlin-Worley channel carries real contrast into the shader.
    (v / total * 1.3 + 0.5).clamp(0.0, 1.0)
}

fn remap(v: f32, lo: f32, hi: f32) -> f32 {
    ((v - lo) / (hi - lo).max(1e-4)).clamp(0.0, 1.0)
}

/// The shape texture's four channels at `t` (0..1 tile coordinates).
pub(super) fn shape_texel(t: [f32; 3]) -> [f32; 4] {
    let w = worley_fbm(t, 4, 11);
    let perlin_worley = remap(perlin_fbm(t, 4, 3), w - 1.0, 1.0);
    [perlin_worley, w, worley_fbm(t, 8, 23), worley_fbm(t, 16, 37)]
}

/// The detail texture's channels at `t` (0..1 tile coordinates).
pub(super) fn detail_texel(t: [f32; 3]) -> [f32; 4] {
    [worley_fbm(t, 2, 51), worley_fbm(t, 4, 61), worley_fbm(t, 8, 71), 1.0]
}

/// The warp texture's channels at `t`: four unrelated Perlin fBm fields,
/// two cells per tile at their broadest (four texels per cell at the finest).
pub(super) fn warp_texel(t: [f32; 3]) -> [f32; 4] {
    [perlin_fbm(t, 2, 101), perlin_fbm(t, 2, 211), perlin_fbm(t, 2, 307), perlin_fbm(t, 2, 401)]
}

/// Bake `size`³ RGBA8 texels of `texel` (texel centres), z-slices split
/// over the available threads.
pub(super) fn bake(size: u32, texel: fn([f32; 3]) -> [f32; 4]) -> Vec<u8> {
    let n = size as usize;
    let slice = n * n * 4;
    let mut out = vec![0u8; slice * n];
    let threads = std::thread::available_parallelism().map_or(1, |p| p.get()).min(n);
    let per = n.div_ceil(threads);
    std::thread::scope(|scope| {
        for (chunk_index, chunk) in out.chunks_mut(slice * per).enumerate() {
            scope.spawn(move || {
                for (zi, z_slice) in chunk.chunks_mut(slice).enumerate() {
                    let z = chunk_index * per + zi;
                    for y in 0..n {
                        for x in 0..n {
                            let t = [
                                (x as f32 + 0.5) / n as f32,
                                (y as f32 + 0.5) / n as f32,
                                (z as f32 + 0.5) / n as f32,
                            ];
                            let v = texel(t);
                            let o = (y * n + x) * 4;
                            for c in 0..4 {
                                z_slice[o + c] = (v[c].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                            }
                        }
                    }
                }
            });
        }
    });
    out
}

/// One mip level down: each texel the mean of a 2x2x2 block. `size` is
/// even (a power of two), so the blocks tile the volume exactly and the
/// result still tiles.
pub(super) fn downsample_3d(data: &[u8], size: u32) -> Vec<u8> {
    let n = size as usize;
    let h = (n / 2).max(1);
    let mut out = vec![0u8; h * h * h * 4];
    for z in 0..h {
        for y in 0..h {
            for x in 0..h {
                let mut sum = [0u32; 4];
                for k in 0..8 {
                    let (sx, sy, sz) = (2 * x + (k & 1), 2 * y + ((k >> 1) & 1), 2 * z + (k >> 2));
                    let i = ((sz.min(n - 1) * n + sy.min(n - 1)) * n + sx.min(n - 1)) * 4;
                    for c in 0..4 {
                        sum[c] += data[i + c] as u32;
                    }
                }
                let o = ((z * h + y) * h + x) * 4;
                for c in 0..4 {
                    out[o + c] = ((sum[c] + 4) / 8) as u8;
                }
            }
        }
    }
    out
}

/// `level0` and every level below it, down to 1x1x1.
pub(super) fn mip_chain(level0: Vec<u8>, size: u32) -> Vec<Vec<u8>> {
    let mut levels = vec![level0];
    let mut s = size;
    while s > 1 {
        let next = downsample_3d(levels.last().expect("level 0 is there"), s);
        levels.push(next);
        s /= 2;
    }
    levels
}

/// A `size`² tile of blue noise, one byte a pixel, that wraps on both axes:
/// each value 0..255 equally often, and neighbouring pixels far apart in
/// value. The march offsets each ray's first step by it (`cloud_march_fs`).
/// With white noise, neighbouring pixels can draw similar offsets by chance,
/// so the history's 3x3 neighbourhood sometimes averages to a visible
/// clump; blue noise spreads every neighbourhood evenly over 0..1.
///
/// Void-and-cluster (Ulichney 1993), simplified: a Gaussian energy
/// (sigma 1.5) on a torus, a sparse seed relaxed by moving its tightest
/// cluster into its largest void until stable, then ranked by removing the
/// tightest cluster (down from the seed's count) and filling the largest
/// void (up from it). The O(n²) energy updates cost about 30 ms at 64²,
/// once at startup.
pub(super) fn blue_noise(size: u32) -> Vec<u8> {
    let n = size as usize;
    let count = n * n;
    // The energy one pixel adds at every offset, wrapped.
    let sigma = 1.5f64;
    let mut kernel = vec![0.0f64; count];
    for dy in 0..n {
        for dx in 0..n {
            let wx = dx.min(n - dx) as f64;
            let wy = dy.min(n - dy) as f64;
            kernel[dy * n + dx] = (-(wx * wx + wy * wy) / (2.0 * sigma * sigma)).exp();
        }
    }
    let mut energy = vec![0.0f64; count];
    let mut on = vec![false; count];
    let toggle = |energy: &mut [f64], on: &mut [bool], p: usize, set: bool| {
        on[p] = set;
        let sign = if set { 1.0 } else { -1.0 };
        let (px, py) = (p % n, p / n);
        for qy in 0..n {
            let ky = ((qy + n - py) % n) * n;
            let row = qy * n;
            for qx in 0..n {
                energy[row + qx] += sign * kernel[ky + (qx + n - px) % n];
            }
        }
    };
    // Ties go to the lowest index, so the result is a pure function of `size`.
    let tightest = |energy: &[f64], on: &[bool]| {
        let mut best = usize::MAX;
        for i in 0..count {
            if on[i] && (best == usize::MAX || energy[i] > energy[best]) {
                best = i;
            }
        }
        best
    };
    let largest_void = |energy: &[f64], on: &[bool]| {
        let mut best = usize::MAX;
        for i in 0..count {
            if !on[i] && (best == usize::MAX || energy[i] < energy[best]) {
                best = i;
            }
        }
        best
    };

    // A sparse white-noise seed, about a tenth of the pixels.
    for i in 0..count {
        if unit(hash3((i % n) as i32, (i / n) as i32, 0, 919)) < 0.1 {
            toggle(&mut energy, &mut on, i, true);
        }
    }
    let seeded = on.iter().filter(|&&v| v).count();
    loop {
        let c = tightest(&energy, &on);
        toggle(&mut energy, &mut on, c, false);
        let v = largest_void(&energy, &on);
        if v == c {
            toggle(&mut energy, &mut on, c, true);
            break;
        }
        toggle(&mut energy, &mut on, v, true);
    }

    let mut rank = vec![0usize; count];
    let (seed_energy, seed_on) = (energy.clone(), on.clone());
    for r in (0..seeded).rev() {
        let c = tightest(&energy, &on);
        rank[c] = r;
        toggle(&mut energy, &mut on, c, false);
    }
    energy = seed_energy;
    on = seed_on;
    for r in seeded..count {
        let v = largest_void(&energy, &on);
        rank[v] = r;
        toggle(&mut energy, &mut on, v, true);
    }
    rank.iter().map(|&r| (r * 256 / count) as u8).collect()
}

/// The baked noise, kept alive for the procedural sky's bind group.
pub(super) struct CloudNoise {
    _shape: wgpu::Texture,
    _detail: wgpu::Texture,
    _warp: wgpu::Texture,
    _blue_noise: wgpu::Texture,
    pub(super) shape_view: wgpu::TextureView,
    pub(super) detail_view: wgpu::TextureView,
    pub(super) warp_view: wgpu::TextureView,
    pub(super) blue_noise_view: wgpu::TextureView,
    pub(super) sampler: wgpu::Sampler,
}

/// A `size`² R8 texture, one level: the shader reads it texel for texel.
fn upload_2d(device: &wgpu::Device, queue: &wgpu::Queue, label: &str, size: u32, data: &[u8]) -> wgpu::Texture {
    let extent = wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 1 };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: extent,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        data,
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(size), rows_per_image: Some(size) },
        extent,
    );
    texture
}

fn upload(device: &wgpu::Device, queue: &wgpu::Queue, label: &str, size: u32, level0: Vec<u8>) -> wgpu::Texture {
    let levels = mip_chain(level0, size);
    let extent = wgpu::Extent3d { width: size, height: size, depth_or_array_layers: size };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: extent,
        mip_level_count: levels.len() as u32,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    for (level, data) in levels.iter().enumerate() {
        let s = (size >> level).max(1);
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: level as u32,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(s * 4),
                rows_per_image: Some(s),
            },
            wgpu::Extent3d { width: s, height: s, depth_or_array_layers: s },
        );
    }
    texture
}

impl CloudNoise {
    pub(super) fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let shape = upload(device, queue, "cloud_shape_noise", SHAPE_SIZE, bake(SHAPE_SIZE, shape_texel));
        let detail = upload(device, queue, "cloud_detail_noise", DETAIL_SIZE, bake(DETAIL_SIZE, detail_texel));
        let warp = upload(device, queue, "cloud_warp_noise", WARP_SIZE, bake(WARP_SIZE, warp_texel));
        let shape_view = shape.create_view(&wgpu::TextureViewDescriptor::default());
        let warp_view = warp.create_view(&wgpu::TextureViewDescriptor::default());
        let detail_view = detail.create_view(&wgpu::TextureViewDescriptor::default());
        let blue_noise =
            upload_2d(device, queue, "cloud_blue_noise", BLUE_NOISE_SIZE, &blue_noise(BLUE_NOISE_SIZE));
        let blue_noise_view = blue_noise.create_view(&wgpu::TextureViewDescriptor::default());
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("cloud_noise_sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        Self {
            _shape: shape,
            _detail: detail,
            _warp: warp,
            _blue_noise: blue_noise,
            shape_view,
            detail_view,
            warp_view,
            blue_noise_view,
            sampler,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blue_noise_is_deterministic_and_uses_every_value_equally() {
        let tile = blue_noise(BLUE_NOISE_SIZE);
        assert_eq!(tile, blue_noise(BLUE_NOISE_SIZE), "same size, same tile");
        assert_eq!(tile.len(), (BLUE_NOISE_SIZE * BLUE_NOISE_SIZE) as usize);
        let mut histogram = [0u32; 256];
        for &v in &tile {
            histogram[v as usize] += 1;
        }
        let each = BLUE_NOISE_SIZE * BLUE_NOISE_SIZE / 256;
        assert!(histogram.iter().all(|&c| c == each), "every value {each} times: {histogram:?}");
    }

    #[test]
    fn blue_noise_has_little_low_frequency_energy_even_across_the_seam() {
        let n = BLUE_NOISE_SIZE as usize;
        let tile: Vec<f64> = blue_noise(BLUE_NOISE_SIZE).iter().map(|&v| (v as f64 + 0.5) / 256.0).collect();
        // White noise's 4x4 block means vary by 1/12/16. The blocks start
        // two pixels in, so half of them straddle the tile's seam.
        let mut sum = 0.0;
        let mut sum2 = 0.0;
        let blocks = (n / 4) * (n / 4);
        for by in 0..n / 4 {
            for bx in 0..n / 4 {
                let mut mean = 0.0;
                for k in 0..16 {
                    let x = (bx * 4 + 2 + k % 4) % n;
                    let y = (by * 4 + 2 + k / 4) % n;
                    mean += tile[y * n + x] / 16.0;
                }
                sum += mean;
                sum2 += mean * mean;
            }
        }
        let mean = sum / blocks as f64;
        let variance = sum2 / blocks as f64 - mean * mean;
        let white = 1.0 / 12.0 / 16.0;
        eprintln!("4x4 block-mean variance: blue {variance:.6}, white {white:.6}");
        assert!(variance < white / 4.0, "blue {variance} vs white {white}");
        // And neighbours are further apart than white noise's 1/3.
        let mut step = 0.0;
        for y in 0..n {
            for x in 0..n {
                step += (tile[y * n + x] - tile[y * n + (x + 1) % n]).abs();
                step += (tile[y * n + x] - tile[((y + 1) % n) * n + x]).abs();
            }
        }
        let step = step / (2 * n * n) as f64;
        eprintln!("mean neighbour step: blue {step:.3}, white 0.333");
        assert!(step > 0.36, "neighbour step {step}");
    }

    #[test]
    fn noise_tiles_across_every_face() {
        // A tile coordinate and the same point one tile over must agree,
        // or the repeat sampler shows a seam every tile.
        for &t in &[[0.13, 0.71, 0.42], [0.99, 0.01, 0.5], [0.5, 0.5, 0.999]] {
            for axis in 0..3 {
                let mut shifted = t;
                shifted[axis] += 1.0;
                let a = shape_texel(t);
                let b = shape_texel(shifted);
                let c = detail_texel(t);
                let d = detail_texel(shifted);
                let e = warp_texel(t);
                let f = warp_texel(shifted);
                for ch in 0..4 {
                    assert!((a[ch] - b[ch]).abs() < 1e-4, "shape ch {ch} axis {axis}: {a:?} vs {b:?}");
                    assert!((c[ch] - d[ch]).abs() < 1e-4, "detail ch {ch} axis {axis}: {c:?} vs {d:?}");
                    assert!((e[ch] - f[ch]).abs() < 1e-4, "warp ch {ch} axis {axis}: {e:?} vs {f:?}");
                }
            }
        }
    }

    #[test]
    fn baked_noise_spans_the_range_and_is_deterministic() {
        let a = bake(DETAIL_SIZE, detail_texel);
        assert_eq!(a.len(), (DETAIL_SIZE * DETAIL_SIZE * DETAIL_SIZE * 4) as usize);
        assert_eq!(a, bake(DETAIL_SIZE, detail_texel));
        let r: Vec<u8> = a.chunks(4).map(|t| t[0]).collect();
        let (lo, hi) = (*r.iter().min().unwrap(), *r.iter().max().unwrap());
        // Not flat: the erosion needs real contrast.
        assert!(hi as i32 - lo as i32 > 120, "detail R spans only {lo}..{hi}");
    }

    #[test]
    fn warp_channels_are_centred_varied_and_independent() {
        // The warp shifts by (channel - 0.5): centred, or every cloud slides
        // one way; varied, or nothing is warped; unrelated, or the warp only
        // moves along a diagonal.
        let n = 16;
        let mut sum = [0.0f32; 4];
        let mut lo = [f32::MAX; 4];
        let mut hi = [f32::MIN; 4];
        let mut samples = Vec::new();
        for z in 0..n {
            for y in 0..n {
                for x in 0..n {
                    let t = [(x as f32 + 0.3) / n as f32, (y as f32 + 0.6) / n as f32, (z as f32 + 0.1) / n as f32];
                    let v = warp_texel(t);
                    for c in 0..4 {
                        sum[c] += v[c];
                        lo[c] = lo[c].min(v[c]);
                        hi[c] = hi[c].max(v[c]);
                    }
                    samples.push(v);
                }
            }
        }
        let count = samples.len() as f32;
        let mean: Vec<f32> = sum.iter().map(|s| s / count).collect();
        for c in 0..4 {
            assert!((mean[c] - 0.5).abs() < 0.08, "warp ch {c} mean {}", mean[c]);
            assert!(hi[c] - lo[c] > 0.5, "warp ch {c} spans only {}..{}", lo[c], hi[c]);
        }
        let corr = |a: usize, b: usize| {
            let (mut sab, mut saa, mut sbb) = (0.0f32, 0.0f32, 0.0f32);
            for v in &samples {
                let (da, db) = (v[a] - mean[a], v[b] - mean[b]);
                sab += da * db;
                saa += da * da;
                sbb += db * db;
            }
            sab / (saa * sbb).sqrt()
        };
        for (a, b) in [(0, 1), (0, 2), (1, 2), (0, 3)] {
            assert!(corr(a, b).abs() < 0.3, "warp ch {a} and {b} correlate: {}", corr(a, b));
        }
    }

    #[test]
    fn mip_chain_halves_down_to_one_texel() {
        let levels = mip_chain(bake(DETAIL_SIZE, detail_texel), DETAIL_SIZE);
        assert_eq!(levels.len(), DETAIL_SIZE.trailing_zeros() as usize + 1);
        for (l, data) in levels.iter().enumerate() {
            let s = (DETAIL_SIZE >> l) as usize;
            assert_eq!(data.len(), s * s * s * 4, "level {l}");
        }
    }

    #[test]
    fn each_level_keeps_its_parents_mean() {
        let levels = mip_chain(bake(DETAIL_SIZE, detail_texel), DETAIL_SIZE);
        let mean = |d: &[u8], c: usize| d.chunks(4).map(|t| t[c] as f64).sum::<f64>() / (d.len() / 4) as f64;
        for l in 1..levels.len() {
            for c in 0..3 {
                let (a, b) = (mean(&levels[l - 1], c), mean(&levels[l], c));
                assert!((a - b).abs() <= 1.0, "level {l} ch {c}: {a} vs {b}");
            }
        }
    }

    #[test]
    fn downsample_averages_each_block() {
        // A 2-texel checker of 0 and 255 is a flat 128 one level down; a
        // filter that missed a corner of the block would leave a pattern.
        let n = 4usize;
        let mut data = vec![0u8; n * n * n * 4];
        for z in 0..n {
            for y in 0..n {
                for x in 0..n {
                    let v = if (x + y + z) % 2 == 0 { 255 } else { 0 };
                    data[((z * n + y) * n + x) * 4..][..4].fill(v);
                }
            }
        }
        let half = downsample_3d(&data, n as u32);
        assert_eq!(half.len(), 2 * 2 * 2 * 4);
        assert!(half.iter().all(|&v| v == 128), "{half:?}");
    }

    #[test]
    fn shader_frequencies_match_the_baked_sizes() {
        // vc_density picks each texture's mip level from these constants:
        // a size that drifts from them would pick the wrong level.
        let src = super::super::shaders::PROCEDURAL_SKY_SHADER_WGSL;
        // The warp noise is still baked and bound but no longer read: the
        // cloud maps' displacement took over its job.
        for (name, size) in [("VC_SHAPE_TEXELS", SHAPE_SIZE), ("VC_DETAIL_TEXELS", DETAIL_SIZE)] {
            let decl = format!("const {name}: f32 = {size}.0;");
            assert!(src.contains(&decl), "procedural sky must declare `{decl}`");
        }
        // The march tiles the blue noise at its baked size.
        let decl = format!("const VC_BLUE_NOISE_SIZE: u32 = {BLUE_NOISE_SIZE}u;");
        assert!(src.contains(&decl), "procedural sky must declare `{decl}`");
    }

    #[test]
    fn shape_noise_sits_where_the_cloud_erosion_expects() {
        // vc_density erodes the coverage by the LUT's softness times one
        // minus this channel (R, Perlin-Worley: high inside a billow). How
        // much of a cloud survives depends on its spread: tuned against a
        // mean near 0.67, as in the game's baked cloud_shape.
        let data = bake(SHAPE_SIZE, shape_texel);
        let n = (data.len() / 4) as f64;
        let mean = data.chunks(4).map(|t| t[0] as f64 / 255.0).sum::<f64>() / n;
        assert!((0.6..0.75).contains(&mean), "shape R mean {mean}");
    }

    #[test]
    fn erosion_is_centred_on_the_detail_noise_mean() {
        // The shader moves a cloud's edge by (erode - VC_ERODE_MEAN), so the
        // clouds keep their size on average; the mean of its detail mix
        // (and of 1 - mix, used higher up) must sit close to that constant.
        let data = bake(DETAIL_SIZE, detail_texel);
        let n = (data.len() / 4) as f64;
        let mean = data
            .chunks(4)
            .map(|t| (t[0] as f64 * 0.3 + t[1] as f64 * 0.4 + t[2] as f64 * 0.3) / 255.0)
            .sum::<f64>()
            / n;
        println!("detail mix mean {mean:.4}");
        let src = super::super::shaders::PROCEDURAL_SKY_SHADER_WGSL;
        let line = src.lines().find(|l| l.starts_with("const VC_ERODE_MEAN")).expect("VC_ERODE_MEAN");
        let c: f64 = line.split('=').nth(1).unwrap().trim().trim_end_matches(';').parse().unwrap();
        assert!((c - mean).abs() < 0.03, "VC_ERODE_MEAN {c} vs detail mean {mean}");
    }

    #[test]
    fn shape_channel_varies_enough_to_carve_puffs() {
        // Perlin-Worley sits mostly high (the shader's coverage remap does
        // the carving), but it must vary: a flat channel gives a flat slab.
        // Sample a coarse grid rather than baking 128³ in a test.
        let mut lo = f32::MAX;
        let mut hi = f32::MIN;
        for z in 0..8 {
            for y in 0..8 {
                for x in 0..8 {
                    let t = [x as f32 / 8.0 + 0.03, y as f32 / 8.0 + 0.05, z as f32 / 8.0 + 0.07];
                    let v = shape_texel(t)[0];
                    lo = lo.min(v);
                    hi = hi.max(v);
                }
            }
        }
        assert!(hi - lo > 0.4, "shape R spans only {lo}..{hi}");
    }
}
