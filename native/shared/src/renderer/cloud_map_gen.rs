//! Live cloud maps: the coverage map, the displacement map and the height
//! LUT of `cloud_maps` rebuilt from settings while a game's dev panel is
//! open, so a slider shows its effect on the clouds at once.
//!
//! It is a port of the offline bake a game ships (Bloom Car POC's
//! scripts/cloud-noise.py, which `CloudMapSettings::default()` reproduces):
//!
//! - The random lattices (Perlin gradients, Worley points) come from
//!   `cloud_map_rng`, NumPy's generator bit for bit, in the order the script
//!   draws them. They are made on the CPU and uploaded only when the seed or
//!   a cell or octave count changes.
//! - Coverage and displacement are computed on the GPU (`CLOUD_MAP_GEN_WGSL`):
//!   the noise fields, the coverage's percentile stretch (an exact radix
//!   select of the two ranks NumPy interpolates between), the displacement's
//!   mean (NumPy's pairwise float32 sum, in the same order) and largest
//!   deviation, quantization to the .raw codes, and the mip chain
//!   `cloud_maps::mip_chain` would make from them. The results are copied
//!   into textures of the formats `cloud_maps` uploads, so drawing them costs
//!   what drawing the loaded maps costs.
//! - The height LUT (3 x 128 texels) is computed on the CPU: the weather
//!   strip and the active band are mixed from it on the CPU anyway
//!   (`cloud_maps::mix_strip`), and a GPU copy would need a readback.
//!
//! The script computes some steps in float64 (NumPy promotes float32 mixed
//! with int32 or float64 scalars); the GPU does them in float32. The maps
//! then differ from the bake's in the last bit of a few texels (see
//! `results` in the C2 ticket of Bloom Car POC's cloud controls work); the
//! LUT matches exactly.

use super::cloud_map_rng::NumpyRng;
use super::cloud_maps::LutTexels;
use super::Renderer;

/// Side of the coverage and displacement maps, as baked.
pub(super) const MAP_SIZE: u32 = 512;
const MAP_TEXELS: usize = (MAP_SIZE * MAP_SIZE) as usize;
/// Rows of the height LUT, and its columns (cumulus, altocumulus, stratus).
pub(super) const LUT_HEIGHT: u32 = 128;
pub(super) const LUT_COLUMNS: usize = 3;
/// The finest Perlin lattice a fractal may reach (cells << (octaves - 1)),
/// and the finest Worley one (cells x 4): the lattices are uploaded whole.
pub(super) const MAX_PERLIN_LATTICE: u32 = 128;
pub(super) const MAX_WORLEY_LATTICE: u32 = 64;

/// The coverage map's noise (cloud-noise.py `coverage`).
#[derive(Clone, Debug, PartialEq)]
pub(super) struct CoverageNoise {
    /// NumPy seed of both maps' random lattices.
    pub(super) seed: u32,
    /// Perlin cells per tile of layer 1, and its octaves.
    pub(super) layer1_cells: u32,
    pub(super) layer1_octaves: u32,
    /// Worley cells per tile that break layer 1 into clumps.
    pub(super) edge_cells: u32,
    /// Worley cells per tile of layer 2.
    pub(super) layer2_cells: u32,
    /// The slow Perlin mask that breaks layer 2 into patches.
    pub(super) patch_cells: u32,
    pub(super) patch_octaves: u32,
    /// Mask value where layer 2 starts, and where it is whole.
    pub(super) patch_low: f64,
    pub(super) patch_high: f64,
    /// Percent of texels the stretch clips at each end.
    pub(super) contrast: f64,
    /// Layer 2 moved against layer 1, in tiles.
    pub(super) layer2_offset: [f64; 2],
}

impl Default for CoverageNoise {
    fn default() -> Self {
        Self {
            seed: 1,
            layer1_cells: 3,
            layer1_octaves: 5,
            edge_cells: 6,
            layer2_cells: 12,
            patch_cells: 4,
            patch_octaves: 3,
            patch_low: 0.35,
            patch_high: 0.65,
            contrast: 1.0,
            layer2_offset: [0.0, 0.0],
        }
    }
}

/// The displacement map's noise (cloud-noise.py `displacement`).
#[derive(Clone, Debug, PartialEq)]
pub(super) struct DisplacementNoise {
    pub(super) cells: u32,
    pub(super) octaves: u32,
    /// Scale on the offsets, which at 1 reach from 0 to 1 at the extremes.
    pub(super) strength: f64,
}

impl Default for DisplacementNoise {
    fn default() -> Self {
        Self {
            cells: 4,
            octaves: 5,
            strength: 1.0,
        }
    }
}

/// One weather column of the height LUT (cloud-noise.py `profile_column`):
/// each layer's band [amount, bottom, full, fade start, top] over the cloud
/// band's height (0 base, 1 top), and the erosion softness [base, gain,
/// from, to] = base + gain x smoothstep(from, to, h).
#[derive(Clone, Debug, PartialEq)]
pub(super) struct ProfileColumn {
    pub(super) layer1: [f64; 5],
    pub(super) layer2: [f64; 5],
    pub(super) softness: [f64; 4],
}

/// The baked columns: cumulus, altocumulus, stratus.
pub(super) fn default_profile() -> [ProfileColumn; LUT_COLUMNS] {
    [
        ProfileColumn {
            layer1: [1.0, 0.03, 0.07, 0.07, 0.70],
            layer2: [0.6, 0.80, 0.83, 0.86, 0.90],
            softness: [0.45, 0.45, 0.05, 0.5],
        },
        ProfileColumn {
            layer1: [1.0, 0.50, 0.56, 0.62, 0.72],
            layer2: [1.0, 0.78, 0.81, 0.84, 0.90],
            softness: [0.75, 0.0, 0.0, 1.0],
        },
        ProfileColumn {
            layer1: [1.0, 0.06, 0.09, 0.18, 0.30],
            layer2: [0.0, 0.0, 0.1, 0.2, 0.3],
            softness: [0.15, 0.2, 0.1, 0.3],
        },
    ]
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct CloudMapSettings {
    pub(super) coverage: CoverageNoise,
    pub(super) displacement: DisplacementNoise,
    pub(super) profile: [ProfileColumn; LUT_COLUMNS],
}

impl Default for CloudMapSettings {
    fn default() -> Self {
        Self {
            coverage: CoverageNoise::default(),
            displacement: DisplacementNoise::default(),
            profile: default_profile(),
        }
    }
}

fn whole(v: f64, name: &str, min: u32, max: u32) -> Result<u32, String> {
    if !v.is_finite() || v.fract() != 0.0 || v < min as f64 || v > max as f64 {
        return Err(format!(
            "{name} = {v}: expected a whole number in {min}..{max}"
        ));
    }
    Ok(v as u32)
}

fn finite(v: f64, name: &str) -> Result<f64, String> {
    if v.is_finite() {
        Ok(v)
    } else {
        Err(format!("{name} = {v}: expected a finite number"))
    }
}

fn check_fractal(name: &str, cells: u32, octaves: u32, max: u32) -> Result<(), String> {
    if octaves > 8 || (cells as u64) << (octaves - 1) > max as u64 {
        return Err(format!(
            "{name}: {cells} cells over {octaves} octaves is finer than {max} per tile"
        ));
    }
    Ok(())
}

impl CoverageNoise {
    /// From `setCloudCoverageNoise`'s arguments: seed, layer 1 cells and
    /// octaves, edge cells, layer 2 cells, patch cells and octaves, patch
    /// low and high, contrast, layer 2 offset x and y.
    pub(super) fn from_args(a: [f64; 12]) -> Result<Self, String> {
        let c = Self {
            seed: whole(a[0], "seed", 0, u32::MAX)?,
            layer1_cells: whole(a[1], "layer 1 cells", 1, MAX_PERLIN_LATTICE)?,
            layer1_octaves: whole(a[2], "layer 1 octaves", 1, 8)?,
            edge_cells: whole(a[3], "edge cells", 1, MAX_WORLEY_LATTICE)?,
            layer2_cells: whole(a[4], "layer 2 cells", 1, MAX_WORLEY_LATTICE)?,
            patch_cells: whole(a[5], "patch cells", 1, MAX_PERLIN_LATTICE)?,
            patch_octaves: whole(a[6], "patch octaves", 1, 8)?,
            patch_low: finite(a[7], "patch low")?,
            patch_high: finite(a[8], "patch high")?,
            contrast: finite(a[9], "contrast")?,
            layer2_offset: [
                finite(a[10], "layer 2 offset x")?,
                finite(a[11], "layer 2 offset y")?,
            ],
        };
        check_fractal(
            "layer 1",
            c.layer1_cells,
            c.layer1_octaves,
            MAX_PERLIN_LATTICE,
        )?;
        check_fractal(
            "patches",
            c.patch_cells,
            c.patch_octaves,
            MAX_PERLIN_LATTICE,
        )?;
        check_fractal("edge cells", c.edge_cells, 3, MAX_WORLEY_LATTICE)?;
        check_fractal("layer 2 cells", c.layer2_cells, 3, MAX_WORLEY_LATTICE)?;
        if !(0.0..50.0).contains(&c.contrast) {
            return Err(format!(
                "contrast = {}: expected 0 to below 50 (percent clipped at each end)",
                c.contrast
            ));
        }
        Ok(c)
    }
}

impl DisplacementNoise {
    /// From `setCloudDisplacementNoise`'s arguments: cells, octaves, strength.
    pub(super) fn from_args(a: [f64; 3]) -> Result<Self, String> {
        let d = Self {
            cells: whole(a[0], "displacement cells", 1, MAX_PERLIN_LATTICE)?,
            octaves: whole(a[1], "displacement octaves", 1, 8)?,
            strength: finite(a[2], "displacement strength")?,
        };
        check_fractal("displacement", d.cells, d.octaves, MAX_PERLIN_LATTICE)?;
        Ok(d)
    }
}

impl ProfileColumn {
    /// From `setCloudHeightProfile`'s arguments after the column: layer 1
    /// amount, bottom, full, fade, top; the same for layer 2; softness base,
    /// gain, from, to.
    pub(super) fn from_args(a: [f64; 14]) -> Result<Self, String> {
        for (i, v) in a.iter().enumerate() {
            finite(*v, &format!("height profile value {i}"))?;
        }
        Ok(Self {
            layer1: [a[0], a[1], a[2], a[3], a[4]],
            layer2: [a[5], a[6], a[7], a[8], a[9]],
            softness: [a[10], a[11], a[12], a[13]],
        })
    }
}

// ---------------------------------------------------------------- height LUT

/// cloud-noise.py `smoothstep`, with NumPy's types: the edges are float64
/// (their difference too) and are rounded to float32 where they meet the
/// float32 heights.
fn smoothstep(e0: f64, e1: f64, v: f32) -> f32 {
    let t = ((v - e0 as f32) / (e1 - e0).max(1e-6) as f32).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn band(h: f32, b: &[f64; 5]) -> f32 {
    let [amount, bottom, full, fade_start, top] = *b;
    amount as f32 * (smoothstep(bottom, full, h) * (1.0 - smoothstep(fade_start, top, h)))
}

/// The height LUT as the bake quantizes it: RGBA8 codes, x (column)
/// fastest. R/G = 1 - each layer's band, B = softness, A = 1.
pub(super) fn height_lut_bytes(profile: &[ProfileColumn; LUT_COLUMNS]) -> Vec<u8> {
    let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
    let mut out = Vec::with_capacity(LUT_HEIGHT as usize * LUT_COLUMNS * 4);
    for row in 0..LUT_HEIGHT {
        let h = (row as f32 + 0.5) / LUT_HEIGHT as f32;
        for p in profile {
            let [base, gain, lo, hi] = p.softness;
            out.push(q(1.0 - band(h, &p.layer1)));
            out.push(q(1.0 - band(h, &p.layer2)));
            out.push(q(base as f32 + gain as f32 * smoothstep(lo, hi, h)));
            out.push(255);
        }
    }
    out
}

// ---------------------------------------------------------------- lattices

/// Where one octave's lattice sits in the uploaded tables: [cells per tile,
/// first entry, 0, 0]. Perlin entries are gradient indices (bytes), Worley
/// entries are points (three floats each).
type Octave = [u32; 4];

/// The random lattices of both maps, drawn as cloud-noise.py draws them.
#[derive(Debug, PartialEq)]
pub(super) struct Lattices {
    pub(super) gradients: Vec<u8>,
    pub(super) points: Vec<f32>,
    pub(super) octaves: Vec<Octave>,
    /// [first octave, octave count] of: edge Worley, layer 1 Perlin, patch
    /// Perlin, layer 2 Worley, then the three displacement channels' Perlin.
    pub(super) fields: [[u32; 2]; 7],
}

/// What decides the lattices: the seed and every cell and octave count.
pub(super) fn lattice_key(s: &CloudMapSettings) -> [u32; 9] {
    let c = &s.coverage;
    let d = &s.displacement;
    [
        c.seed,
        c.layer1_cells,
        c.layer1_octaves,
        c.edge_cells,
        c.layer2_cells,
        c.patch_cells,
        c.patch_octaves,
        d.cells,
        d.octaves,
    ]
}

impl Lattices {
    /// The table packed() makes, drawn on threads straight into it. About a
    /// million gradients and half a million points from one NumPy stream took
    /// 4 ms on one core (with packing), too much for a frame where the seed
    /// or a cell count is dragged. Every draw takes one 32-bit half of the
    /// stream, so each value's place in it is known up front: each thread
    /// jumps ahead to its stretch. Four threads: in the game each spawn
    /// waited about 0.1 ms for a core, so sixteen took 2 ms and four 1 ms
    /// (draw and upload, measured with --panel-sweep maps.seed). NumPy's
    /// integers(0, 12) redraws a value about once in a billion; then this
    /// falls back to draw().packed().
    ///
    /// `words` is the caller's, kept between draws: a fresh 2.7 MB table
    /// costs its page faults again every time.
    pub(super) fn draw_packed(
        s: &CloudMapSettings,
        words: &mut Vec<u32>,
    ) -> ([u32; 2], [[u32; 2]; 7]) {
        let (l, segments) = Self::layout(s);
        let gradients: usize = segments.iter().filter(|g| !g.0).map(|g| g.1).sum();
        let points: usize = segments.iter().filter(|g| g.0).map(|g| g.1).sum();
        words.clear();
        words.extend(l.octaves.iter().flatten().copied());
        let gradients_at = words.len();
        let points_at = gradients_at + gradients.div_ceil(4);
        words.resize(points_at + points, 0);
        let rng = NumpyRng::new(s.coverage.seed as u64);
        let threads = std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .clamp(1, 4);
        let piece = (gradients + points).div_ceil(threads).max(4096);
        // Cut the stream into pieces of at most `piece` values, each with the
        // part of the table it fills.
        let (head, tail) = words.split_at_mut(points_at);
        let mut grads: &mut [u8] =
            &mut bytemuck::cast_slice_mut::<u32, u8>(&mut head[gradients_at..])[..gradients];
        let mut pts: &mut [u32] = tail;
        let mut pieces: Vec<(usize, Piece)> = Vec::new();
        let mut at = 0;
        for (is_points, n) in segments {
            let mut done = 0;
            while done < n {
                let m = piece.min(n - done);
                let out = if is_points {
                    let (now, rest) = std::mem::take(&mut pts).split_at_mut(m);
                    pts = rest;
                    Piece::Points(now)
                } else {
                    let (now, rest) = std::mem::take(&mut grads).split_at_mut(m);
                    grads = rest;
                    Piece::Gradients(now)
                };
                pieces.push((at + done, out));
                done += m;
            }
            at += n;
        }
        // One thread per group of pieces of about `piece` values.
        let mut groups: Vec<Vec<(usize, Piece)>> = vec![Vec::new()];
        let mut filled = 0;
        for p in pieces {
            let n = p.1.len();
            if filled + n > piece && !groups.last().unwrap().is_empty() {
                groups.push(Vec::new());
                filled = 0;
            }
            filled += n;
            groups.last_mut().unwrap().push(p);
        }
        let rejected = std::thread::scope(|scope| {
            let handles: Vec<_> = groups
                .into_iter()
                .map(|group| {
                    let rng = rng.clone();
                    scope.spawn(move || group.into_iter().any(|(start, out)| out.fill(&rng, start)))
                })
                .collect();
            handles.into_iter().any(|h| h.join().unwrap_or(true))
        });
        if rejected {
            let l = Self::draw(s);
            let (packed, at) = l.packed();
            *words = packed;
            return (at, l.fields);
        }
        ([gradients_at as u32, points_at as u32], l.fields)
    }

    /// The octave table and fields, and the stream's segments in draw order:
    /// (points?, values). The same order and offsets as draw_one_by_one.
    fn layout(s: &CloudMapSettings) -> (Self, Vec<(bool, usize)>) {
        let mut plan = Plan {
            l: Self {
                gradients: Vec::new(),
                points: Vec::new(),
                octaves: Vec::new(),
                fields: [[0; 2]; 7],
            },
            segments: Vec::new(),
            gradients: 0,
            points: 0,
        };
        let c = &s.coverage;
        let d = &s.displacement;
        plan.l.fields[0] = plan.worleys(c.edge_cells);
        plan.l.fields[1] = plan.perlins(c.layer1_cells, c.layer1_octaves);
        plan.l.fields[2] = plan.perlins(c.patch_cells, c.patch_octaves);
        plan.l.fields[3] = plan.worleys(c.layer2_cells);
        for i in 0..3 {
            plan.l.fields[4 + i] = plan.perlins(d.cells, d.octaves);
        }
        (plan.l, plan.segments)
    }

    /// cloud-noise.py's draws, one at a time.
    pub(super) fn draw(s: &CloudMapSettings) -> Self {
        let mut rng = NumpyRng::new(s.coverage.seed as u64);
        let mut l = Self {
            gradients: Vec::new(),
            points: Vec::new(),
            octaves: Vec::new(),
            fields: [[0; 2]; 7],
        };
        let c = &s.coverage;
        let d = &s.displacement;
        l.fields[0] = l.worleys(&mut rng, c.edge_cells);
        l.fields[1] = l.perlins(&mut rng, c.layer1_cells, c.layer1_octaves);
        l.fields[2] = l.perlins(&mut rng, c.patch_cells, c.patch_octaves);
        l.fields[3] = l.worleys(&mut rng, c.layer2_cells);
        for i in 0..3 {
            l.fields[4 + i] = l.perlins(&mut rng, d.cells, d.octaves);
        }
        l
    }

    /// `perlin_fbm`: `rng.integers(0, 12, size=(p, p, p))` per octave.
    fn perlins(&mut self, rng: &mut NumpyRng, cells: u32, octaves: u32) -> [u32; 2] {
        let first = self.octaves.len() as u32;
        for o in 0..octaves {
            let p = cells << o;
            self.octaves.push([p, self.gradients.len() as u32, 0, 0]);
            for _ in 0..p * p * p {
                self.gradients.push(rng.below(12) as u8);
            }
        }
        [first, octaves]
    }

    /// `worley_fbm`: `rng.random((c, c, c, 3), dtype=np.float32)` for c =
    /// cells x 1, 2, 4.
    fn worleys(&mut self, rng: &mut NumpyRng, cells: u32) -> [u32; 2] {
        let first = self.octaves.len() as u32;
        for m in [1, 2, 4] {
            let c = cells * m;
            self.octaves.push([c, (self.points.len() / 3) as u32, 0, 0]);
            for _ in 0..c * c * c * 3 {
                self.points.push(rng.next_f32());
            }
        }
        [first, 3]
    }

    /// The table the shader reads: the octaves, then the gradients four to a
    /// word, then the points; with each part's first word.
    fn packed(&self) -> (Vec<u32>, [u32; 2]) {
        let mut words: Vec<u32> = Vec::with_capacity(
            self.octaves.len() * 4 + self.gradients.len().div_ceil(4) + self.points.len(),
        );
        words.extend(self.octaves.iter().flatten().copied());
        let gradients_at = words.len() as u32;
        words.extend(self.gradients.chunks(4).map(|c| {
            let mut b = [0u8; 4];
            b[..c.len()].copy_from_slice(c);
            u32::from_le_bytes(b)
        }));
        let points_at = words.len() as u32;
        words.extend(self.points.iter().map(|p| p.to_bits()));
        (words, [gradients_at, points_at])
    }
}

/// A stretch of the stream and where it goes in the packed table.
enum Piece<'a> {
    Gradients(&'a mut [u8]),
    /// f32 bits.
    Points(&'a mut [u32]),
}

impl Piece<'_> {
    fn len(&self) -> usize {
        match self {
            Piece::Gradients(g) => g.len(),
            Piece::Points(p) => p.len(),
        }
    }

    /// Draw the values from 32-bit draw `start` of `rng`'s stream on, as
    /// NumpyRng::below(12) and next_f32 would; true if below(12) would have
    /// redrawn one (the stream then shifts).
    fn fill(self, rng: &NumpyRng, start: usize) -> bool {
        let mut r = rng.clone();
        r.advance((start / 2) as u64);
        if start % 2 == 1 {
            r.next_u32();
        }
        match self {
            Piece::Points(out) => {
                for o in out.iter_mut() {
                    *o = r.next_f32().to_bits();
                }
                false
            }
            Piece::Gradients(out) => {
                let threshold = (u32::MAX - 11) % 12;
                let mut rejected = false;
                for o in out.iter_mut() {
                    let m = r.next_u32() as u64 * 12;
                    rejected |= (m as u32) < threshold;
                    *o = (m >> 32) as u8;
                }
                rejected
            }
        }
    }
}

/// Lattices::layout's bookkeeping: the octaves laid out so far and the
/// gradients and points they hold.
struct Plan {
    l: Lattices,
    segments: Vec<(bool, usize)>,
    gradients: u32,
    points: u32,
}

impl Plan {
    fn perlins(&mut self, cells: u32, octaves: u32) -> [u32; 2] {
        let first = self.l.octaves.len() as u32;
        for o in 0..octaves {
            let p = cells << o;
            self.l.octaves.push([p, self.gradients, 0, 0]);
            self.gradients += p * p * p;
            self.segments.push((false, (p * p * p) as usize));
        }
        [first, octaves]
    }

    fn worleys(&mut self, cells: u32) -> [u32; 2] {
        let first = self.l.octaves.len() as u32;
        for m in [1, 2, 4] {
            let c = cells * m;
            self.l.octaves.push([c, self.points, 0, 0]);
            self.points += c * c * c;
            self.segments.push((true, (c * c * c * 3) as usize));
        }
        [first, 3]
    }
}

/// NumPy's 'linear' percentile of `n` sorted values at `percent`: the rank
/// below it and the weight of the next one.
pub(super) fn percentile_rank(n: usize, percent: f64) -> (u32, f64) {
    let virtual_index = (n as f64 - 1.0) * (percent / 100.0);
    let below = virtual_index.floor();
    (below as u32, virtual_index - below)
}

// ---------------------------------------------------------------- GPU

/// The mip levels of a MAP_SIZE map: [side, first texel in the f32
/// pyramid, first word in the upload buffer, row pitch in words].
fn levels() -> Vec<[u32; 4]> {
    let mut out = Vec::new();
    let (mut side, mut pyramid, mut upload) = (MAP_SIZE, 0u32, 0u32);
    loop {
        // copy_buffer_to_texture wants rows of a multiple of 256 bytes.
        let pitch = side.max(64);
        out.push([side, pyramid, upload, pitch]);
        pyramid += side * side;
        upload += pitch * side;
        if side == 1 {
            return out;
        }
        side /= 2;
    }
}

const HIST_HI_BINS: u32 = 16384;
const HIST_LO_BINS: u32 = 65536;
/// Scratch words: two high histograms, eight low ones, the selections, the
/// displacement's block sums, its sums and deviations.
const SCRATCH_SELECT: u32 = 2 * HIST_HI_BINS + 8 * HIST_LO_BINS;
const SCRATCH_BLOCKS: u32 = SCRATCH_SELECT + 32;
const DISP_BLOCKS: u32 = (MAP_TEXELS / 128) as u32;
const SCRATCH_STATS: u32 = SCRATCH_BLOCKS + 3 * DISP_BLOCKS;
const SCRATCH_WORDS: u32 = SCRATCH_STATS + 8;

/// Per-dispatch job, at a 256-byte dynamic offset.
const JOB_STRIDE: u64 = 256;

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    /// edge worley, layer 1 perlin, patch perlin, layer 2 worley ([first, count] packed as first | count << 16).
    fields: [u32; 4],
    /// The displacement channels' perlin, packed alike; then the gradient and point tables' first word.
    disp: [u32; 4],
    /// [low rank, high rank, gradients at, points at]
    ranks: [u32; 4],
    /// layer 2 offset x, y, patch low, patch span
    f0: [f32; 4],
    /// displacement strength, low rank weight, high rank weight, 0
    f1: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct Job {
    /// map (0 coverage, 1 displacement), source level index, 0, 0
    a: [u32; 4],
    _pad: [u32; 60],
}

const COVERAGE_LEVELS: usize = 10;

/// The live maps on the GPU. Created the first time a game changes a map
/// setting; until then nothing of this exists.
pub(super) struct CloudMapGen {
    pub(super) settings: CloudMapSettings,
    /// Settings changed since the last build.
    pub(super) dirty: bool,
    /// Built at least once: the textures hold maps.
    built: bool,
    built_lattices: Option<[u32; 9]>,
    /// `Lattices::fields` and the gradient and point tables' first words, as uploaded.
    fields: [[u32; 2]; 7],
    tables_at: [u32; 2],
    lattice_buffer: wgpu::Buffer,
    lattice_words: u64,
    tables: wgpu::Buffer,
    params: wgpu::Buffer,
    /// Written once at creation; held so it lives as long as bg1, which reads it.
    _jobs: wgpu::Buffer,
    work: wgpu::Buffer,
    scratch: wgpu::Buffer,
    /// Coverage codes (R | G << 16), then displacement codes (RGBA8), then
    /// both maps' mip levels in the textures' bytes.
    out: wgpu::Buffer,
    bgl0: wgpu::BindGroupLayout,
    bg0: wgpu::BindGroup,
    bg1: wgpu::BindGroup,
    pipelines: Vec<(&'static str, wgpu::ComputePipeline)>,
    pub(super) coverage: wgpu::Texture,
    pub(super) coverage_view: wgpu::TextureView,
    pub(super) displacement: wgpu::Texture,
    pub(super) displacement_view: wgpu::TextureView,
    pub(super) lut: wgpu::Texture,
    pub(super) lut_view: wgpu::TextureView,
    /// The LUT's codes as last built, for the bake and the weather strip.
    pub(super) lut_bytes: Vec<u8>,
    /// The lattices' packed table, kept for the next draw (Lattices::draw_packed).
    lattice_table: Vec<u32>,
}

fn storage(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// Stage 0 entry points, in dispatch order.
const ENTRIES: [&str; 12] = [
    "cov_raw",
    "hist_hi",
    "select_hi",
    "hist_lo",
    "select_lo",
    "cov_final",
    "disp_raw",
    "disp_blocks",
    "disp_sum",
    "disp_dev",
    "disp_final",
    "mip",
];

fn texture(
    device: &wgpu::Device,
    label: &str,
    w: u32,
    h: u32,
    mips: u32,
    format: wgpu::TextureFormat,
) -> (wgpu::Texture, wgpu::TextureView) {
    let t = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: mips,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let v = t.create_view(&wgpu::TextureViewDescriptor::default());
    (t, v)
}

/// What a level-0 coverage code and a displacement code decode to, as
/// `cloud_maps::decode` does it (the shader's division need not round the
/// same way): 65536 then 256 floats.
fn decode_tables() -> Vec<f32> {
    (0..=65535u32)
        .map(|q| q as f32 / 65535.0)
        .chain((0..=255u32).map(|q| q as f32 / 255.0))
        .collect()
}

impl CloudMapGen {
    pub(super) fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let buffer = |label: &str, size: u64, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        use wgpu::BufferUsages as U;
        let levels = levels();
        let pyramid_texels: u32 = levels.iter().map(|l| l[0] * l[0]).sum();
        let upload_words: u32 = levels.iter().map(|l| l[3] * l[0]).sum();
        let tables_data = decode_tables();
        let tables = buffer(
            "cloud_map_gen_tables",
            tables_data.len() as u64 * 4,
            U::STORAGE | U::COPY_DST,
        );
        queue.write_buffer(&tables, 0, bytemuck::cast_slice(&tables_data));
        let params = buffer(
            "cloud_map_gen_params",
            std::mem::size_of::<Params>() as u64,
            U::UNIFORM | U::COPY_DST,
        );
        let job_count = 2 * COVERAGE_LEVELS as u64;
        let jobs = buffer(
            "cloud_map_gen_jobs",
            JOB_STRIDE * job_count,
            U::UNIFORM | U::COPY_DST,
        );
        let job_data: Vec<Job> = (0..job_count as u32)
            .map(|i| Job {
                a: [i / COVERAGE_LEVELS as u32, i % COVERAGE_LEVELS as u32, 0, 0],
                _pad: [0; 60],
            })
            .collect();
        queue.write_buffer(&jobs, 0, bytemuck::cast_slice(&job_data));
        // Raw coverage (2 x N), raw displacement (3 x N), then the f32 pyramids (2 and 4 channels).
        let work_words = 5 * MAP_TEXELS as u64 + 6 * pyramid_texels as u64;
        let work = buffer(
            "cloud_map_gen_work",
            work_words * 4,
            U::STORAGE | U::COPY_SRC,
        );
        let scratch = buffer(
            "cloud_map_gen_scratch",
            SCRATCH_WORDS as u64 * 4,
            U::STORAGE | U::COPY_DST,
        );
        let out_words = 2 * MAP_TEXELS as u64 + 2 * upload_words as u64;
        let out = buffer("cloud_map_gen_out", out_words * 4, U::STORAGE | U::COPY_SRC);
        let lattice_words = 1u64 << 20;
        let lattice_buffer = buffer(
            "cloud_map_gen_lattices",
            lattice_words * 4,
            U::STORAGE | U::COPY_DST,
        );

        let uniform = |binding, dynamic| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: dynamic,
                min_binding_size: None,
            },
            count: None,
        };
        let bgl0 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cloud_map_gen_bgl0"),
            entries: &[
                uniform(0, false),
                storage(1, true),
                storage(2, true),
                storage(3, false),
                storage(4, false),
                storage(5, false),
            ],
        });
        let bgl1 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cloud_map_gen_bgl1"),
            entries: &[uniform(0, true)],
        });
        let bg1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cloud_map_gen_bg1"),
            layout: &bgl1,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &jobs,
                    offset: 0,
                    size: std::num::NonZeroU64::new(std::mem::size_of::<Job>() as u64),
                }),
            }],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cloud_map_gen"),
            source: wgpu::ShaderSource::Wgsl(cloud_map_gen_wgsl().into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cloud_map_gen_layout"),
            bind_group_layouts: &[Some(&bgl0), Some(&bgl1)],
            immediate_size: 0,
        });
        let pipelines = ENTRIES
            .iter()
            .map(|&entry| {
                let p = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: Some(&layout),
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                });
                (entry, p)
            })
            .collect();
        let (coverage, coverage_view) = texture(
            device,
            "cloud_coverage_live",
            MAP_SIZE,
            MAP_SIZE,
            COVERAGE_LEVELS as u32,
            wgpu::TextureFormat::Rg16Float,
        );
        let (displacement, displacement_view) = texture(
            device,
            "cloud_displacement_live",
            MAP_SIZE,
            MAP_SIZE,
            COVERAGE_LEVELS as u32,
            wgpu::TextureFormat::Rgba8Unorm,
        );
        let (lut, lut_view) = texture(
            device,
            "cloud_height_lut_live",
            LUT_COLUMNS as u32,
            LUT_HEIGHT,
            1,
            wgpu::TextureFormat::Rgba8Unorm,
        );
        let bg0 = Self::bind_group0(
            device,
            &bgl0,
            &params,
            &tables,
            &lattice_buffer,
            &work,
            &scratch,
            &out,
        );
        Self {
            settings: CloudMapSettings::default(),
            dirty: true,
            built: false,
            built_lattices: None,
            fields: [[0; 2]; 7],
            tables_at: [0; 2],
            lattice_buffer,
            lattice_words,
            tables,
            params,
            _jobs: jobs,
            work,
            scratch,
            out,
            bgl0,
            bg0,
            bg1,
            pipelines,
            coverage,
            coverage_view,
            displacement,
            displacement_view,
            lut,
            lut_view,
            lut_bytes: Vec::new(),
            lattice_table: Vec::new(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn bind_group0(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        params: &wgpu::Buffer,
        tables: &wgpu::Buffer,
        lattices: &wgpu::Buffer,
        work: &wgpu::Buffer,
        scratch: &wgpu::Buffer,
        out: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        fn e(binding: u32, b: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry {
                binding,
                resource: b.as_entire_binding(),
            }
        }
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cloud_map_gen_bg0"),
            layout,
            entries: &[
                e(0, params),
                e(1, tables),
                e(2, lattices),
                e(3, work),
                e(4, scratch),
                e(5, out),
            ],
        })
    }

    fn pipeline(&self, entry: &str) -> &wgpu::ComputePipeline {
        &self
            .pipelines
            .iter()
            .find(|(e, _)| *e == entry)
            .expect("cloud_map_gen entry point")
            .1
    }

    /// Rebuild the maps from `settings` into `encoder` (and the LUT on the
    /// CPU, written through `queue`). Redraws the lattices only when their
    /// key changed.
    pub(super) fn build(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        timestamp_writes: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) {
        self.dirty = false;
        self.built = true;
        let s = self.settings.clone();
        self.lut_bytes = height_lut_bytes(&s.profile);
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.lut,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &self.lut_bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(LUT_COLUMNS as u32 * 4),
                rows_per_image: Some(LUT_HEIGHT),
            },
            wgpu::Extent3d {
                width: LUT_COLUMNS as u32,
                height: LUT_HEIGHT,
                depth_or_array_layers: 1,
            },
        );

        let key = lattice_key(&s);
        if self.built_lattices != Some(key) {
            let mut words = std::mem::take(&mut self.lattice_table);
            let (tables_at, fields) = Lattices::draw_packed(&s, &mut words);
            if words.len() as u64 > self.lattice_words {
                self.lattice_words = (words.len() as u64).next_power_of_two();
                self.lattice_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("cloud_map_gen_lattices"),
                    size: self.lattice_words * 4,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                self.bg0 = Self::bind_group0(
                    device,
                    &self.bgl0,
                    &self.params,
                    &self.tables,
                    &self.lattice_buffer,
                    &self.work,
                    &self.scratch,
                    &self.out,
                );
            }
            queue.write_buffer(&self.lattice_buffer, 0, bytemuck::cast_slice(&words));
            self.lattice_table = words;
            self.built_lattices = Some(key);
            self.fields = fields;
            self.tables_at = tables_at;
        }
        let pack = |f: [u32; 2]| f[0] | f[1] << 16;
        let fields = self.fields;
        let c = &s.coverage;
        let (lo_rank, lo_w) = percentile_rank(MAP_TEXELS, c.contrast);
        let (hi_rank, hi_w) = percentile_rank(MAP_TEXELS, 100.0 - c.contrast);
        let params = Params {
            fields: [
                pack(fields[0]),
                pack(fields[1]),
                pack(fields[2]),
                pack(fields[3]),
            ],
            disp: [pack(fields[4]), pack(fields[5]), pack(fields[6]), 0],
            ranks: [lo_rank, hi_rank, self.tables_at[0], self.tables_at[1]],
            f0: [
                c.layer2_offset[0] as f32,
                c.layer2_offset[1] as f32,
                c.patch_low as f32,
                (c.patch_high - c.patch_low).max(1e-6) as f32,
            ],
            f1: [
                s.displacement.strength as f32,
                lo_w as f32,
                hi_w as f32,
                0.0,
            ],
        };
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&params));
        encoder.clear_buffer(&self.scratch, 0, None);

        let groups = |n: u32| n.div_ceil(256);
        let n = MAP_TEXELS as u32;
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("cloud_map_gen"),
            timestamp_writes,
        });
        pass.set_bind_group(0, &self.bg0, &[]);
        let run = |pass: &mut wgpu::ComputePass, entry: &str, job: u32, x: u32| {
            pass.set_pipeline(self.pipeline(entry));
            pass.set_bind_group(1, &self.bg1, &[(job as u64 * JOB_STRIDE) as u32]);
            pass.dispatch_workgroups(x, 1, 1);
        };
        run(&mut pass, "cov_raw", 0, groups(n));
        run(&mut pass, "hist_hi", 0, groups(2 * n));
        run(&mut pass, "select_hi", 0, 8);
        run(&mut pass, "hist_lo", 0, groups(2 * n));
        run(&mut pass, "select_lo", 0, 8);
        run(&mut pass, "cov_final", 0, groups(n));
        run(&mut pass, "disp_raw", 0, groups(n));
        run(&mut pass, "disp_blocks", 0, groups(3 * DISP_BLOCKS));
        run(&mut pass, "disp_sum", 0, 3);
        run(&mut pass, "disp_dev", 0, groups(3 * n));
        run(&mut pass, "disp_final", 0, groups(n));
        let levels = levels();
        for map in 0..2u32 {
            for level in 1..levels.len() as u32 {
                let side = levels[level as usize][0];
                run(
                    &mut pass,
                    "mip",
                    map * COVERAGE_LEVELS as u32 + level,
                    groups(side * side),
                );
            }
        }
        drop(pass);

        let upload_base = 2 * MAP_TEXELS as u64;
        let upload_words: u64 = levels.iter().map(|l| (l[3] * l[0]) as u64).sum();
        for (map, texture) in [&self.coverage, &self.displacement].into_iter().enumerate() {
            for (level, l) in levels.iter().enumerate() {
                encoder.copy_buffer_to_texture(
                    wgpu::TexelCopyBufferInfo {
                        buffer: &self.out,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: (upload_base + map as u64 * upload_words + l[2] as u64) * 4,
                            bytes_per_row: Some(l[3] * 4),
                            rows_per_image: Some(l[0]),
                        },
                    },
                    wgpu::TexelCopyTextureInfo {
                        texture,
                        mip_level: level as u32,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::Extent3d {
                        width: l[0],
                        height: l[0],
                        depth_or_array_layers: 1,
                    },
                );
            }
        }
    }

    pub(super) fn built(&self) -> bool {
        self.built
    }

    /// The maps the sky draws, where that is the live ones: `gen` once a
    /// game has built it, else None (the bound, loaded maps). The one place
    /// that choice is made, for the sky's bind group and the previews.
    /// Takes the field, not the renderer, so callers can borrow others.
    pub(super) fn live(gen: &Option<CloudMapGen>) -> Option<&CloudMapGen> {
        gen.as_ref().filter(|g| g.built())
    }

    /// The LUT as `cloud_maps` keeps one.
    pub(super) fn lut_texels(&self) -> LutTexels {
        LutTexels {
            width: LUT_COLUMNS as u32,
            height: LUT_HEIGHT,
            texels: self.lut_bytes.iter().map(|&b| b as f32 / 255.0).collect(),
        }
    }

    /// The last build's coverage and displacement codes, exactly the
    /// bake's .raw bytes: waits for the GPU.
    pub(super) fn read_codes(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<(Vec<u8>, Vec<u8>), String> {
        let size = 2 * MAP_TEXELS as u64 * 4;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cloud_map_gen_readback"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("cloud_map_gen_readback"),
        });
        encoder.copy_buffer_to_buffer(&self.out, 0, &staging, 0, size);
        queue.submit(Some(encoder.finish()));
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .map_err(|e| format!("waiting for the GPU: {e}"))?;
        rx.recv()
            .map_err(|e| format!("reading the maps back: {e}"))?
            .map_err(|e| format!("reading the maps back: {e}"))?;
        let bytes = slice.get_mapped_range().to_vec();
        staging.unmap();
        let half = MAP_TEXELS * 4;
        Ok((bytes[..half].to_vec(), bytes[half..].to_vec()))
    }
}

/// The generator's WGSL, with the map size and layout constants filled in.
pub(super) fn cloud_map_gen_wgsl() -> String {
    let levels = levels();
    let pyramid_texels: u32 = levels.iter().map(|l| l[0] * l[0]).sum();
    let upload_words: u32 = levels.iter().map(|l| l[3] * l[0]).sum();
    let table = |i: usize| {
        levels
            .iter()
            .map(|l| format!("{}u", l[i]))
            .collect::<Vec<_>>()
            .join(", ")
    };
    format!(
        "const SIZE: u32 = {size}u;\nconst N: u32 = {n}u;\nconst LEVELS: u32 = {count}u;\n\
         const PYRAMID_TEXELS: u32 = {pyramid}u;\nconst UPLOAD_WORDS: u32 = {upload}u;\n\
         const LEVEL_SIDE = array<u32, {count}>({side});\nconst LEVEL_PYRAMID = array<u32, {count}>({pyr});\n\
         const LEVEL_UPLOAD = array<u32, {count}>({up});\nconst LEVEL_PITCH = array<u32, {count}>({pitch});\n\
         const HIST_HI_BINS: u32 = {hhi}u;\nconst HIST_LO_BINS: u32 = {hlo}u;\nconst SCRATCH_SELECT: u32 = {ssel}u;\n\
         const SCRATCH_BLOCKS: u32 = {sblk}u;\nconst DISP_BLOCKS: u32 = {dblk}u;\nconst SCRATCH_STATS: u32 = {sstat}u;\n{body}",
        size = MAP_SIZE,
        n = MAP_TEXELS,
        count = levels.len(),
        pyramid = pyramid_texels,
        upload = upload_words,
        side = table(0),
        pyr = table(1),
        up = table(2),
        pitch = table(3),
        hhi = HIST_HI_BINS,
        hlo = HIST_LO_BINS,
        ssel = SCRATCH_SELECT,
        sblk = SCRATCH_BLOCKS,
        dblk = DISP_BLOCKS,
        sstat = SCRATCH_STATS,
        body = CLOUD_MAP_GEN_WGSL,
    )
}

const CLOUD_MAP_GEN_WGSL: &str = include_str!("cloud_map_gen.wgsl");

impl Renderer {
    fn cloud_map_gen_mut(&mut self) -> &mut CloudMapGen {
        let (device, queue) = (&self.device, &self.queue);
        self.cloud_map_gen
            .get_or_insert_with(|| CloudMapGen::new(device, queue))
    }

    /// The coverage map's noise (see `CoverageNoise::from_args` for the
    /// order). The first map setting a game makes starts the live maps:
    /// from the next frame they are rebuilt whenever a setting changes and
    /// bound in place of the loaded ones. Why not, when a value is bad
    /// (nothing changes then).
    pub fn set_cloud_coverage_noise(&mut self, args: [f64; 12]) -> Result<(), String> {
        let c = CoverageNoise::from_args(args)?;
        let gen = self.cloud_map_gen_mut();
        if gen.settings.coverage != c || !gen.built {
            gen.settings.coverage = c;
            gen.dirty = true;
        }
        Ok(())
    }

    /// The displacement map's noise: cells, octaves, strength.
    pub fn set_cloud_displacement_noise(&mut self, args: [f64; 3]) -> Result<(), String> {
        let d = DisplacementNoise::from_args(args)?;
        let gen = self.cloud_map_gen_mut();
        if gen.settings.displacement != d || !gen.built {
            gen.settings.displacement = d;
            gen.dirty = true;
        }
        Ok(())
    }

    /// One weather column of the height LUT (0 cumulus, 1 altocumulus, 2
    /// stratus; see `ProfileColumn::from_args` for the values).
    pub fn set_cloud_height_profile(&mut self, column: f64, args: [f64; 14]) -> Result<(), String> {
        if !(column >= 0.0 && column < LUT_COLUMNS as f64 && column.fract() == 0.0) {
            return Err(format!("column {column}: expected 0, 1 or 2"));
        }
        let p = ProfileColumn::from_args(args)?;
        let gen = self.cloud_map_gen_mut();
        let slot = &mut gen.settings.profile[column as usize];
        if *slot != p || !gen.built {
            *slot = p;
            gen.dirty = true;
        }
        Ok(())
    }

    /// Before the clouds are drawn: rebuild the live maps if a setting
    /// changed, and bind them. Nothing at all until a game sets one.
    pub(super) fn build_live_cloud_maps(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        profiler: Option<&mut crate::profiler::Profiler>,
    ) {
        let Some(gen) = self.cloud_map_gen.as_mut() else {
            return;
        };
        if !gen.dirty {
            return;
        }
        match profiler {
            Some(profiler) => {
                profiler.begin("cloud_map_build");
                gen.build(
                    &self.device,
                    &self.queue,
                    encoder,
                    profiler.compute_pass_timestamp_writes("cloud_map_build"),
                );
                profiler.end("cloud_map_build");
            }
            None => gen.build(&self.device, &self.queue, encoder, None),
        }
        let lut = gen.lut_texels();
        self.cloud_maps.set_live_lut(&self.device, &self.queue, lut);
        self.rebuild_procedural_sky_bind_group();
    }

    /// Write the maps as the game's bake does into `dir` (which must
    /// exist): cloud_coverage.raw, cloud_height_lut.raw and
    /// cloud_displacement.raw, from the current settings (the defaults if
    /// none was set: the maps the bake ships). Waits for the GPU. The
    /// .json next to each is the caller's to write.
    pub fn bake_cloud_maps(&mut self, dir: &str) -> Result<(), String> {
        let built = self.cloud_map_gen_mut().built;
        if !built {
            self.cloud_map_gen_mut().dirty = true;
        }
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("cloud_map_bake"),
            });
        self.build_live_cloud_maps(&mut encoder, None);
        self.queue.submit(Some(encoder.finish()));
        let gen = self.cloud_map_gen.as_ref().expect("made above");
        let (coverage, displacement) = gen.read_codes(&self.device, &self.queue)?;
        for (name, bytes) in [
            ("cloud_coverage.raw", &coverage),
            ("cloud_height_lut.raw", &gen.lut_bytes),
            ("cloud_displacement.raw", &displacement),
        ] {
            let path = std::path::Path::new(dir).join(name);
            std::fs::write(&path, bytes).map_err(|e| format!("{}: {e}", path.display()))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The height LUT the game ships, baked by cloud-noise.py with its defaults.
    const SHIPPED_LUT: &[u8] =
        include_bytes!("../../tests/fixtures/cloud_maps/cloud_height_lut.raw");

    #[test]
    fn default_height_lut_is_the_shipped_bake() {
        assert_eq!(height_lut_bytes(&default_profile()), SHIPPED_LUT);
    }

    #[test]
    fn a_profile_moves_only_its_own_column() {
        let mut p = default_profile();
        p[2].layer1 = [1.0, 0.2, 0.3, 0.4, 0.5];
        let lut = height_lut_bytes(&p);
        for (i, (a, b)) in lut.iter().zip(SHIPPED_LUT).enumerate() {
            if (i / 4) % LUT_COLUMNS != 2 {
                assert_eq!(a, b, "texel {} changed", i / 4);
            }
        }
        // Row 45 (h = 0.355): stratus layer 1 is now whole (R 0); it was absent (255).
        assert_eq!(SHIPPED_LUT[(45 * LUT_COLUMNS + 2) * 4], 255);
        assert_eq!(lut[(45 * LUT_COLUMNS + 2) * 4], 0);
    }

    #[test]
    fn edges_together_make_a_step() {
        let mut p = default_profile();
        p[0].layer1 = [1.0, 0.5, 0.5, 0.9, 0.9];
        let lut = height_lut_bytes(&p);
        // Below 0.5: no layer (R 255); above: whole (R 0).
        assert_eq!(lut[(60 * LUT_COLUMNS) * 4], 255);
        assert_eq!(lut[(70 * LUT_COLUMNS) * 4], 0);
    }

    #[test]
    fn settings_are_checked_and_name_the_bad_value() {
        let ok = [
            1.0, 3.0, 5.0, 6.0, 12.0, 4.0, 3.0, 0.35, 0.65, 1.0, 0.0, 0.0,
        ];
        assert_eq!(
            CoverageNoise::from_args(ok).unwrap(),
            CoverageNoise::default()
        );
        let mut a = ok;
        a[2] = 2.5;
        assert!(CoverageNoise::from_args(a)
            .unwrap_err()
            .contains("layer 1 octaves"));
        let mut a = ok;
        a[2] = 7.0; // 3 << 6 = 192 > 128
        assert!(CoverageNoise::from_args(a).unwrap_err().contains("layer 1"));
        let mut a = ok;
        a[4] = 17.0; // 17 x 4 > 64
        assert!(CoverageNoise::from_args(a)
            .unwrap_err()
            .contains("layer 2 cells"));
        let mut a = ok;
        a[9] = 50.0;
        assert!(CoverageNoise::from_args(a)
            .unwrap_err()
            .contains("contrast"));
        assert_eq!(
            DisplacementNoise::from_args([4.0, 5.0, 1.0]).unwrap(),
            DisplacementNoise::default()
        );
        assert!(DisplacementNoise::from_args([4.0, 6.0, 1.0]).is_ok()); // 128
        assert!(DisplacementNoise::from_args([4.0, 7.0, 1.0]).is_err());
        assert!(ProfileColumn::from_args([f64::NAN; 14])
            .unwrap_err()
            .contains("value 0"));
    }

    #[test]
    fn the_threaded_draw_is_the_scripts_draw() {
        let mut moved = CloudMapSettings::default();
        moved.coverage.seed = 7;
        moved.coverage.layer1_cells = 5;
        moved.coverage.edge_cells = 3;
        moved.displacement.octaves = 3;
        for s in [CloudMapSettings::default(), moved] {
            let l = Lattices::draw(&s);
            let (words, at) = l.packed();
            let mut drawn = vec![7; 3];
            assert!(Lattices::draw_packed(&s, &mut drawn) == (at, l.fields));
            assert!(drawn == words);
        }
    }

    #[test]
    fn lattices_are_drawn_in_the_scripts_order() {
        let l = Lattices::draw(&CloudMapSettings::default());
        // Edge worley 6, 12, 24; layer 1 perlin 3..48; patch 4..16; layer 2 worley 12..48; 3 x displacement 4..64.
        let cells: Vec<u32> = l.octaves.iter().map(|o| o[0]).collect();
        assert_eq!(
            cells,
            [
                6, 12, 24, 3, 6, 12, 24, 48, 4, 8, 16, 12, 24, 48, 4, 8, 16, 32, 64, 4, 8, 16, 32,
                64, 4, 8, 16, 32, 64
            ]
        );
        assert_eq!(
            l.fields,
            [[0, 3], [3, 5], [8, 3], [11, 3], [14, 5], [19, 5], [24, 5]]
        );
        // The first edge-worley points: np.random.default_rng(1).random(3, dtype=np.float32).
        assert_eq!(
            l.points[..3],
            [
                f32::from_bits(0x3ef245c8),
                f32::from_bits(0x3f0306bd),
                f32::from_bits(0x3f4152a8)
            ]
        );
        assert_eq!(l.gradients.len(), 126387 + 4672 + 3 * 299584);
    }

    #[test]
    fn percentile_rank_is_numpys_linear_index() {
        // (262144 - 1) x 0.01 = 2621.43
        let (k, w) = percentile_rank(MAP_TEXELS, 1.0);
        assert_eq!(k, 2621);
        assert!((w - 0.43).abs() < 1e-9);
        let (k, w) = percentile_rank(MAP_TEXELS, 99.0);
        assert_eq!(k, 259521);
        assert!((w - 0.57).abs() < 1e-6);
    }

    #[test]
    fn levels_pad_rows_for_buffer_copies() {
        let l = levels();
        assert_eq!(l.len(), COVERAGE_LEVELS);
        assert_eq!(l[0], [512, 0, 0, 512]);
        assert_eq!(l[1], [256, 512 * 512, 512 * 512, 256]);
        assert!(l.iter().all(|l| l[3] * 4 % 256 == 0));
    }

    #[test]
    fn the_shader_parses() {
        let src = cloud_map_gen_wgsl();
        let module = naga::front::wgsl::parse_str(&src)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{e:?}"));
        for entry in ENTRIES {
            assert!(
                module.entry_points.iter().any(|e| e.name == entry),
                "{entry} missing"
            );
        }
    }

    // ---- on the GPU (skipped without an adapter)

    fn try_device() -> Option<(wgpu::Device, wgpu::Queue)> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::all(),
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapter =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
                .ok()?;
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).ok()
    }

    fn build_codes(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        gen: &mut CloudMapGen,
    ) -> (Vec<u32>, Vec<u32>) {
        let mut encoder = device.create_command_encoder(&Default::default());
        gen.build(device, queue, &mut encoder, None);
        queue.submit(Some(encoder.finish()));
        let (c, d) = gen.read_codes(device, queue).expect("read back");
        (
            bytemuck::pod_collect_to_vec(&c),
            bytemuck::pod_collect_to_vec(&d),
        )
    }

    fn fixture(bytes: &[u8]) -> Vec<u32> {
        bytemuck::pod_collect_to_vec(bytes)
    }

    /// Texels (every 8th of each row and column) whose channels differ from
    /// the shipped bake, and the largest difference in codes.
    fn compare(got: &[u32], shipped: &[u32], bits: u32) -> (usize, u32) {
        let channels = 32 / bits;
        let mask = (1u32 << bits) - 1;
        let (mut texels, mut worst) = (0, 0);
        for (k, want) in shipped.iter().enumerate() {
            let (y, x) = (k / 64 * 8, k % 64 * 8);
            let g = got[y * MAP_SIZE as usize + x];
            let mut differs = false;
            for c in 0..channels {
                let (a, b) = ((g >> (c * bits)) & mask, (want >> (c * bits)) & mask);
                worst = worst.max(a.abs_diff(b));
                differs |= a != b;
            }
            texels += differs as usize;
        }
        (texels, worst)
    }

    #[test]
    fn default_maps_match_the_shipped_bake_on_the_gpu() {
        let Some((device, queue)) = try_device() else {
            eprintln!("skip: no GPU adapter in this environment");
            return;
        };
        let mut gen = CloudMapGen::new(&device, &queue);
        let (coverage, displacement) = build_codes(&device, &queue, &mut gen);
        let shipped_c = fixture(include_bytes!(
            "../../tests/fixtures/cloud_maps/cloud_coverage_every_8th.raw"
        ));
        let shipped_d = fixture(include_bytes!(
            "../../tests/fixtures/cloud_maps/cloud_displacement_every_8th.raw"
        ));
        let (texels_c, worst_c) = compare(&coverage, &shipped_c, 16);
        let (texels_d, worst_d) = compare(&displacement, &shipped_d, 8);
        eprintln!("coverage: {texels_c} of 4096 texels differ, by up to {worst_c} / 65535");
        eprintln!("displacement: {texels_d} of 4096 texels differ, by up to {worst_d} / 255");
        // float32 where the script has float64: the last bit of a few
        // texels (measured: 1.5% of coverage samples, no displacement one;
        // over the whole maps 0.9% / 0.6% of coverage codes and 12
        // displacement texels, all by one code).
        assert!(
            worst_c <= 1 && texels_c <= 82,
            "coverage: {texels_c} texels, worst {worst_c}"
        );
        assert!(
            worst_d <= 1 && texels_d <= 41,
            "displacement: {texels_d} texels, worst {worst_d}"
        );
    }

    fn read_level(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        texture: &wgpu::Texture,
        level: u32,
    ) -> Vec<u8> {
        let side = MAP_SIZE >> level;
        let pitch = (side * 4).max(256);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (pitch * side) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: level,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(pitch),
                    rows_per_image: Some(side),
                },
            },
            wgpu::Extent3d {
                width: side,
                height: side,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(encoder.finish()));
        buffer.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .unwrap();
        let data = buffer.slice(..).get_mapped_range().to_vec();
        data.chunks(pitch as usize)
            .flat_map(|row| row[..side as usize * 4].to_vec())
            .collect()
    }

    #[test]
    fn the_textures_hold_what_loading_the_codes_would_upload() {
        use super::super::cloud_maps::{decode, encode, mip_chain, RawFormat};
        let Some((device, queue)) = try_device() else {
            eprintln!("skip: no GPU adapter in this environment");
            return;
        };
        let mut gen = CloudMapGen::new(&device, &queue);
        // Not the defaults: the offsets and contrast move every texel.
        gen.settings.coverage.contrast = 3.0;
        gen.settings.coverage.layer2_offset = [0.3, -0.2];
        gen.settings.displacement.strength = 0.7;
        build_codes(&device, &queue, &mut gen);
        let (c, d) = gen.read_codes(&device, &queue).unwrap();
        for (bytes, format, texture, channels) in [
            (c, RawFormat::Rg16Unorm, &gen.coverage, 2),
            (d, RawFormat::Rgba8Unorm, &gen.displacement, 4),
        ] {
            let levels = mip_chain(
                decode(&bytes, format, MAP_SIZE, MAP_SIZE).unwrap(),
                MAP_SIZE,
                MAP_SIZE,
                channels,
            );
            assert_eq!(levels.len(), COVERAGE_LEVELS);
            for (level, (_, _, texels)) in levels.iter().enumerate() {
                let want = encode(format, texels);
                let got = read_level(&device, &queue, texture, level as u32);
                let differ = want.iter().zip(&got).filter(|(a, b)| a != b).count();
                assert_eq!(differ, 0, "{format:?} level {level}: {differ} bytes differ");
            }
        }
    }

    #[test]
    fn a_new_seed_draws_new_maps_and_the_old_one_comes_back() {
        let Some((device, queue)) = try_device() else {
            eprintln!("skip: no GPU adapter in this environment");
            return;
        };
        let mut gen = CloudMapGen::new(&device, &queue);
        let first = build_codes(&device, &queue, &mut gen);
        gen.settings.coverage.seed = 2;
        let second = build_codes(&device, &queue, &mut gen);
        assert_ne!(first.0, second.0);
        assert_ne!(first.1, second.1);
        gen.settings.coverage.seed = 1;
        assert_eq!(build_codes(&device, &queue, &mut gen), first);
    }
}
