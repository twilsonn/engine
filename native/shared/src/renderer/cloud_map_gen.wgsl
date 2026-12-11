// Live cloud maps (cloud_map_gen.rs): Bloom Car POC's scripts/cloud-noise.py
// `coverage` and `displacement` on the GPU. Each step follows the script's
// NumPy expression in the same order; comments name it. Constants (SIZE, N,
// LEVEL_*, HIST_*, SCRATCH_*) are prepended by cloud_map_gen_wgsl().

struct Params {
    // [first octave | count << 16] of edge worley, layer 1 perlin, patch perlin, layer 2 worley.
    fields: vec4<u32>,
    // The same for the three displacement channels.
    disp: vec4<u32>,
    // low rank, high rank, gradients' first word, points' first word.
    ranks: vec4<u32>,
    // layer 2 offset x, y, patch low, patch span.
    f0: vec4<f32>,
    // displacement strength, low rank weight, high rank weight.
    f1: vec4<f32>,
}

struct Job {
    // map (0 coverage, 1 displacement), level (mip: the level written).
    a: vec4<u32>,
}

@group(0) @binding(0) var<uniform> P: Params;
// Codes 0..65535 / 65535, then 0..255 / 255, as the CPU decodes them.
@group(0) @binding(1) var<storage, read> decoded: array<f32>;
// Octaves [cells, first entry, 0, 0], gradient bytes, point floats.
@group(0) @binding(2) var<storage, read> lattices: array<u32>;
// Raw coverage (2N), raw displacement (3N), coverage pyramid (2 ch), displacement pyramid (4 ch).
@group(0) @binding(3) var<storage, read_write> work: array<f32>;
// Histograms, selections, block sums, stats.
@group(0) @binding(4) var<storage, read_write> scratch: array<atomic<u32>>;
// Coverage codes (N), displacement codes (N), then each map's mip levels as texture bytes.
@group(0) @binding(5) var<storage, read_write> out: array<u32>;
@group(1) @binding(0) var<uniform> J: Job;

const RAW_DISP: u32 = 2u * N;
const PYRAMID_COV: u32 = 5u * N;
const PYRAMID_DISP: u32 = 5u * N + 2u * PYRAMID_TEXELS;
const UPLOAD: u32 = 2u * N;
const HIST_LO: u32 = 2u * HIST_HI_BINS;

// The 12 cube-edge gradients, in the script's order.
const GRADIENTS = array<vec3<f32>, 12>(
    vec3<f32>(1.0, 1.0, 0.0), vec3<f32>(-1.0, 1.0, 0.0), vec3<f32>(1.0, -1.0, 0.0), vec3<f32>(-1.0, -1.0, 0.0),
    vec3<f32>(1.0, 0.0, 1.0), vec3<f32>(-1.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, -1.0), vec3<f32>(-1.0, 0.0, -1.0),
    vec3<f32>(0.0, 1.0, 1.0), vec3<f32>(0.0, -1.0, 1.0), vec3<f32>(0.0, 1.0, -1.0), vec3<f32>(0.0, -1.0, -1.0),
);

// a mod p, in 0..p. Not `%` on a negative i32: on at least one driver
// (NVIDIA, Vulkan) it came out as the unsigned remainder.
fn wrap(a: i32, p: i32) -> i32 {
    var r = a - i32(floor(f32(a) / f32(p))) * p;
    if (r < 0) {
        r += p;
    }
    if (r >= p) {
        r -= p;
    }
    return r;
}

fn gradient(g: u32) -> vec3<f32> {
    let w = lattices[P.ranks.z + g / 4u];
    return GRADIENTS[(w >> ((g % 4u) * 8u)) & 0xffu];
}

fn fade(t: f32) -> f32 {
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

fn corner(i: vec3<i32>, f: vec3<f32>, d: vec3<i32>, n: i32, first: u32) -> f32 {
    let idx = (wrap(i.x + d.x, n) * n + wrap(i.y + d.y, n)) * n + wrap(i.z + d.z, n);
    let g = gradient(first + u32(idx));
    let r = f - vec3<f32>(d);
    return g.x * r.x + g.y * r.y + g.z * r.z;
}

// perlin(x, y, z, period, rng) for octave `o`.
fn perlin(p: vec3<f32>, o: u32) -> f32 {
    let n = i32(lattices[o * 4u]);
    let first = lattices[o * 4u + 1u];
    let pp = p * f32(n);
    let fl = floor(pp);
    let f = pp - fl;
    let i = vec3<i32>(fl);
    let c000 = corner(i, f, vec3<i32>(0, 0, 0), n, first);
    let c100 = corner(i, f, vec3<i32>(1, 0, 0), n, first);
    let c010 = corner(i, f, vec3<i32>(0, 1, 0), n, first);
    let c110 = corner(i, f, vec3<i32>(1, 1, 0), n, first);
    let c001 = corner(i, f, vec3<i32>(0, 0, 1), n, first);
    let c101 = corner(i, f, vec3<i32>(1, 0, 1), n, first);
    let c011 = corner(i, f, vec3<i32>(0, 1, 1), n, first);
    let c111 = corner(i, f, vec3<i32>(1, 1, 1), n, first);
    let u = fade(f.x);
    let v = fade(f.y);
    let w = fade(f.z);
    let x00 = c000 + (c100 - c000) * u;
    let x10 = c010 + (c110 - c010) * u;
    let x01 = c001 + (c101 - c001) * u;
    let x11 = c011 + (c111 - c011) * u;
    let y0 = x00 + (x10 - x00) * v;
    let y1 = x01 + (x11 - x01) * v;
    return y0 + (y1 - y0) * w;
}

// perlin_fbm over the octaves `field` (first | count << 16).
fn perlin_fbm(p: vec3<f32>, field: u32) -> f32 {
    let first = field & 0xffffu;
    let count = field >> 16u;
    var v = 0.0;
    var amp = 0.5;
    var total = 0.0;
    for (var o = 0u; o < count; o++) {
        v += amp * perlin(p, first + o);
        total += amp;
        amp *= 0.5;
    }
    return clamp(v / total * 1.3 + 0.5, 0.0, 1.0);
}

fn point(i: u32) -> vec3<f32> {
    let at = P.ranks.w + i * 3u;
    return vec3<f32>(bitcast<f32>(lattices[at]), bitcast<f32>(lattices[at + 1u]), bitcast<f32>(lattices[at + 2u]));
}

// worley(x, y, z, cells, rng) for octave `o`.
fn worley(p: vec3<f32>, o: u32) -> f32 {
    let n = i32(lattices[o * 4u]);
    let first = lattices[o * 4u + 1u];
    let pp = p * f32(n);
    let i = vec3<i32>(floor(pp));
    var best = 3.0e38;
    for (var dz = -1; dz <= 1; dz++) {
        for (var dy = -1; dy <= 1; dy++) {
            for (var dx = -1; dx <= 1; dx++) {
                let c = i + vec3<i32>(dx, dy, dz);
                let idx = (wrap(c.x, n) * n + wrap(c.y, n)) * n + wrap(c.z, n);
                let r = vec3<f32>(c) + point(first + u32(idx)) - pp;
                let x2 = r.x * r.x;
                let y2 = r.y * r.y;
                let z2 = r.z * r.z;
                best = min(best, x2 + y2 + z2);
            }
        }
    }
    return clamp(1.0 - sqrt(best), 0.0, 1.0);
}

fn worley_fbm(p: vec3<f32>, field: u32) -> f32 {
    let first = field & 0xffffu;
    var v = 0.0;
    v += 0.625 * worley(p, first);
    v += 0.25 * worley(p, first + 1u);
    v += 0.125 * worley(p, first + 2u);
    return v;
}

fn remap(v: f32, lo: f32, hi: f32) -> f32 {
    return clamp((v - lo) / max(hi - lo, 1e-4), 0.0, 1.0);
}

// grid2: the texel's centre in tile space on the plane z = 0.37.
fn grid(i: u32) -> vec3<f32> {
    let x = (f32(i % SIZE) + 0.5) / f32(SIZE);
    let y = (f32(i / SIZE) + 0.5) / f32(SIZE);
    return vec3<f32>(x, y, 0.37);
}

@compute @workgroup_size(256)
fn cov_raw(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= N) {
        return;
    }
    let p = grid(i);
    let cells = worley_fbm(p, P.fields.x);
    let layer1 = remap(perlin_fbm(p, P.fields.y), cells - 1.0, 1.0);
    let p2 = vec3<f32>(p.x + P.f0.x, p.y + P.f0.y, p.z);
    let mask = perlin_fbm(p2, P.fields.z);
    let t = clamp((mask - P.f0.z) / P.f0.w, 0.0, 1.0);
    let layer2 = worley_fbm(p2, P.fields.w) * (t * t * (3.0 - 2.0 * t));
    work[i] = layer1;
    work[N + i] = layer2;
}

// ---- stretch: NumPy's percentile picks two ranks per end; a radix select
// finds each rank's value exactly, high 16 bits of the float first. The
// values are 0..1, so their bits sort as they do.

fn value_bits(e: u32) -> u32 {
    return bitcast<u32>(abs(work[e]));
}

@compute @workgroup_size(256)
fn hist_hi(@builtin(global_invocation_id) id: vec3<u32>) {
    let e = id.x;
    if (e >= 2u * N) {
        return;
    }
    let layer = e / N;
    atomicAdd(&scratch[layer * HIST_HI_BINS + (value_bits(e) >> 16u)], 1u);
}

// The rank selection `r` looks for: layer r / 4; low rank, its next, high
// rank, its next.
fn rank_of(r: u32) -> u32 {
    let w = r % 4u;
    let base = select(P.ranks.x, P.ranks.y, w >= 2u);
    return min(base + (w % 2u), N - 1u);
}

var<workgroup> partial: array<u32, 256>;

// Find the bin of `bins` bins at `hist` where rank `rank` falls: its index
// and the rank left inside it. One workgroup.
fn select_bin(t: u32, hist: u32, bins: u32, rank: u32) -> vec2<u32> {
    let per = bins / 256u;
    var s = 0u;
    for (var b = 0u; b < per; b++) {
        s += atomicLoad(&scratch[hist + t * per + b]);
    }
    partial[t] = s;
    workgroupBarrier();
    var found = vec2<u32>(0u, 0u);
    if (t == 0u) {
        var before = 0u;
        var chunk = 0u;
        for (; chunk < 255u; chunk++) {
            if (before + partial[chunk] > rank) {
                break;
            }
            before += partial[chunk];
        }
        var b = chunk * per;
        let end = b + per;
        for (; b + 1u < end; b++) {
            let h = atomicLoad(&scratch[hist + b]);
            if (before + h > rank) {
                break;
            }
            before += h;
        }
        found = vec2<u32>(b, rank - before);
    }
    return found;
}

@compute @workgroup_size(256)
fn select_hi(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let r = wid.x;
    let found = select_bin(lid.x, (r / 4u) * HIST_HI_BINS, HIST_HI_BINS, rank_of(r));
    if (lid.x == 0u) {
        atomicStore(&scratch[SCRATCH_SELECT + r * 2u], found.x);
        atomicStore(&scratch[SCRATCH_SELECT + r * 2u + 1u], found.y);
    }
}

@compute @workgroup_size(256)
fn hist_lo(@builtin(global_invocation_id) id: vec3<u32>) {
    let e = id.x;
    if (e >= 2u * N) {
        return;
    }
    let layer = e / N;
    let bits = value_bits(e);
    for (var w = 0u; w < 4u; w++) {
        let r = layer * 4u + w;
        if ((bits >> 16u) == atomicLoad(&scratch[SCRATCH_SELECT + r * 2u])) {
            atomicAdd(&scratch[HIST_LO + r * HIST_LO_BINS + (bits & 0xffffu)], 1u);
        }
    }
}

@compute @workgroup_size(256)
fn select_lo(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let r = wid.x;
    let residual = atomicLoad(&scratch[SCRATCH_SELECT + r * 2u + 1u]);
    let found = select_bin(lid.x, HIST_LO + r * HIST_LO_BINS, HIST_LO_BINS, residual);
    if (lid.x == 0u) {
        let hi = atomicLoad(&scratch[SCRATCH_SELECT + r * 2u]);
        atomicStore(&scratch[SCRATCH_SELECT + 16u + r], (hi << 16u) | found.x);
    }
}

fn selected(r: u32) -> f32 {
    return bitcast<f32>(atomicLoad(&scratch[SCRATCH_SELECT + 16u + r]));
}

// NumPy's _lerp between the two ranks around a percentile.
fn percentile(r: u32, t: f32) -> f32 {
    let a = selected(r);
    let b = selected(r + 1u);
    let d = b - a;
    return select(a + d * t, b - d * (1.0 - t), t >= 0.5);
}

// Round to the nearest f16, ties to even: what half::f16::from_f32 gives
// the CPU upload. For 0..1 (no overflow handling).
fn f16_bits(v: f32) -> u32 {
    let b = bitcast<u32>(v);
    let e = i32((b >> 23u) & 0xffu) - 112;
    let m = b & 0x7fffffu;
    if (e > 0) {
        var h = (u32(e) << 10u) | (m >> 13u);
        let rest = m & 0x1fffu;
        if (rest > 0x1000u || (rest == 0x1000u && (h & 1u) == 1u)) {
            h += 1u;
        }
        return h;
    }
    if (e < -10) {
        return 0u;
    }
    let mm = m | 0x800000u;
    let shift = u32(14 - e);
    var h = mm >> shift;
    let rest = mm & ((1u << shift) - 1u);
    let halfway = 1u << (shift - 1u);
    if (rest > halfway || (rest == halfway && (h & 1u) == 1u)) {
        h += 1u;
    }
    return h;
}

@compute @workgroup_size(256)
fn cov_final(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= N) {
        return;
    }
    var codes = 0u;
    var upload = 0u;
    for (var layer = 0u; layer < 2u; layer++) {
        let lo = percentile(layer * 4u, P.f1.y);
        let hi = percentile(layer * 4u + 2u, P.f1.z);
        let s = remap(work[layer * N + i], lo, hi);
        // quantize: clip * 65535 + 0.5, truncated.
        let q = u32(s * 65535.0 + 0.5);
        let v = decoded[q];
        work[PYRAMID_COV + i * 2u + layer] = v;
        codes |= q << (16u * layer);
        upload |= f16_bits(v) << (16u * layer);
    }
    out[i] = codes;
    out[UPLOAD + i] = upload;
}

// ---- displacement

@compute @workgroup_size(256)
fn disp_raw(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= N) {
        return;
    }
    let p = grid(i);
    work[RAW_DISP + i] = perlin_fbm(p, P.disp.x);
    work[RAW_DISP + N + i] = perlin_fbm(p, P.disp.y);
    work[RAW_DISP + 2u * N + i] = perlin_fbm(p, P.disp.z);
}

// v.mean(): NumPy's pairwise float32 sum. N splits in halves down to blocks
// of 128, each summed with eight accumulators.
@compute @workgroup_size(256)
fn disp_blocks(@builtin(global_invocation_id) id: vec3<u32>) {
    let k = id.x;
    if (k >= 3u * DISP_BLOCKS) {
        return;
    }
    let base = RAW_DISP + (k / DISP_BLOCKS) * N + (k % DISP_BLOCKS) * 128u;
    var r: array<f32, 8>;
    for (var j = 0u; j < 8u; j++) {
        r[j] = work[base + j];
    }
    for (var i = 8u; i < 128u; i += 8u) {
        for (var j = 0u; j < 8u; j++) {
            r[j] += work[base + i + j];
        }
    }
    let s = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    atomicStore(&scratch[SCRATCH_BLOCKS + k], bitcast<u32>(s));
}

var<workgroup> sums_a: array<f32, 2048>;
var<workgroup> sums_b: array<f32, 2048>;

// The halves' tree over the block sums, one workgroup per channel; then
// the mean (N is a power of two, so the division is exact).
@compute @workgroup_size(256)
fn disp_sum(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let c = wid.x;
    let t = lid.x;
    for (var j = 0u; j < 8u; j++) {
        sums_a[t * 8u + j] = bitcast<f32>(atomicLoad(&scratch[SCRATCH_BLOCKS + c * DISP_BLOCKS + t * 8u + j]));
    }
    workgroupBarrier();
    var count = DISP_BLOCKS / 2u;
    var from_a = true;
    loop {
        for (var i = t; i < count; i += 256u) {
            if (from_a) {
                sums_b[i] = sums_a[2u * i] + sums_a[2u * i + 1u];
            } else {
                sums_a[i] = sums_b[2u * i] + sums_b[2u * i + 1u];
            }
        }
        workgroupBarrier();
        from_a = !from_a;
        if (count == 1u) {
            break;
        }
        count /= 2u;
    }
    if (t == 0u) {
        let total = select(sums_a[0], sums_b[0], !from_a);
        atomicStore(&scratch[SCRATCH_STATS + c], bitcast<u32>(total * (1.0 / f32(N))));
    }
}

fn mean(c: u32) -> f32 {
    return bitcast<f32>(atomicLoad(&scratch[SCRATCH_STATS + c]));
}

// np.abs(v - m).max(): non-negative floats' bits order as they do.
@compute @workgroup_size(256)
fn disp_dev(@builtin(global_invocation_id) id: vec3<u32>) {
    let e = id.x;
    if (e >= 3u * N) {
        return;
    }
    let c = e / N;
    atomicMax(&scratch[SCRATCH_STATS + 3u + c], bitcast<u32>(abs(work[RAW_DISP + e] - mean(c))));
}

@compute @workgroup_size(256)
fn disp_final(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= N) {
        return;
    }
    var codes = 255u << 24u;
    for (var c = 0u; c < 3u; c++) {
        let m = mean(c);
        let dev = bitcast<f32>(atomicLoad(&scratch[SCRATCH_STATS + 3u + c]));
        let offset = (work[RAW_DISP + c * N + i] - m) / (2.0 * dev) * P.f1.x;
        let v = clamp(0.5 + offset, 0.0, 1.0);
        let q = u32(v * 255.0 + 0.5);
        work[PYRAMID_DISP + i * 4u + c] = decoded[65536u + q];
        codes |= q << (8u * c);
    }
    work[PYRAMID_DISP + i * 4u + 3u] = 1.0;
    out[N + i] = codes;
    out[UPLOAD + UPLOAD_WORDS + i] = codes;
}

// ---- mips: cloud_maps::mip_chain's exact 2x2 averages of the level above
// (in f32), encoded as cloud_maps::encode does.

// (v * 255).round(): ties away from zero, as Rust rounds.
fn unorm8(v: f32) -> u32 {
    let x = clamp(v, 0.0, 1.0) * 255.0;
    let fl = floor(x);
    return u32(select(round(x), fl + 1.0, x - fl == 0.5));
}

@compute @workgroup_size(256)
fn mip(@builtin(global_invocation_id) id: vec3<u32>) {
    let map = J.a.x;
    let level = J.a.y;
    let side = LEVEL_SIDE[level];
    let i = id.x;
    if (i >= side * side) {
        return;
    }
    let src_side = LEVEL_SIDE[level - 1u];
    let x = i % side;
    let y = i / side;
    let channels = select(2u, 4u, map == 1u);
    let pyramid = select(PYRAMID_COV, PYRAMID_DISP, map == 1u);
    let src = pyramid + LEVEL_PYRAMID[level - 1u] * channels;
    let dst = pyramid + (LEVEL_PYRAMID[level] + i) * channels;
    var encoded = 0u;
    for (var c = 0u; c < channels; c++) {
        var sum = 0.0;
        for (var k = 0u; k < 4u; k++) {
            let sx = min(x * 2u + (k % 2u), src_side - 1u);
            let sy = min(y * 2u + (k / 2u), src_side - 1u);
            sum += work[src + (sy * src_side + sx) * channels + c];
        }
        let v = sum * 0.25;
        work[dst + c] = v;
        if (map == 0u) {
            encoded |= f16_bits(v) << (16u * c);
        } else {
            encoded |= unorm8(v) << (8u * c);
        }
    }
    out[UPLOAD + map * UPLOAD_WORDS + LEVEL_UPLOAD[level] + y * LEVEL_PITCH[level] + x] = encoded;
}
