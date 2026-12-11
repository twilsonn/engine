// The clouds' 3D noise (cloud_noise_gen.rs): cloud_noise.rs's `oracle` on
// the GPU, step for step, so a texture matches the CPU bake it replaced
// within a code. Constants (VOLUME_SIZE, LEVEL_*) are prepended by
// cloud_noise_gen_wgsl().

struct Volume {
    // KIND_* per channel (see cloud_noise.rs).
    kind: vec4<u32>,
    cells: vec4<u32>,
    seed: vec4<u32>,
    // Worley octave weights xyz, Perlin gain w.
    weights: vec4<f32>,
    // x: shape blend.
    f: vec4<f32>,
}

struct Params {
    v: array<Volume, 3>,
}

struct Job {
    // volume (0 shape, 1 detail, 2 warp), level written, first z-slice
    // (level 0 is made a slab of slices at a time).
    a: vec4<u32>,
}

@group(0) @binding(0) var<uniform> P: Params;
// Each volume's mip levels as texture bytes (RGBA8 in a u32), rows padded
// to LEVEL_PITCH words for the buffer-to-texture copy.
@group(0) @binding(1) var<storage, read_write> out: array<u32>;
@group(1) @binding(0) var<uniform> J: Job;

const KIND_WORLEY: u32 = 1u;
const KIND_PERLIN: u32 = 2u;
const KIND_PERLIN_WORLEY: u32 = 3u;

const GRADIENTS = array<vec3<f32>, 12>(
    vec3<f32>(1.0, 1.0, 0.0), vec3<f32>(-1.0, 1.0, 0.0), vec3<f32>(1.0, -1.0, 0.0), vec3<f32>(-1.0, -1.0, 0.0),
    vec3<f32>(1.0, 0.0, 1.0), vec3<f32>(-1.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, -1.0), vec3<f32>(-1.0, 0.0, -1.0),
    vec3<f32>(0.0, 1.0, 1.0), vec3<f32>(0.0, -1.0, 1.0), vec3<f32>(0.0, 1.0, -1.0), vec3<f32>(0.0, -1.0, -1.0),
);

// cloud_noise.rs hash3: u32 arithmetic wraps in WGSL as in Rust.
fn hash3(x: i32, y: i32, z: i32, seed: u32) -> u32 {
    var h = (bitcast<u32>(x) * 0x8da6b343u) ^ (bitcast<u32>(y) * 0xd8163841u)
        ^ (bitcast<u32>(z) * 0xcb1ab31fu) ^ (seed * 0x165667b1u);
    h = h * 747796405u + 2891336453u;
    let word = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    return (word >> 22u) ^ word;
}

fn unit(h: u32) -> f32 {
    return f32(h & 0x00ffffffu) * (1.0 / 16777216.0);
}

// a mod p for a lattice coordinate one cell either side of the tile
// (-1..p), the only ones the noise reads: no division, and not `%` on a
// negative i32, which one driver (NVIDIA, Vulkan) computed unsigned.
fn wrap(a: i32, p: i32) -> i32 {
    return select(select(a, a - p, a >= p), a + p, a < 0);
}

fn fade(t: vec3<f32>) -> vec3<f32> {
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

// a + (b - a) t, as the oracle's lerp (mix rounds differently).
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    return a + (b - a) * t;
}

fn grad(i: vec3<i32>, d: vec3<i32>, f: vec3<f32>, period: i32, seed: u32) -> f32 {
    let h = hash3(wrap(i.x + d.x, period), wrap(i.y + d.y, period), wrap(i.z + d.z, period), seed);
    let g = GRADIENTS[h % 12u];
    let o = f - vec3<f32>(d);
    return g.x * o.x + g.y * o.y + g.z * o.z;
}

fn perlin(p: vec3<f32>, period: i32, seed: u32) -> f32 {
    let fl = floor(p);
    let i = vec3<i32>(fl);
    let f = p - fl;
    let u = fade(f);
    let x00 = lerp(grad(i, vec3<i32>(0, 0, 0), f, period, seed), grad(i, vec3<i32>(1, 0, 0), f, period, seed), u.x);
    let x10 = lerp(grad(i, vec3<i32>(0, 1, 0), f, period, seed), grad(i, vec3<i32>(1, 1, 0), f, period, seed), u.x);
    let x01 = lerp(grad(i, vec3<i32>(0, 0, 1), f, period, seed), grad(i, vec3<i32>(1, 0, 1), f, period, seed), u.x);
    let x11 = lerp(grad(i, vec3<i32>(0, 1, 1), f, period, seed), grad(i, vec3<i32>(1, 1, 1), f, period, seed), u.x);
    return lerp(lerp(x00, x10, u.y), lerp(x01, x11, u.y), u.z);
}

fn worley(p: vec3<f32>, cells: i32, seed: u32) -> f32 {
    let i = vec3<i32>(floor(p));
    var best = 3.4e38;
    for (var dz = -1; dz <= 1; dz++) {
        let wz = wrap(i.z + dz, cells);
        for (var dy = -1; dy <= 1; dy++) {
            let wy = wrap(i.y + dy, cells);
            for (var dx = -1; dx <= 1; dx++) {
                let c = i + vec3<i32>(dx, dy, dz);
                let h = hash3(wrap(c.x, cells), wy, wz, seed);
                let q = vec3<f32>(c) + vec3<f32>(
                    unit(h),
                    unit(hash3(bitcast<i32>(h), 1, 0, seed)),
                    unit(hash3(bitcast<i32>(h), 2, 0, seed)),
                );
                let e = q - p;
                best = min(best, e.x * e.x + e.y * e.y + e.z * e.z);
            }
        }
    }
    return clamp(1.0 - sqrt(best), 0.0, 1.0);
}

fn worley_fbm(t: vec3<f32>, cells: u32, seed: u32, weights: vec4<f32>) -> f32 {
    var v = 0.0;
    for (var k = 0u; k < 3u; k++) {
        let octave = 1u << k;
        let n = cells * octave;
        v += weights[k] * worley(t * f32(n), i32(n), seed + octave);
    }
    return v;
}

fn perlin_fbm(t: vec3<f32>, period: u32, seed: u32, gain: f32) -> f32 {
    var v = 0.0;
    var amp = 0.5;
    var total = 0.0;
    for (var octave = 0u; octave < 4u; octave++) {
        let n = period << octave;
        v += amp * perlin(t * f32(n), i32(n), seed + octave);
        total += amp;
        amp *= gain;
    }
    return clamp(v / total * 1.3 + 0.5, 0.0, 1.0);
}

fn channel(vol: Volume, c: u32, t: vec3<f32>) -> f32 {
    switch vol.kind[c] {
        case 1u: { return worley_fbm(t, vol.cells[c], vol.seed[c], vol.weights); }
        case 2u: { return perlin_fbm(t, vol.cells[c], vol.seed[c], vol.weights.w); }
        default: { return 1.0; }
    }
}

fn unorm8(v: f32) -> u32 {
    return u32(clamp(v, 0.0, 1.0) * 255.0 + 0.5);
}

// Level 0 of volume J.a.x from slice J.a.z on, one texel a thread.
@compute @workgroup_size(256)
fn noise_texel(@builtin(global_invocation_id) id: vec3<u32>) {
    let volume = J.a.x;
    let n = VOLUME_SIZE[volume];
    let i = id.x + J.a.z * n * n;
    if (i >= n * n * n) {
        return;
    }
    let x = i % n;
    let y = (i / n) % n;
    let z = i / (n * n);
    let nf = f32(n);
    let t = vec3<f32>((f32(x) + 0.5) / nf, (f32(y) + 0.5) / nf, (f32(z) + 0.5) / nf);
    let vol = P.v[volume];
    var v = vec4<f32>(0.0);
    v.y = channel(vol, 1u, t);
    v.z = channel(vol, 2u, t);
    v.w = channel(vol, 3u, t);
    if (vol.kind.x == KIND_PERLIN_WORLEY) {
        let p = perlin_fbm(t, vol.cells.x, vol.seed.x, vol.weights.w);
        let lo = (v.y - 1.0) * vol.f.x;
        v.x = clamp((p - lo) / max(1.0 - lo, 1e-4), 0.0, 1.0);
    } else {
        v.x = channel(vol, 0u, t);
    }
    let at = LEVEL_AT[volume * MAX_LEVELS] + (z * n + y) * LEVEL_PITCH[volume * MAX_LEVELS] + x;
    out[at] = unorm8(v.x) | (unorm8(v.y) << 8u) | (unorm8(v.z) << 16u) | (unorm8(v.w) << 24u);
}

// Level J.a.y of volume J.a.x from the level above: each byte the rounded
// mean of its 2x2x2 block (cloud_noise.rs oracle::downsample_3d).
@compute @workgroup_size(256)
fn noise_mip(@builtin(global_invocation_id) id: vec3<u32>) {
    let volume = J.a.x;
    let level = J.a.y;
    let k = volume * MAX_LEVELS + level;
    let s = VOLUME_SIZE[volume] >> level;
    let i = id.x;
    if (i >= s * s * s) {
        return;
    }
    let x = i % s;
    let y = (i / s) % s;
    let z = i / (s * s);
    let src_side = s * 2u;
    let src = LEVEL_AT[k - 1u];
    let src_pitch = LEVEL_PITCH[k - 1u];
    var sum = vec4<u32>(0u);
    for (var b = 0u; b < 8u; b++) {
        let sx = min(2u * x + (b & 1u), src_side - 1u);
        let sy = min(2u * y + ((b >> 1u) & 1u), src_side - 1u);
        let sz = min(2u * z + (b >> 2u), src_side - 1u);
        let w = out[src + (sz * src_side + sy) * src_pitch + sx];
        sum += vec4<u32>(w & 255u, (w >> 8u) & 255u, (w >> 16u) & 255u, w >> 24u);
    }
    let m = (sum + 4u) / 8u;
    out[LEVEL_AT[k] + (z * s + y) * LEVEL_PITCH[k] + x] = m.x | (m.y << 8u) | (m.z << 16u) | (m.w << 24u);
}
