// One cloud deck — shared by the sky that draws the clouds and the ground that
// takes their shadow.
//
// WHY THIS IS ONE FILE. These used to be two unrelated noise fields that had
// never been reconciled, and the result did not survive looking at:
//
//   - The sky's puffs were fBm over a plane pinned to the CAMERA, so they slid
//     along with the player instead of hanging over the world.
//   - The ground's "cloud shadow" was a *different*, much finer field on a
//     different noise, drifting ~80x faster (20 m/s against the sky's 0.25).
//
// So the shadow racing across the grass had no cloud above it, and the cloud
// overhead cast nothing. Worse, only the materials that happened to carry a copy
// of the ground function darkened at all: in the shooter that was the grass, but
// not the terrain under it, nor the trees standing in it — a cloud shadow that
// crosses the field and ignores the forest in the middle of it.
//
// Now there is ONE field, in WORLD space, and the shadow you are standing in
// belongs to the cloud you can look up and see.
//
// THE MODEL. The deck is a horizontal plane at `p.y` metres. A view ray and a
// sun ray are both intersected with it; whatever they hit is the same cloud.
// That is the entire trick, and it is why the apparent size of a cloud in the
// sky and the size of its shadow on the ground are no longer independently
// tunable — they are the same number seen from two directions, which is the
// point.

// Value of the lattice point `p` (integer-valued), 0..1. An integer hash: the
// usual fract(sin(dot(p, k)) * 43758.5) sits on a sine of an argument in the
// thousands, where f32 rounding decides the result, so the same corner could
// hash differently from the two cells that share it (the compiler is free to
// fold `i + (1, 0)` into the dot product). That left a seam along lattice
// lines: faint in the flat deck, a wall once the volumetric layer extrudes
// the field through its height.
fn cloud_hash(p: vec2<f32>) -> f32 {
    let q = bitcast<vec2<u32>>(vec2<i32>(p));
    var h = q.x * 1597334673u ^ q.y * 3812015801u;
    h = h * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    h = (h >> 22u) ^ h;
    return f32(h >> 8u) / 16777216.0;
}

fn cloud_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let uu = f * f * (3.0 - 2.0 * f);
    let a = cloud_hash(i);
    let b = cloud_hash(i + vec2<f32>(1.0, 0.0));
    let c = cloud_hash(i + vec2<f32>(0.0, 1.0));
    let d = cloud_hash(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, uu.x), mix(c, d, uu.x), uu.y);
}

fn cloud_fbm(p0: vec2<f32>) -> f32 {
    var s = 0.0;
    var amp = 0.5;
    var q = p0;
    for (var i = 0; i < 5; i = i + 1) {
        s = s + amp * cloud_noise(q);
        q = q * 2.03;
        amp = amp * 0.5;
    }
    return s;
}

// Cloud params, passed by each caller from whichever uniform block it happens to
// have (the sky pass and the material ABI do not share one, so this file takes
// them explicitly rather than reaching for a global):
//
//   x = shadow strength   0 = the world ignores the clouds entirely (default)
//   y = deck height       world metres
//   z = feature scale     noise units per metre — 1/z is the cloud size
//   w = drift speed       metres/second
//
// The drift DIRECTION is the wind vector — the same one that bends the grass —
// so the clouds travel the way the foliage under them is leaning. A game that
// never set a wind still gets a slow default heading rather than a frozen sky.
fn cloud_drift(wind_xy: vec2<f32>, t: f32, speed: f32) -> vec2<f32> {
    var d = wind_xy;
    if (dot(d, d) < 1e-6) { d = vec2<f32>(1.0, 0.25); }
    return normalize(d) * speed * t;
}

// Coverage of the deck at a point ON the deck. 0 = clear sky, 1 = solid cloud.
//
// `cover` is the weather's cloud cover (set_weather): the share of the sky the
// deck fills, 0 = a clear day, 1 = a closed overcast. A negative cover means no
// weather was set and keeps the fair-weather deck this file always drew.
fn cloud_density_weather(deck_xz: vec2<f32>, wind_xy: vec2<f32>, t: f32, cp: vec4<f32>,
                         cover: f32) -> f32 {
    let p = cloud_warp((deck_xz - cloud_drift(wind_xy, t, cp.w)) * cp.z);
    return cloud_coverage_of(cloud_fbm(p), cover);
}

// Domain warp of the deck's noise coordinates (one unit is about a cloud).
// The fBm alone makes round blobs of much the same size; a broad warp (cells
// two clouds across, shifting by up to 0.4 of a cloud) bends and stretches
// them into irregular shapes (more stretched them into long sausages), and a
// finer one roughens their outlines. Every
// reader of the field goes through it, so the ground's shadows, the flat deck
// and the volume stay matched.
fn cloud_warp(p: vec2<f32>) -> vec2<f32> {
    let broad = vec2<f32>(cloud_noise(p * 0.45 + vec2<f32>(17.3, 5.1)),
                          cloud_noise(p * 0.45 + vec2<f32>(-9.7, 31.9))) - 0.5;
    let q = p + broad * 0.8;
    let fine = vec2<f32>(cloud_noise(q * 1.7 + vec2<f32>(3.7, -12.2)),
                         cloud_noise(q * 1.7 + vec2<f32>(-21.4, 8.6))) - 0.5;
    return q + fine * 0.5;
}

// For the volumetric layer: the field before its edge is smoothstepped
// (`cloud_coverage_raw`), from its three broadest octaves only. The coverage
// saturates at 1 across a cloud's interior, which gave every cloud a flat top;
// the raw value keeps rising inside a cloud, so its height can follow the
// noise's hills. The fine octaves (features down to ~1/16 of a cloud) became
// vertical streaks when extruded through the layer; the layer's 3D noise
// supplies that detail instead. The dropped octaves' mean (half their
// weight) is added back, so the clouds stay where the ground's shadows are.
fn cloud_density_weather_raw(deck_xz: vec2<f32>, wind_xy: vec2<f32>, t: f32, cp: vec4<f32>,
                             cover: f32) -> f32 {
    var q = cloud_warp((deck_xz - cloud_drift(wind_xy, t, cp.w)) * cp.z);
    var s = 0.0;
    var amp = 0.5;
    for (var i = 0; i < 3; i = i + 1) {
        s = s + amp * cloud_noise(q);
        q = q * 2.03;
        amp = amp * 0.5;
    }
    return cloud_coverage_raw(s + 0.5 * (0.0625 + 0.03125), cover);
}

// Coverage (0 clear .. 1 solid) from the deck's fBm value `f`.
fn cloud_coverage_of(f: f32, cover: f32) -> f32 {
    return smoothstep(0.0, 1.0, cloud_coverage_raw(f, cover));
}

// Where `f` sits across the cloud's edge: 0 at its outer rim, 1 where the
// coverage becomes solid, beyond 1 further inside. Unclamped.
fn cloud_coverage_raw(f: f32, cover: f32) -> f32 {
    if (cover < 0.0) {
        // The threshold is high on purpose: it buys mostly-open sky with the
        // occasional real cloud, instead of a permanent grey smear. A low
        // threshold here is what makes a procedural deck read as fog.
        return (f - 0.56) / 0.48;
    }
    // The noise sits around 0.48 with nearly all of it between 0.2 and 0.8.
    // Sliding the threshold through that band is what moves the sky from open
    // to closed; the edge narrows as it closes so an overcast is a ceiling and
    // not a haze.
    let c = clamp(cover, 0.0, 1.0);
    // At full cover the whole edge lies below zero, the least the noise can
    // be, so a closed deck has no hole anywhere.
    let lo = mix(0.86, -0.26, c);
    let width = mix(0.42, 0.20, c);
    return (f - lo) / width;
}

fn cloud_density(deck_xz: vec2<f32>, wind_xy: vec2<f32>, t: f32, cp: vec4<f32>) -> f32 {
    return cloud_density_weather(deck_xz, wind_xy, t, cp, -1.0);
}

// Where a ray from `origin` along `dir` pierces the deck.
fn cloud_deck_hit(origin: vec3<f32>, dir: vec3<f32>, deck_y: f32) -> vec2<f32> {
    let t = (deck_y - origin.y) / dir.y;
    return origin.xz + dir.xz * t;
}

// --- the two consumers -------------------------------------------------------

// SKY: coverage along a view ray. Returns (coverage, sun-alignment) — the caller
// colours the cloud from the second component so puffs facing the sun burn white
// and the ones facing away stay cool grey.
fn cloud_cover_view_weather(cam: vec3<f32>, dir: vec3<f32>, sun_dir: vec3<f32>,
                            wind_xy: vec2<f32>, t: f32, cp: vec4<f32>,
                            cover: f32) -> vec2<f32> {
    // How closed the sky is: 0 until the deck is mostly cloud, 1 at overcast.
    let closed = smoothstep(0.55, 0.95, cover);
    let sun_amt = clamp(dot(dir, sun_dir) * 0.5 + 0.5, 0.0, 1.0);
    // At and below the horizon there is no deck to hit. A closed sky still
    // closes it (seen from a height, the band under the horizon is cloud too).
    if (dir.y <= 0.02) { return vec2<f32>(closed, sun_amt); }
    var cov = cloud_density_weather(cloud_deck_hit(cam, dir, cp.y), wind_xy, t, cp, cover);
    // Toward the horizon a view ray runs so far through the deck that modelling
    // it as an infinitely thin plane stops being defensible — fade out instead
    // of drawing the smear the maths would give. Under a closed sky the far
    // deck is simply cloud, so the fade runs toward that and not toward blue.
    let horizon_fade = smoothstep(0.03, 0.24, dir.y);
    // Thin the deck right around the sun so the disk still burns through; a
    // closed sky hides it.
    let near_sun = smoothstep(0.90, 0.999, dot(dir, sun_dir));
    cov = cov * (1.0 - near_sun * 0.8 * (1.0 - closed)) * mix(0.9, 1.0, closed);
    cov = mix(closed, cov, horizon_fade);
    return vec2<f32>(cov, sun_amt);
}

fn cloud_cover_view(cam: vec3<f32>, dir: vec3<f32>, sun_dir: vec3<f32>,
                    wind_xy: vec2<f32>, t: f32, cp: vec4<f32>) -> vec2<f32> {
    return cloud_cover_view_weather(cam, dir, sun_dir, wind_xy, t, cp, -1.0);
}

// GROUND: how much sun a world point keeps. 1.0 = full sun, lower = under cloud.
// Multiply this into direct sunlight only — a cloud blocks the sun, it does not
// stop the sky from being blue, and folding it into ambient too is what makes
// cloud shadows read as flat grey paint rather than as shade.
fn cloud_shadow_at(world_pos: vec3<f32>, sun_dir: vec3<f32>,
                   wind_xy: vec2<f32>, t: f32, cp: vec4<f32>) -> f32 {
    return cloud_shadow_at_weather(world_pos, sun_dir, wind_xy, t, cp, -1.0);
}

// The same with the weather's cloud cover. A sky that is closing takes the
// sun away whether or not the game asked for cloud shadows: under an overcast
// the direct light is gone, and what is left is the sky.
fn cloud_shadow_at_weather(world_pos: vec3<f32>, sun_dir: vec3<f32>,
                           wind_xy: vec2<f32>, t: f32, cp: vec4<f32>,
                           cover: f32) -> f32 {
    let strength = max(cp.x, smoothstep(0.35, 0.9, cover) * 0.94);
    if (strength <= 0.0) { return 1.0; }
    // Sun on the horizon: the shadow ray runs nearly parallel to the deck and
    // the intersection shoots off to infinity, so the noise lookup lands a
    // kilometre away and swims. Fade the whole effect out as the sun sets.
    let up = sun_dir.y;
    if (up <= 0.02) { return 1.0; }
    let cov = cloud_density_weather(
        cloud_deck_hit(world_pos, sun_dir, cp.y), wind_xy, t, cp, cover);
    return 1.0 - cov * strength * smoothstep(0.02, 0.20, up);
}

// --- RDR2 cloud maps -----------------------------------------------------------
//
// The volumetric clouds take their shape from the cloud maps
// (renderer/cloud_maps.rs, `vc_density` in renderer/shaders/env.rs). Textures
// are passed in, so the shaders that bind them in other groups can share these.

// The weather's cloud cover at which the coverage map is used as it is:
// fair-weather cumulus. More cover adds to the coverage, less takes from it;
// an unset cover (< 0) leaves it alone.
const CLOUD_FAIR_COVER: f32 = 0.3;
// The LUT offsets over which a layer fades out before an offset of 1
// removes it.
const CLOUD_LAYER_FADE: f32 = 0.05;

// smoothstep, but a layer whose edges meet (turned off: both at 1 or more)
// is empty rather than undefined.
fn cloud_smoothstep2(lo: vec2<f32>, hi: vec2<f32>, x: vec2<f32>) -> vec2<f32> {
    let t = clamp((x - lo) / max(hi - lo, vec2<f32>(1e-4)), vec2<f32>(0.0), vec2<f32>(1.0));
    return t * t * (3.0 - 2.0 * t);
}

// The coverage map's two layers at `xz` with the weather's cover applied.
fn cloud_map_coverage(cov_tex: texture_2d<f32>, samp: sampler, xz: vec2<f32>, tiles_per_metre: f32,
                      lod: f32, cover: f32) -> vec2<f32> {
    var c = textureSampleLevel(cov_tex, samp, xz * tiles_per_metre, lod).rg;
    if (cover >= 0.0) { c = c + (cover - CLOUD_FAIR_COVER); }
    return c;
}

// Uv of the height LUT's `column` at `h` (0 at the base of the cloud band, 1
// at its top), on texel centres: a column never blends into the next, and the
// top and bottom rows are reached exactly.
fn cloud_lut_uv(h: f32, column: f32, size: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(
        (clamp(column, 0.0, size.x - 1.0) + 0.5) / size.x,
        (clamp(h, 0.0, 1.0) * (size.y - 1.0) + 0.5) / size.y);
}

// RDR2's coverage through the LUT (slides 14-16): each layer is
// smoothstep(start + offset, full + offset, coverage), `shape` being
// g_CloudShape (layer 1 start, full, layer 2 start, full) and `offset` the
// LUT's at this altitude; an offset of 1 removes the layer there. The layers
// combine with max.
fn cloud_map_density(shape: vec4<f32>, lut_rg: vec2<f32>, c: vec2<f32>) -> f32 {
    // An offset of 1 removes the layer whatever the coverage: the weather's
    // cover can lift the coverage past 1 + start, which would otherwise grow
    // the layer at every altitude. It fades out over the last
    // CLOUD_LAYER_FADE so the layer has no hard top or bottom.
    let present = clamp((1.0 - lut_rg) / CLOUD_LAYER_FADE, vec2<f32>(0.0), vec2<f32>(1.0));
    let layers = cloud_smoothstep2(shape.xz + lut_rg, shape.yw + lut_rg, c) * present;
    return max(layers.x, layers.y);
}

// GROUND, under the volumetric clouds: how much sun a world point keeps
// (1 = full sun), as `cloud_shadow_at_weather` but read from the cloud shadow
// map. That map (`cloud_shadow_fs` in renderer/shaders/env.rs) holds, for
// points on the base of the cloud band, the clouds' transmittance toward the
// sun, marched through the same density the sky draws. A world point is
// carried up its sun ray to the base and reads it there.
//
// `params`: x unused, y = band base (m), z = 1 / the map's extent (m).
// `origin`: xy = world xz of the map's centre, on the band base.
fn cloud_shadow_from_map(world_pos: vec3<f32>, sun_dir: vec3<f32>, cp: vec4<f32>, cover: f32,
                         params: vec4<f32>, origin: vec4<f32>,
                         shadow_map: texture_2d<f32>, samp: sampler) -> f32 {
    let strength = max(cp.x, smoothstep(0.35, 0.9, cover) * 0.94);
    if (strength <= 0.0) { return 1.0; }
    // Sun on the horizon: the ray runs nearly parallel to the band and its
    // crossing shoots off to infinity. Fade the effect out as the sun sets.
    let up = sun_dir.y;
    if (up <= 0.02) { return 1.0; }
    let uv = (cloud_deck_hit(world_pos, sun_dir, params.y) - origin.xy) * params.z + 0.5;
    // Past the map there is no shadow; fade to that over its outer tenth.
    let edge = max(abs(uv.x - 0.5), abs(uv.y - 0.5));
    if (edge >= 0.5) { return 1.0; }
    let reach = 1.0 - smoothstep(0.4, 0.5, edge);
    let transmittance = textureSampleLevel(shadow_map, samp, uv, 0.0).r;
    return 1.0 - (1.0 - transmittance) * reach * strength * smoothstep(0.02, 0.20, up);
}
