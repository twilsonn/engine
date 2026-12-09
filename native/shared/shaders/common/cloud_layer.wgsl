// The volumetric clouds' band: a flat slab, drawn to VC_DRAW_RADIUS of
// horizontal distance round the camera, past which the air's haze (the sky's
// LUTs: vc_aerial, env.rs) takes over.
//
// Flat, not a shell round the planet: the user prefers the deck without the
// horizon bend (T5). A flat slab runs to infinity at the horizon; its rays
// used to be cut to a fixed stretch (4 km), which drew the cut as an arc, and
// distant bases stacked into one bright line that a gaussian distance fade
// hid. Here every ray is bounded by the radius instead, horizontal distance
// from the camera, so a camera inside or above the band (a plane) is bounded
// and faded the same way, and level rays inside it end too.
//
// Pure functions of their arguments (no bindings), so they are checked on
// the GPU directly (renderer/cloud_layer_tests.rs).

const VC_DRAW_RADIUS: f32 = 18000.0;  // metres of horizontal distance
// Cloud fades into the haze over the last this many metres of the radius.
const VC_DRAW_FADE: f32 = 6000.0;
// No band along the ray (returned as its entry).
const VC_NO_ENTRY: f32 = 1e30;

// The stretch of the ray from `cam` along `dir` (unit) inside the band
// between heights `base` and `top` and within `radius` of horizontal
// distance: x = where it enters the band (VC_NO_ENTRY if it never does, even
// past the radius), y = where the march ends. Empty when y <= x.
fn vc_layer_span(cam: vec3<f32>, dir: vec3<f32>, base: f32, top: f32, radius: f32) -> vec2<f32> {
    var t0 = 0.0;
    var t1 = VC_NO_ENTRY;
    if (abs(dir.y) < 1e-6) {
        if (cam.y <= base || cam.y >= top) { return vec2<f32>(VC_NO_ENTRY, 0.0); }
    } else {
        let ta = (base - cam.y) / dir.y;
        let tb = (top - cam.y) / dir.y;
        t1 = max(ta, tb);
        if (t1 <= 0.0) { return vec2<f32>(VC_NO_ENTRY, 0.0); }
        t0 = max(min(ta, tb), 0.0);
    }
    let flat = length(dir.xz);
    if (flat > 1e-6) { t1 = min(t1, radius / flat); }
    return vec2<f32>(t0, t1);
}

// 1 where cloud `r` metres from the camera (horizontally) is drawn in full,
// falling smoothly to 0 at the draw radius: it scales the cloud's extinction.
fn vc_draw_fade(r: f32) -> f32 {
    return 1.0 - smoothstep(VC_DRAW_RADIUS - VC_DRAW_FADE, VC_DRAW_RADIUS, r);
}
