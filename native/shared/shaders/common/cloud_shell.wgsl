// The volumetric clouds' band as a shell round the planet (Schneider, "The
// Real-time Volumetric Cloudscapes of Horizon Zero Dawn", SIGGRAPH 2015,
// slides 71-73; Nubis 2017), with the sky's planet radius (GROUND_R, km).
// A flat slab ran to infinity at the horizon: its rays had to be cut to a
// fixed stretch (4 km), which drew the cut as an arc, and distant bases
// stacked into one bright line that a gaussian distance fade had to hide. On the
// shell a level ray climbs out of the band, so every ray's stretch of cloud
// is bounded, and the deck curves down past the horizon.
//
// The planet's centre stays under the camera, R below its ground point
// (y = 0): the game's ground is flat and the sky's LUTs place the camera at
// the same spot of the planet wherever it is, so the deck overhead is always
// at the deck height and only distant cloud drops (by d^2 / 2R: 8 m at
// 10 km, 280 m at 60 km). The shift as the camera moves is a millimetre per
// metre at 10 km out, far under what the history can see.
//
// Pure functions of their arguments (no bindings), so they are checked on
// the GPU directly (renderer/cloud_shell_tests.rs). Everything is relative
// to the camera, so f32 keeps its precision: R itself is never squared
// against a small difference.

const VC_PLANET_R: f32 = 6360000.0;   // metres: the sky's GROUND_R

// Height of world point `p` above the planet whose centre is R under the
// camera `cam`'s ground point: |p - centre| - R, written as y plus the
// curvature's rise so no large terms cancel.
fn vc_shell_height(p: vec3<f32>, cam: vec3<f32>) -> f32 {
    let d = p.xz - cam.xz;
    let s = dot(d, d);
    let a = p.y + VC_PLANET_R;
    return p.y + s / (sqrt(a * a + s) + a);
}

// Where a ray from height `h_cam` with vertical component `dy` (unit
// direction) is at height `hs`: the two distances, nearer first, or x > y if
// it never is. Stable form of the quadratic (Numerical Recipes 5.6), with
// the constant term as a product of the small height difference.
fn vc_sphere_hits(h_cam: f32, dy: f32, hs: f32) -> vec2<f32> {
    let a = VC_PLANET_R + h_cam;
    let b = a * dy;
    let c = (h_cam - hs) * (2.0 * VC_PLANET_R + h_cam + hs);
    let disc = b * b - c;
    if (disc < 0.0) { return vec2<f32>(1.0, -1.0); }
    let q = -(b + select(-1.0, 1.0, b >= 0.0) * sqrt(disc));
    if (abs(q) < 1e-6) { return vec2<f32>(0.0, 0.0); }
    let r0 = q;
    let r1 = c / q;
    return vec2<f32>(min(r0, r1), max(r0, r1));
}

// No shell along the ray (returned as its entry).
const VC_NO_SHELL: f32 = 1e30;

// The stretch of the ray from `cam` along `dir` inside the shell between
// heights `base` and `top`: x = where it enters (VC_NO_SHELL if it never
// does), y = where the march ends, at most `max_dist`. Empty when y <= x.
// The camera may be below, inside or above the band. A ray that dips under
// the base and climbs back out of it beyond the horizon keeps the gap
// inside its stretch (the density is 0 there); one that meets the ground
// ends at the base, or on the ground.
fn vc_shell_span(cam: vec3<f32>, dir: vec3<f32>, base: f32, top: f32, max_dist: f32) -> vec2<f32> {
    let inside_top = vc_sphere_hits(cam.y, dir.y, top);
    if (inside_top.x > inside_top.y || inside_top.y <= 0.0) { return vec2<f32>(VC_NO_SHELL, 0.0); }
    var t0 = max(inside_top.x, 0.0);
    var t1 = inside_top.y;
    let under = vc_sphere_hits(cam.y, dir.y, base);
    let ground = vc_sphere_hits(cam.y, dir.y, 0.0);
    let hits_ground = ground.x <= ground.y && ground.x > 0.0;
    if (under.x <= under.y) {
        if (under.x <= t0 && t0 < under.y) {
            // Under the base where it starts: the band begins where it climbs out.
            if (hits_ground && ground.x < under.y) { return vec2<f32>(VC_NO_SHELL, 0.0); }
            t0 = under.y;
        } else if (under.x > t0 && hits_ground) {
            t1 = min(t1, under.x);
        }
    }
    if (hits_ground) { t1 = min(t1, ground.x); }
    return vec2<f32>(t0, min(t1, max_dist));
}

// How far along a ray cloud is drawn (Option A of T5): past it the air's
// haze, which the sky-view LUT already holds, takes over, faded in over the
// last VC_DRAW_FADE metres so no edge shows. Drawn to the shell's horizon
// (tens of km), the thin far cloud there was sub-pixel with bright sunlit
// rims, which the 1-in-8 checkerboard rays could not hold still (horizon
// flicker 0.12 vs 0.04), and grazing rays across tens of km of band cost
// +10-20%. Measured (results/T5.md): a 15 km cap faded over its last 5 km
// keeps the horizon at 0.033; 18 km gave 0.043, 20 km 0.047, so longer
// reaches only return as the cloud history gets steadier far away. Along
// the ray, not by height, so a camera inside or above the band (a plane)
// fades distant cloud alike.
const VC_DRAW_DIST: f32 = 15000.0;
const VC_DRAW_FADE: f32 = 5000.0;

// 1 where a ray's cloud is drawn in full, falling smoothly to 0 at the draw
// distance: it scales the cloud's extinction at distance `t` along the ray.
fn vc_draw_fade(t: f32) -> f32 {
    return 1.0 - smoothstep(VC_DRAW_DIST - VC_DRAW_FADE, VC_DRAW_DIST, t);
}
