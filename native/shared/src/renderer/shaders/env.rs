//! Environment: GGX prefilter, sky pass, aerial perspective.
//! Split from renderer/shaders.rs.

pub(in crate::renderer) const PREFILTER_SHADER_WGSL: &str = "
struct PrefilterUniforms {
    /// x = roughness (∈ [0, 1]), y = sample count, zw = mip resolution
    /// in pixels (used for fragCoord → UV conversion).
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: PrefilterUniforms;
@group(0) @binding(1) var src_tex: texture_2d<f32>;
@group(0) @binding(2) var src_samp: sampler;

const PI: f32 = 3.14159265;

fn radical_inverse_vdc(in_bits: u32) -> f32 {
    var bits = in_bits;
    bits = (bits << 16u) | (bits >> 16u);
    bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
    bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
    bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
    bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
    return f32(bits) * 2.3283064e-10;
}

fn hammersley(i: u32, n: u32) -> vec2<f32> {
    return vec2<f32>(f32(i) / f32(n), radical_inverse_vdc(i));
}

fn importance_sample_ggx(xi: vec2<f32>, n: vec3<f32>, roughness: f32) -> vec3<f32> {
    let a = roughness * roughness;
    let phi = 2.0 * PI * xi.x;
    let cos_theta = sqrt((1.0 - xi.y) / (1.0 + (a*a - 1.0) * xi.y));
    let sin_theta = sqrt(max(1.0 - cos_theta * cos_theta, 0.0));
    let h_local = vec3<f32>(sin_theta * cos(phi), sin_theta * sin(phi), cos_theta);

    let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(n.z) < 0.999);
    let t = normalize(cross(up, n));
    let b = cross(n, t);
    return normalize(t * h_local.x + b * h_local.y + n * h_local.z);
}

fn distribution_ggx(n_dot_h: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let denominator = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denominator * denominator, 1e-7);
}

fn dir_to_uv(dir: vec3<f32>) -> vec2<f32> {
    let d = normalize(dir);
    let theta = acos(clamp(d.y, -1.0, 1.0));
    let phi = atan2(d.z, d.x);
    let raw_u = phi / (2.0 * PI);
    return vec2<f32>(raw_u - floor(raw_u), theta / PI);
}

fn uv_to_dir(uv: vec2<f32>) -> vec3<f32> {
    let phi = uv.x * 2.0 * PI;
    let theta = uv.y * PI;
    let sin_theta = sin(theta);
    return vec3<f32>(sin_theta * cos(phi), cos(theta), sin_theta * sin(phi));
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    let x = f32((vid & 1u) * 4u) - 1.0;
    let y = f32((vid >> 1u) * 4u) - 1.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) frag_pos: vec4<f32>) -> @location(0) vec4<f32> {
    let mip_w = u.params.z;
    let mip_h = u.params.w;
    let uv = vec2<f32>(frag_pos.x / mip_w, frag_pos.y / mip_h);
    let n = uv_to_dir(uv);
    let v = n; // Karis simplification

    let n_samples = u32(u.params.y);
    let roughness = u.params.x;
    var color = vec3<f32>(0.0);
    var weight = 0.0;

    for (var i = 0u; i < n_samples; i++) {
        let xi = hammersley(i, n_samples);
        let h = importance_sample_ggx(xi, n, roughness);
        let l = normalize(2.0 * dot(v, h) * h - v);
        let n_dot_l = max(dot(n, l), 0.0);
        if (n_dot_l > 0.0) {
            let n_dot_h = max(dot(n, h), 1e-5);
            let h_dot_v = max(dot(h, v), 1e-5);
            let pdf = max(distribution_ggx(n_dot_h, roughness) * n_dot_h / (4.0 * h_dot_v), 1e-6);
            let sample_solid_angle = 1.0 / (f32(n_samples) * pdf);

            // One equirectangular texel spans d_phi times the exact spherical
            // area between its two latitude edges. Selecting the source mip
            // whose footprint matches the importance sample integrates tiny
            // HDR emitters instead of randomly hitting them as isolated
            // fireflies. A one-level source view naturally clamps this to mip
            // zero for procedural-sky bakes.
            let sample_uv = dir_to_uv(l);
            let source_size = vec2<f32>(textureDimensions(src_tex, 0));
            let half_theta = 0.5 * PI / source_size.y;
            let theta = sample_uv.y * PI;
            let theta0 = max(theta - half_theta, 0.0);
            let theta1 = min(theta + half_theta, PI);
            let texel_solid_angle =
                (2.0 * PI / source_size.x) * max(cos(theta0) - cos(theta1), 1e-8);
            let source_lod =
                0.5 * log2(max(sample_solid_angle / texel_solid_angle, 1.0));
            color += textureSampleLevel(src_tex, src_samp, sample_uv, source_lod).rgb * n_dot_l;
            weight += n_dot_l;
        }
    }
    return vec4<f32>(color / max(weight, 1e-4), 1.0);
}

// Diffuse irradiance convolution (cosine-weighted). Used to populate
// the env mip chain's smallest mip — the scene shader samples that
// mip for IBL diffuse. Cosine-weighted importance sampling means the
// per-sample weight (cos θ / π) cancels the PDF, so we can just
// average the env samples directly. Much closer to a proper diffuse
// irradiance map than 'GGX with roughness = 1' would be.
@fragment
fn fs_diffuse(@builtin(position) frag_pos: vec4<f32>) -> @location(0) vec4<f32> {
    let mip_w = u.params.z;
    let mip_h = u.params.w;
    let uv = vec2<f32>(frag_pos.x / mip_w, frag_pos.y / mip_h);
    let n = uv_to_dir(uv);

    let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(n.z) < 0.999);
    let t = normalize(cross(up, n));
    let b = cross(n, t);

    let n_samples = u32(u.params.y);
    var color = vec3<f32>(0.0);

    for (var i = 0u; i < n_samples; i++) {
        let xi = hammersley(i, n_samples);
        // Cosine-weighted hemisphere sample (Malley's method).
        let phi = 2.0 * PI * xi.x;
        let cos_theta = sqrt(1.0 - xi.y);
        let sin_theta = sqrt(xi.y);
        let l_local = vec3<f32>(sin_theta * cos(phi), sin_theta * sin(phi), cos_theta);
        let l = t * l_local.x + b * l_local.y + n * l_local.z;
        var sample = textureSampleLevel(src_tex, src_samp, dir_to_uv(l), 0.0).rgb;
        // Firefly clamp per env sample. Raw outdoor.hdr has the sun
        // disc at luma 1000+; at N samples per output texel the
        // 1-in-N chance of a sample hitting the sun leaves a bright
        // patch in the 'diffuse' irradiance map at every normal
        // direction that aims near it. Capping each sample at luma
        // 50 bounds the estimator's variance so the convolved output
        // is actually smooth — which is what fs_main_scene expects
        // when it multiplies by base_color for the IBL diffuse term.
        // The Sponza floor's per-pixel normal-map variation was
        // picking different 'bright spots' in the unsmoothed
        // irradiance map, producing exactly the white speckle on
        // the sunlit stone.
        let sample_luma = dot(sample, vec3<f32>(0.2126, 0.7152, 0.0722));
        let cap = 50.0;
        if (sample_luma > cap) {
            sample = sample * (cap / sample_luma);
        }
        color += sample;
    }
    return vec4<f32>(color / f32(n_samples), 1.0);
}
";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn environment_prefilter_shader_parses_with_pdf_lod_selection() {
        wgpu::naga::front::wgsl::parse_str(PREFILTER_SHADER_WGSL)
            .expect("environment prefilter WGSL must parse");
        assert!(PREFILTER_SHADER_WGSL.contains("sample_solid_angle"));
        assert!(PREFILTER_SHADER_WGSL.contains("texel_solid_angle"));
        assert!(PREFILTER_SHADER_WGSL.contains("source_lod"));
    }

    #[test]
    fn procedural_sky_shader_validates_with_dusk_cloud_tint() {
        let module = wgpu::naga::front::wgsl::parse_str(PROCEDURAL_SKY_SHADER_WGSL)
            .unwrap_or_else(|error| panic!("procedural sky WGSL must parse: {error:?}"));
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap_or_else(|error| panic!("procedural sky WGSL must validate: {error:?}"));
        // Clouds take their colour from the atmosphere at dusk.
        assert!(PROCEDURAL_SKY_SHADER_WGSL.contains("fn cloud_sun_tint"));
        assert!(PROCEDURAL_SKY_SHADER_WGSL.contains("fn cloud_sky_ambient"));
        // And can draw the deck as a volume.
        assert!(PROCEDURAL_SKY_SHADER_WGSL.contains("fn vc_march"));
        // And reads the game's cloud maps at the bindings cloud_maps.rs builds.
        for (binding, name) in [(9, "cloud_coverage_tex"), (10, "cloud_height_lut_tex"), (11, "cloud_displacement_tex")] {
            assert!(
                PROCEDURAL_SKY_SHADER_WGSL.contains(&format!("@group(0) @binding({binding}) var {name}: texture_2d<f32>;")),
                "procedural sky declares {name} at binding {binding}"
            );
        }
        assert!(PROCEDURAL_SKY_SHADER_WGSL.contains("fn vc_height_lut"));
        // The uniform block the shader reads is the one the renderer writes.
        let (_, ty) = module
            .types
            .iter()
            .find(|(_, ty)| ty.name.as_deref() == Some("SkyUniforms"))
            .expect("procedural sky declares SkyUniforms");
        assert_eq!(
            ty.inner.size(module.to_ctx()) as usize,
            std::mem::size_of::<crate::renderer::types::SkyUniforms>()
        );
    }

    #[test]
    fn volumetric_march_reads_the_noise_at_the_step_footprint() {
        let start = PROCEDURAL_SKY_SHADER_WGSL.find("fn vc_march(").expect("vc_march exists");
        let len = PROCEDURAL_SKY_SHADER_WGSL[start..].find("\n}\n").expect("vc_march ends");
        let body = &PROCEDURAL_SKY_SHADER_WGSL[start..start + len];
        // A texel narrower than the step falls between samples and aliases,
        // as the shadow pass already accounts for: the march's mip comes
        // from the wider of the pixel and the step it is taking.
        assert!(
            body.contains("let footprint = log2(max(max(t, 1.0) * pixel_angle, select(dt_probe, dt_fine, fine)));"),
            "vc_march picks the noise mip from max(pixel, step)"
        );
    }

    #[test]
    fn volumetric_march_offsets_rays_with_blue_noise() {
        let start = PROCEDURAL_SKY_SHADER_WGSL.find("fn cloud_march_fs(").expect("cloud_march_fs exists");
        let len = PROCEDURAL_SKY_SHADER_WGSL[start..].find("\n}\n").expect("cloud_march_fs ends");
        let body = &PROCEDURAL_SKY_SHADER_WGSL[start..start + len];
        assert!(
            PROCEDURAL_SKY_SHADER_WGSL.contains("@group(0) @binding(12) var cloud_blue_noise_tex: texture_2d<f32>;"),
            "procedural sky declares the blue noise at binding 12"
        );
        assert!(body.contains("vc_blue_noise(p)"), "the ray offset reads the blue noise");
        assert!(
            PROCEDURAL_SKY_SHADER_WGSL.contains("textureLoad(cloud_blue_noise_tex, vec2<u32>(px) % vec2<u32>(VC_BLUE_NOISE_SIZE), 0).r"),
            "tiled at its baked size"
        );
        assert!(body.contains("let jitter = fract(bn.x + f * 0.618034);"), "stepped per frame by the golden ratio");
        assert!(
            !body.contains("fract(vc_pixel_noise(vec2<u32>(in.clip_pos.xy)) + u.intensity.w"),
            "the ray offset no longer comes from the white-noise hash"
        );
    }

    #[test]
    fn volumetric_density_filters_the_camera_rays_edge_over_the_pixel() {
        let start = PROCEDURAL_SKY_SHADER_WGSL.find("fn vc_march(").expect("vc_march exists");
        let len = PROCEDURAL_SKY_SHADER_WGSL[start..].find("\n}\n").expect("vc_march ends");
        let body = &PROCEDURAL_SKY_SHADER_WGSL[start..start + len];
        assert!(
            body.contains("vc_density(p, cover, true, 0.0, footprint, max(t, 1.0) * pixel_angle)"),
            "the camera ray's samples pass the pixel's width as the edge filter"
        );
        // The light, crease and shadow reads keep the sharp surface their
        // shading was tuned on; filtered too, the clouds grew.
        assert!(body.contains("footprint + 2.0, 0.0)"));
        let light_start = PROCEDURAL_SKY_SHADER_WGSL.find("fn vc_light_depth(").expect("vc_light_depth exists");
        let light_len = PROCEDURAL_SKY_SHADER_WGSL[light_start..].find("\n}\n").expect("vc_light_depth ends");
        assert!(PROCEDURAL_SKY_SHADER_WGSL[light_start..light_start + light_len].contains("footprint + 1.0, 0.0)"));
        assert!(PROCEDURAL_SKY_SHADER_WGSL.contains("return vc_filtered_ramp(surface * stretch, width * stretch) * u.volume.z;"));
        // The box-filtered ramp: a point edge unchanged, the middle of a wide one at half.
        assert!(PROCEDURAL_SKY_SHADER_WGSL.contains("fn vc_filtered_ramp(x: f32, w: f32) -> f32 {"));
    }

    #[test]
    fn volumetric_density_is_shaped_by_the_cloud_maps() {
        let start = PROCEDURAL_SKY_SHADER_WGSL.find("fn vc_density(").expect("vc_density exists");
        let len = PROCEDURAL_SKY_SHADER_WGSL[start..].find("\n}\n").expect("vc_density ends");
        let body = &PROCEDURAL_SKY_SHADER_WGSL[start..start + len];
        // RDR2's model: coverage through the height LUT and g_CloudShape,
        // the noise lookup displaced by the displacement map.
        for needed in ["cloud_coverage_tex", "vc_height_lut(", "u.shape", "cloud_displacement_tex", "u.displace", "cloud_shape_tex"] {
            assert!(body.contains(needed), "vc_density reads {needed}");
        }
        // Eroded where the noise's billows are not (1 - R), hard enough to
        // reach through a cloud's body: eroding by R itself kept the creases
        // between billows and left flat slabs.
        assert!(body.contains("let n = 1.0 - textureSampleLevel(cloud_shape_tex"), "vc_density erodes by 1 - R");
        assert!(body.contains("vc_erosion_gain()"), "vc_density scales the erosion past the softness");
        // Not the procedural coverage or the warp noise it replaces.
        // The weather's mixed strip, not a fixed LUT column.
        for gone in ["cloud_density_weather_raw", "cloud_warp_tex", "CLOUD_WEATHER_COLUMN"] {
            assert!(!body.contains(gone), "vc_density no longer reads {gone}");
        }
    }
}

pub(in crate::renderer) const SKY_SHADER_WGSL: &str = "
struct SkyUniforms {
    // Camera world basis (right, up, forward) and screen scale.
    // Reconstructing view direction from these is more numerically
    // robust than inverting the VP matrix and divides — and avoids
    // edge cases like degenerate w divisions at the far plane.
    right:    vec4<f32>,  // xyz = right*tan(fovy/2)*aspect; w unused
    up:       vec4<f32>,  // xyz = up*tan(fovy/2);            w unused
    forward:  vec4<f32>,  // xyz = forward (unit);             w unused
    intensity: vec4<f32>, // x = multiplier; yzw padding
};

@group(0) @binding(0) var<uniform> u: SkyUniforms;
@group(0) @binding(1) var env_tex: texture_2d<f32>;
@group(0) @binding(2) var env_samp: sampler;

const PI: f32 = 3.14159265;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn sky_vs(@builtin(vertex_index) vid: u32) -> VsOut {
    // Single oversized triangle covering [-1,1]^2:
    //   vid 0 → (-1, -1)
    //   vid 1 → ( 3, -1)
    //   vid 2 → (-1,  3)
    let x = f32((vid & 1u) * 4u) - 1.0;
    let y = f32((vid >> 1u) * 4u) - 1.0;
    var out: VsOut;
    out.clip_pos = vec4<f32>(x, y, 1.0, 1.0);
    out.ndc = vec2<f32>(x, y);
    return out;
}

fn aces_tone(c: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let cc = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((c * (c * a + b)) / (c * (c * cc + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn linear_to_srgb_v(c: vec3<f32>) -> vec3<f32> {
    let cutoff = vec3<f32>(0.0031308);
    let lo = c * 12.92;
    let hi = 1.055 * pow(c, vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(hi, lo, c <= cutoff);
}

struct SkyOut {
    @location(0) color: vec4<f32>,
    @location(1) material: vec2<f32>,
    @location(2) velocity: vec2<f32>,
    @location(3) albedo: vec4<f32>,
};

@fragment
fn sky_fs(in: VsOut) -> SkyOut {
    // View direction = forward + ndc.x * (right*tan*aspect)
    //                + ndc.y * (up*tan)
    // The right/up vectors already have the scale baked in.
    let dir = normalize(u.forward.xyz + in.ndc.x * u.right.xyz + in.ndc.y * u.up.xyz);

    // Equirectangular UV — must match bloom-reference exactly:
    //   u = (phi / 2π) wrapped to [0, 1)   → +X direction at u=0
    //   v = theta / π                       → +Y at v=0
    // Earlier `phi/2π + 0.5` gave a 180° rotation that put cloud
    // patterns on the wrong side of the helmet vs the reference.
    //
    // Below-horizon clamp: most outdoor HDRIs (including
    // assets/outdoor.hdr) only contain sky in the upper
    // hemisphere — the lower half mirrors the upper because the
    // photographer captured from a flat/reflective floor. Without
    // a clamp, the sky-dome render shows the mirror when the
    // camera looks below the horizon (e.g. standing on the
    // Sponza roof, any pitch-down shot). Clamp v at 0.5 so
    // below-horizon directions re-sample the horizon ring,
    // smoothly fading to a 'hazy ground' appearance.
    let theta = acos(clamp(dir.y, -1.0, 1.0));
    let phi = atan2(dir.z, dir.x);
    let raw_u = phi / (2.0 * PI);
    let u_coord = raw_u - floor(raw_u); // fract(); WGSL has no rem_euclid
    let v_unclamped = theta / PI;
    // Slightly below v=0.5 to sample the horizon ring and not
    // clip to a single texel row; texture filter smooths over
    // the last 2 % of vertical space.
    let v_coord = min(v_unclamped, 0.5);

    // Clamp u to half-texel inside [0,1] so the bilinear filter
    // never reaches across the ±180° seam (u wraps 0↔1).
    let tex_w = f32(textureDimensions(env_tex, 0).x);
    let half_texel = 0.5 / tex_w;
    let safe_u = clamp(u_coord, half_texel, 1.0 - half_texel);

    let radiance = textureSample(env_tex, env_samp, vec2<f32>(safe_u, v_coord)).rgb * u.intensity.x;
    // Output linear HDR radiance — the composite pass downstream does
    // the ACES tonemap + sRGB encode in one place. Sky writes to the
    // material G-buffer too: 0 metallic, 1 roughness — sky never
    // reflects, never gets reflected from (well, it gets sampled by
    // SSR via the HDR RT, but that's expected behavior).
    // Sky is at infinity — zero velocity (stationary background).
    // Sky albedo is zero — sky is the indirect-light source itself,
    // so SSGI rays landing on sky pixels must not multiply by anything
    // (otherwise the bounce would be tinted by background radiance,
    // which is wrong for a directional distant light).
    return SkyOut(vec4<f32>(radiance, 1.0), vec2<f32>(0.0, 1.0), vec2<f32>(0.0, 0.0), vec4<f32>(0.0));
}
";

// EN-005 V2 — aerial-perspective 3D LUT bake.
//
// Each voxel (NDC.x, NDC.y, depth-slice) holds the integrated in-
// scattered radiance and accumulated transmittance from the camera
// to a sample point along the view ray. scene_compose samples this
// in place of its 16-step volumetric fog march when procedural sky
// is on, giving per-pixel angular variation (sunset side warmer than
// the opposite horizon) at a fraction of the per-frame cost.
//
// Engine units assumed metres; atmosphere math runs in kilometres.
// Camera height above sea level is treated as 0.5 km regardless of
// actual y — same approximation the sky-view shader uses, since the
// atmosphere is far thicker than typical scene height variation.

pub(in crate::renderer) const AERIAL_PERSPECTIVE_SHADER_WGSL: &str = "
struct AerialParams {
    // xyz = camera world position (metres), w = max distance (km)
    cam_pos: vec4<f32>,
    inv_vp: mat4x4<f32>,
    // xyz = sun direction (unit), w = sun intensity scale
    sun: vec4<f32>,
    // x = rayleigh density mult, y = mie density mult, z = strength of the
    // result (1 = physical), w unused
    knobs: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: AerialParams;
@group(0) @binding(1) var transmittance_lut: texture_2d<f32>;
@group(0) @binding(2) var multi_scattering_lut: texture_2d<f32>;
@group(0) @binding(3) var lut_samp: sampler;
@group(0) @binding(4) var aerial_out: texture_storage_3d<rgba16float, write>;

const PI: f32 = 3.14159265;
const GROUND_R: f32 = 6360.0;
const ATMOS_TOP: f32 = 6460.0;
const RAY_H: f32 = 8.0;
const MIE_H: f32 = 1.2;
const RAY_SCAT: vec3<f32> = vec3<f32>(5.802e-3, 13.558e-3, 33.100e-3);
const MIE_SCAT: f32 = 3.996e-3;
const MIE_EXT: f32 = 4.440e-3;
const O3_ABS: vec3<f32> = vec3<f32>(0.650e-3, 1.881e-3, 0.085e-3);
const O3_PEAK: f32 = 25.0;
const O3_HALF: f32 = 15.0;

const MARCH_STEPS: u32 = 16u;

fn ray_density(alt: f32) -> f32 { return exp(-alt / RAY_H); }
fn mie_density(alt: f32) -> f32 { return exp(-alt / MIE_H); }
fn o3_density(alt: f32) -> f32 { return max(0.0, 1.0 - abs(alt - O3_PEAK) / O3_HALF); }

fn extinction(alt: f32) -> vec3<f32> {
    let rd = ray_density(alt) * u.knobs.x;
    let md = mie_density(alt) * u.knobs.y;
    let od = o3_density(alt);
    return RAY_SCAT * rd + vec3<f32>(MIE_EXT) * md + O3_ABS * od;
}

fn sample_transmittance(r: f32, mu: f32) -> vec3<f32> {
    let v = clamp((r - GROUND_R) / (ATMOS_TOP - GROUND_R), 0.0, 1.0);
    let uu = clamp((mu + 1.0) * 0.5, 0.0, 1.0);
    return textureSampleLevel(transmittance_lut, lut_samp, vec2<f32>(uu, v), 0.0).rgb;
}

fn sample_multi_scattering(r: f32, mu_s: f32) -> vec3<f32> {
    let v = clamp((r - GROUND_R) / (ATMOS_TOP - GROUND_R), 0.0, 1.0);
    let uu = clamp((mu_s + 1.0) * 0.5, 0.0, 1.0);
    return textureSampleLevel(multi_scattering_lut, lut_samp, vec2<f32>(uu, v), 0.0).rgb;
}

fn rayleigh_phase(cos_t: f32) -> f32 {
    return (3.0 / (16.0 * PI)) * (1.0 + cos_t * cos_t);
}

fn mie_phase(cos_t: f32) -> f32 {
    let g = 0.8;
    let g2 = g * g;
    let num = 3.0 * (1.0 - g2) * (1.0 + cos_t * cos_t);
    let den = 8.0 * PI * (2.0 + g2) * pow(max(1.0 + g2 - 2.0 * g * cos_t, 1e-6), 1.5);
    return num / den;
}

@compute @workgroup_size(8, 8, 1)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(aerial_out);
    if (gid.x >= dims.x || gid.y >= dims.y || gid.z >= dims.z) { return; }

    // Voxel → NDC. Note: WebGPU NDC has Y up; our render target had
    // Y down in pixel space but inv_vp produces world space directly,
    // so we use NDC y = 1 - 2*v to match (top of screen = +Y in NDC).
    let uv = (vec2<f32>(f32(gid.x), f32(gid.y)) + vec2<f32>(0.5))
           / vec2<f32>(f32(dims.x), f32(dims.y));
    let ndc_xy = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);

    // Reconstruct a far-plane world point through (ndc_xy, z=1). The
    // ray from cam_pos through that point is the per-voxel view ray.
    let far_h = u.inv_vp * vec4<f32>(ndc_xy, 1.0, 1.0);
    let far_world = far_h.xyz / far_h.w;
    let view_dir = normalize(far_world - u.cam_pos.xyz);

    // Depth slicing — linear from camera out to max_dist_km. The
    // (gid.z + 0.5) / dims.z maps 0..max evenly; near voxels resolve
    // close haze, far voxels capture distant horizon scatter.
    let max_dist_km = u.cam_pos.w;
    let target_dist_km = (f32(gid.z) + 0.5) / f32(dims.z) * max_dist_km;

    // March from camera to (camera + view_dir * target_dist_km).
    // Atmosphere math is in km; the engine world-space view ray is
    // unit-length so we scale step-distance directly.
    let n_steps = MARCH_STEPS;
    let step_km = target_dist_km / f32(n_steps);
    let sun = normalize(u.sun.xyz);

    // Sea-level approximation for camera radius — sky-view shader
    // uses the same trick. Atmosphere is so much thicker than scene
    // height variation that the per-altitude correction is < 1 LSB.
    let r0 = GROUND_R + 0.5;
    let mu = view_dir.y;
    let mu_s_cam = sun.y;
    let nu = dot(view_dir, sun);
    let phase_r = rayleigh_phase(nu);
    let phase_m = mie_phase(nu);

    var transmittance = vec3<f32>(1.0);
    var in_scatter = vec3<f32>(0.0);
    for (var i = 0u; i < n_steps; i = i + 1u) {
        let d = (f32(i) + 0.5) * step_km;
        let r_d = sqrt(r0 * r0 + d * d + 2.0 * r0 * mu * d);
        let alt = max(0.0, r_d - GROUND_R);

        let mu_s_p = clamp((r0 * mu_s_cam + d * dot(view_dir, sun)) / r_d, -1.0, 1.0);

        let rd = ray_density(alt) * u.knobs.x;
        let md = mie_density(alt) * u.knobs.y;
        let scat_r = RAY_SCAT * rd;
        let scat_m = vec3<f32>(MIE_SCAT) * md;

        let ext = extinction(alt);
        let step_t = exp(-ext * step_km);

        let t_sun = sample_transmittance(r_d, mu_s_p);
        let single = (scat_r * phase_r + scat_m * phase_m) * t_sun;
        let psi_ms = sample_multi_scattering(r_d, mu_s_p);
        let multi = (scat_r + scat_m) * psi_ms * (1.0 / (4.0 * PI));

        in_scatter = in_scatter + transmittance * (single + multi) * step_km;
        transmittance = transmittance * step_t;
    }

    in_scatter = in_scatter * u.sun.w;

    // Mean transmittance — scene_compose applies it as a single
    // scalar attenuation. Per-channel transmittance would be tighter
    // physics but pushes us off the existing fog composite shape.
    let strength = u.knobs.z;
    in_scatter = in_scatter * strength;
    let mean_t = mix(1.0, (transmittance.x + transmittance.y + transmittance.z) / 3.0, clamp(strength, 0.0, 1.0));

    textureStore(
        aerial_out,
        vec3<i32>(i32(gid.x), i32(gid.y), i32(gid.z)),
        vec4<f32>(in_scatter, mean_t),
    );
}
";

// ============================================================================
// EN-005 Phase 2 — Procedural sky (Hillaire 2020)
// ============================================================================
//
// Two shaders working off the LUTs baked in atmosphere_lut.rs:
//
//  1. SKY_VIEW_LUT_SHADER_WGSL — compute pass, dispatched on sun-move.
//     Ray-marches every (azimuth, elevation) texel of a 2D radiance
//     cache, accumulating Rayleigh + Mie + ozone single-scattering
//     and reading the multi-scattering LUT for the bounce term.
//
//  2. PROCEDURAL_SKY_SHADER_WGSL — fullscreen render pass per frame.
//     Reconstructs view direction per pixel, samples the sky-view
//     LUT for sky radiance, draws the sun disk attenuated by
//     transmittance. Slots into the existing HDR pass in place of
//     `sky_pipeline` when procedural sky is enabled.
//
// Shared atmosphere parameters are inlined as `const`s in each shader
// rather than uniformed — they're physical constants, not user knobs.
// The runtime knobs (sun direction, density multipliers) live in the
// uniform blocks.

pub(in crate::renderer) const SKY_VIEW_LUT_SHADER_WGSL: &str = "
struct SkyViewParams {
    // xyz = sun direction (world space, unit), w = sun intensity scale
    sun: vec4<f32>,
    // x = rayleigh density multiplier
    // y = mie density multiplier
    // z = ground albedo (grey)
    // w = unused
    knobs: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: SkyViewParams;
@group(0) @binding(1) var transmittance_lut: texture_2d<f32>;
@group(0) @binding(2) var multi_scattering_lut: texture_2d<f32>;
@group(0) @binding(3) var lut_samp: sampler;
@group(0) @binding(4) var sky_view_out: texture_storage_2d<rgba16float, write>;

// --- Atmosphere constants (must match atmosphere_lut.rs) ---
const PI: f32 = 3.14159265;
const GROUND_R: f32 = 6360.0;
const ATMOS_TOP: f32 = 6460.0;
const RAY_H: f32 = 8.0;
const MIE_H: f32 = 1.2;
const RAY_SCAT: vec3<f32> = vec3<f32>(5.802e-3, 13.558e-3, 33.100e-3);
const MIE_SCAT: f32 = 3.996e-3;
const MIE_EXT: f32 = 4.440e-3;
const O3_ABS: vec3<f32> = vec3<f32>(0.650e-3, 1.881e-3, 0.085e-3);
const O3_PEAK: f32 = 25.0;
const O3_HALF: f32 = 15.0;

const VIEW_STEPS: u32 = 32u;

fn ray_density(alt: f32) -> f32 { return exp(-alt / RAY_H); }
fn mie_density(alt: f32) -> f32 { return exp(-alt / MIE_H); }
fn o3_density(alt: f32) -> f32 { return max(0.0, 1.0 - abs(alt - O3_PEAK) / O3_HALF); }

fn extinction(alt: f32) -> vec3<f32> {
    let rd = ray_density(alt) * u.knobs.x;
    let md = mie_density(alt) * u.knobs.y;
    let od = o3_density(alt);
    return RAY_SCAT * rd + vec3<f32>(MIE_EXT) * md + O3_ABS * od;
}

fn ray_atmosphere_intersect(r: f32, mu: f32, sphere_r: f32) -> f32 {
    // Returns the first positive intersection distance, or -1 if none.
    let disc = r * r * (mu * mu - 1.0) + sphere_r * sphere_r;
    if (disc < 0.0) { return -1.0; }
    let sd = sqrt(disc);
    let t1 = -r * mu - sd;
    let t2 = -r * mu + sd;
    if (t1 > 0.0) { return t1; }
    if (t2 > 0.0) { return t2; }
    return -1.0;
}

fn dist_to_boundary(r: f32, mu: f32) -> f32 {
    let to_top = ray_atmosphere_intersect(r, mu, ATMOS_TOP);
    let to_ground = ray_atmosphere_intersect(r, mu, GROUND_R);
    if (to_ground > 0.0 && (to_top < 0.0 || to_ground < to_top)) {
        return to_ground;
    }
    return max(to_top, 0.0);
}

// LUT mappings (must match atmosphere_lut.rs).
fn sample_transmittance(r: f32, mu: f32) -> vec3<f32> {
    let v = clamp((r - GROUND_R) / (ATMOS_TOP - GROUND_R), 0.0, 1.0);
    let uu = clamp((mu + 1.0) * 0.5, 0.0, 1.0);
    return textureSampleLevel(transmittance_lut, lut_samp, vec2<f32>(uu, v), 0.0).rgb;
}

fn sample_multi_scattering(r: f32, mu_s: f32) -> vec3<f32> {
    let v = clamp((r - GROUND_R) / (ATMOS_TOP - GROUND_R), 0.0, 1.0);
    let uu = clamp((mu_s + 1.0) * 0.5, 0.0, 1.0);
    return textureSampleLevel(multi_scattering_lut, lut_samp, vec2<f32>(uu, v), 0.0).rgb;
}

fn rayleigh_phase(cos_t: f32) -> f32 {
    return (3.0 / (16.0 * PI)) * (1.0 + cos_t * cos_t);
}

fn mie_phase(cos_t: f32) -> f32 {
    // Cornette-Shanks, g=0.8 — standard for atmospheric Mie.
    let g = 0.8;
    let g2 = g * g;
    let num = 3.0 * (1.0 - g2) * (1.0 + cos_t * cos_t);
    let den = 8.0 * PI * (2.0 + g2) * pow(max(1.0 + g2 - 2.0 * g * cos_t, 1e-6), 1.5);
    return num / den;
}

// Decode (workgroup-local) coords into a world-space view direction.
// V1 uses linear (azimuth, elevation) — simple, slightly horizon-poor;
// future revision can switch to Hillaire's sin² mapping for sharper
// horizon detail.
fn sky_view_uv_to_dir(uv: vec2<f32>) -> vec3<f32> {
    let azimuth = uv.x * 2.0 * PI;
    let elevation = (uv.y - 0.5) * PI; // [-π/2, π/2]
    let cos_e = cos(elevation);
    return vec3<f32>(cos_e * cos(azimuth), sin(elevation), cos_e * sin(azimuth));
}

@compute @workgroup_size(8, 8, 1)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(sky_view_out);
    if (gid.x >= dims.x || gid.y >= dims.y) { return; }

    let uv = (vec2<f32>(f32(gid.x), f32(gid.y)) + vec2<f32>(0.5)) / vec2<f32>(f32(dims.x), f32(dims.y));
    let view_dir = sky_view_uv_to_dir(uv);

    // V1: camera at sea level, atmosphere centred at origin. The y axis
    // is up; r = GROUND_R + altitude. Phase 3 lifts this once the host
    // can pass per-frame camera height.
    let r0 = GROUND_R + 0.5; // 0.5 km above ground = typical eye height + atmospheric haze
    let mu = view_dir.y;     // cos(view-zenith)
    let sun = normalize(u.sun.xyz);
    let mu_s = sun.y;
    let nu = dot(view_dir, sun); // cos(view-sun angle)

    let total_dist = dist_to_boundary(r0, mu);
    if (total_dist <= 0.0) {
        textureStore(sky_view_out, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }

    let dx = total_dist / f32(VIEW_STEPS);
    var radiance = vec3<f32>(0.0);
    var transmittance = vec3<f32>(1.0);

    let phase_r = rayleigh_phase(nu);
    let phase_m = mie_phase(nu);

    for (var i: u32 = 0u; i < VIEW_STEPS; i = i + 1u) {
        let d = (f32(i) + 0.5) * dx;
        // Radius at sample point.
        let r_d = sqrt(r0 * r0 + d * d + 2.0 * r0 * mu * d);
        let alt = max(0.0, r_d - GROUND_R);

        // Sun zenith cosine at the sample point (parallel-sun
        // approximation — sun direction stays fixed in world space).
        let mu_s_p = clamp((r0 * mu_s + d * dot(view_dir, sun)) / r_d, -1.0, 1.0);

        let rd = ray_density(alt) * u.knobs.x;
        let md = mie_density(alt) * u.knobs.y;
        let scat_r = RAY_SCAT * rd;
        let scat_m = vec3<f32>(MIE_SCAT) * md;

        let ext = extinction(alt);
        let step_t = exp(-ext * dx);

        // Sun radiance at sample after travelling to top of atmosphere.
        let t_sun = sample_transmittance(r_d, mu_s_p);

        // Single-scattering — Rayleigh + Mie with their phase functions.
        let single = (scat_r * phase_r + scat_m * phase_m) * t_sun;

        // Multi-scattering — isotropic (1/4π) scaled by the LUT-baked
        // bounce coefficient. Hillaire's energy-conserving form.
        let psi_ms = sample_multi_scattering(r_d, mu_s_p);
        let multi = (scat_r + scat_m) * psi_ms * (1.0 / (4.0 * PI));

        let in_scatter = (single + multi) * dx;
        // Analytic in-scattering integral: contribution × accumulated transmittance.
        radiance = radiance + transmittance * in_scatter;
        transmittance = transmittance * step_t;
    }

    radiance = radiance * u.sun.w;

    textureStore(
        sky_view_out,
        vec2<i32>(i32(gid.x), i32(gid.y)),
        vec4<f32>(radiance, 1.0),
    );
}
";

// EN-005 Phase 3 — sky-view LUT → equirect HDR re-projection. Drives
// the existing GGX prefilter chain (which is the IBL specular source
// for PBR materials), so material reflections track the procedural
// sky as the sun moves.
//
// Sky-view LUT v-axis goes nadir→zenith (0 → 1); prefilter equirect
// v-axis goes zenith→nadir (0 → 1). The only correction needed is
// `sky_view_v = 1 - equirect_v`. Destination dimensions arrive in a
// small uniform so the shader can map gl_FragCoord to UV (the
// existing prefilter shader uses the same pattern).

pub(in crate::renderer) const EQUIRECT_FROM_SKY_VIEW_SHADER_WGSL: &str = "
struct BakeParams {
    // x = dest width, y = dest height, zw unused
    dims: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: BakeParams;
@group(0) @binding(1) var sky_view_lut: texture_2d<f32>;
@group(0) @binding(2) var lut_samp: sampler;

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    let x = f32((vid & 1u) * 4u) - 1.0;
    let y = f32((vid >> 1u) * 4u) - 1.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) frag_pos: vec4<f32>) -> @location(0) vec4<f32> {
    // Equirect destination UV (matches `prefilter`'s `dir_to_uv`
    // convention: u = phi/(2π), v = theta/π where theta is from zenith).
    let uv = vec2<f32>(frag_pos.x / u.dims.x, frag_pos.y / u.dims.y);

    // Convert to sky-view LUT UV — only the v axis differs:
    //   sky-view: v ∈ [0, 1] ↔ elevation ∈ [-π/2, π/2]   (0 = nadir, 1 = zenith)
    //   equirect: v ∈ [0, 1] ↔ theta     ∈ [0, π]        (0 = zenith, 1 = nadir)
    // → sky_view_v = 1 - equirect_v, u stays the same.
    let lut_uv = vec2<f32>(uv.x, 1.0 - uv.y);
    return textureSampleLevel(sky_view_lut, lut_samp, lut_uv, 0.0);
}
";

// The cloud deck is prepended verbatim rather than `#include`d: this shader is a
// raw source const compiled straight to wgpu, and does not run through the
// material preprocessor. Same file either way, so the sky and the ground cannot
// drift apart — which is exactly how they got out of sync in the first place.
pub(in crate::renderer) const PROCEDURAL_SKY_SHADER_WGSL: &str = concat!(
    include_str!("../../../shaders/common/clouds.wgsl"),
    include_str!("../../../shaders/common/cloud_layer.wgsl"),
    r#"
struct SkyUniforms {
    // xyz = camera basis (pre-scaled by tan(fovy/2) and aspect).
    // w   = camera world position, one component per row — the cloud deck is
    //       anchored in WORLD space, so the sky pass needs the camera's
    //       position and not merely its orientation. Packed into the spare
    //       .w lanes to avoid growing the bind group.
    right:    vec4<f32>,
    up:       vec4<f32>,
    forward:  vec4<f32>,
    intensity: vec4<f32>, // x = scene-wide intensity multiplier, y = time (s), z = weather cloud cover (< 0 = unset)
    cloud:    vec4<f32>,  // x = shadow strength, y = deck height, z = scale, w = drift speed
    wind:     vec4<f32>,  // xy = wind direction in the XZ plane
    volume:   vec4<f32>,  // x = volumetric on, y = thickness (m), z = density, w = detail
    quality:  vec4<f32>,  // x = volumetric quality: 1 high (detail in the cloud's own
                          //     shadow, crease shading), 0 low;
                          // y = cloud map debug view (0 off, 1 coverage, 2 height LUT,
                          //     3 displacement); z = coverage-map tiles per metre;
                          // w = rays per pixel of the converged reference, 0 off
                          //     (volumetric_clouds::reference_rays)
    shape:    vec4<f32>,  // RDR2's g_CloudShape: the coverage thresholds where layer 1
                          // starts (x) and is full (y), and layer 2's (z, w)
    displace: vec4<f32>,  // x = displacement reach (m), y = displacement-map tiles per
                          // metre; zw = world xz of the cloud shadow map's centre,
                          // on the band base (cloud_shadow_fs)
    weather:  vec4<f32>,  // xy = the span of the band (0 = base, 1 = top) where the
                          // weather's LUT strip has any layer; empty when x > y
                          // zw = TAA projection jitter (NDC), for the sky pass
    // The volumetric clouds' shape and lighting tuning (volumetric_clouds.rs
    // CloudTuning, defaults the values these were as constants):
    // [0] x sigma, y detail erosion, z erosion gain, w ambient scale;
    // [1] x shape-noise freq, y detail freq, zw log2(freq x texels) of each;
    // [2] x crease darkening, y layer spread (octaves), z sun, w unused.
    tune: array<vec4<f32>, 3>,
};

struct SunUniforms {
    sun: vec4<f32>,        // xyz = sun direction, w = sun intensity
    params: vec4<f32>,     // x = sun angular radius (rad), y = limb darkening, zw unused
};

@group(0) @binding(0) var<uniform> u: SkyUniforms;
@group(0) @binding(1) var sky_view_lut: texture_2d<f32>;
@group(0) @binding(2) var lut_samp: sampler;
@group(0) @binding(3) var<uniform> sun_u: SunUniforms;
@group(0) @binding(4) var transmittance_lut: texture_2d<f32>;
@group(0) @binding(5) var cloud_shape_tex: texture_3d<f32>;
@group(0) @binding(6) var cloud_detail_tex: texture_3d<f32>;
@group(0) @binding(7) var cloud_noise_samp: sampler;
@group(0) @binding(8) var cloud_warp_tex: texture_3d<f32>;
// The game's cloud maps (RDR2's model, renderer/cloud_maps.rs); placeholders
// until it binds some. Coverage: R/G = layer 1/2, tiles, read through the
// noise's repeat sampler. Height LUT: the weather's column, mixed from the
// LUT atlas's columns, row 0 the base of the cloud band, read through
// lut_samp (clamped). Displacement:
// RGB offsets centred on 0.5, tiles.
@group(0) @binding(9) var cloud_coverage_tex: texture_2d<f32>;
@group(0) @binding(10) var cloud_height_lut_tex: texture_2d<f32>;
@group(0) @binding(11) var cloud_displacement_tex: texture_2d<f32>;
// A tile of blue noise for the march's ray offsets (renderer/cloud_noise.rs).
@group(0) @binding(12) var cloud_blue_noise_tex: texture_2d<f32>;

// The volumetric clouds are marched in a checkerboard over a quarter-resolution grid (`cloud_march_fs`),
// blended with the reprojected last frames (`cloud_resolve_fs`) and sampled
// by the sky (`sky_fs`). See renderer/volumetric_clouds.rs.
struct CloudTemporal {
    // Last frame's camera basis, scaled as SkyUniforms' (.w = its position).
    prev_right: vec4<f32>,
    prev_up: vec4<f32>,
    prev_forward: vec4<f32>,
    // x = frame index (the march reads the same one from SkyUniforms, as it
    // binds no group 1), y = 1 when the history is usable, z = blend weight
    // of a fresh sample while the view holds still, w = the same once the
    // history moves (cloud_resolve_fs).
    params: vec4<f32>,
    // xy = how far the wind carried the cloud field since last frame (world
    // x, z in m; volumetric_clouds.rs drift_step), zw unused.
    drift: vec4<f32>,
};
@group(1) @binding(0) var<uniform> vc_t: CloudTemporal;
// Transmittance of the clouds below which a sky pixel is theirs: TAA passes
// it through (post.rs TAA_CLOUD_CLEAR, the same value), so sky_fs draws it
// unjittered.
const VC_TAA_CLEAR: f32 = 0.99;
// This frame's march, half the history's pixels (a checkerboard,
// vc_checker_px): rgb = light scattered toward the camera, a = transmittance
// of the sky behind, the deck past the marched range and the aerial perspective folded in.
@group(1) @binding(1) var vc_raw: texture_2d<f32>;
// Transmittance-weighted distance to the cloud (m), 0 where there is none.
@group(1) @binding(2) var vc_raw_depth: texture_2d<f32>;
// Resolved clouds, at the render's resolution: last frame's while
// resolving, this frame's in the sky.
@group(1) @binding(3) var vc_hist: texture_2d<f32>;
@group(1) @binding(4) var vc_samp: sampler;
// How many fresh samples each history pixel holds (cloud_resolve_fs): last
// frame's while resolving.
@group(1) @binding(5) var vc_conf: texture_2d<f32>;
// The distance to each history pixel's cloud (m, 0 = none), written beside
// it: each pixel reprojects at its own cloud's distance, and the resolve's
// box only takes rays at a similar one (vc_same_layer), so a near cloud (a
// plane in the layer) never blends into a far one behind it.
@group(1) @binding(6) var vc_hist_depth: texture_2d<f32>;

struct VcResolveOut {
    @location(0) color: vec4<f32>,
    @location(1) conf: f32,
    @location(2) depth: f32,
};

const PI: f32 = 3.14159265;
const GROUND_R: f32 = 6360.0;
const ATMOS_TOP: f32 = 6460.0;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn sky_vs(@builtin(vertex_index) vid: u32) -> VsOut {
    let x = f32((vid & 1u) * 4u) - 1.0;
    let y = f32((vid >> 1u) * 4u) - 1.0;
    var out: VsOut;
    out.clip_pos = vec4<f32>(x, y, 1.0, 1.0);
    out.ndc = vec2<f32>(x, y);
    return out;
}

fn dir_to_sky_uv(dir: vec3<f32>) -> vec2<f32> {
    // Inverse of sky_view_uv_to_dir in the compute shader. Matches
    // the linear (azimuth, elevation) parameterization.
    let elevation = asin(clamp(dir.y, -1.0, 1.0));
    let azimuth = atan2(dir.z, dir.x);
    var u_norm = azimuth / (2.0 * PI);
    if (u_norm < 0.0) { u_norm = u_norm + 1.0; }
    let v_norm = elevation / PI + 0.5;
    return vec2<f32>(u_norm, v_norm);
}

// The cloud field itself (cloud_fbm / cloud_cover_view / cloud_shadow_at) is
// prepended from common/clouds.wgsl — the same file the world materials include
// for their shadow term.

fn sample_transmittance(r: f32, mu: f32) -> vec3<f32> {
    let v = clamp((r - GROUND_R) / (ATMOS_TOP - GROUND_R), 0.0, 1.0);
    let uu = clamp((mu + 1.0) * 0.5, 0.0, 1.0);
    return textureSampleLevel(transmittance_lut, lut_samp, vec2<f32>(uu, v), 0.0).rgb;
}

// Cloud colour from the atmosphere itself, so the clouds follow the same sunset
// the sky shows instead of staying white against it (no new uniforms: both
// LUTs are already bound to this pass).
//
// The colour of the sunlight that reaches the deck: the transmittance from the
// deck toward the sun, divided by that of a sun overhead so a high sun is
// white and the day's clouds keep their colour. A deck in the air still sees
// a sun just below the ground's horizon, which is the afterglow.
fn cloud_sun_tint(sun_dir: vec3<f32>, deck_y: f32) -> vec3<f32> {
    let r = GROUND_R + max(deck_y, 0.0) * 0.001;
    let t = sample_transmittance(r, sun_dir.y);
    let t_zenith = max(sample_transmittance(r, 1.0), vec3<f32>(1e-4));
    return clamp(t / t_zenith, vec3<f32>(0.0), vec3<f32>(1.0));
}

// The sky light that reaches a cloud's shaded side, as sky-view LUT radiance
// (before the pass's intensity scale): the zenith and the low sky under the
// sun, which at dusk is what turns the undersides pink and violet, and after
// it fades with the sky instead of leaving grey cloud over a black night.
fn cloud_sky_ambient(sun_dir: vec3<f32>) -> vec3<f32> {
    let zenith = textureSampleLevel(sky_view_lut, lut_samp, dir_to_sky_uv(vec3<f32>(0.0, 1.0, 0.0)), 0.0).rgb;
    var flat_sun = vec2<f32>(sun_dir.x, sun_dir.z);
    if (dot(flat_sun, flat_sun) < 1e-6) { flat_sun = vec2<f32>(1.0, 0.0); }
    flat_sun = normalize(flat_sun);
    // About 8 degrees up, toward the sun.
    let low = normalize(vec3<f32>(flat_sun.x * 0.99, 0.14, flat_sun.y * 0.99));
    let glow = textureSampleLevel(sky_view_lut, lut_samp, dir_to_sky_uv(low), 0.0).rgb;
    return (zenith + glow) * 0.5;
}

// --- Volumetric cloud layer ---------------------------------------------------
//
// The deck given depth, shaped by Red Dead Redemption 2's cloud model (Bauer,
// SIGGRAPH 2019 Advances, slides 14-17; the maps are renderer/cloud_maps.rs):
// a coverage map says where each of two layers has cloud, a height LUT how
// tall it stands, a displacement map moves the 3D noise that erodes it into
// separate clouds. The slab spans 40% of its thickness below the deck height
// and 60% above. The ground's shadows read the same maps
// (`cloud_shadow_maps`), so they lie under these clouds.

// Extinction per metre at density 1 (cumulus).
fn vc_sigma() -> f32 { return u.tune[0].x; }
// The march probes empty sky in coarse steps without the detail noise, and
// on touching cloud steps back and walks it in fine steps (finer near the
// camera). Fixed steps long enough to cross the sky gave a cloud two or three
// samples: its edges came out sliced, as hatching and comb-like streaks.
const VC_MAX_ITER: i32 = 384;
const VC_COARSE_STEPS: f32 = 64.0; // coarse probes across the marched span (high quality)
const VC_COARSE_STEPS_LOW: f32 = 48.0;
// Fine steps a little under a tenth of a billow (a quarter of a ~1.2 km
// cloud) near the camera, longer far away where a pixel spans more.
const VC_FINE_MIN: f32 = 16.0;     // metres per fine step near the camera
const VC_FINE_MAX: f32 = 64.0;     // ... and far away
const VC_FINE_MIN_LOW: f32 = 24.0; // the same at low quality
const VC_FINE_MAX_LOW: f32 = 80.0;
const VC_EMPTY_RUN: i32 = 8;       // fine steps of clear air before going coarse again
// The light march (vc_light_depth, Nubis 2017): a cone of VC_LIGHT_STEPS
// samples toward the sun.
const VC_LIGHT_STEPS: i32 = 6;
const VC_LIGHT_FIRST: f32 = 10.0;  // metres: the first light step, under the light's mean free
                                   // path (14 m) so a billow can shade the one beside it
const VC_LIGHT_GROWTH: f32 = 2.0;  // each step this much longer: 630 m in six
const VC_LIGHT_CONE: f32 = 0.5;    // the cone's radius per metre toward the sun
// Each cone sample turns the golden angle round the sun ray from the last.
const VC_LIGHT_TURN: vec2<f32> = vec2<f32>(-0.73736888, 0.67549029);
// Optical depth past which the light march stops: the octave that reaches
// furthest (exp(-od / 4), weight 0.16) leaves under 0.3% of the sun.
const VC_LIGHT_OPAQUE: f32 = 16.0;
const VC_LIGHT_DETAIL: i32 = 2;    // light steps that see the detail (high quality)
// How far the detail moves the edge, either way around the detail noise's
// mean (cloud_noise.rs checks it), so the clouds keep their size; what it
// adds stays inside the coarse probe's margin.
fn vc_erode() -> f32 { return u.tune[0].y; }
const VC_ERODE_LOW: f32 = 0.24;    // low quality: within the narrower probe margin
const VC_ERODE_MEAN: f32 = 0.5;
// The coarse probe dilates the shape by this much: it reads no detail, so it
// must reach as far as the detail can add (vc_erode() * VC_ERODE_MEAN). A wider
// margin starts the fine walk further out round every cloud, which is most
// of what the stronger erosion costs: low quality keeps the narrow one.
const VC_PROBE_MARGIN: f32 = 0.25;
const VC_PROBE_MARGIN_LOW: f32 = 0.12;

// The coarse probe's margin: at least VC_PROBE_MARGIN, wider when a tuning
// lets the detail add more (at the default erosion, exactly it).
fn vc_probe_margin(high: bool) -> f32 {
    return select(VC_PROBE_MARGIN_LOW, max(VC_PROBE_MARGIN, vc_erode() * VC_ERODE_MEAN), high);
}

fn vc_high_quality() -> bool {
    return u.quality.x > 0.5;
}
// Crease shading: the sky light on a point dims with the cloud above it,
// probed this far up.
const VC_AO_PROBE: f32 = 150.0;
fn vc_ao() -> f32 { return u.tune[2].x; }
// Probes at least this many metres apart per metre of distance: rays near
// the horizon cross the band out to VC_DRAW_RADIUS (they used to be
// were cut at 4 km), where a pixel is already metres wide.
const VC_COARSE_GROW: f32 = 0.005; // a probe every 75 m at 15 km
// A still view keeps a history this many times further outside the box than
// a moving one (cloud_resolve_fs).
const VC_TOL_STILL: f32 = 4.0;
// Rays that enter the band beyond this (m) march from a still offset.
const VC_STILL_JITTER_FROM: f32 = 15000.0;
// Two cloud distances further apart than this many octaves are different
// layers of cloud (vc_same_layer): 0.5 is a ratio of 1.41.
fn vc_layer_spread() -> f32 { return u.tune[2].y; }
// Sunlight on the clouds, relative to the flat deck's lit white.
fn vc_sun() -> f32 { return u.tune[2].z; }
// Multiplier on the sky light reaching the clouds' shaded side.
fn vc_ambient() -> f32 { return u.tune[0].w; }
// The noise textures' frequencies (tiles per cloud, 1/cloud.z metres) and
// sizes (renderer/cloud_noise.rs): together the metres per texel, from which
// vc_density picks each texture's mip level.
// Shape noise: a tile every 1 / (featureScale x vc_shape_freq()) metres, 2.5 km
// at the default scale, so its billows (4 cells a tile) are ~600 m, well
// under the cloud band's depth. At 0.25 they were 2.5 km, taller than the
// band, and each cloud was its coverage extruded into a flat slab.
fn vc_shape_freq() -> f32 { return u.tune[1].x; }
// How far past the LUT's softness the shape noise may erode.
fn vc_erosion_gain() -> f32 { return u.tune[0].z; }
const VC_SHAPE_TEXELS: f32 = 128.0;
fn vc_detail_freq() -> f32 { return u.tune[1].y; }
const VC_DETAIL_TEXELS: f32 = 64.0;
const VC_BLUE_NOISE_SIZE: u32 = 64u;

// --- Cloud maps (RDR2) ---------------------------------------------------------

// Coverage-map uv of a world point's xz.
fn vc_map_uv(xz: vec2<f32>) -> vec2<f32> {
    return xz * u.quality.z;
}

// The weather's height profile at `h`, 0 at the base of the cloud band and 1
// at its top. Binding 10 is not the LUT atlas but one column mixed from its
// columns by the weather's weights (cloud_maps.rs), so a weather change
// blends. On texel centres, so the top and bottom rows are reached exactly.
fn vc_height_lut(h: f32) -> vec4<f32> {
    let size = vec2<f32>(textureDimensions(cloud_height_lut_tex));
    return textureSampleLevel(cloud_height_lut_tex, lut_samp, cloud_lut_uv(h, 0.0, size), 0.0);
}

// A cloud map drawn over the sky, to check what the game bound. Coverage and
// displacement are shown where the ray meets the deck plane (above the
// camera only); the weather's mixed LUT column as a strip at the top of the
// screen, its base at the bottom.
fn vc_debug_view(radiance: vec3<f32>, ndc: vec2<f32>, cam: vec3<f32>, dir: vec3<f32>) -> vec3<f32> {
    let mode = u.quality.y;
    // About the daylight sky's own brightness, so the exposure and tonemap
    // leave the values readable instead of clipping them.
    let gain = 0.4;
    // Sampled before branching on the ray, so the derivatives that pick the
    // mip level are defined.
    let t = (u.cloud.y - cam.y) / max(dir.y, 1e-3);
    let uv = vc_map_uv(cam.xz + dir.xz * t);
    let coverage = textureSample(cloud_coverage_tex, cloud_noise_samp, uv).rg;
    let displacement = textureSample(cloud_displacement_tex, cloud_noise_samp, uv).rgb;
    let on_deck = dir.y > 0.0 && t > 0.0;
    if (mode < 1.5) {
        if (on_deck) { return vec3<f32>(coverage, 0.0) * gain; }
        return radiance;
    }
    if (mode < 2.5) {
        // Top centre, clear of the HUD and of the ground, which covers the sky.
        let lo = vec2<f32>(-0.2, 0.3);
        let hi = vec2<f32>(0.2, 0.95);
        if (all(ndc >= lo) && all(ndc <= hi)) {
            let f = (ndc - lo) / (hi - lo);
            return vc_height_lut(f.y).rgb * gain;
        }
        return radiance;
    }
    if (on_deck) { return displacement * gain; }
    return radiance;
}

fn vc_base() -> f32 {
    return u.cloud.y - 0.4 * u.volume.y;
}

fn vc_cam() -> vec3<f32> {
    return vec3<f32>(u.right.w, u.up.w, u.forward.w);
}

// The fair cover and layer smoothstep are common/clouds.wgsl's
// (CLOUD_FAIR_COVER, cloud_map_density).

// Density (0..1 x the density setting) at world point `p`. `detail` adds the
// edge erosion; the light march leaves it out. `margin` dilates the shape:
// the coarse march probes with it, since it reads no detail, so a dilated
// undetailed probe cannot skip a thin edge that a plain density probe would
// hit in one pixel and miss in the next (a speckled outline).
// `footprint` is log2 of the metres the sample stands for (the wider of a
// pixel at its distance and the march step): each texture is read at the
// mip level where a texel is that wide, so a distant cloud reads its noise
// filtered instead of aliased (which the march's per-frame jitter turned
// into sparkle). A texel narrower than the step falls between samples just
// as one narrower than the pixel does.
// `edge` is the width in metres to anti-alias the cloud's surface over (a
// camera ray's pixel), or 0 for the sharp surface.
fn vc_density(p: vec3<f32>, cover: f32, detail: bool, margin: f32, footprint: f32, edge: f32) -> f32 {
    let thick = u.volume.y;
    let h = (p.y - vc_base()) / thick;
    if (h <= 0.0 || h >= 1.0) { return 0.0; }
    // The whole field drifts with the wind (RDR2 moves only the noise, so
    // its clouds form and fade in place under a static map).
    let drift = cloud_drift(u.wind.xy, u.intensity.y, u.cloud.w);
    let q = p - vec3<f32>(drift.x, 0.0, drift.y);
    // Coverage through the LUT (slides 14-16): each layer is
    // smoothstep(start + offset, full + offset, coverage), with the LUT's
    // offset at this altitude; 1 removes the layer there.
    let cov_lod = max(footprint + log2(u.quality.z * f32(textureDimensions(cloud_coverage_tex).x)), 0.0);
    let c = cloud_map_coverage(cloud_coverage_tex, cloud_noise_samp, q.xz, u.quality.z, cov_lod, cover);
    let lut = vc_height_lut(h);
    let d = cloud_map_density(u.shape, lut.rg, c);
    // No coverage, no cloud: the erosion below only takes away, and the
    // probe's margin must not grow cloud out of clear sky.
    if (d <= 0.0) { return 0.0; }
    // Displacement (slide 17): the 2D map read top-down (xz) and from the
    // side (xy) gives a 3D offset for the noise, so no two clouds share a
    // silhouette. Centred on 0.5.
    let disp_lod = max(footprint + log2(u.displace.y * f32(textureDimensions(cloud_displacement_tex).x)), 0.0);
    let from_top = textureSampleLevel(cloud_displacement_tex, cloud_noise_samp, q.xz * u.displace.y, disp_lod).rgb;
    let from_side = textureSampleLevel(cloud_displacement_tex, cloud_noise_samp, q.xy * u.displace.y, disp_lod).rgb;
    let qd = q + (vec3<f32>(from_top.r, from_side.g, from_top.b) - 0.5) * (2.0 * u.displace.x);
    // log2(footprint / texel) = footprint + log2(texels per metre).
    let lz = footprint + log2(u.cloud.z);
    // Perlin-Worley is high inside a billow, so the erosion takes the
    // cloud away where it is low: the puffs are the noise's billows. Eroding
    // by the noise itself kept the creases between billows instead, which
    // flattened the clouds into slabs.
    // tune[1].z = log2(shape freq x VC_SHAPE_TEXELS), taken on the CPU.
    let n = 1.0 - textureSampleLevel(cloud_shape_tex, cloud_noise_samp, qd * (u.cloud.z * vc_shape_freq()),
        max(lz + u.tune[1].z, 0.0)).r;
    // Erosion: the noise, scaled by the LUT's softness, is taken off the
    // coverage and what is left stretched back to 0..1 (Schneider's remap).
    // RDR2's rescale(noise, lut.b, d) read literally, (d - n) / (lut.b - n),
    // turns the clouds inside out wherever the noise exceeds the softness.
    // vc_erosion_gain() lets the noise reach through a cloud's body (where
    // the coverage gives d = 1), not only trim its rim: at most 0.8 of it
    // left every cloud one solid mass.
    let e = min(lut.b * vc_erosion_gain(), 1.0) * n;
    let stretch = 1.0 / max(1.0 - e, 1e-3);
    var surface = d - e + margin;
    // The detail can still add up to vc_erode() * VC_ERODE_MEAN.
    let high = vc_high_quality();
    if (surface <= -vc_probe_margin(high)) { return 0.0; }
    // tune[1].w = log2(detail freq x VC_DETAIL_TEXELS).
    let detail_lod = max(lz + u.tune[1].w, 0.0);
    // Past two levels down the detail is smaller than the sample: fade it
    // out, or it erodes a distant edge into a pattern the history cannot
    // settle.
    var detail_fade = 1.0 - clamp(detail_lod - 2.0, 0.0, 1.0);
    // A camera ray instead fades it by its size on screen: kept while its
    // finest cells (a sixteenth of a detail tile) span four pixels, gone by
    // two, where it only shimmers. The level above counts the march step
    // too, which grows with distance, so it erased the detail from every
    // cloud past ~6 km however large it stood on screen.
    if (edge > 0.0) {
        let cell = 1.0 / (16.0 * u.cloud.z * vc_detail_freq());
        detail_fade = smoothstep(2.0, 4.0, cell / edge);
    }
    if (detail && u.volume.w > 0.0 && detail_fade > 0.0) {
        let dn = textureSampleLevel(cloud_detail_tex, cloud_noise_samp, qd * (u.cloud.z * vc_detail_freq()), detail_lod).rgb;
        // Weighted toward the finer octaves: the broadest (cells ~150 m
        // across) only made the billows bigger, not more detailed.
        let dfbm = dn.r * 0.3 + dn.g * 0.4 + dn.b * 0.3;
        // Wispy underneath, billowing on top.
        let erode = mix(dfbm, 1.0 - dfbm, clamp(h * 3.0, 0.0, 1.0));
        // Applied before the stretch: eroding the density afterwards only
        // touched the thin rim where it was below 1.
        surface = surface - (erode - VC_ERODE_MEAN) * select(VC_ERODE_LOW, vc_erode(), high)
            * u.volume.w * detail_fade;
    }
    // Analytic anti-aliasing: the clamp below is a ramp in `surface`, and a
    // camera ray's sample stands for a pixel `edge` metres wide, so it gets
    // the ramp averaged over the surface values that pixel spans instead of
    // its value at one point. Read at a point, the eroded surface's stretch
    // made a cloud's edge a step a few metres wide, which each pixel took
    // whole or missed: stair-stepped rims. The surface's slope comes from the
    // noises' cell sizes (four cells a tile) times how far each erodes.
    // Capped at the probe margin, so a softened edge never reaches past what
    // the coarse probe dilates to. The light, crease and shadow-map reads
    // pass 0: their shading was tuned on the sharp surface.
    var slope = min(lut.b * vc_erosion_gain(), 1.0) * vc_shape_freq();
    if (detail && u.volume.w > 0.0) {
        slope = slope + select(VC_ERODE_LOW, vc_erode(), high) * u.volume.w * detail_fade * vc_detail_freq();
    }
    let width = min(slope * 4.0 * u.cloud.z * edge, vc_probe_margin(high));
    return vc_filtered_ramp(surface * stretch, width * stretch) * u.volume.z;
}

// clamp(x, 0, 1) averaged over x +- w / 2 (a box filter): the difference of
// its integral, 0 below 0, x^2 / 2 up to 1, then x - 1/2.
fn vc_ramp_integral(x: f32) -> f32 {
    if (x <= 0.0) { return 0.0; }
    if (x < 1.0) { return 0.5 * x * x; }
    return x - 0.5;
}

fn vc_filtered_ramp(x: f32, w: f32) -> f32 {
    if (w < 1e-3) { return clamp(x, 0.0, 1.0); }
    let h = 0.5 * w;
    return clamp((vc_ramp_integral(x + h) - vc_ramp_integral(x - h)) / w, 0.0, 1.0);
}

// Uniform 0..1 noise per pixel (PCG hash).
fn vc_pixel_noise(px: vec2<u32>) -> f32 {
    var h = px.x * 1664525u + px.y * 1013904223u + 374761393u;
    h = h * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    h = (h >> 22u) ^ h;
    return f32(h >> 8u) / 16777216.0;
}

fn vc_hg(cos_t: f32, g: f32) -> f32 {
    let g2 = g * g;
    return (1.0 - g2) / (4.0 * PI * pow(max(1.0 + g2 - 2.0 * g * cos_t, 1e-4), 1.5));
}

// Two lobes, scaled so an isotropic phase is 1: the forward lobe is the
// silver lining round a cloud with the sun behind it. `c` shrinks both for
// the multiple-scattering octaves, which spread the light out.
fn vc_phase(cos_t: f32, c: f32) -> f32 {
    return 4.0 * PI * mix(vc_hg(cos_t, 0.8 * c), vc_hg(cos_t, -0.3 * c), 0.7);
}

struct VcResult {
    scattered: vec3<f32>,
    transmittance: f32,
    depth: f32,  // transmittance-weighted distance to the cloud, 0 if none
    entry: f32,  // where the ray enters the band (VC_NO_ENTRY if never), marched or not
};

// Optical depth from `p` toward the sun (Nubis 2017's light cone). Steps
// grow geometrically (VC_LIGHT_GROWTH) from VC_LIGHT_FIRST, each sampled at
// its middle: equal steps made the shadow depth jump by one step's worth
// wherever a cloud's far wall crossed a sample, and with the sun low those
// jumps ran down the cloud as vertical stripes. Each sample sits off the
// sun ray by VC_LIGHT_CONE of its distance, turning the golden angle from
// the last, so the six read the density round the light's path, not along
// one line. The cone is the same every frame: the first step is about the
// light's mean free path in a cumulus, and moving its sample from frame to
// frame swung a sunlit rim's brightness several-fold, a flicker the history
// could not average out.
//
// The cone never rises above the sun ray: an offset that would point up is
// laid level (cone_v points down, and only k.y > 0 moves along it). With
// the sun just under the horizon (sunset, 0.6 deg down) the lit part of a
// belly is a skin a few metres thick: the sun ray leaves the base 100 m out
// for every metre above it. Brightness there is a knife edge of the samples'
// height: lifted even ~10 m above the ray (any upward spread, 0.15 of the
// cone or more) they land deep in the deck and the bellies went dark (a
// third of T3's brightness); spread down, they leave the deck and the
// bellies turned a flat, too-bright wash, lit even with the sun above the
// base. Level samples keep T3's lit, textured undersides. The knife edge is
// also the sunset flicker (rays' jittered heights sample that skin), which
// the light march cannot smooth without moving that brightness: it is left
// to the primary march (results/T4-fix.md).
//
// Every sample reads the noise: samples from the maps alone followed the
// smooth coverage map, and the grey undersides showed its level lines as
// contour rings. There is no long sample past the cone, so the light reaches
// 630 m, like T3's five-step line. Deep in a cloud, once the light is gone
// (VC_LIGHT_OPAQUE), the rest are skipped.
fn vc_light_depth(p: vec3<f32>, sun_dir: vec3<f32>, cover: f32, high: bool, footprint: f32) -> f32 {
    // The cone's two axes across the sun ray; recomputed per call rather
    // than held through the march's loop (no measurable difference).
    let cone_ref = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(sun_dir.y) > 0.9);
    let cone_u = normalize(cross(sun_dir, cone_ref));
    let cone_v0 = cross(sun_dir, cone_u);
    let cone_v = select(cone_v0, -cone_v0, cone_v0.y > 0.0);
    var od = 0.0;
    var lt = 0.0;
    var ls = VC_LIGHT_FIRST;
    var k = vec2<f32>(1.0, 0.0);
    for (var j = 0; j < VC_LIGHT_STEPS; j = j + 1) {
        let mid = lt + ls * 0.5;
        let lp = p + sun_dir * mid + (cone_u * k.x + cone_v * max(k.y, 0.0)) * (VC_LIGHT_CONE * mid);
        // The first steps see the detail (high quality), so the small
        // billows shade each other; further out it would be lost in the long
        // steps. A level coarser: the steps outgrow a pixel.
        let with_detail = high && j < VC_LIGHT_DETAIL;
        let ld = vc_density(lp, cover, with_detail, 0.0, footprint + 1.0, 0.0);
        od = od + ld * vc_sigma() * ls;
        lt = lt + ls;
        ls = ls * VC_LIGHT_GROWTH;
        k = vec2<f32>(k.x * VC_LIGHT_TURN.x - k.y * VC_LIGHT_TURN.y, k.x * VC_LIGHT_TURN.y + k.y * VC_LIGHT_TURN.x);
        if (od > VC_LIGHT_OPAQUE) { break; }
    }
    return od;
}

// March the slab along `dir` from `cam`, wherever the camera is: below it,
// inside it or above it. `pixel_angle` is the width of the pixel the result
// lands in, in radians: with the distance it gives each sample's footprint.
// `jitter` offsets the first step (0..1 of one); `still_jitter` replaces it
// for rays that enter the band beyond VC_STILL_JITTER_FROM.
fn vc_march(cam: vec3<f32>, dir: vec3<f32>, sun_dir: vec3<f32>, cover: f32,
            sun_rad: vec3<f32>, ambient: vec3<f32>, jitter: f32, still_jitter: f32,
            pixel_angle: f32) -> VcResult {
    var res: VcResult;
    res.scattered = vec3<f32>(0.0);
    res.transmittance = 1.0;
    res.depth = 0.0;
    res.entry = VC_NO_ENTRY;
    let thick = u.volume.y;
    // Only the part of the band the weather fills: a thin layer high in a
    // deep band is entered nearer and left sooner.
    let base = vc_base() + thick * u.weather.x;
    let top = vc_base() + thick * u.weather.y;
    if (top <= base) { return res; }
    // Cloud is drawn to VC_DRAW_RADIUS of horizontal distance round the
    // camera, fading out before it (cloud_layer.wgsl): that bounds every
    // ray, the level ones too, without cutting any to a fixed stretch.
    let span = vc_layer_span(cam, dir, base, top, VC_DRAW_RADIUS);
    let flat = length(dir.xz);
    res.entry = span.x;
    let t0 = span.x;
    let t1 = span.y;
    if (t1 <= t0) { return res; }

    let high = vc_high_quality();
    let dt_coarse = clamp((t1 - t0) / select(VC_COARSE_STEPS_LOW, VC_COARSE_STEPS, high), 20.0, 120.0);
    let cos_t = dot(dir, sun_dir);
    // Far rays keep a still offset (Nubis 2023): a distant cloud is a few
    // history pixels whose steps are long, and a new offset every frame
    // swung each of them more than the history's box could tell from a
    // real change. Held, the offset's banding is a fixed per-pixel pattern
    // the blue noise has already broken up, and the history keeps it steady.
    var t = t0 + dt_coarse * select(jitter, still_jitter, t0 > VC_STILL_JITTER_FROM);
    var fine = false;
    var empty_run = 0;
    var weight = 0.0;
    for (var i = 0; i < VC_MAX_ITER; i = i + 1) {
        if (t >= t1) { break; }
        let p = cam + dir * t;
        let dt_fine = clamp(t * 0.006, select(VC_FINE_MIN_LOW, VC_FINE_MIN, high), select(VC_FINE_MAX_LOW, VC_FINE_MAX, high));
        let dt_probe = max(dt_coarse, t * VC_COARSE_GROW);
        let footprint = log2(max(max(t, 1.0) * pixel_angle, select(dt_probe, dt_fine, fine)));
        if (!fine) {
            if (vc_density(p, cover, false, vc_probe_margin(high), footprint, 0.0) > 0.0) {
                // Back up one probe and walk the cloud finely from there.
                fine = true;
                empty_run = 0;
                t = max(t - dt_probe, t0);
            } else {
                t = t + dt_probe;
            }
            continue;
        }
        let dt = dt_fine;
        // The edge filtered over the pixel, not the step: the jitter and the
        // history already spread the step's samples along the ray.
        let d = vc_density(p, cover, true, 0.0, footprint, max(t, 1.0) * pixel_angle) * vc_draw_fade(t * flat);
        if (d > 0.0) {
            empty_run = 0;
            // Optical depth toward the sun: the cloud's own shadow.
            let od = vc_light_depth(p, sun_dir, cover, high, footprint);
            // Multiple scattering (Wrenninge): octaves that reach further into
            // the cloud with less light and a broader phase.
            var sun_s = 0.0;
            var a = 1.0;
            var b = 1.0;
            var c = 1.0;
            for (var k = 0; k < 3; k = k + 1) {
                sun_s = sun_s + a * vc_phase(cos_t, c) * exp(-od * b);
                a = a * 0.4;
                b = b * 0.5;
                c = c * 0.5;
            }
            let sigma = d * vc_sigma();
            // Powder: the dark edges of a cloud seen away from the sun.
            let powder = mix(1.0 - exp(-sigma * 60.0), 1.0, 0.5 + 0.5 * cos_t);
            let h = clamp((p.y - base) / thick, 0.0, 1.0);
            // Sky light: the underside sees the dark ground, the top the sky.
            // Creases (high quality): less sky reaches a point with cloud
            // above it, which shades the folds between billows and the
            // bellies under them instead of lighting them all alike.
            var occ = 1.0;
            if (high) {
                let above = vc_density(p + vec3<f32>(0.0, VC_AO_PROBE, 0.0), cover, false, 0.0, footprint + 2.0, 0.0);
                occ = exp(-above * vc_ao());
            }
            let lum = sun_rad * sun_s * powder + ambient * mix(0.2, 1.0, h) * occ;
            // Energy-conserving step (Hillaire): what this step scatters is
            // what it takes out of the ray.
            let step_t = exp(-sigma * dt);
            let absorbed = res.transmittance * (1.0 - step_t);
            res.scattered = res.scattered + lum * absorbed;
            res.depth = res.depth + t * absorbed;
            weight = weight + absorbed;
            res.transmittance = res.transmittance * step_t;
            if (res.transmittance < 0.02) { break; }
        } else {
            empty_run = empty_run + 1;
            if (empty_run >= VC_EMPTY_RUN) { fine = false; }
        }
        t = t + dt;
    }
    if (weight > 0.0) { res.depth = res.depth / weight; }
    return res;
}

struct SkyOut {
    @location(0) color: vec4<f32>,
    @location(1) material: vec2<f32>,
    @location(2) velocity: vec2<f32>,
    @location(3) albedo: vec4<f32>,
};

const CLOUD_SHADE_GREY: vec3<f32> = vec3<f32>(0.62, 0.66, 0.76);

// The light on the clouds, shared by the flat deck and the volume.
struct CloudTerms {
    daylight: f32,
    // The sunlight's colour at the deck, brightened, 0 once the sun is down.
    sun_col: vec3<f32>,
    // The light on a cloud's shaded side.
    shade: vec3<f32>,
};

fn cloud_terms(sun_dir: vec3<f32>) -> CloudTerms {
    var t: CloudTerms;
    // Lit from above by what is left of the day: at dusk and at night every
    // cloud is dark, not only the overcast ceiling below (broken cloud kept
    // its daytime brightness and glowed against the night sky).
    t.daylight = mix(0.12, 1.0, smoothstep(-0.25, 0.1, sun_dir.y));
    // Low sun: the shaded side takes the sky's light and the sunlit side
    // the sunlight's colour, added on top. A high sun (dusk = 0) gives
    // exactly the day's mix of white puffs and cool grey shade.
    let dusk = 1.0 - smoothstep(0.05, 0.35, sun_dir.y);
    let sun_tint = mix(vec3<f32>(1.0), cloud_sun_tint(sun_dir, u.cloud.y), dusk);
    // Brighten the reddened sunlight to the square root of its luminance:
    // the transmittance alone turns sunset clouds dull brown rather than
    // the glowing orange the eye sees against a darkening sky, and the
    // root still falls to 0 as the sun leaves the deck.
    let tint_lum = dot(sun_tint, vec3<f32>(0.2126, 0.7152, 0.0722));
    // A sun below the deck's horizon (it dips under 1 degree from a few
    // hundred metres up) lights nothing; the transmittance LUT alone still
    // returns light for it, which lit night clouds white.
    let sun_up = smoothstep(-0.03, 0.0, sun_dir.y);
    t.sun_col = sun_tint / sqrt(max(tint_lum, 1e-6)) * sun_up;
    // Slightly brighter than the sky behind; the floor keeps a faint
    // night deck rather than holes cut out of the dark.
    let sky_shade = max(cloud_sky_ambient(sun_dir) * u.intensity.x * 1.2, CLOUD_SHADE_GREY * 0.03);
    t.shade = mix(CLOUD_SHADE_GREY * t.daylight, sky_shade, dusk);
    return t;
}

fn vc_ndc_to_uv(ndc: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
}

// Which history pixel march texel `m` renders on frame `frame`: one of each
// pair along a row, the other one the next frame, offset row by row, a
// checkerboard that covers every history pixel once every two frames (RDR2
// slide 51). The old scheme marched one pixel of each 4x4 block of a
// full-resolution history a frame: each pixel was fresh only every sixteen
// frames, and fifteen in sixteen of the screen were history or a stretch of
// samples 4 pixels apart (blocky edges, trails, flicker).
fn vc_checker_px(m: vec2<i32>, frame: f32) -> vec2<i32> {
    let f = i32(frame);
    return vec2<i32>(m.x * 2 + ((m.y + f) & 1), m.y);
}

// History pixel `px` was marched on frame `frame` (vc_checker_px).
fn vc_fresh(px: vec2<i32>, frame: f32) -> bool {
    return ((px.x + px.y + i32(frame)) & 1) == 0;
}

// Which screen pixel of its grid pixel's 2x2 a ray lands on, on frame
// `frame`: a grid pixel is fresh every other frame, and on its successive
// fresh frames its ray visits all four (diagonals first, so consecutive rays
// land far apart).
fn vc_sub_px(frame: f32) -> vec2<i32> {
    var order = array<vec2<i32>, 4>(vec2<i32>(0, 0), vec2<i32>(1, 1), vec2<i32>(1, 0), vec2<i32>(0, 1));
    return order[(u32(frame) >> 1u) & 3u];
}

// The blue-noise tile at a pixel (wrapping).
fn vc_blue_noise(px: vec2<i32>) -> f32 {
    return textureLoad(cloud_blue_noise_tex, vec2<u32>(px) % vec2<u32>(VC_BLUE_NOISE_SIZE), 0).r;
}

// --- Cloud shadow map ----------------------------------------------------------
//
// The ground's cloud shadow (`cloud_shadow_from_map`, common/clouds.wgsl). Each
// texel is a point on the base of the cloud band, CLOUD_SHADOW_EXTENT metres
// across the map round `u.displace.zw`; it marches up the sun ray through the
// band and keeps the transmittance. The same density as the clouds on screen,
// noise and displacement included, so each shadow has its cloud overhead; the
// fine detail is left out, as in the clouds' own light march. The coverage map
// alone is kilometres across and smooth: its shadow was an even dimming, the
// separate puffs being the noise's.
const CLOUD_SHADOW_EXTENT: f32 = 8000.0;
// Texels a side (volumetric_clouds::SHADOW_MAP_SIZE): 31 m each.
const CLOUD_SHADOW_SIZE: f32 = 256.0;
const CLOUD_SHADOW_STEPS: i32 = 16;

@fragment
fn cloud_shadow_fs(in: VsOut) -> @location(0) vec4<f32> {
    let sun_dir = normalize(sun_u.sun.xyz);
    if (sun_dir.y <= 0.02) { return vec4<f32>(1.0); }
    // The ground reads uv = 0.5 + (xz - centre) / extent: v grows with z,
    // down the rows, while ndc y grows up them.
    let uv = vec2<f32>(in.ndc.x * 0.5 + 0.5, 0.5 - in.ndc.y * 0.5);
    let base_xz = u.displace.zw + (uv - 0.5) * CLOUD_SHADOW_EXTENT;
    // Through the part of the band the weather fills (the march's span),
    // along the sun ray that leaves this point of the base. The map's 8 km
    // square lies inside the draw radius, so every texel sees the whole band.
    let span = u.weather.y - u.weather.x;
    if (span <= 0.0) { return vec4<f32>(1.0); }
    let start = vec3<f32>(base_xz.x, vc_base(), base_xz.y) + sun_dir * (u.volume.y * u.weather.x / sun_dir.y);
    let step = u.volume.y * span / sun_dir.y / f32(CLOUD_SHADOW_STEPS);
    // The noise read at the texel's footprint or the step, whichever is wider.
    let texel = CLOUD_SHADOW_EXTENT / CLOUD_SHADOW_SIZE;
    let footprint = log2(max(texel, step));
    let cover = u.intensity.z;
    var od = 0.0;
    for (var i = 0; i < CLOUD_SHADOW_STEPS; i = i + 1) {
        let p = start + sun_dir * ((f32(i) + 0.5) * step);
        od = od + vc_density(p, cover, false, 0.0, footprint, 0.0) * vc_sigma() * step;
    }
    return vec4<f32>(exp(-od), 0.0, 0.0, 1.0);
}

struct CloudMarchOut {
    @location(0) color: vec4<f32>,
    @location(1) depth: f32,
};

// The most rays a reference pixel takes (volumetric_clouds::MAX_REFERENCE_RAYS).
const VC_MAX_REFERENCE_RAYS: u32 = 64u;

// Before the scene pass: march the volume for half the history's pixels, a
// checkerboard (this target is half the history's width; vc_checker_px).
// For the converged reference
// (u.quality.w rays) the target is the history's size and every pixel takes
// that many rays spread over it, averaged: no history, nothing left to
// converge, so the normal march can be measured against it.
@fragment
fn cloud_march_fs(in: VsOut) -> CloudMarchOut {
    let sun_dir = normalize(sun_u.sun.xyz);
    // One pixel here in NDC (y falls as the row rises, so dpdy is negative,
    // as a step down the rows should be).
    let pixel_ndc = vec2<f32>(dpdx(in.ndc.x), dpdy(in.ndc.y));
    let rays = u32(u.quality.w);
    if (rays > 0u) {
        // `right` is scaled by tan(fovx/2), so NDC times its length is the
        // angle: a whole pixel, as each ray covers one.
        let pixel_angle = abs(pixel_ndc.x) * length(u.right.xyz);
        let bn = vc_blue_noise(vec2<i32>(in.clip_pos.xy));
        var color = vec4<f32>(0.0);
        var depth = 0.0;
        var hits = 0.0;
        let n = min(rays, VC_MAX_REFERENCE_RAYS);
        for (var i = 0u; i < n; i = i + 1u) {
            // Halton (2, 3) over the pixel, and the step offsets spread
            // evenly over 0..1 from the pixel's blue noise.
            var h = vec2<f32>(0.0);
            var f = vec2<f32>(0.5, 1.0 / 3.0);
            var k = vec2<u32>(i + 1u, i + 1u);
            for (var d = 0; d < 7; d = d + 1) {
                h = h + f * vec2<f32>(k % vec2<u32>(2u, 3u));
                k = k / vec2<u32>(2u, 3u);
                f = f / vec2<f32>(2.0, 3.0);
            }
            let ndc = in.ndc + (h - 0.5) * pixel_ndc;
            let dir = normalize(u.forward.xyz + ndc.x * u.right.xyz + ndc.y * u.up.xyz);
            let jit = fract(bn + f32(i) * 0.618034);
            let ray = vc_march_ray(dir, sun_dir, jit, jit, pixel_angle);
            color = color + ray.color;
            if (ray.depth > 0.0) {
                depth = depth + ray.depth;
                hits = hits + 1.0;
            }
        }
        var out: CloudMarchOut;
        out.color = color / f32(n);
        out.depth = select(0.0, depth / max(hits, 1.0), hits > 0.0);
        return out;
    }
    // The quarter-resolution grid pixel this texel marches this frame (half
    // of them, a checkerboard; a texel here is two grid pixels wide and one
    // high), and the screen pixel of its 2x2 the ray lands on (each in turn
    // on the grid pixel's successive fresh frames: a ray every eight frames
    // for each screen pixel of the history).
    let q = vc_checker_px(vec2<i32>(in.clip_pos.xy), u.intensity.w);
    let p = q * 2 + vc_sub_px(u.intensity.w);
    let px_ndc = vec2<f32>(abs(pixel_ndc.x) * 0.25, pixel_ndc.y * 0.5);
    // Each ray takes its own point in its screen pixel and its own start
    // offset along the march, fresh every frame (RDR2 slide 51): blue noise
    // at the screen pixel, so the box the resolve builds from neighbouring
    // rays spans the whole range of offsets instead of clumps of similar
    // ones, stepped each frame by a low-discrepancy sequence (golden ratio;
    // R2 for the 2D point) so a pixel's successive rays spread evenly. White
    // noise from a hash clumped into speckle; interleaved gradient noise
    // hatched the edges.
    let f = u.intensity.w;
    let bn = vec3<f32>(vc_blue_noise(p), vc_blue_noise(p + vec2<i32>(23, 41)), vc_blue_noise(p + vec2<i32>(47, 13)));
    let jitter = fract(bn.x + f * 0.618034);
    let sub = fract(bn.yz + f * vec2<f32>(0.7548777, 0.5698403)) - 0.5;
    let ndc = vec2<f32>(-1.0, 1.0) + (vec2<f32>(p) + 0.5 + sub) * px_ndc;
    let dir = normalize(u.forward.xyz + ndc.x * u.right.xyz + ndc.y * u.up.xyz);
    // A screen pixel; `right` is scaled by tan(fovx/2), so NDC times its
    // length is the angle.
    let pixel_angle = px_ndc.x * length(u.right.xyz);
    return vc_march_ray(dir, sun_dir, jitter, bn.x, pixel_angle);
}

// Aerial perspective over what lies `d` metres from the camera along `dir`
// (Hillaire 2016 sec 5.9.1: applied at the clouds' mean distance), from the
// sky's own LUTs, so far cloud takes the haze the sky itself shows there.
struct VcAerial {
    transmittance: vec3<f32>,  // from the camera to the point
    inscatter: vec3<f32>,      // light the air scatters toward the camera before it
};

fn vc_aerial(cam_y: f32, dir: vec3<f32>, d: f32) -> VcAerial {
    var out: VcAerial;
    // In km, from the sky's camera (GROUND_R + 0.5 km, as the sky-view LUT
    // has it) raised by the camera's own height.
    let r_c = GROUND_R + 0.5 + max(cam_y, 0.0) * 0.001;
    let dk = max(d, 0.0) * 0.001;
    let mu = dir.y;
    let r_p = sqrt(r_c * r_c + dk * dk + 2.0 * r_c * mu * dk);
    let mu_p = clamp((r_c * mu + dk) / r_p, -1.0, 1.0);
    // The LUT holds the transmittance to the top of the atmosphere: the
    // stretch between the two points is the ratio of the two looked up along
    // the upward ray (a downward one reversed).
    var t: vec3<f32>;
    if (mu >= 0.0) {
        t = sample_transmittance(r_c, mu) / max(sample_transmittance(r_p, mu_p), vec3<f32>(1e-6));
    } else {
        t = sample_transmittance(r_p, -mu_p) / max(sample_transmittance(r_c, -mu), vec3<f32>(1e-6));
    }
    t = clamp(t, vec3<f32>(0.0), vec3<f32>(1.0));
    // The light scattered in before the point: the sky's radiance along the
    // ray (all the way out) times the share of the ray's extinction that lies
    // before the point, (1 - T) / (1 - T to the top), as if each stretch of
    // air sent the same light per unit of extinction. Below the horizon, the
    // horizon ring the sky draws there (sky_fs).
    let sky_dir = normalize(vec3<f32>(dir.x, max(dir.y, 0.012), dir.z));
    let sky = textureSampleLevel(sky_view_lut, lut_samp, dir_to_sky_uv(sky_dir), 0.0).rgb * u.intensity.x;
    let t_sky = sample_transmittance(r_c, sky_dir.y);
    let share = clamp((1.0 - t) / max(1.0 - t_sky, vec3<f32>(1e-4)), vec3<f32>(0.0), vec3<f32>(1.0));
    out.transmittance = t;
    out.inscatter = sky * share;
    return out;
}

// One ray of the march toward `dir`, with the deck past the marched range
// and the aerial perspective folded in.
fn vc_march_ray(dir: vec3<f32>, sun_dir: vec3<f32>, jitter: f32, still_jitter: f32, pixel_angle: f32) -> CloudMarchOut {
    let cam = vc_cam();
    let cover = u.intensity.z;
    let terms = cloud_terms(sun_dir);
    // A cumulus' shaded side and belly are lit by the blue sky dome: bluer
    // than the flat deck's grey (reference photos put blue/red near 1.2).
    let ambient = terms.shade * vec3<f32>(0.9, 0.97, 1.12) * vc_ambient();
    let vc = vc_march(cam, dir, sun_dir, cover, terms.sun_col * terms.daylight * vc_sun(), ambient, jitter,
        still_jitter, pixel_angle);
    // Seen from under the band, the deck past the marched range (and where a
    // ray ends on the ground before reaching it, under the horizon ring the
    // sky draws there) is filled by its mean look: clear under fair weather,
    // the deck's own grey under a closing one, so an overcast reaches the
    // horizon instead of leaving a strip of blue below it. The aerial
    // perspective then hazes it like any far cloud. From inside or above the
    // band the rays that miss it look into clear sky.
    let closed = smoothstep(0.55, 0.95, cover);
    let base = vc_base();
    var fill = 0.0;
    var fill_depth = 0.0;
    if (cam.y < base) {
        // Ramped by where the ray enters the band, horizontally, as the
        // clouds fade. Hazed as if no further than where the planet's curve
        // would hide the base (sqrt(2 R h), ~118 km): the flat band's entry
        // runs to infinity at the horizon, past where the LUTs make sense.
        let fill_radius = vc.entry * length(dir.xz);
        fill = 1.0 - vc_draw_fade(fill_radius);
        fill_depth = min(vc.entry, sqrt(2000.0 * GROUND_R * (base - cam.y)));
    }
    let keep = 1.0 - fill;
    let color = keep * vc.scattered + fill * closed * terms.shade;
    let transmittance = keep * vc.transmittance + fill * (1.0 - closed);
    // The haze at the mean distance of what the ray sees, each part
    // weighted by how much of the sky behind it hides.
    let w_cloud = keep * (1.0 - vc.transmittance);
    let w_fill = fill * closed;
    let depth = (w_cloud * vc.depth + w_fill * fill_depth) / max(w_cloud + w_fill, 1e-6);
    let air = vc_aerial(cam.y, dir, depth);
    // What the sky pass shows is sky * a + rgb: the cloud seen through the
    // air before it, and that air's own light where the cloud hides the sky
    // (the sky-view radiance already holds it where the sky shows through).
    var out: CloudMarchOut;
    out.color = vec4<f32>(air.transmittance * color + (1.0 - transmittance) * air.inscatter, transmittance);
    out.depth = vc.depth;
    return out;
}

fn vc_luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

// The space the history is compared in: rgb tonemapped by its luminance
// (c / (1 + L)) and turned into YCoCg, alpha as is. In raw HDR the rims lit
// by a low sun (the phase lobe makes them ~10x the body) dominated the
// neighbourhood box and swung it from frame to frame. Inverse: vc_from_clip.
fn vc_to_clip(c: vec4<f32>) -> vec4<f32> {
    let rgb = max(c.rgb, vec3<f32>(0.0));
    let t = rgb / (1.0 + vc_luma(rgb));
    return vec4<f32>(
        dot(t, vec3<f32>(0.25, 0.5, 0.25)),
        dot(t, vec3<f32>(0.5, 0.0, -0.5)),
        dot(t, vec3<f32>(-0.25, 0.5, -0.25)),
        c.a);
}

fn vc_from_clip(v: vec4<f32>) -> vec4<f32> {
    let t = max(vec3<f32>(v.x + v.y - v.z, v.x + v.z, v.x - v.y - v.z), vec3<f32>(0.0));
    // t = c / (1 + L(c)) gives L(t) = L / (1 + L), so c = t / (1 - L(t)).
    return vec4<f32>(t / max(1.0 - vc_luma(t), 1e-3), v.a);
}

// How far `h` lies outside the box (`centre` +- `extent`), in box
// half-widths: at most 1 inside it. Clipping is
// `centre + (h - centre) / max(m, 1)`, which moves the history toward the
// box centre (Playdead's clip) instead of clamping each channel apart,
// which shifts its hue.
fn vc_box_distance(h: vec4<f32>, centre: vec4<f32>, extent: vec4<f32>) -> f32 {
    let units = abs(h - centre) / max(extent, vec4<f32>(1e-4));
    return max(max(units.x, units.y), max(units.z, units.w));
}

// The history pixel `uv` falls in, for a history of `size`.
fn vc_uv_px(uv: vec2<f32>, size: vec2<f32>) -> vec2<i32> {
    return clamp(vec2<i32>(floor(uv * size)), vec2<i32>(0), vec2<i32>(size) - 1);
}

// Two cloud distances (m) belong to the same layer of cloud: within
// vc_layer_spread() octaves of each other. No cloud (0) goes with any: a
// cloud's edge is its own cloud and the sky beside it.
fn vc_same_layer(a: f32, b: f32) -> bool {
    return a <= 0.0 || b <= 0.0 || abs(log2(a / b)) < vc_layer_spread();
}

// Where the world point `depth` m along `dir` from `cam` lay on last frame's
// screen (uv; off screen is outside 0..1). The wind has carried the cloud on
// since, so the point steps back by the drift: the camera's move alone
// fetched the sky a drifting cloud had just covered, a trail behind every
// cloud. No cloud (0) is taken as infinitely far: the camera's turn alone.
fn vc_reproject(cam: vec3<f32>, dir: vec3<f32>, depth: f32) -> vec2<f32> {
    let dist = select(depth, 1.0e6, depth <= 0.0);
    let world = cam + dir * dist - vec3<f32>(vc_t.drift.x, 0.0, vc_t.drift.y);
    let v = world - vec3<f32>(vc_t.prev_right.w, vc_t.prev_up.w, vc_t.prev_forward.w);
    let z = dot(v, vc_t.prev_forward.xyz);
    if (z <= 0.0) { return vec2<f32>(-1.0); }
    let pr = vc_t.prev_right.xyz;
    let pu = vc_t.prev_up.xyz;
    return vc_ndc_to_uv(vec2<f32>(dot(v, pr) / (dot(pr, pr) * z), dot(v, pu) / (dot(pu, pu) * z)));
}

struct VcRay {
    color: vec4<f32>,
    depth: f32,
};

// This frame's ray of quarter-resolution grid pixel `q` (march texel
// (q.x / 2, q.y)), clamped to the grid.
fn vc_ray(q: vec2<i32>, mmax: vec2<i32>) -> VcRay {
    let at = clamp(vec2<i32>(q.x >> 1u, q.y), vec2<i32>(0), mmax);
    return VcRay(textureLoad(vc_raw, at, 0), textureLoad(vc_raw_depth, at, 0).r);
}

// Grid pixel `q` this frame: its own ray if it was marched, else its four
// marched sides averaged (their nearest cloud for the distance).
fn vc_grid_ray(q: vec2<i32>, mmax: vec2<i32>, frame: f32) -> VcRay {
    if (vc_fresh(q, frame)) { return vc_ray(q, mmax); }
    var c = vec4<f32>(0.0);
    var d = 0.0;
    for (var k = 0; k < 4; k = k + 1) {
        let o = select(vec2<i32>(select(-1, 1, k == 1), 0), vec2<i32>(0, select(-1, 1, k == 3)), k >= 2);
        let r = vc_ray(q + o, mmax);
        c = c + 0.25 * r.color;
        if (r.depth > 0.0 && (d <= 0.0 || r.depth < d)) { d = r.depth; }
    }
    return VcRay(c, d);
}

// This frame's clouds at screen pixel `px`, from the quarter-resolution
// grid: RDR2's 4-tap upscale (slide 55), the four grid pixels round it,
// bilinear, but only those at the distance of the nearest one
// (vc_same_layer), so a near cloud's edge over a far one does not take on a
// halo of the far one. Not dithered: RDR2 picks one of the four at random,
// which only TAA on the clouds can smooth, and that flickered 4-6x as much.
// Every grid pixel is at most a frame old (vc_grid_ray), so this is the
// picture for pixels whose history is gone or moving.
fn vc_estimate(px: vec2<i32>, mmax: vec2<i32>, frame: f32) -> VcRay {
    // This frame's rays all landed on screen pixel vc_sub_px of their grid
    // pixel's 2x2 (and a filled pixel's four sides average to the same
    // place), not on the grid pixel's centre: read at the grid point where
    // they lie, or the estimate shifts by half a pixel, a different way
    // every frame.
    let sp = vec2<f32>(px - vc_sub_px(frame)) * 0.5;
    let base = vec2<i32>(floor(sp));
    let f = sp - floor(sp);
    var cs: array<vec4<f32>, 4>;
    var ds: array<f32, 4>;
    var ws: array<f32, 4>;
    var best = 0;
    for (var k = 0; k < 4; k = k + 1) {
        let o = vec2<i32>(k & 1, k >> 1u);
        let t = vc_grid_ray(base + o, mmax, frame);
        cs[k] = t.color;
        ds[k] = t.depth;
        let wo = select(1.0 - f, f, o == vec2<i32>(1));
        ws[k] = wo.x * wo.y;
        if (ws[k] > ws[best]) { best = k; }
    }
    let d_ref = ds[best];
    var c = vec4<f32>(0.0);
    var w = 0.0;
    var d = 0.0;
    for (var k = 0; k < 4; k = k + 1) {
        let t = VcRay(cs[k], ds[k]);
        if (vc_same_layer(t.depth, d_ref)) {
            c = c + t.color * ws[k];
            w = w + ws[k];
            if (t.depth > 0.0 && (d <= 0.0 || t.depth < d)) { d = t.depth; }
        }
    }
    return VcRay(c / max(w, 1e-6), d);
}

// Bicubic (Catmull-Rom) fetch from five bilinear taps (Jimenez, Karis). The
// history is re-read at a fractional position every frame for some twenty
// frames: a bilinear fetch blurs a little each time and the blurs compound
// into a smear whenever the camera moves; Catmull-Rom keeps it sharp. Its
// negative lobes can ring below zero: the result is clamped, and alpha
// (a transmittance) kept within 0..1.
fn vc_sample_catmull_rom(tex: texture_2d<f32>, uv: vec2<f32>) -> vec4<f32> {
    let size = vec2<f32>(textureDimensions(tex));
    let sp = uv * size;
    let tc = floor(sp - 0.5) + 0.5;
    let f = sp - tc;
    let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    let w3 = f * f * (-0.5 + 0.5 * f);
    let w12 = w1 + w2;
    let t0 = (tc - 1.0) / size;
    let t3 = (tc + 2.0) / size;
    let t12 = (tc + w2 / w12) / size;
    var r = textureSampleLevel(tex, vc_samp, vec2<f32>(t12.x, t0.y), 0.0) * (w12.x * w0.y);
    r = r + textureSampleLevel(tex, vc_samp, vec2<f32>(t0.x, t12.y), 0.0) * (w0.x * w12.y);
    r = r + textureSampleLevel(tex, vc_samp, t12, 0.0) * (w12.x * w12.y);
    r = r + textureSampleLevel(tex, vc_samp, vec2<f32>(t3.x, t12.y), 0.0) * (w3.x * w12.y);
    r = r + textureSampleLevel(tex, vc_samp, vec2<f32>(t12.x, t3.y), 0.0) * (w12.x * w3.y);
    let wsum = w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y;
    let c = r / wsum;
    return vec4<f32>(max(c.rgb, vec3<f32>(0.0)), clamp(c.a, 0.0, 1.0));
}

// The resolved clouds at `uv`, bicubic, clamped to the four texels it lies
// between. Catmull-Rom overshoots at an edge: in the resolve, which re-reads
// the history every frame, the repeats grew single pixels into specks; in
// the sky's upsample, the overshoot in the transmittance left a dark rim
// round partly covered edges and, channel by channel, coloured fringes.
fn vc_sample_history(uv: vec2<f32>) -> vec4<f32> {
    let hist_size = vec2<i32>(textureDimensions(vc_hist));
    let base_px = vec2<i32>(floor(uv * vec2<f32>(hist_size) - 0.5));
    var near_lo = vec4<f32>(1e9);
    var near_hi = vec4<f32>(-1e9);
    for (var k = 0; k < 4; k = k + 1) {
        let at = clamp(base_px + vec2<i32>(k & 1, k >> 1u), vec2<i32>(0), hist_size - 1);
        let c = textureLoad(vc_hist, at, 0);
        near_lo = min(near_lo, c);
        near_hi = max(near_hi, c);
    }
    return clamp(vc_sample_catmull_rom(vc_hist, uv), near_lo, near_hi);
}

// Full resolution, after the march: update the history. One screen pixel
// in eight has a ray this frame (the one its grid pixel's ray landed on,
// vc_sub_px) and averages it in; the others keep their history. Either way
// the history is fetched where this pixel's cloud was on screen last frame,
// at its own cloud's distance (a near cloud never moves with a far one), and
// compared with a box of this frame's rays nearby at that distance, in
// vc_to_clip's space. RDR2 keeps its history at the quarter resolution it
// marches at; upscaled, that capped every view's error above the bar (the
// converged reference itself, downsampled and upscaled, scored 1.83 at
// sunset), so the rays build a full-resolution history instead.
//
// A history inside the box, or a little outside it (the rays' noise), is
// kept as is; snapping it into the box every frame snapped cloud edges to
// the rays' jitter (flicker). One well outside (a view that opened up, a
// cloud that changed) is pulled in, more the further out it lies. The fresh
// pixel averages its ray in as one of the samples its history holds
// (vc_conf), a running mean down to the settled weight.
@fragment
fn cloud_resolve_fs(in: VsOut) -> VcResolveOut {
    let px = vec2<i32>(in.clip_pos.xy);
    // The converged reference: the march's own pixels, which are the history's.
    if (u.quality.w > 0.5) { return VcResolveOut(textureLoad(vc_raw, px, 0), 0.0, textureLoad(vc_raw_depth, px, 0).r); }
    let hsize = vec2<f32>(textureDimensions(vc_hist));
    let mmax = vec2<i32>(textureDimensions(vc_raw)) - 1;
    let q = px / 2;
    let qfresh = vc_fresh(q, vc_t.params.x);
    let fresh = qfresh && all((px & vec2<i32>(1)) == vc_sub_px(vc_t.params.x));
    let dir = normalize(u.forward.xyz + in.ndc.x * u.right.xyz + in.ndc.y * u.up.xyz);
    let cam = vec3<f32>(u.right.w, u.up.w, u.forward.w);
    // This frame's clouds here: the ray itself on the pixel it landed on.
    // Elsewhere the 4-tap estimate, needed only where there is no history
    // (below): read for every pixel it cost a third of the resolve.
    var cur = vec4<f32>(0.0);
    var cur_depth = 0.0;
    if (fresh) {
        let r = vc_ray(q, mmax);
        cur = r.color;
        cur_depth = r.depth;
    }
    // This pixel's cloud distance: its ray's, else its history's, found
    // from the nearest cloud among this frame's rays in the grid's 3x3 (only
    // a guess where to read it). The closest depth around moved a far cloud
    // beside a near one with the near one.
    var nearest = cur_depth;
    if (!(fresh && cur_depth > 0.0)) {
        let parity3 = select(1, 0, qfresh);
        for (var y = -1; y <= 1; y = y + 1) {
            for (var x = -1; x <= 1; x = x + 1) {
                if (((x + y) & 1) != parity3) { continue; }
                let at = clamp(vec2<i32>((q.x + x) >> 1u, q.y + y), vec2<i32>(0), mmax);
                let d = textureLoad(vc_raw_depth, at, 0).r;
                if (d > 0.0 && (nearest <= 0.0 || d < nearest)) { nearest = d; }
            }
        }
    }
    let valid = vc_t.params.y > 0.5;
    var ref_depth = nearest;
    let uv0 = vc_reproject(cam, dir, ref_depth);
    let on0 = all(uv0 >= vec2<f32>(0.0)) && all(uv0 <= vec2<f32>(1.0));
    if (!(fresh && cur_depth > 0.0) && valid && on0) {
        let hist_d = textureLoad(vc_hist_depth, vc_uv_px(uv0, hsize), 0).r;
        if (hist_d > 0.0) { ref_depth = hist_d; }
    }
    let uv = vc_reproject(cam, dir, ref_depth);
    let on_screen = all(uv >= vec2<f32>(0.0)) && all(uv <= vec2<f32>(1.0));
    // No history here (sky that came into view as the camera turned): this
    // frame's picture. A ray counts as one sample, the estimate as none, so
    // the next ray replaces it.
    if (!valid || !on_screen) {
        if (!fresh) {
            let e = vc_estimate(px, mmax, vc_t.params.x);
            cur = e.color;
            cur_depth = e.depth;
        }
        return VcResolveOut(cur, select(0.0, 1.0, fresh), cur_depth);
    }
    // The box, from this frame's rays in the 5x5 of the grid round this
    // pixel's (a checkerboard: 12 or 13) at this pixel's distance, sky
    // included; from all of them if none is (a near cloud passed over a far
    // one). Re-read in the loop: an array indexed in a loop spills out of
    // registers (it cost an earlier quarter-resolution resolve 700 us at
    // 1440p).
    let parity = select(1, 0, qfresh);
    var m1 = vec4<f32>(0.0);
    var m2 = vec4<f32>(0.0);
    var lo = vec4<f32>(1e9);
    var hi = vec4<f32>(-1e9);
    var n_box = 0.0;
    for (var pass_ = 0; pass_ < 2; pass_ = pass_ + 1) {
        for (var y = -2; y <= 2; y = y + 1) {
            // Only the checkerboard's marched pixels on this row.
            for (var x = -2 + ((y + 2 + parity) & 1); x <= 2; x = x + 2) {
                let r = vc_ray(q + vec2<i32>(x, y), mmax);
                if (pass_ == 0 && !vc_same_layer(r.depth, ref_depth)) { continue; }
                let c = vc_to_clip(r.color);
                m1 = m1 + c;
                m2 = m2 + c * c;
                lo = min(lo, c);
                hi = max(hi, c);
                n_box = n_box + 1.0;
            }
        }
        if (n_box > 0.0) { break; }
    }
    m1 = m1 / n_box;
    let sigma = sqrt(max(m2 / n_box - m1 * m1, vec4<f32>(0.0)));
    // The neighbourhood's range, narrowed to 1.5 standard deviations around
    // its mean where one outlier stretches it.
    let box_lo = max(lo, m1 - 1.5 * sigma);
    let box_hi = min(hi, m1 + 1.5 * sigma);
    let centre = (box_lo + box_hi) * 0.5;
    // A floor, so a uniform patch (empty sky) still tolerates rounding.
    let extent = max((box_hi - box_lo) * 0.5, vec4<f32>(0.01));

    let hist = vc_sample_history(uv);
    let h = vc_to_clip(hist);
    let m = vc_box_distance(h, centre, extent);
    let clipped = vc_from_clip(centre + (h - centre) / max(m, 1.0));
    // How far the history moved on screen: from half a pixel a frame up the
    // view is moving (a turn), below it still (the drift of a cloud a few km
    // out is a twentieth of a pixel a frame).
    let moved = length((uv - vc_ndc_to_uv(in.ndc)) * hsize);
    let moving = smoothstep(0.1, 0.5, moved);
    // How many box half-widths out a history is still the rays' noise. Held
    // still, the reprojection (drift included) is exact and the history is
    // right unless the clouds themselves changed, while the box, from single
    // jittered rays, swings wide along bright rims: rejecting at the moving
    // tolerance there let the rays' noise through as flicker. More tolerant
    // then.
    let tol = mix(VC_TOL_STILL, 1.0, moving);
    // The fresh samples the history holds here. Each fetch of a moving
    // history resamples it, so moving caps the count where the moving
    // weight is; a history far outside the box loses it (below).
    var n = textureSampleLevel(vc_conf, vc_samp, uv, 0.0).r;
    n = min(n, mix(1.0 / vc_t.params.z - 1.0, 1.0 / vc_t.params.w - 1.0, moving));
    let reject = smoothstep(2.25 * tol, 4.5 * tol, m);
    let kept = mix(hist, clipped, reject);
    // Only a history far outside (a view that opened up) loses its count:
    // clipping at the nearer reach happens along bright rims from the rays'
    // noise alone, and restarting the count there let single rays through as
    // flicker.
    let fast = smoothstep(3.0 * tol, 6.0 * tol, m);
    n = n * (1.0 - fast);
    // The history's cloud, seen from this frame's camera.
    let kept_depth = select(0.0, ref_depth, ref_depth > 0.0 && kept.a < 0.999);
    if (!fresh) {
        // Kept, even while the view moves: leaning on this frame's estimate
        // instead (half way) took one frame's quarter-resolution rays' noise
        // with it, turning error 0.68 -> 1.82; so did taking it where the
        // history lies far outside the box (no better than the clip).
        return VcResolveOut(kept, n, kept_depth);
    }
    // A still view takes the slow weight, so each edge pixel averages many
    // sub-pixel points and settles on its partial cover. Once the history
    // moves, each fetch resamples it and a slow weight trails dark smears
    // behind clouds, so the faster one comes back (the cap on n above). In
    // between the ray is averaged in as one of n + 1: a history that just
    // stopped moving, or was seeded, converges at the running mean's pace,
    // not the settled one's.
    let weight = max(1.0 / (n + 1.0), vc_t.params.z);
    let samples = min(n + 1.0, 1.0 / vc_t.params.z - 1.0);
    let color = mix(kept, cur, weight);
    var depth = kept_depth;
    if (cur_depth > 0.0) {
        depth = select(cur_depth, mix(kept_depth, cur_depth, weight), kept_depth > 0.0 && vc_same_layer(kept_depth, cur_depth));
    } else if (color.a >= 0.999) {
        depth = 0.0;
    }
    return VcResolveOut(color, samples, depth);
}

@fragment
fn sky_fs(in: VsOut) -> SkyOut {
    // Jittered as geometry is by its projection (TAA; 0 when off), so TAA
    // averages the sky's and the clouds' edges over sub-pixel offsets like
    // any other surface's. Unjittered, TAA's unjitter shifted the sky by an
    // offset it never had. Geometry moves by -jitter in NDC (proj[2][0] times
    // view z), so this pixel shows the direction at +jitter.
    var ndc = in.ndc + u.weather.zw;
    // The volumetric clouds, marched and resolved before this pass (the
    // history is at the render's resolution). Unjittered, and with them the
    // sky behind: TAA leaves a pixel with cloud as drawn (post.rs
    // taa_cloud_pixel, the same threshold), so any jitter there would wobble
    // it every frame; the sun's disk behind a thin cloud flickered.
    var c = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    if (u.volume.x > 0.5) {
        c = vc_sample_history(vc_ndc_to_uv(in.ndc));
        if (c.a < VC_TAA_CLEAR) { ndc = in.ndc; }
    }
    let dir = normalize(u.forward.xyz + ndc.x * u.right.xyz + ndc.y * u.up.xyz);
    // Below the horizon the sky-view LUT holds the ray that ends on the planet:
    // a short, unlit path, so nearly black. A scene whose ground stops short of
    // the true horizon (every scene, seen from a few hundred metres up: the
    // horizon dips 2 degrees at 600 m when the ground mesh ends 16 km out) showed
    // that as a dark band between its last geometry and the sky. Re-sample the
    // horizon ring there instead, as the HDRI sky above does: the ground beyond
    // the mesh is haze.
    let sky_dir = normalize(vec3<f32>(dir.x, max(dir.y, 0.012), dir.z));
    let uv = dir_to_sky_uv(sky_dir);
    var radiance = textureSampleLevel(sky_view_lut, lut_samp, uv, 0.0).rgb;

    // Sun disk: if view direction is within sun_angular_radius of sun
    // direction, add the sun's radiance attenuated by atmospheric
    // transmittance toward the sun. Below the horizon (sun.y < 0) we
    // skip — sun has set, no disk.
    let sun_dir = normalize(sun_u.sun.xyz);
    let cos_to_sun = dot(dir, sun_dir);
    let cos_radius = cos(sun_u.params.x);
    if (cos_to_sun > cos_radius && sun_dir.y > -0.05) {
        let r0 = GROUND_R + 0.5;
        let t_sun = sample_transmittance(r0, sun_dir.y);
        // Limb darkening: fade toward the disk edge by params.y.
        let edge = (cos_to_sun - cos_radius) / (1.0 - cos_radius);
        let limb = mix(1.0 - sun_u.params.y, 1.0, sqrt(max(edge, 0.0)));
        // Sun radiance ~ 20 (linear) at unit intensity; t_sun colours it.
        let sun_radiance = vec3<f32>(20.0) * sun_u.sun.w * limb * t_sun;
        radiance = radiance + sun_radiance;
    }

    radiance = radiance * u.intensity.x;

    // Procedural cloud layer, composited over the scaled sky radiance. Cloud
    // colour is absolute HDR (puffy white in sun, cool grey in shadow) so the
    // clouds read brighter than the sky behind them regardless of env intensity.
    //
    // The deck is sampled in WORLD space from the camera's actual position, so
    // the cloud overhead is the one whose shadow the ground is sampling. It also
    // means the clouds now hold still as the player walks under them, instead of
    // sliding along pinned to the camera.
    let cam = vec3<f32>(u.right.w, u.up.w, u.forward.w);
    let cover = u.intensity.z;

    let terms = cloud_terms(sun_dir);
    let daylight = terms.daylight;
    let sun_col = terms.sun_col;
    let shade = terms.shade;
    let shade_grey = CLOUD_SHADE_GREY;

    if (u.volume.x > 0.5) {
        // The sky behind is dimmed by the clouds' transmittance and their
        // light added. Bicubic, which is exact on pixel centres and keeps an
        // edge sharp if the sizes ever differ.
        radiance = radiance * c.a + c.rgb;
    } else {
    let cc = cloud_cover_view_weather(cam, dir, sun_dir, u.wind.xy, u.intensity.y, u.cloud, cover);
    if (cc.x > 0.0) {
        let lit = cc.y * cc.y;
        let sunlit = (vec3<f32>(2.6, 2.5, 2.35) - shade_grey) * sun_col * daylight;
        var cloud_col = shade + sunlit * lit;
        // A closing sky stops being sunlit puffs: the deck thickens, the sun
        // no longer reaches its underside, and what is seen from below is a
        // grey ceiling, darkest where it is densest.
        let closed = smoothstep(0.45, 0.95, cover);
        if (closed > 0.0) {
            // The same field at a lower cover picks out where the deck is
            // thickest: those cores are the dark bellies of an overcast, and
            // the thinner cloud between them is where the light comes through.
            let core = cloud_cover_view_weather(
                cam, dir, sun_dir, u.wind.xy, u.intensity.y, u.cloud, cover - 0.38).x;
            // `daylight` (above) darkens it too: it read as a grey day sky over a night city.
            // Its sunlit top is out of sight; the dusk reaches it as the colour
            // of the light coming through.
            let ceiling = mix(vec3<f32>(1.30, 1.34, 1.42), vec3<f32>(0.46, 0.49, 0.56), core)
                * mix(0.9, 1.2, lit) * daylight * mix(vec3<f32>(1.0), sun_col, 0.6);
            cloud_col = mix(cloud_col, ceiling, closed);
        }
        radiance = mix(radiance, cloud_col, cc.x);
    }
    }

    // EN-005 Phase 4 — sub-LSB dither to break up the banding that
    // Rgba16Float storage produces in low-frequency regions like the
    // zenith (where sky color changes < 1 lsb across many pixels).
    // Half an lsb either way, relative: a half float's lsb is 2^-10 of
    // the value. The old dither added a fixed 1/1024 from a hash linear
    // in x and y; in a dark dusk sky that was many lsbs, exposure lifted
    // it, and its low bits repeated along diagonals: visible stripes.
    if (u.quality.y > 0.5) {
        radiance = vc_debug_view(radiance, in.ndc, cam, dir);
    }

    let dither = vc_pixel_noise(vec2<u32>(in.clip_pos.xy)) - 0.5;
    radiance = radiance * (1.0 + dither * (1.0 / 1024.0));

    var out: SkyOut;
    out.color = vec4<f32>(radiance, 1.0);
    out.material = vec2<f32>(0.0, 0.0);
    out.velocity = vc_sky_velocity(in.ndc);
    out.albedo = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    return out;
}

// The sky's motion, in geometry's convention (core.rs): current minus last
// frame's NDC, halved, with the jitter cancelled (both unjittered here), so a
// still camera gives exactly 0. The sky is at infinity: the camera's turn
// alone moves it. Last frame's basis is the cloud history's (vc_t), which the
// cloud passes hold for this whole frame. Zero before there is one.
fn vc_sky_velocity(ndc: vec2<f32>) -> vec2<f32> {
    if (vc_t.params.y < 0.5) { return vec2<f32>(0.0); }
    let dir = u.forward.xyz + ndc.x * u.right.xyz + ndc.y * u.up.xyz;
    let z = dot(dir, vc_t.prev_forward.xyz);
    if (z <= 1e-5) { return vec2<f32>(0.0); }
    let pr = vc_t.prev_right.xyz;
    let pu = vc_t.prev_up.xyz;
    let prev_ndc = vec2<f32>(dot(dir, pr) / (dot(pr, pr) * z), dot(dir, pu) / (dot(pu, pu) * z));
    return (ndc - prev_ndc) * 0.5;
}
"#
);

/// EN-011 — single-target reflection shader for rendering cached models
/// (trees, house, etc.) into a planar-reflection probe with a mirrored
/// view-projection. Deliberately lightweight (base colour × sun N·L + ambient,
/// alpha-cutout discard) — a water reflection doesn't need the full deferred
/// PBR/SSAO stack, and a single HDR colour target (vs the main 4-target MRT)
/// lets it draw straight into the probe RT. Group layouts are owned by the
/// renderer: g0 = dynamic per-draw model uniform, g1 = sun/ambient, g2 = the
/// scene material bind group (we only sample base colour + alpha).
pub(in crate::renderer) const REFLECT_SCENE_WGSL: &str = "
struct ReflectModelU { mvp: mat4x4<f32>, model: mat4x4<f32> };
@group(0) @binding(0) var<uniform> u: ReflectModelU;

struct ReflectLight {
    sun_dir: vec4<f32>,    // xyz dir (TO-sun), w = intensity
    sun_color: vec4<f32>,  // rgb, w unused
    ambient: vec4<f32>,    // rgb, w = intensity
    cam_pos: vec4<f32>,    // xyz = MAIN camera pos (cascade selection), w unused
    shadow_splits: vec4<f32>,   // xyz = cascade split distances, w = shadows-enabled
    shadow_cascades: array<mat4x4<f32>, 3>,
};
@group(1) @binding(0) var<uniform> light: ReflectLight;
@group(1) @binding(1) var refl_shadow_0: texture_depth_2d;
@group(1) @binding(2) var refl_shadow_1: texture_depth_2d;
@group(1) @binding(3) var refl_shadow_2: texture_depth_2d;
@group(1) @binding(4) var refl_shadow_samp: sampler_comparison;

@group(2) @binding(0) var base_tex: texture_2d<f32>;
@group(2) @binding(1) var base_samp: sampler;

struct VsIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
    @location(3) uv: vec2<f32>,
};
struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) n: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) col: vec4<f32>,
    @location(3) wpos: vec3<f32>,
};

@vertex
fn vs_reflect(in: VsIn) -> VsOut {
    var o: VsOut;
    o.pos = u.mvp * vec4<f32>(in.position, 1.0);
    o.n = normalize((u.model * vec4<f32>(in.normal, 0.0)).xyz);
    o.uv = in.uv;
    o.col = in.color;
    o.wpos = (u.model * vec4<f32>(in.position, 1.0)).xyz;
    return o;
}

fn srgb_lin(c: vec3<f32>) -> vec3<f32> {
    let lo = c / 12.92;
    let hi = pow(max((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(0.0)), vec3<f32>(2.4));
    return select(hi, lo, c <= vec3<f32>(0.04045));
}

// Single-tap cascade shadow for the reflection pass. Cascade selection uses
// distance from the MAIN camera (the cascades were fit around it; reflected
// geometry is the same world geometry). Same normal-offset receiver bias as
// the main pass — texel-proportional push along the surface normal — so the
// mirrored scene doesn't acne. One tap (no PCF) is enough: the probe is
// consumed through the water's perturbed half-res lookup.
fn refl_sun_shadow(wp: vec3<f32>, n: vec3<f32>) -> f32 {
    if (light.shadow_splits.w < 0.5) { return 1.0; }
    let dist = length(wp - light.cam_pos.xyz);
    var c = 2;
    if (dist <= light.shadow_splits.x) { c = 0; }
    else if (dist <= light.shadow_splits.y) { c = 1; }
    var fit = light.shadow_splits.z;
    if (c == 0) { fit = light.shadow_splits.x; }
    else if (c == 1) { fit = light.shadow_splits.y; }
    let dim = f32(textureDimensions(refl_shadow_0).x);
    let vp_c = light.shadow_cascades[c];
    let p = wp + n * (2.0 * fit / dim) * 1.5;
    let clip = vp_c * vec4<f32>(p, 1.0);
    let ndc = clip.xyz / clip.w;
    if (ndc.x < -1.0 || ndc.x > 1.0 || ndc.y < -1.0 || ndc.y > 1.0 ||
        ndc.z < 0.0 || ndc.z > 1.0) {
        return 1.0;
    }
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 1.0 - (ndc.y * 0.5 + 0.5));
    // One texel of world distance as NDC depth (the z row of the ortho VP
    // is 1 / its depth range), the main pass's receiver bias. A constant
    // in NDC scaled with whatever the scene bounds pancake that range to.
    let ndc_per_m = length(vec3<f32>(vp_c[0][2], vp_c[1][2], vp_c[2][2]));
    let ref_d = ndc.z - (2.0 * fit / dim) * ndc_per_m;
    if (c == 0) { return textureSampleCompareLevel(refl_shadow_0, refl_shadow_samp, uv, ref_d); }
    if (c == 1) { return textureSampleCompareLevel(refl_shadow_1, refl_shadow_samp, uv, ref_d); }
    return textureSampleCompareLevel(refl_shadow_2, refl_shadow_samp, uv, ref_d);
}

@fragment
fn fs_reflect(in: VsOut) -> @location(0) vec4<f32> {
    let tex = textureSample(base_tex, base_samp, in.uv);
    if (tex.a < 0.5) { discard; }   // alpha-cutout foliage reflects its shape
    let base = srgb_lin(tex.rgb) * in.col.rgb;
    let n = normalize(in.n);
    // sun_dir is direction-TO-sun (engine convention), so N.L uses +sun_dir.
    let ndl = max(dot(n, normalize(light.sun_dir.xyz)), 0.0);
    let shadow = refl_sun_shadow(in.wpos, n);
    // Hemisphere tint on the ambient: up-facing surfaces see more sky.
    let hemi = 0.75 + 0.25 * clamp(n.y, -1.0, 1.0);
    let lit = base * (light.ambient.rgb * light.ambient.w * hemi
                      + light.sun_color.rgb * light.sun_dir.w * ndl * shadow);
    return vec4<f32>(lit, 1.0);   // alpha 1 = 'real reflection here' for the water blend
}
";
