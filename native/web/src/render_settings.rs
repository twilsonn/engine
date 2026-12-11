//! Renderer-settings FFI surface for web — wasm_bindgen wrappers over
//! the same shared engine methods native's define_core_ffi! generates
//! wrappers for. Split from lib.rs (2000-line file policy).

use crate::engine;
use wasm_bindgen::prelude::*;

// ---------------------------------------------------------------------------
// Renderer settings — parity with the native define_core_ffi! surface.
// (Added when tools/validate-ffi.js gained web coverage; these were the
// silent gaps that made web games' graphics settings no-ops.)
// ---------------------------------------------------------------------------

#[wasm_bindgen]
pub fn bloom_set_fog(
    r: f64,
    g: f64,
    b: f64,
    density: f64,
    height_ref: f64,
    height_falloff: f64,
) -> f64 {
    let r_ = engine();
    r_.renderer.set_fog_color(r as f32, g as f32, b as f32);
    r_.renderer.set_fog_density(density as f32);
    r_.renderer
        .set_fog_height_falloff(height_ref as f32, height_falloff as f32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_volumetric_fog(
    enabled: f64,
    density: f64,
    height_ref: f64,
    height_falloff: f64,
    range: f64,
) -> f64 {
    // Stored; the pass itself is desktop only (renderer/volumetric_fog.rs).
    engine().renderer.set_volumetric_fog(
        enabled != 0.0,
        density as f32,
        height_ref as f32,
        height_falloff as f32,
        range as f32,
    );
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_volumetric_fog_light(
    r: f64,
    g: f64,
    b: f64,
    sun_strength: f64,
    light_strength: f64,
    anisotropy: f64,
) -> f64 {
    engine().renderer.set_volumetric_fog_light(
        [r as f32, g as f32, b as f32],
        sun_strength as f32,
        light_strength as f32,
        anisotropy as f32,
    );
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_chromatic_aberration(strength: f64) -> f64 {
    engine().renderer.set_chromatic_aberration(strength as f32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_vignette(strength: f64, softness: f64) -> f64 {
    engine()
        .renderer
        .set_vignette(strength as f32, softness as f32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_film_grain(strength: f64) -> f64 {
    engine().renderer.set_film_grain(strength as f32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_sharpen_strength(strength: f64) -> f64 {
    engine().renderer.set_sharpen_strength(strength as f32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_ssgi_probe_spacing(pixels: f64) -> f64 {
    engine()
        .renderer
        .set_ssgi_probe_spacing(pixels.max(0.0) as u32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_shadow_map_size(texels: f64) -> f64 {
    if bloom_shared::shadows::store_cascade_map_size(texels.max(0.0) as u32) {
        1.0
    } else {
        0.0
    }
}
#[wasm_bindgen]
pub fn bloom_set_shadow_filter_4tap(on: f64) -> f64 {
    engine().renderer.set_shadow_filter_4tap(on != 0.0);
    1.0
}
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn bloom_set_far_shadow(
    cx: f64,
    cz: f64,
    half_x: f64,
    half_z: f64,
    y_min: f64,
    y_max: f64,
    refresh: f64,
) -> f64 {
    engine().renderer.set_far_shadow(
        cx as f32,
        cz as f32,
        half_x as f32,
        half_z as f32,
        y_min as f32,
        y_max as f32,
        refresh.max(1.0) as u32,
    );
    1.0
}
#[wasm_bindgen]
pub fn bloom_far_shadow_stat(which: f64) -> f64 {
    engine().renderer.far_shadow_stat(which as u32)
}
#[wasm_bindgen]
pub fn bloom_set_shadow_cascade_stagger(on: f64) -> f64 {
    engine().renderer.set_shadow_cascade_stagger(on != 0.0);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_draw_shadow_casting(on: f64) -> f64 {
    engine().renderer.set_immediate_cast_shadows(on != 0.0);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_max_texture_size(px: f64) -> f64 {
    bloom_shared::models::set_max_model_texture_size(if px > 0.0 { px as u32 } else { 0 });
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_texture_streaming(_budget_mb: f64) -> f64 {
    // Not on the web: models arrive as bytes with no file to read levels
    // from later. 0 tells the game nothing was turned on.
    0.0
}
#[wasm_bindgen]
pub fn bloom_set_shadow_distance(metres: f64) -> f64 {
    engine().renderer.set_shadow_distance(metres as f32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_shadow_softness(softness: f64) -> f64 {
    engine().renderer.set_shadow_softness(softness as f32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_ssao_downscale(divisor: f64) -> f64 {
    engine()
        .renderer
        .set_ssao_downscale(divisor.max(0.0) as u32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_sun_shafts(strength: f64, decay: f64, r: f64, g: f64, b: f64) -> f64 {
    let eng = engine();
    eng.renderer.set_sun_shaft_strength(strength as f32);
    eng.renderer.set_sun_shaft_decay(decay as f32);
    eng.renderer
        .set_sun_shaft_color(r as f32, g as f32, b as f32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_auto_exposure(on: f64) -> f64 {
    engine().renderer.set_auto_exposure(on != 0.0);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_manual_exposure(value: f64) -> f64 {
    engine().renderer.set_manual_exposure(value as f32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_camera_clip_planes(near: f64, far: f64) -> f64 {
    engine()
        .renderer
        .set_camera_clip_planes(near as f32, far as f32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_taa_enabled(on: f64) -> f64 {
    engine().renderer.set_taa_enabled(on != 0.0);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_taa_sky_only(on: f64) -> f64 {
    engine().renderer.set_taa_sky_only(on != 0.0);
    1.0
}
#[wasm_bindgen]
pub fn bloom_reset_temporal_history() -> f64 {
    engine().renderer.reset_temporal_history();
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_occlusion_culling(on: f64) -> f64 {
    engine().renderer.occlusion.enabled = on != 0.0;
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_render_scale(scale: f64) -> f64 {
    engine().renderer.set_render_scale(scale as f32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_get_render_scale() -> f64 {
    engine().renderer.render_scale() as f64
}
#[wasm_bindgen]
pub fn bloom_set_upscale_mode(mode: f64) -> f64 {
    engine().renderer.set_upscale_mode(mode as u32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_cas_strength(strength: f64) -> f64 {
    engine().renderer.set_cas_strength(strength as f32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_get_physical_width() -> f64 {
    engine().renderer.physical_width() as f64
}
#[wasm_bindgen]
pub fn bloom_get_physical_height() -> f64 {
    engine().renderer.physical_height() as f64
}
#[wasm_bindgen]
pub fn bloom_set_auto_resolution(target_hz: f64, enabled: f64) -> f64 {
    let eng = engine();
    if enabled != 0.0 {
        let current = eng.renderer.render_scale();
        eng.drs.enable(target_hz as f32, current);
    } else {
        eng.drs.disable();
    }
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_aerial_perspective(strength: f64) -> f64 {
    engine()
        .renderer
        .set_aerial_perspective_strength(strength as f32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_env_intensity(intensity: f64) -> f64 {
    engine().renderer.set_env_intensity(intensity as f32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_ssgi_enabled(enabled: f64) -> f64 {
    engine().renderer.set_ssgi_enabled(enabled != 0.0);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_ssgi_intensity(intensity: f64) -> f64 {
    engine().renderer.set_ssgi_intensity(intensity as f32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_ssgi_radius(radius: f64) -> f64 {
    engine().renderer.set_ssgi_radius(radius as f32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_set_dof(enabled: f64, focus_distance: f64, aperture: f64) -> f64 {
    let r = &mut engine().renderer;
    r.set_dof_enabled(enabled != 0.0);
    r.set_dof_focus_distance(focus_distance as f32);
    r.set_dof_aperture(aperture as f32);
    1.0
}
// Colour grading reads a file; the web build has no synchronous file read, so
// the table is not loadable there yet. Strength still applies (to nothing).
#[wasm_bindgen]
pub fn bloom_set_color_grade(_path: f64, _strength: f64) -> f64 {
    0.0
}
#[wasm_bindgen]
pub fn bloom_set_color_grade_strength(strength: f64) -> f64 {
    engine().renderer.set_color_grade_strength(strength as f32);
    1.0
}
#[wasm_bindgen]
pub fn bloom_write_color_grade_neutral(_path: f64, _size: f64) -> f64 {
    0.0
}
#[wasm_bindgen]
pub fn bloom_set_dof_range(near_sharp: f64, far_sharp: f64, max_blur: f64) -> f64 {
    engine()
        .renderer
        .set_dof_range(near_sharp as f32, far_sharp as f32, max_blur as f32);
    1.0
}

#[wasm_bindgen]
pub fn bloom_set_bloom_intensity(value: f64) -> f64 {
    engine().renderer.set_bloom_intensity(value as f32);
    1.0
}

#[wasm_bindgen]
pub fn bloom_set_tonemap(kind: f64) -> f64 {
    engine().renderer.set_tonemap_kind(kind as u32);
    1.0
}

#[wasm_bindgen]
pub fn bloom_set_color_saturation(value: f64) -> f64 {
    engine().renderer.set_color_saturation(value as f32);
    1.0
}

#[wasm_bindgen]
pub fn bloom_set_auto_exposure_key(key: f64) -> f64 {
    engine().renderer.set_auto_exposure_key(key as f32);
    1.0
}

#[wasm_bindgen]
pub fn bloom_set_auto_exposure_rate(rate: f64) -> f64 {
    engine().renderer.set_auto_exposure_rate(rate as f32);
    1.0
}

#[wasm_bindgen]
pub fn bloom_set_volumetric_clouds(on: f64, thickness: f64, density: f64, detail: f64) -> f64 {
    engine().renderer.set_volumetric_clouds(on != 0.0, thickness as f32, density as f32, detail as f32);
    1.0
}

#[wasm_bindgen]
pub fn bloom_set_volumetric_cloud_quality(level: f64) -> f64 {
    engine().renderer.set_volumetric_cloud_quality(level as f32);
    1.0
}

#[wasm_bindgen]
pub fn bloom_load_cloud_map(_path: f64, _format: f64, _width: f64, _height: f64) -> f64 {
    // Needs fetch() for the file, as bloom_load_texture does.
    0.0
}

#[wasm_bindgen]
pub fn bloom_unload_cloud_map(handle: f64) -> f64 {
    if engine().renderer.unload_cloud_map(handle as u32) { 1.0 } else { 0.0 }
}

#[wasm_bindgen]
pub fn bloom_set_cloud_maps(coverage: f64, height_lut: f64, displacement: f64) -> f64 {
    match engine().renderer.set_cloud_maps(coverage as u32, height_lut as u32, displacement as u32) {
        Ok(()) => 1.0,
        Err(_) => 0.0,
    }
}

#[wasm_bindgen]
pub fn bloom_set_cloud_weather_mix(w0: f64, w1: f64, w2: f64, w3: f64) -> f64 {
    match engine().renderer.set_cloud_weather_mix([w0 as f32, w1 as f32, w2 as f32, w3 as f32]) {
        Ok(()) => 1.0,
        Err(_) => 0.0,
    }
}

#[wasm_bindgen]
pub fn bloom_set_cloud_map_scale(tile_metres: f64) -> f64 {
    engine().renderer.set_cloud_map_scale(tile_metres as f32);
    1.0
}

#[wasm_bindgen]
pub fn bloom_set_volumetric_cloud_debug(mode: f64) -> f64 {
    engine().renderer.set_volumetric_cloud_debug(mode as f32);
    1.0
}

#[wasm_bindgen]
pub fn bloom_set_volumetric_cloud_reference(rays: f64) -> f64 {
    engine().renderer.set_volumetric_cloud_reference(rays as f32);
    1.0
}

#[wasm_bindgen]
pub fn bloom_set_cloud_time(seconds: f64) -> f64 {
    engine().renderer.set_cloud_time(seconds as f32);
    1.0
}

#[wasm_bindgen]
pub fn bloom_set_cloud_shape(layer1_start: f64, layer1_full: f64, layer2_start: f64, layer2_full: f64) -> f64 {
    engine().renderer.set_cloud_shape(layer1_start as f32, layer1_full as f32, layer2_start as f32, layer2_full as f32);
    1.0
}

#[wasm_bindgen]
pub fn bloom_set_cloud_displacement(reach_metres: f64, tile_metres: f64) -> f64 {
    engine().renderer.set_cloud_displacement(reach_metres as f32, tile_metres as f32);
    1.0
}

#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn bloom_set_cloud_tuning(sigma: f64, erode: f64, erosion_gain: f64, shape_freq: f64, detail_freq: f64, ao: f64, layer_spread: f64, sun: f64, ambient: f64) -> f64 {
    engine().renderer.set_cloud_tuning([sigma as f32, erode as f32, erosion_gain as f32, shape_freq as f32, detail_freq as f32, ao as f32, layer_spread as f32, sun as f32, ambient as f32]);
    1.0
}

// The live cloud map and noise calls below return 0 when the renderer
// refuses an argument, without logging (the native FFI logs why), and the
// bakes always return 0: wasm has no file system.

#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn bloom_set_cloud_coverage_noise(
    seed: f64, layer1_cells: f64, layer1_octaves: f64, edge_cells: f64, layer2_cells: f64, patch_cells: f64,
    patch_octaves: f64, patch_low: f64, patch_high: f64, contrast: f64, offset_x: f64, offset_y: f64,
) -> f64 {
    let args = [seed, layer1_cells, layer1_octaves, edge_cells, layer2_cells, patch_cells, patch_octaves, patch_low, patch_high, contrast, offset_x, offset_y];
    if engine().renderer.set_cloud_coverage_noise(args).is_ok() { 1.0 } else { 0.0 }
}

#[wasm_bindgen]
pub fn bloom_set_cloud_displacement_noise(cells: f64, octaves: f64, strength: f64) -> f64 {
    if engine().renderer.set_cloud_displacement_noise([cells, octaves, strength]).is_ok() { 1.0 } else { 0.0 }
}

#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn bloom_set_cloud_height_profile(
    column: f64, a1: f64, b1: f64, f1: f64, d1: f64, t1: f64, a2: f64, b2: f64, f2: f64, d2: f64, t2: f64,
    soft_base: f64, soft_gain: f64, soft_from: f64, soft_to: f64,
) -> f64 {
    let args = [a1, b1, f1, d1, t1, a2, b2, f2, d2, t2, soft_base, soft_gain, soft_from, soft_to];
    if engine().renderer.set_cloud_height_profile(column, args).is_ok() { 1.0 } else { 0.0 }
}

#[wasm_bindgen]
pub fn bloom_bake_cloud_maps(_dir: f64) -> f64 {
    // Writes files: wasm has no fs.
    0.0
}

#[wasm_bindgen]
pub fn bloom_draw_cloud_texture(source: f64, channel: f64, x: f64, y: f64, w: f64, h: f64) -> f64 {
    if engine().renderer.draw_cloud_texture(source, channel, x, y, w, h).is_ok() { 1.0 } else { 0.0 }
}

#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn bloom_set_cloud_volume_noise(
    seed: f64, shape_perlin_cells: f64, shape_worley_g: f64, shape_worley_b: f64, shape_worley_a: f64,
    shape_blend: f64, detail_r: f64, detail_g: f64, detail_b: f64, warp_cells: f64,
    worley_w1: f64, worley_w2: f64, worley_w3: f64, perlin_gain: f64,
) -> f64 {
    let args = [seed, shape_perlin_cells, shape_worley_g, shape_worley_b, shape_worley_a, shape_blend, detail_r, detail_g, detail_b, warp_cells, worley_w1, worley_w2, worley_w3, perlin_gain];
    if engine().renderer.set_cloud_volume_noise(args).is_ok() { 1.0 } else { 0.0 }
}

#[wasm_bindgen]
pub fn bloom_bake_cloud_noise(_dir: f64) -> f64 {
    // Writes files: wasm has no fs.
    0.0
}

#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn bloom_draw_cloud_noise_slice(source: f64, channel: f64, slice: f64, x: f64, y: f64, w: f64, h: f64) -> f64 {
    if engine().renderer.draw_cloud_noise_slice(source, channel, slice, x, y, w, h).is_ok() { 1.0 } else { 0.0 }
}

#[wasm_bindgen]
pub fn bloom_reset_cloud_history() -> f64 {
    engine().renderer.reset_cloud_history();
    1.0
}

#[wasm_bindgen]
pub fn bloom_set_auto_exposure_rates(brighter: f64, darker: f64) -> f64 {
    engine().renderer.set_auto_exposure_rates(brighter as f32, darker as f32);
    1.0
}

#[wasm_bindgen]
pub fn bloom_set_auto_exposure_range(min: f64, max: f64) -> f64 {
    engine().renderer.set_auto_exposure_range(min as f32, max as f32);
    1.0
}

// Render quality toggles (individual + preset) — ticket 011.
// These mirror native's settings surface so browser games never discover
// missing controls only after deployment.
#[wasm_bindgen]
pub fn bloom_set_quality_preset(preset: f64) -> f64 {
    engine().renderer.apply_quality_preset(preset as u32);
    1.0
}

#[wasm_bindgen]
pub fn bloom_set_shadows_enabled(on: f64) -> f64 {
    engine().renderer.set_shadows_enabled(on != 0.0);
    1.0
}

#[wasm_bindgen]
pub fn bloom_set_shadows_always_fresh(on: f64) -> f64 {
    engine().renderer.set_shadows_always_fresh(on != 0.0);
    1.0
}

#[wasm_bindgen]
pub fn bloom_set_bloom_enabled(on: f64) -> f64 {
    engine().renderer.set_bloom_enabled(on != 0.0);
    1.0
}

#[wasm_bindgen]
pub fn bloom_set_ssao_enabled(on: f64) -> f64 {
    engine().renderer.set_ssao_enabled(on != 0.0);
    1.0
}

#[wasm_bindgen]
pub fn bloom_set_ssao_intensity(value: f64) -> f64 {
    engine().renderer.set_ssao_strength(value as f32);
    1.0
}

#[wasm_bindgen]
pub fn bloom_set_ssao_radius(world_radius: f64) -> f64 {
    engine().renderer.set_ssao_radius(world_radius as f32);
    1.0
}

#[wasm_bindgen]
pub fn bloom_set_wind(dir_x: f64, dir_z: f64, amplitude: f64, frequency: f64) -> f64 {
    engine().renderer.set_wind(
        dir_x as f32,
        dir_z as f32,
        amplitude as f32,
        frequency as f32,
    );
    1.0
}

#[wasm_bindgen]
pub fn bloom_set_output_scale(scale: f64) -> f64 {
    engine().renderer.set_output_scale(scale as f32);
    1.0
}

#[wasm_bindgen]
pub fn bloom_get_output_scale() -> f64 {
    engine().renderer.output_scale() as f64
}

#[wasm_bindgen]
pub fn bloom_set_model_foliage_wind(model: f64, amount: f64) -> f64 {
    engine()
        .renderer
        .set_model_foliage_wind(model.to_bits(), amount as f32);
    1.0
}

#[wasm_bindgen]
pub fn bloom_set_foliage_shadow_motion(on: f64) -> f64 {
    engine().renderer.set_foliage_shadow_motion(on > 0.5);
    1.0
}

#[wasm_bindgen]
pub fn bloom_set_weather(cloud_cover: f64, wetness: f64) -> f64 {
    engine()
        .renderer
        .set_weather(cloud_cover as f32, wetness as f32);
    1.0
}

#[wasm_bindgen]
pub fn bloom_set_cutout_env_specular(keep: f64) -> f64 {
    engine().renderer.set_cutout_env_specular(keep as f32);
    1.0
}

#[wasm_bindgen]
pub fn bloom_set_cutout_edge_fade(full: f64, none: f64) -> f64 {
    engine()
        .renderer
        .set_cutout_edge_fade(full as f32, none as f32);
    1.0
}

#[wasm_bindgen]
pub fn bloom_set_cloud_shadows(
    strength: f64,
    deck_height: f64,
    feature_scale: f64,
    drift_speed: f64,
) -> f64 {
    engine().renderer.set_cloud_shadows(
        strength as f32,
        deck_height as f32,
        feature_scale as f32,
        drift_speed as f32,
    );
    1.0
}

#[wasm_bindgen]
pub fn bloom_set_ssr_enabled(on: f64) -> f64 {
    engine().renderer.set_ssr_enabled(on != 0.0);
    1.0
}

#[wasm_bindgen]
pub fn bloom_set_ssr_range(max_distance: f64, steps: f64, curve: f64) -> f64 {
    engine()
        .renderer
        .set_ssr_range(max_distance as f32, steps as f32, curve as f32);
    1.0
}

#[wasm_bindgen]
pub fn bloom_set_ssr_strength(strength: f64) -> f64 {
    engine().renderer.set_ssr_strength(strength as f32);
    1.0
}

#[wasm_bindgen]
pub fn bloom_set_motion_blur_enabled(on: f64) -> f64 {
    engine().renderer.set_motion_blur_enabled(on != 0.0);
    1.0
}

#[wasm_bindgen]
pub fn bloom_set_sss_enabled(on: f64) -> f64 {
    engine().renderer.set_sss_enabled(on != 0.0);
    1.0
}

// LOD: pointer-taking variants share the cross-module WASM memory TODO
// with bloom_scene_update_geometry above; the model-based variant works.
#[wasm_bindgen]
pub fn bloom_scene_set_lod(
    _handle: f64,
    _lod_index: f64,
    _vert_ptr: f64,
    _vert_count: f64,
    _idx_ptr: f64,
    _idx_count: f64,
    _max_coverage: f64,
) -> f64 {
    // TODO: Phase 4 — pointer/buffer passing from Perry WASM linear memory.
    0.0
}
#[wasm_bindgen]
pub fn bloom_scene_attach_model_lod(
    node: f64,
    model: f64,
    mesh_index: f64,
    lod_index: f64,
    max_coverage: f64,
) -> f64 {
    let eng = engine();
    let mi = mesh_index as usize;
    let Some(md) = eng.models.models.get(model) else {
        return 0.0;
    };
    if mi >= md.meshes.len() {
        return 0.0;
    }
    let mesh = &md.meshes[mi];
    let (v, i) = (mesh.vertices.to_vertices(), mesh.indices.clone());
    eng.scene
        .set_lod_geometry(node, lod_index as usize, v, i, max_coverage as f32);
    1.0
}

// Shadows from local lights on material-path receivers
// (shared renderer/local_light_shadows.rs). The browser build does not carry
// the two extra material bindings, so the shared renderer reports 0 here and
// submits the light unshadowed: the same calls are safe on every platform.
#[wasm_bindgen]
pub fn bloom_set_local_light_shadows(max_lights: f64, resolution: f64) -> f64 {
    f64::from(engine().renderer.set_local_light_shadows(
        max_lights.clamp(0.0, 16.0) as u32,
        resolution.clamp(0.0, 4096.0) as u32,
    ))
}

#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn bloom_add_point_light_with_shadow(
    x: f64,
    y: f64,
    z: f64,
    range: f64,
    r: f64,
    g: f64,
    b: f64,
    intensity: f64,
) -> f64 {
    f64::from(engine().renderer.add_point_light_with_shadow(
        x as f32,
        y as f32,
        z as f32,
        range as f32,
        r as f32,
        g as f32,
        b as f32,
        intensity as f32,
    ))
}
