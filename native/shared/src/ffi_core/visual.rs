//! Lighting, shadows, post-FX, environment, and render-quality settings.
//!
//! Section of [`define_core_ffi!`](crate::define_core_ffi) — see
//! `ffi_core/mod.rs` for the architecture and the invoking-crate contract.
//! Internal: platform crates must invoke `define_core_ffi!()`, never the
//! section macros directly.

#[doc(hidden)]
#[macro_export]
macro_rules! __bloom_ffi_visual {
    () => {
        // bloom_set_env_clear_from_hdr  [source: curated; gated: image-extras]
        #[cfg(feature = "image-extras")]
        #[no_mangle]
        pub extern "C" fn bloom_set_env_clear_from_hdr(path_ptr: *const u8) -> f64 {
            $crate::ffi::guard_applied("bloom_set_env_clear_from_hdr", move || {
                let path = $crate::string_header::str_from_header(path_ptr);
                let path: &str = &bloom_resolve_asset_path(path);
                engine().renderer.set_env_clear_from_hdr_file(path);
            })
        }
        #[cfg(not(feature = "image-extras"))]
        #[no_mangle]
        pub extern "C" fn bloom_set_env_clear_from_hdr(_path_ptr: *const u8) -> f64 {
            $crate::ffi::feature_off_warn_once("bloom_set_env_clear_from_hdr", "image-extras");
            0.0
        }

        // bloom_set_target_fps  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_target_fps(fps: f64) {
            $crate::ffi::guard("bloom_set_target_fps", move || {
                engine().target_fps = fps;
            })
        }

        // bloom_set_direct_2d_mode  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_direct_2d_mode(on: f64) {
            $crate::ffi::guard("bloom_set_direct_2d_mode", move || {
                engine().direct_2d_mode = on > 0.5;
            })
        }

        // bloom_set_sound_volume  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_sound_volume(handle: f64, volume: f64) {
            $crate::ffi::guard("bloom_set_sound_volume", move || {
                engine().audio.set_sound_volume(handle, volume as f32);
            })
        }

        // bloom_set_master_volume  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_master_volume(volume: f64) {
            $crate::ffi::guard("bloom_set_master_volume", move || {
                engine().audio.set_master_volume(volume as f32);
            })
        }

        // bloom_set_listener_position  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_listener_position(
            x: f64,
            y: f64,
            z: f64,
            fx: f64,
            fy: f64,
            fz: f64,
        ) {
            $crate::ffi::guard("bloom_set_listener_position", move || {
                engine().audio.set_listener_position(
                    x as f32, y as f32, z as f32, fx as f32, fy as f32, fz as f32,
                );
            })
        }

        // bloom_set_texture_filter  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_texture_filter(handle: f64, mode: f64) {
            $crate::ffi::guard("bloom_set_texture_filter", move || {
                let eng = engine();
                if let Some(tex) = eng.textures.get(handle) {
                    let bind_group_idx = tex.bind_group_idx;
                    eng.renderer.set_texture_filter(bind_group_idx, mode > 0.5);
                }
            })
        }

        // bloom_set_material_reflection_probe  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_material_reflection_probe(material: f64, probe: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_material_reflection_probe", move || {
                engine()
                    .renderer
                    .set_material_reflection_probe(material as u32, probe as u32);
            })
        }

        // bloom_set_material_texture_array  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_material_texture_array(
            material: f64,
            slot: f64,
            array: f64,
        ) -> f64 {
            $crate::ffi::guard_applied("bloom_set_material_texture_array", move || {
                engine().renderer.set_material_texture_array(
                    material as u32,
                    slot as u32,
                    array as u32,
                );
            })
        }

        // bloom_set_material_shading_model  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_material_shading_model(material: f64, model: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_material_shading_model", move || {
                engine()
                    .renderer
                    .set_material_shading_model(material as u32, model as u32);
            })
        }

        // bloom_set_material_probe_visible  [source: shared]
        #[no_mangle]
        pub extern "C" fn bloom_set_material_probe_visible(material: f64, visible: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_material_probe_visible", move || {
                engine()
                    .renderer
                    .set_material_probe_visible(material as u32, visible != 0.0);
            })
        }

        // bloom_set_material_foliage  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_material_foliage(
            material: f64,
            trans_r: f64,
            trans_g: f64,
            trans_b: f64,
            trans_amount: f64,
            wrap_factor: f64,
        ) -> f64 {
            $crate::ffi::guard_applied("bloom_set_material_foliage", move || {
                engine().renderer.set_material_foliage(
                    material as u32,
                    [trans_r as f32, trans_g as f32, trans_b as f32],
                    trans_amount as f32,
                    wrap_factor as f32,
                );
            })
        }

        // bloom_set_post_pass  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_post_pass(source_ptr: *const u8) -> f64 {
            $crate::ffi::guard("bloom_set_post_pass", move || {
                let source = $crate::string_header::str_from_header(source_ptr);
                match engine().renderer.set_post_pass(source) {
                    Ok(()) => 1.0,
                    Err(e) => {
                        eprintln!("[post_pass] compile failed: {:?}", e);
                        0.0
                    }
                }
            })
        }

        // bloom_set_joint_test  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_joint_test(joint_index: f64, angle: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_joint_test", move || {
                engine()
                    .renderer
                    .set_joint_test(joint_index as usize, angle as f32);
            })
        }

        // bloom_set_ambient_light  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_ambient_light(r: f64, g: f64, b: f64, intensity: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_ambient_light", move || {
                engine().renderer.set_ambient_light(r, g, b, intensity);
            })
        }

        // bloom_set_directional_light  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_directional_light(
            dx: f64,
            dy: f64,
            dz: f64,
            r: f64,
            g: f64,
            b: f64,
            intensity: f64,
        ) -> f64 {
            $crate::ffi::guard_applied("bloom_set_directional_light", move || {
                engine()
                    .renderer
                    .set_directional_light(dx, dy, dz, r, g, b, intensity);
            })
        }

        // bloom_set_procedural_sky  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_procedural_sky(
            enabled: f64,
            rayleigh_density: f64,
            mie_density: f64,
            ground_albedo: f64,
        ) -> f64 {
            $crate::ffi::guard_applied("bloom_set_procedural_sky", move || {
                engine().renderer.set_procedural_sky(
                    enabled != 0.0,
                    rayleigh_density as f32,
                    mie_density as f32,
                    ground_albedo as f32,
                );
            })
        }

        // bloom_set_sun_direction  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_sun_direction(
            dx: f64,
            dy: f64,
            dz: f64,
            intensity: f64,
        ) -> f64 {
            $crate::ffi::guard_applied("bloom_set_sun_direction", move || {
                engine().renderer.set_sun_direction(
                    dx as f32,
                    dy as f32,
                    dz as f32,
                    intensity as f32,
                );
            })
        }

        // bloom_set_fog  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_fog(
            r: f64,
            g: f64,
            b: f64,
            density: f64,
            height_ref: f64,
            height_falloff: f64,
        ) -> f64 {
            $crate::ffi::guard_applied("bloom_set_fog", move || {
                let r_ = engine();
                r_.renderer.set_fog_color(r as f32, g as f32, b as f32);
                r_.renderer.set_fog_density(density as f32);
                r_.renderer
                    .set_fog_height_falloff(height_ref as f32, height_falloff as f32);
            })
        }

        // bloom_set_volumetric_fog: the lit fog (renderer/volumetric_fog.rs).
        #[no_mangle]
        pub extern "C" fn bloom_set_volumetric_fog(
            enabled: f64,
            density: f64,
            height_ref: f64,
            height_falloff: f64,
            range: f64,
        ) -> f64 {
            $crate::ffi::guard_applied("bloom_set_volumetric_fog", move || {
                engine().renderer.set_volumetric_fog(
                    enabled != 0.0,
                    density as f32,
                    height_ref as f32,
                    height_falloff as f32,
                    range as f32,
                );
            })
        }

        // bloom_set_volumetric_fog_light
        #[no_mangle]
        pub extern "C" fn bloom_set_volumetric_fog_light(
            r: f64,
            g: f64,
            b: f64,
            sun_strength: f64,
            light_strength: f64,
            anisotropy: f64,
        ) -> f64 {
            $crate::ffi::guard_applied("bloom_set_volumetric_fog_light", move || {
                engine().renderer.set_volumetric_fog_light(
                    [r as f32, g as f32, b as f32],
                    sun_strength as f32,
                    light_strength as f32,
                    anisotropy as f32,
                );
            })
        }

        // bloom_set_chromatic_aberration  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_chromatic_aberration(strength: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_chromatic_aberration", move || {
                engine().renderer.set_chromatic_aberration(strength as f32);
            })
        }

        // bloom_set_vignette  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_vignette(strength: f64, softness: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_vignette", move || {
                engine()
                    .renderer
                    .set_vignette(strength as f32, softness as f32);
            })
        }

        // bloom_set_film_grain  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_film_grain(strength: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_film_grain", move || {
                engine().renderer.set_film_grain(strength as f32);
            })
        }

        // bloom_set_sharpen_strength  [round-2 audit F8]
        #[no_mangle]
        pub extern "C" fn bloom_set_sharpen_strength(strength: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_sharpen_strength", move || {
                engine().renderer.set_sharpen_strength(strength as f32);
            })
        }

        // bloom_set_ssgi_probe_spacing
        #[no_mangle]
        pub extern "C" fn bloom_set_ssgi_probe_spacing(pixels: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_ssgi_probe_spacing", move || {
                engine()
                    .renderer
                    .set_ssgi_probe_spacing(pixels.max(0.0) as u32);
            })
        }

        // bloom_set_shadow_map_size — before initWindow only; needs no engine.
        #[no_mangle]
        pub extern "C" fn bloom_set_shadow_map_size(texels: f64) -> f64 {
            if $crate::shadows::store_cascade_map_size(texels.max(0.0) as u32) {
                1.0
            } else {
                0.0
            }
        }

        // bloom_set_shadow_filter_4tap
        #[no_mangle]
        pub extern "C" fn bloom_set_shadow_filter_4tap(on: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_shadow_filter_4tap", move || {
                engine().renderer.set_shadow_filter_4tap(on != 0.0);
            })
        }

        // bloom_set_far_shadow
        #[no_mangle]
        pub extern "C" fn bloom_set_far_shadow(
            center_x: f64,
            center_z: f64,
            half_x: f64,
            half_z: f64,
            y_min: f64,
            y_max: f64,
            refresh_frames: f64,
        ) -> f64 {
            $crate::ffi::guard_applied("bloom_set_far_shadow", move || {
                engine().renderer.set_far_shadow(
                    center_x as f32,
                    center_z as f32,
                    half_x as f32,
                    half_z as f32,
                    y_min as f32,
                    y_max as f32,
                    refresh_frames.max(1.0) as u32,
                );
            })
        }

        // bloom_far_shadow_stat
        #[no_mangle]
        pub extern "C" fn bloom_far_shadow_stat(which: f64) -> f64 {
            engine().renderer.far_shadow_stat(which as u32)
        }

        // bloom_set_shadow_cascade_stagger
        #[no_mangle]
        pub extern "C" fn bloom_set_shadow_cascade_stagger(on: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_shadow_cascade_stagger", move || {
                engine().renderer.set_shadow_cascade_stagger(on != 0.0);
            })
        }

        // bloom_set_shadow_softness
        #[no_mangle]
        pub extern "C" fn bloom_set_shadow_softness(softness: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_shadow_softness", move || {
                engine().renderer.set_shadow_softness(softness as f32);
            })
        }

        // bloom_set_draw_shadow_casting
        #[no_mangle]
        pub extern "C" fn bloom_set_draw_shadow_casting(on: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_draw_shadow_casting", move || {
                engine().renderer.set_immediate_cast_shadows(on != 0.0);
            })
        }

        // bloom_set_max_texture_size
        #[no_mangle]
        pub extern "C" fn bloom_set_max_texture_size(px: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_max_texture_size", move || {
                $crate::models::set_max_model_texture_size(if px > 0.0 { px as u32 } else { 0 });
            })
        }

        // bloom_set_texture_streaming
        #[no_mangle]
        pub extern "C" fn bloom_set_texture_streaming(budget_mb: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_texture_streaming", move || {
                engine().renderer.set_texture_streaming(budget_mb as f32);
            })
        }

        // bloom_set_shadow_distance
        #[no_mangle]
        pub extern "C" fn bloom_set_shadow_distance(metres: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_shadow_distance", move || {
                engine().renderer.set_shadow_distance(metres as f32);
            })
        }

        // bloom_set_ssao_downscale
        #[no_mangle]
        pub extern "C" fn bloom_set_ssao_downscale(divisor: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_ssao_downscale", move || {
                engine()
                    .renderer
                    .set_ssao_downscale(divisor.max(0.0) as u32);
            })
        }

        // bloom_set_present_mode  [round-2 audit F6]
        #[no_mangle]
        pub extern "C" fn bloom_set_present_mode(mode: f64) -> f64 {
            $crate::ffi::guard("bloom_set_present_mode", move || {
                if engine().renderer.set_present_mode(mode as u32) {
                    1.0
                } else {
                    0.0
                }
            })
        }

        // bloom_get_present_mode  [quality qualification]
        #[no_mangle]
        pub extern "C" fn bloom_get_present_mode() -> f64 {
            $crate::ffi::guard("bloom_get_present_mode", move || {
                engine().renderer.present_mode_code() as f64
            })
        }

        // GH #130 — capability-tiered material/texture indirection report.
        #[no_mangle]
        pub extern "C" fn bloom_get_material_binding_capabilities() -> *const u8 {
            $crate::ffi::guard("bloom_get_material_binding_capabilities", move || {
                let report = engine().renderer.material_binding_report_json();
                $crate::string_header::alloc_perry_string(&report)
            })
        }

        // GH #138 — complete public renderer capability report.
        #[no_mangle]
        pub extern "C" fn bloom_get_renderer_capabilities() -> *const u8 {
            $crate::ffi::guard("bloom_get_renderer_capabilities", move || {
                let report = engine().renderer.renderer_capability_report_json();
                $crate::string_header::alloc_perry_string(&report)
            })
        }

        // GH #133 — selected imported glTF transmission/refraction route.
        // 0=legacy opt-out, 1=scene snapshot, 2=environment fallback.
        #[no_mangle]
        pub extern "C" fn bloom_get_imported_refraction_mode() -> f64 {
            $crate::ffi::guard("bloom_get_imported_refraction_mode", move || {
                engine().renderer.imported_refraction_mode_code() as f64
            })
        }

        // GH #133 — conventional imported-transparency composition.
        // preference: 0=sorted, 1=auto, 2=weighted; active: 0=sorted, 1=weighted.
        #[no_mangle]
        pub extern "C" fn bloom_set_transparency_composition_mode(mode: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_transparency_composition_mode", move || {
                engine()
                    .renderer
                    .set_transparency_composition_mode(mode as u32);
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_get_transparency_composition_mode() -> f64 {
            $crate::ffi::guard("bloom_get_transparency_composition_mode", move || {
                engine().renderer.transparency_composition_mode_code() as f64
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_get_active_transparency_composition_mode() -> f64 {
            $crate::ffi::guard(
                "bloom_get_active_transparency_composition_mode",
                move || {
                    engine()
                        .renderer
                        .active_transparency_composition_mode_code() as f64
                },
            )
        }

        // Debug qualification override: 0=auto, 1=C, 2=B, 3=A.
        #[no_mangle]
        pub extern "C" fn bloom_set_material_binding_tier_override(tier: f64) -> f64 {
            $crate::ffi::guard("bloom_set_material_binding_tier_override", move || {
                engine()
                    .renderer
                    .set_material_binding_tier_override(tier as u32) as u8 as f64
            })
        }

        // bloom_set_sun_shafts  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_sun_shafts(
            strength: f64,
            decay: f64,
            r: f64,
            g: f64,
            b: f64,
        ) -> f64 {
            $crate::ffi::guard_applied("bloom_set_sun_shafts", move || {
                let eng = engine();
                eng.renderer.set_sun_shaft_strength(strength as f32);
                eng.renderer.set_sun_shaft_decay(decay as f32);
                eng.renderer
                    .set_sun_shaft_color(r as f32, g as f32, b as f32);
            })
        }

        // bloom_set_auto_exposure  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_auto_exposure(on: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_auto_exposure", move || {
                engine().renderer.set_auto_exposure(on != 0.0);
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_set_occlusion_culling(on: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_occlusion_culling", move || {
                engine().renderer.occlusion.set_enabled(on != 0.0);
            })
        }

        // bloom_set_camera_clip_planes  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_camera_clip_planes(near: f64, far: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_camera_clip_planes", move || {
                engine()
                    .renderer
                    .set_camera_clip_planes(near as f32, far as f32);
            })
        }

        // bloom_set_taa_enabled  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_taa_enabled(on: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_taa_enabled", move || {
                engine().renderer.set_taa_enabled(on != 0.0);
            })
        }

        // bloom_set_taa_sky_only
        #[no_mangle]
        pub extern "C" fn bloom_set_taa_sky_only(on: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_taa_sky_only", move || {
                engine().renderer.set_taa_sky_only(on != 0.0);
            })
        }

        // bloom_set_render_scale  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_render_scale(scale: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_render_scale", move || {
                engine().renderer.set_render_scale(scale as f32);
            })
        }

        // bloom_set_upscale_mode  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_upscale_mode(mode: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_upscale_mode", move || {
                engine().renderer.set_upscale_mode(mode as u32);
            })
        }

        // bloom_set_cas_strength  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_cas_strength(strength: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_cas_strength", move || {
                engine().renderer.set_cas_strength(strength as f32);
            })
        }

        // bloom_set_auto_resolution  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_auto_resolution(target_hz: f64, enabled: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_auto_resolution", move || {
                let eng = engine();
                if enabled != 0.0 {
                    let current = eng.renderer.render_scale();
                    eng.drs.enable(target_hz as f32, current);
                } else {
                    eng.drs.disable();
                }
            })
        }

        // bloom_set_manual_exposure  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_manual_exposure(value: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_manual_exposure", move || {
                engine().renderer.set_manual_exposure(value as f32);
            })
        }

        // bloom_set_aerial_perspective  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_aerial_perspective(strength: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_aerial_perspective", move || {
                engine()
                    .renderer
                    .set_aerial_perspective_strength(strength as f32);
            })
        }

        // bloom_set_env_intensity  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_env_intensity(intensity: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_env_intensity", move || {
                engine().renderer.set_env_intensity(intensity as f32);
            })
        }

        // bloom_set_ssgi_enabled  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_ssgi_enabled(enabled: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_ssgi_enabled", move || {
                engine().renderer.set_ssgi_enabled(enabled != 0.0);
            })
        }

        // bloom_set_path_tracing — 0 off / 1 progressive / 2 realtime
        // (docs/pt/pt-roadmap.md). Needs hardware ray query; without it
        // the request is rejected with a false status.
        #[no_mangle]
        pub extern "C" fn bloom_set_path_tracing(mode: f64) -> f64 {
            $crate::ffi::guard("bloom_set_path_tracing", move || {
                let renderer = &mut engine().renderer;
                let mode = mode as u32;
                if mode == 0 || renderer.pt_supported() {
                    renderer.set_path_tracing(mode);
                    1.0
                } else {
                    0.0
                }
            })
        }

        // bloom_reset_temporal_history — call before the next 3D camera
        // after a cut, teleport, FOV discontinuity, or world load.
        #[no_mangle]
        pub extern "C" fn bloom_reset_temporal_history() -> f64 {
            $crate::ffi::guard_applied("bloom_reset_temporal_history", move || {
                engine().renderer.reset_temporal_history();
            })
        }

        // bloom_path_tracing_supported — 1.0 when the device can trace
        // (same ray-query requirement as Lumen's HW backend), else 0.0.
        #[no_mangle]
        pub extern "C" fn bloom_path_tracing_supported() -> f64 {
            $crate::ffi::guard("bloom_path_tracing_supported", move || {
                if engine().renderer.pt_supported() {
                    1.0
                } else {
                    0.0
                }
            })
        }

        // bloom_set_ssgi_intensity  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_ssgi_intensity(intensity: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_ssgi_intensity", move || {
                engine().renderer.set_ssgi_intensity(intensity as f32);
            })
        }

        // bloom_set_ssgi_radius  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_ssgi_radius(radius: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_ssgi_radius", move || {
                engine().renderer.set_ssgi_radius(radius as f32);
            })
        }

        // bloom_set_dof  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_dof(enabled: f64, focus_distance: f64, aperture: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_dof", move || {
                let r = &mut engine().renderer;
                r.set_dof_enabled(enabled != 0.0);
                r.set_dof_focus_distance(focus_distance as f32);
                r.set_dof_aperture(aperture as f32);
            })
        }

        // bloom_set_dof_range — the band around the focus distance that
        // stays sharp, and the largest blur radius.
        #[no_mangle]
        pub extern "C" fn bloom_set_dof_range(
            near_sharp: f64,
            far_sharp: f64,
            max_blur: f64,
        ) -> f64 {
            $crate::ffi::guard_applied("bloom_set_dof_range", move || {
                engine().renderer.set_dof_range(
                    near_sharp as f32,
                    far_sharp as f32,
                    max_blur as f32,
                );
            })
        }

        // bloom_set_quality_preset  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_quality_preset(preset: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_quality_preset", move || {
                engine().renderer.apply_quality_preset(preset as u32);
            })
        }

        // bloom_set_shadows_enabled  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_shadows_enabled(on: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_shadows_enabled", move || {
                engine().renderer.set_shadows_enabled(on != 0.0);
            })
        }

        // bloom_set_shadows_always_fresh  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_shadows_always_fresh(on: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_shadows_always_fresh", move || {
                engine().renderer.set_shadows_always_fresh(on != 0.0);
            })
        }

        // bloom_set_bloom_enabled  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_bloom_enabled(on: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_bloom_enabled", move || {
                engine().renderer.set_bloom_enabled(on != 0.0);
            })
        }

        // bloom_set_bloom_intensity  [source: art-direction]
        // Scales the bloom contribution added to the HDR scene before tonemap
        // (0 = none, ~0.04 subtle default, higher = stronger glow).
        #[no_mangle]
        pub extern "C" fn bloom_set_bloom_intensity(value: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_bloom_intensity", move || {
                engine().renderer.set_bloom_intensity(value as f32);
            })
        }

        // bloom_set_tonemap  [source: art-direction]
        // Selects the tonemap operator: 0 = compact ACES, 1 = AgX, 2 = full
        // ACES RRT+ODT fit with a 6.0 white point.
        #[no_mangle]
        pub extern "C" fn bloom_set_tonemap(kind: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_tonemap", move || {
                engine().renderer.set_tonemap_kind(kind as u32);
            })
        }

        // bloom_set_color_saturation  [source: art-direction]
        // Post-tonemap output saturation (1 = neutral, 0 = grayscale).
        #[no_mangle]
        pub extern "C" fn bloom_set_color_saturation(value: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_color_saturation", move || {
                engine().renderer.set_color_saturation(value as f32);
            })
        }

        // bloom_set_auto_exposure_key  [source: art-direction]
        // Target scene-average luma for auto-exposure. Lower = the auto-
        // exposure aims for a darker, more saturated midpoint (less wash-out);
        // higher = brighter.
        #[no_mangle]
        pub extern "C" fn bloom_set_auto_exposure_key(key: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_auto_exposure_key", move || {
                engine().renderer.set_auto_exposure_key(key as f32);
            })
        }

        // bloom_set_auto_exposure_rate  [source: art-direction]
        // Per-frame adaptation rate for auto-exposure (0 = frozen, ~0.05 = a
        // smooth eye-adaptation feel, 1 = instant).
        #[no_mangle]
        pub extern "C" fn bloom_set_auto_exposure_rate(rate: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_auto_exposure_rate", move || {
                engine().renderer.set_auto_exposure_rate(rate as f32);
            })
        }

        // bloom_set_volumetric_clouds  [source: art-direction]
        // Draw the cloud deck as a ray-marched volume (thickness m, density,
        // detail erosion 0..1) instead of a flat plane.
        #[no_mangle]
        pub extern "C" fn bloom_set_volumetric_clouds(on: f64, thickness: f64, density: f64, detail: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_volumetric_clouds", move || {
                engine().renderer.set_volumetric_clouds(on != 0.0, thickness as f32, density as f32, detail as f32);
            })
        }

        // bloom_set_volumetric_cloud_quality  [source: art-direction]
        // Volumetric cloud quality: 1 high (detail shades the clouds, creases
        // darken), 0 low (a cheaper march without them).
        #[no_mangle]
        pub extern "C" fn bloom_set_volumetric_cloud_quality(level: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_volumetric_cloud_quality", move || {
                engine().renderer.set_volumetric_cloud_quality(level as f32);
            })
        }

        // bloom_set_volumetric_cloud_reference  [source: art-direction]
        // Measuring tool: draw the volumetric clouds as a converged reference,
        // every pixel marched with `rays` jittered rays and no history; 0 (the
        // default) is the normal march.
        #[no_mangle]
        pub extern "C" fn bloom_set_volumetric_cloud_reference(rays: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_volumetric_cloud_reference", move || {
                engine().renderer.set_volumetric_cloud_reference(rays as f32);
            })
        }

        // bloom_set_cloud_time  [source: art-direction]
        // Hold the time the clouds drift by at `seconds` (repeatable
        // captures); negative gives it back to the clock.
        #[no_mangle]
        pub extern "C" fn bloom_set_cloud_time(seconds: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_cloud_time", move || {
                engine().renderer.set_cloud_time(seconds as f32);
            })
        }

        // bloom_set_cloud_maps  [source: art-direction]
        // Bind loaded cloud maps (coverage, height LUT, displacement) to the
        // sky; 0 for one binds its placeholder. 0 back, logged, when a handle
        // is not a loaded map: nothing changes then.
        #[no_mangle]
        pub extern "C" fn bloom_set_cloud_maps(coverage: f64, height_lut: f64, displacement: f64) -> f64 {
            $crate::ffi::guard("bloom_set_cloud_maps", move || {
                match engine().renderer.set_cloud_maps(coverage as u32, height_lut as u32, displacement as u32) {
                    Ok(()) => 1.0,
                    Err(error) => {
                        eprintln!("bloom: set_cloud_maps: {}", error);
                        0.0
                    }
                }
            })
        }

        // bloom_set_cloud_weather_mix  [source: art-direction]
        // The weather the volumetric clouds take their height profile from:
        // one weight per height-LUT column (normalized), so a weather change
        // can blend. 0 back, logged, when no weight is above 0.
        #[no_mangle]
        pub extern "C" fn bloom_set_cloud_weather_mix(w0: f64, w1: f64, w2: f64, w3: f64) -> f64 {
            $crate::ffi::guard("bloom_set_cloud_weather_mix", move || {
                match engine().renderer.set_cloud_weather_mix([w0 as f32, w1 as f32, w2 as f32, w3 as f32]) {
                    Ok(()) => 1.0,
                    Err(error) => {
                        eprintln!("bloom: set_cloud_weather_mix: {}", error);
                        0.0
                    }
                }
            })
        }

        // bloom_set_cloud_map_scale  [source: art-direction]
        // Metres of ground one coverage-map tile spans (RDR2: 32 km).
        #[no_mangle]
        pub extern "C" fn bloom_set_cloud_map_scale(tile_metres: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_cloud_map_scale", move || {
                engine().renderer.set_cloud_map_scale(tile_metres as f32);
            })
        }

        // bloom_set_cloud_shape  [source: art-direction]
        // RDR2's g_CloudShape: the coverage where each cloud layer starts and
        // where it is full. Both 1 turns a layer off.
        #[no_mangle]
        pub extern "C" fn bloom_set_cloud_shape(layer1_start: f64, layer1_full: f64, layer2_start: f64, layer2_full: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_cloud_shape", move || {
                engine().renderer.set_cloud_shape(layer1_start as f32, layer1_full as f32, layer2_start as f32, layer2_full as f32);
            })
        }

        // bloom_set_cloud_tuning  [source: art-direction]
        // The volumetric clouds' shape and lighting constants (a dev
        // panel's sliders); see Renderer::set_cloud_tuning. A value that is
        // not finite keeps its default.
        #[no_mangle]
        pub extern "C" fn bloom_set_cloud_tuning(
            sigma: f64, erode: f64, erosion_gain: f64, shape_freq: f64, detail_freq: f64, ao: f64, layer_spread: f64, sun: f64, ambient: f64,
        ) -> f64 {
            $crate::ffi::guard_applied("bloom_set_cloud_tuning", move || {
                engine().renderer.set_cloud_tuning([sigma as f32, erode as f32, erosion_gain as f32, shape_freq as f32, detail_freq as f32, ao as f32, layer_spread as f32, sun as f32, ambient as f32]);
            })
        }

        // bloom_set_cloud_coverage_noise  [source: art-direction]
        // The live coverage map's noise (a dev panel): seed, layer 1 cells
        // and octaves, edge cells, layer 2 cells, patch cells and octaves,
        // patch low and high, contrast %, layer 2 offset x and y. The first
        // map setting starts the live maps (renderer/cloud_map_gen.rs). 0,
        // logged, when a value is out of range: nothing changes then.
        #[no_mangle]
        pub extern "C" fn bloom_set_cloud_coverage_noise(
            seed: f64,
            layer1_cells: f64,
            layer1_octaves: f64,
            edge_cells: f64,
            layer2_cells: f64,
            patch_cells: f64,
            patch_octaves: f64,
            patch_low: f64,
            patch_high: f64,
            contrast: f64,
            offset_x: f64,
            offset_y: f64,
        ) -> f64 {
            $crate::ffi::guard("bloom_set_cloud_coverage_noise", move || {
                let args = [
                    seed,
                    layer1_cells,
                    layer1_octaves,
                    edge_cells,
                    layer2_cells,
                    patch_cells,
                    patch_octaves,
                    patch_low,
                    patch_high,
                    contrast,
                    offset_x,
                    offset_y,
                ];
                match engine().renderer.set_cloud_coverage_noise(args) {
                    Ok(()) => 1.0,
                    Err(error) => {
                        eprintln!("bloom: set_cloud_coverage_noise: {}", error);
                        0.0
                    }
                }
            })
        }

        // bloom_set_cloud_displacement_noise  [source: art-direction]
        // The live displacement map's noise: cells, octaves, strength. 0,
        // logged, when a value is out of range.
        #[no_mangle]
        pub extern "C" fn bloom_set_cloud_displacement_noise(
            cells: f64,
            octaves: f64,
            strength: f64,
        ) -> f64 {
            $crate::ffi::guard("bloom_set_cloud_displacement_noise", move || match engine()
                .renderer
                .set_cloud_displacement_noise([cells, octaves, strength])
            {
                Ok(()) => 1.0,
                Err(error) => {
                    eprintln!("bloom: set_cloud_displacement_noise: {}", error);
                    0.0
                }
            })
        }

        // bloom_set_cloud_height_profile  [source: art-direction]
        // One column of the live height LUT (0 cumulus, 1 altocumulus, 2
        // stratus): each layer's amount, bottom, full, fade and top over
        // the cloud band, then the softness base, gain, from and to. 0,
        // logged, when a value is out of range.
        #[no_mangle]
        pub extern "C" fn bloom_set_cloud_height_profile(
            column: f64,
            a1: f64,
            b1: f64,
            f1: f64,
            d1: f64,
            t1: f64,
            a2: f64,
            b2: f64,
            f2: f64,
            d2: f64,
            t2: f64,
            soft_base: f64,
            soft_gain: f64,
            soft_from: f64,
            soft_to: f64,
        ) -> f64 {
            $crate::ffi::guard("bloom_set_cloud_height_profile", move || {
                let args = [
                    a1, b1, f1, d1, t1, a2, b2, f2, d2, t2, soft_base, soft_gain, soft_from,
                    soft_to,
                ];
                match engine().renderer.set_cloud_height_profile(column, args) {
                    Ok(()) => 1.0,
                    Err(error) => {
                        eprintln!("bloom: set_cloud_height_profile: {}", error);
                        0.0
                    }
                }
            })
        }

        // bloom_bake_cloud_maps  [source: art-direction]
        // Write the live maps' cloud_coverage.raw, cloud_height_lut.raw and
        // cloud_displacement.raw into a folder, as the game's offline bake
        // does (waits for the GPU). 0, logged, when a file can't be written.
        #[no_mangle]
        pub extern "C" fn bloom_bake_cloud_maps(dir_ptr: *const u8) -> f64 {
            $crate::ffi::guard("bloom_bake_cloud_maps", move || {
                let dir = $crate::string_header::str_from_header(dir_ptr);
                let resolved: &str = &bloom_resolve_asset_path(dir);
                match engine().renderer.bake_cloud_maps(resolved) {
                    Ok(()) => 1.0,
                    Err(error) => {
                        eprintln!("bloom: bake_cloud_maps '{}': {}", resolved, error);
                        0.0
                    }
                }
            })
        }

        // bloom_draw_cloud_texture  [source: art-direction]
        // Draw a cloud map the sky reads into a 2D rect (a dev panel's
        // preview): source 0 coverage, 1 displacement, 2 height LUT, 3 the
        // weather strip; channel 0 RGB, 1..4 R/G/B/A as grey. 0, logged,
        // when an argument is out of range.
        #[no_mangle]
        pub extern "C" fn bloom_draw_cloud_texture(
            source: f64,
            channel: f64,
            x: f64,
            y: f64,
            w: f64,
            h: f64,
        ) -> f64 {
            $crate::ffi::guard("bloom_draw_cloud_texture", move || {
                match engine()
                    .renderer
                    .draw_cloud_texture(source, channel, x, y, w, h)
                {
                    Ok(()) => 1.0,
                    Err(error) => {
                        eprintln!("bloom: draw_cloud_texture: {}", error);
                        0.0
                    }
                }
            })
        }

        // bloom_set_cloud_volume_noise  [source: art-direction]
        // The clouds' 3D noise settings (a dev panel): seed, shape Perlin
        // cells, shape Worley G/B/A cells, shape Perlin/Worley blend,
        // detail R/G/B cells, warp cells, Worley octave weights 1/2/3,
        // Perlin octave gain (renderer/cloud_noise.rs VolumeNoise). The
        // textures a change touches are made again on the GPU over the next
        // frames. 0, logged, when a value is out of range: nothing changes.
        #[no_mangle]
        pub extern "C" fn bloom_set_cloud_volume_noise(
            seed: f64,
            shape_perlin_cells: f64,
            shape_worley_g: f64,
            shape_worley_b: f64,
            shape_worley_a: f64,
            shape_blend: f64,
            detail_r: f64,
            detail_g: f64,
            detail_b: f64,
            warp_cells: f64,
            worley_w1: f64,
            worley_w2: f64,
            worley_w3: f64,
            perlin_gain: f64,
        ) -> f64 {
            $crate::ffi::guard("bloom_set_cloud_volume_noise", move || {
                let args = [
                    seed,
                    shape_perlin_cells,
                    shape_worley_g,
                    shape_worley_b,
                    shape_worley_a,
                    shape_blend,
                    detail_r,
                    detail_g,
                    detail_b,
                    warp_cells,
                    worley_w1,
                    worley_w2,
                    worley_w3,
                    perlin_gain,
                ];
                match engine().renderer.set_cloud_volume_noise(args) {
                    Ok(()) => 1.0,
                    Err(error) => {
                        eprintln!("bloom: set_cloud_volume_noise: {}", error);
                        0.0
                    }
                }
            })
        }

        // bloom_bake_cloud_noise  [source: art-direction]
        // Write the clouds' 3D noise as drawn (level 0, RGBA8) into a
        // folder: cloud_noise_shape.raw, _detail.raw, _warp.raw (waits
        // for the GPU). 0, logged, when a file can't be written.
        #[no_mangle]
        pub extern "C" fn bloom_bake_cloud_noise(dir_ptr: *const u8) -> f64 {
            $crate::ffi::guard("bloom_bake_cloud_noise", move || {
                let dir = $crate::string_header::str_from_header(dir_ptr);
                let resolved: &str = &bloom_resolve_asset_path(dir);
                match engine().renderer.bake_cloud_noise(resolved) {
                    Ok(()) => 1.0,
                    Err(error) => {
                        eprintln!("bloom: bake_cloud_noise '{}': {}", resolved, error);
                        0.0
                    }
                }
            })
        }

        // bloom_draw_cloud_noise_slice  [source: art-direction]
        // Draw a z-slice of a cloud noise texture into a 2D rect (a dev
        // panel's preview): source 0 shape, 1 detail, 2 warp; channel 0
        // RGB, 1..4 R/G/B/A as grey; slice 0..1 through the volume. 0,
        // logged, when an argument is out of range.
        #[no_mangle]
        pub extern "C" fn bloom_draw_cloud_noise_slice(
            source: f64,
            channel: f64,
            slice: f64,
            x: f64,
            y: f64,
            w: f64,
            h: f64,
        ) -> f64 {
            $crate::ffi::guard("bloom_draw_cloud_noise_slice", move || {
                match engine()
                    .renderer
                    .draw_cloud_noise_slice(source, channel, slice, x, y, w, h)
                {
                    Ok(()) => 1.0,
                    Err(error) => {
                        eprintln!("bloom: draw_cloud_noise_slice: {}", error);
                        0.0
                    }
                }
            })
        }

        // bloom_reset_cloud_history  [source: art-direction]
        // Start the volumetric clouds' history afresh next frame, so a
        // change to them shows at once instead of blending in.
        #[no_mangle]
        pub extern "C" fn bloom_reset_cloud_history() -> f64 {
            $crate::ffi::guard_applied("bloom_reset_cloud_history", move || {
                engine().renderer.reset_cloud_history();
            })
        }

        // bloom_set_cloud_displacement  [source: art-direction]
        // Metres the displacement map moves the clouds' 3D noise lookup, and
        // the metres one tile of it spans.
        #[no_mangle]
        pub extern "C" fn bloom_set_cloud_displacement(reach_metres: f64, tile_metres: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_cloud_displacement", move || {
                engine().renderer.set_cloud_displacement(reach_metres as f32, tile_metres as f32);
            })
        }

        // bloom_set_volumetric_cloud_debug  [source: art-direction]
        // Draw a cloud map over the sky: 0 off, 1 coverage, 2 height LUT,
        // 3 displacement.
        #[no_mangle]
        pub extern "C" fn bloom_set_volumetric_cloud_debug(mode: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_volumetric_cloud_debug", move || {
                engine().renderer.set_volumetric_cloud_debug(mode as f32);
            })
        }

        // bloom_set_auto_exposure_rates  [source: art-direction]
        // Per-frame adaptation rates for a scene that got brighter (exposure
        // falls) and one that got darker (exposure rises).
        #[no_mangle]
        pub extern "C" fn bloom_set_auto_exposure_rates(brighter: f64, darker: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_auto_exposure_rates", move || {
                engine().renderer.set_auto_exposure_rates(brighter as f32, darker as f32);
            })
        }

        // bloom_set_auto_exposure_range  [source: art-direction]
        // Clamp on the auto-exposure multiplier (default 0.1 .. 10).
        #[no_mangle]
        pub extern "C" fn bloom_set_auto_exposure_range(min: f64, max: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_auto_exposure_range", move || {
                engine().renderer.set_auto_exposure_range(min as f32, max as f32);
            })
        }

        // bloom_set_ssao_enabled  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_ssao_enabled(on: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_ssao_enabled", move || {
                engine().renderer.set_ssao_enabled(on != 0.0);
            })
        }

        // bloom_set_ssao_intensity  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_ssao_intensity(value: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_ssao_intensity", move || {
                engine().renderer.set_ssao_strength(value as f32);
            })
        }

        // bloom_set_ssao_radius  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_ssao_radius(world_radius: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_ssao_radius", move || {
                engine().renderer.set_ssao_radius(world_radius as f32);
            })
        }

        // bloom_set_wind  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_wind(
            dir_x: f64,
            dir_z: f64,
            amplitude: f64,
            frequency: f64,
        ) -> f64 {
            $crate::ffi::guard_applied("bloom_set_wind", move || {
                engine().renderer.set_wind(
                    dir_x as f32,
                    dir_z as f32,
                    amplitude as f32,
                    frequency as f32,
                );
            })
        }

        // bloom_set_model_foliage_wind  [EN-041]
        //
        // Mark a cached model as a plant so the wind bends it. amount ~1.0 for a
        // tree. The engine used to sway alpha-cut materials only, so leaf cards
        // fluttered and every trunk stood rigid.
        #[no_mangle]
        pub extern "C" fn bloom_set_model_foliage_wind(model: f64, amount: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_model_foliage_wind", move || {
                engine()
                    .renderer
                    .set_model_foliage_wind(model.to_bits(), amount as f32);
            })
        }

        // bloom_set_foliage_shadow_motion  [EN-041]
        //
        // Let foliage sway in the shadow pass too, so the canopy dapple moves.
        // NOT free: a moving caster cannot reuse the cached static shadow depth.
        #[no_mangle]
        pub extern "C" fn bloom_set_foliage_shadow_motion(on: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_foliage_shadow_motion", move || {
                engine().renderer.set_foliage_shadow_motion(on > 0.5);
            })
        }

        // bloom_set_cutout_edge_fade  [EN-071]
        //
        // Thin out leaf cards as they turn edge on to the view (0 / 0 = off).
        #[no_mangle]
        pub extern "C" fn bloom_set_cutout_edge_fade(full: f64, none: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_cutout_edge_fade", move || {
                engine()
                    .renderer
                    .set_cutout_edge_fade(full as f32, none as f32);
            })
        }

        // bloom_set_cutout_env_specular  [EN-071]
        //
        // Share of the environment's specular reflection that cut-out materials keep (1 = all).
        #[no_mangle]
        pub extern "C" fn bloom_set_cutout_env_specular(keep: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_cutout_env_specular", move || {
                engine().renderer.set_cutout_env_specular(keep as f32);
            })
        }

        // bloom_set_output_scale  [EN-046]
        //
        // Shrink the SWAPCHAIN, not the G-buffer. This is the only knob that touches
        // the fixed cost of the TSR upscale + final composite, which is what actually
        // dominates a 4K frame — render_scale does not.
        #[no_mangle]
        pub extern "C" fn bloom_set_output_scale(scale: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_output_scale", move || {
                engine().renderer.set_output_scale(scale as f32);
            })
        }

        #[no_mangle]
        pub extern "C" fn bloom_get_output_scale() -> f64 {
            $crate::ffi::guard("bloom_get_output_scale", move || {
                engine().renderer.output_scale() as f64
            })
        }

        // bloom_set_cloud_shadows  [EN-040]
        //
        // Opt the world into the deck the sky is already drawing. strength 0
        // (the default) = sky-only clouds, which is what every game that never
        // calls this keeps.
        #[no_mangle]
        pub extern "C" fn bloom_set_weather(cloud_cover: f64, wetness: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_weather", move || {
                engine()
                    .renderer
                    .set_weather(cloud_cover as f32, wetness as f32);
            })
        }

        // bloom_set_cloud_shadows
        #[no_mangle]
        pub extern "C" fn bloom_set_cloud_shadows(
            strength: f64,
            deck_height: f64,
            feature_scale: f64,
            drift_speed: f64,
        ) -> f64 {
            $crate::ffi::guard_applied("bloom_set_cloud_shadows", move || {
                engine().renderer.set_cloud_shadows(
                    strength as f32,
                    deck_height as f32,
                    feature_scale as f32,
                    drift_speed as f32,
                );
            })
        }

        // bloom_set_ssr_enabled  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_ssr_enabled(on: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_ssr_enabled", move || {
                engine().renderer.set_ssr_enabled(on != 0.0);
            })
        }

        // bloom_set_ssr_range  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_ssr_range(max_distance: f64, steps: f64, curve: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_ssr_range", move || {
                engine()
                    .renderer
                    .set_ssr_range(max_distance as f32, steps as f32, curve as f32);
            })
        }

        // bloom_set_ssr_strength  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_ssr_strength(strength: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_ssr_strength", move || {
                engine().renderer.set_ssr_strength(strength as f32);
            })
        }

        // bloom_set_motion_blur_enabled  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_motion_blur_enabled(on: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_motion_blur_enabled", move || {
                engine().renderer.set_motion_blur_enabled(on != 0.0);
            })
        }

        // bloom_set_sss_enabled  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_sss_enabled(on: f64) -> f64 {
            $crate::ffi::guard_applied("bloom_set_sss_enabled", move || {
                engine().renderer.set_sss_enabled(on != 0.0);
            })
        }

        // bloom_set_profiler_enabled  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_profiler_enabled(on: f64) {
            $crate::ffi::guard("bloom_set_profiler_enabled", move || {
                engine().profiler.set_enabled(on != 0.0);
            })
        }

        // bloom_set_music_volume  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_music_volume(handle: f64, volume: f64) {
            $crate::ffi::guard("bloom_set_music_volume", move || {
                engine().audio.set_music_volume(handle, volume as f32);
            })
        }

        // bloom_add_directional_light  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_add_directional_light(
            dx: f64,
            dy: f64,
            dz: f64,
            r: f64,
            g: f64,
            b: f64,
            intensity: f64,
        ) {
            $crate::ffi::guard("bloom_add_directional_light", move || {
                engine().renderer.add_directional_light(
                    dx as f32,
                    dy as f32,
                    dz as f32,
                    r as f32,
                    g as f32,
                    b as f32,
                    intensity as f32,
                );
            })
        }

        // bloom_add_point_light  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_add_point_light(
            x: f64,
            y: f64,
            z: f64,
            range: f64,
            r: f64,
            g: f64,
            b: f64,
            intensity: f64,
        ) {
            $crate::ffi::guard("bloom_add_point_light", move || {
                engine().renderer.add_point_light(
                    x as f32,
                    y as f32,
                    z as f32,
                    range as f32,
                    r as f32,
                    g as f32,
                    b as f32,
                    intensity as f32,
                );
            })
        }

        // bloom_add_shadowed_point_light  [issue #132 local VSM]
        #[no_mangle]
        pub extern "C" fn bloom_add_shadowed_point_light(
            x: f64,
            y: f64,
            z: f64,
            range: f64,
            r: f64,
            g: f64,
            b: f64,
            intensity: f64,
        ) -> f64 {
            $crate::ffi::guard("bloom_add_shadowed_point_light", move || {
                f64::from(engine().renderer.add_shadowed_point_light(
                    x as f32,
                    y as f32,
                    z as f32,
                    range as f32,
                    r as f32,
                    g as f32,
                    b as f32,
                    intensity as f32,
                ))
            })
        }

        // bloom_set_local_light_shadows  [renderer/local_light_shadows.rs]
        #[no_mangle]
        pub extern "C" fn bloom_set_local_light_shadows(max_lights: f64, resolution: f64) -> f64 {
            $crate::ffi::guard("bloom_set_local_light_shadows", move || {
                f64::from(engine().renderer.set_local_light_shadows(
                    max_lights.clamp(0.0, 16.0) as u32,
                    resolution.clamp(0.0, 4096.0) as u32,
                ))
            })
        }

        // bloom_add_point_light_with_shadow  [renderer/local_light_shadows.rs]
        #[no_mangle]
        pub extern "C" fn bloom_add_point_light_with_shadow(
            x: f64,
            y: f64,
            z: f64,
            range: f64,
            r: f64,
            g: f64,
            b: f64,
            intensity: f64,
        ) -> f64 {
            $crate::ffi::guard("bloom_add_point_light_with_shadow", move || {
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
            })
        }

        // bloom_add_shadowed_spot_light  [issue #132 local VSM]
        #[no_mangle]
        pub extern "C" fn bloom_add_shadowed_spot_light(
            x: f64,
            y: f64,
            z: f64,
            direction_x: f64,
            direction_y: f64,
            direction_z: f64,
            range: f64,
            inner_cone_degrees: f64,
            outer_cone_degrees: f64,
            r: f64,
            g: f64,
            b: f64,
            intensity: f64,
        ) -> f64 {
            $crate::ffi::guard("bloom_add_shadowed_spot_light", move || {
                f64::from(engine().renderer.add_shadowed_spot_light(
                    x as f32,
                    y as f32,
                    z as f32,
                    direction_x as f32,
                    direction_y as f32,
                    direction_z as f32,
                    range as f32,
                    inner_cone_degrees as f32,
                    outer_cone_degrees as f32,
                    r as f32,
                    g as f32,
                    b as f32,
                    intensity as f32,
                ))
            })
        }

        // bloom_set_cursor_shape  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_set_cursor_shape(shape: f64) {
            $crate::ffi::guard("bloom_set_cursor_shape", move || {
                engine().input.cursor_shape = shape as u32;
            })
        }

        // bloom_enable_shadows  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_enable_shadows() -> f64 {
            $crate::ffi::guard_applied("bloom_enable_shadows", move || {
                engine().renderer.shadow_map.enable();
            })
        }

        // bloom_disable_shadows  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_disable_shadows() -> f64 {
            $crate::ffi::guard_applied("bloom_disable_shadows", move || {
                engine().renderer.shadow_map.disable();
            })
        }

        // bloom_dump_shadow_map  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_dump_shadow_map(path_ptr: *const u8) {
            $crate::ffi::guard("bloom_dump_shadow_map", move || {
                let path = $crate::string_header::str_from_header(path_ptr).to_string();
                engine().renderer.dump_shadow_map(&path);
            })
        }

        // bloom_enable_postfx  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_enable_postfx() {
            $crate::ffi::guard("bloom_enable_postfx", move || {
                let eng = engine();
                let w = eng.renderer.width();
                let h = eng.renderer.height();
                let fmt = eng.renderer.surface_format();
                eng.postfx = Some($crate::postfx::PostFxPipeline::new(
                    &eng.renderer.device,
                    w,
                    h,
                    fmt,
                ));
            })
        }

        // bloom_disable_postfx  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_disable_postfx() {
            $crate::ffi::guard("bloom_disable_postfx", move || {
                engine().postfx = None;
            })
        }

        // bloom_splat_impulse  [source: macos]
        #[no_mangle]
        pub extern "C" fn bloom_splat_impulse(x: f64, z: f64, radius: f64, strength: f64) {
            $crate::ffi::guard("bloom_splat_impulse", move || {
                engine().renderer.impulse_field.submit_splat(
                    x as f32,
                    z as f32,
                    radius as f32,
                    strength as f32,
                );
            })
        }
    };
}
