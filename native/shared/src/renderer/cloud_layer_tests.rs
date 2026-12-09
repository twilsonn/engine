//! The volumetric clouds' layer (shaders/common/cloud_layer.wgsl), run on
//! the GPU: a flat band drawn to VC_DRAW_RADIUS of horizontal distance round
//! the camera, fed rays from a camera below, inside and above it. Expected
//! distances are worked by hand from the slab: height difference / dir.y,
//! and the radius / the ray's horizontal length.

use wgpu::util::DeviceExt;

const LAYER_WGSL: &str = include_str!("../../shaders/common/cloud_layer.wgsl");

const HARNESS_WGSL: &str = "
struct Case { cam: vec4<f32>, dir: vec4<f32>, extra: vec4<f32>, p: vec4<f32> };
@group(0) @binding(0) var<storage, read> cases: array<Case>;
@group(0) @binding(1) var<storage, read_write> outs: array<vec4<f32>>;
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let c = cases[id.x];
    // cam.w = draw radius, dir.w = base, extra.x = top, extra.y = a
    // horizontal distance for the draw fade.
    let span = vc_layer_span(c.cam.xyz, normalize(c.dir.xyz), c.dir.w, c.extra.x, c.cam.w);
    outs[id.x] = vec4<f32>(span, 0.0, vc_draw_fade(c.extra.y));
}
";

/// One case: camera, direction, band, radius, and a distance to fade at.
struct Case {
    cam: [f32; 3],
    dir: [f32; 3],
    base: f32,
    top: f32,
    max_dist: f32,
    p: [f32; 3],
    fade_t: f32,
}

fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::all(),
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())).ok()?;
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("cloud-layer-test"),
        required_limits: wgpu::Limits::downlevel_defaults(),
        ..Default::default()
    }))
    .ok()
}

/// (entry, end, height of `p`, draw fade at `fade_t`) for each case, or None without a GPU.
fn run(cases: &[Case]) -> Option<Vec<[f32; 4]>> {
    let (device, queue) = device()?;
    let src = format!("{LAYER_WGSL}\n{HARNESS_WGSL}");
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("cloud-layer-test"),
        source: wgpu::ShaderSource::Wgsl(src.into()),
    });
    let input: Vec<f32> = cases
        .iter()
        .flat_map(|c| {
            [
                c.cam[0], c.cam[1], c.cam[2], c.max_dist, c.dir[0], c.dir[1], c.dir[2], c.base, c.top, c.fade_t, 0.0, 0.0,
                c.p[0], c.p[1], c.p[2], 0.0,
            ]
        })
        .collect();
    let input_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("cases"),
        contents: bytemuck::cast_slice(&input),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let size = (cases.len() * 16) as u64;
    let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("outs"),
        size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let read_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("read"),
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("cloud-layer-test"),
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: input_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: out_buf.as_entire_binding() },
        ],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(cases.len() as u32, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&out_buf, 0, &read_buf, 0, size);
    queue.submit([encoder.finish()]);
    read_buf.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None }).ok()?;
    let data: Vec<f32> = bytemuck::cast_slice(&read_buf.slice(..).get_mapped_range()).to_vec();
    Some(data.chunks(4).map(|c| [c[0], c[1], c[2], c[3]]).collect())
}

/// A constant of the layer file, read from its source.
fn layer_const(name: &str) -> f32 {
    let at = LAYER_WGSL.find(&format!("const {name}: f32 = ")).unwrap_or_else(|| panic!("{name} declared"));
    let rest = &LAYER_WGSL[at..];
    let value = &rest[rest.find('=').unwrap() + 1..rest.find(';').unwrap()];
    value.trim().parse().unwrap()
}

/// The game's band (base 1100 m, top 3100 m) drawn to 18 km round the camera.
fn case(cam: [f32; 3], dir: [f32; 3]) -> Case {
    Case { cam, dir, base: 1100.0, top: 3100.0, max_dist: 18000.0, p: [0.0, 0.0, 0.0], fade_t: 0.0 }
}

fn near(got: f32, want: f32, tol: f32) -> bool {
    (got - want).abs() <= tol
}

fn empty(o: [f32; 4]) -> bool {
    o[1] <= o[0]
}

#[test]
fn a_vertical_ray_crosses_the_flat_band_from_below_inside_and_above() {
    let up = [0.0, 1.0, 0.0];
    let down = [0.0, -1.0, 0.0];
    let cases = [
        case([0.0, 2.0, 0.0], up),
        case([0.0, 2.0, 0.0], down),
        case([30.0, 2000.0, -7.0], up),
        case([30.0, 2000.0, -7.0], down),
        case([0.0, 5000.0, 0.0], down),
        case([0.0, 5000.0, 0.0], up),
    ];
    let Some(out) = run(&cases) else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    let want = [(1098.0, 3098.0), (0.0, -1.0), (0.0, 1100.0), (0.0, 900.0), (1900.0, 3900.0), (0.0, -1.0)];
    for (i, (o, w)) in out.iter().zip(want).enumerate() {
        if w.1 < 0.0 {
            assert!(empty(*o), "case {i}: {o:?} should be empty");
        } else {
            assert!(near(o[0], w.0, 0.05) && near(o[1], w.1, 0.05), "case {i}: {o:?}, want {w:?}");
        }
    }
}

#[test]
fn a_ray_ends_at_the_draw_radius_round_the_camera_not_a_fixed_span() {
    let (s3, c3) = (3.0f32.to_radians().sin(), 3.0f32.to_radians().cos());
    let (s5, c5) = (5.0f32.to_radians().sin(), 5.0f32.to_radians().cos());
    let (s10, c10) = (10.0f32.to_radians().sin(), 10.0f32.to_radians().cos());
    let cases = [
        // From the ground, 10 degrees up: through the whole band inside 18 km.
        case([0.0, 2.0, 0.0], [c10, s10, 0.0]),
        // 5 degrees up: in at 12.6 km, out of the radius before the top.
        case([0.0, 2.0, 0.0], [0.0, s5, c5]),
        // 3 degrees up: the base is 21 km out, past the radius: nothing drawn,
        // but where it would enter is known.
        case([0.0, 2.0, 0.0], [c3, s3, 0.0]),
        // Level, inside the band (a plane): to the radius, not forever.
        case([0.0, 2000.0, 0.0], [1.0, 0.0, 0.0]),
        // Level from the ground or above it: never in.
        case([0.0, 2.0, 0.0], [1.0, 0.0, 0.0]),
        case([0.0, 5000.0, 0.0], [1.0, 0.0, 0.0]),
        // From above, 3 degrees down: the top is 36 km out, past the radius.
        case([0.0, 5000.0, 0.0], [0.0, -s3, c3]),
        // From the ground, toward the ground: nothing.
        case([0.0, 2.0, 0.0], [0.0, -s3, c3]),
    ];
    let Some(out) = run(&cases) else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    let tol = 1.0;
    assert!(near(out[0][0], 1098.0 / s10, tol) && near(out[0][1], 3098.0 / s10, tol), "10 deg: {:?}", out[0]);
    assert!(near(out[1][0], 1098.0 / s5, tol) && near(out[1][1], 18000.0 / c5, tol), "5 deg: {:?}", out[1]);
    assert!(empty(out[2]) && near(out[2][0], 1098.0 / s3, tol), "3 deg: {:?}", out[2]);
    assert!(out[3][0] == 0.0 && near(out[3][1], 18000.0, tol), "level inside: {:?}", out[3]);
    for i in [4, 5, 6, 7] {
        assert!(empty(out[i]), "case {i}: {:?} should be empty", out[i]);
    }
}

#[test]
fn clouds_fade_into_the_haze_by_the_draw_radius() {
    // Cloud is drawn to VC_DRAW_RADIUS of horizontal distance round the
    // camera, then the sky's haze takes over smoothly: by horizontal
    // distance, so a camera inside or above the band fades distant cloud
    // the same way.
    let radius = layer_const("VC_DRAW_RADIUS");
    let width = layer_const("VC_DRAW_FADE");
    assert_eq!(radius, 18000.0, "the user's 18 km");
    assert!(width > 0.0 && width < radius, "fade {width}");
    let at = |r: f32| {
        let mut c = case([0.0, 2.0, 0.0], [0.0, 1.0, 0.0]);
        c.fade_t = r;
        c
    };
    let rs = [0.0, radius - width - 1.0, radius - width * 0.75, radius - width * 0.5, radius - width * 0.25, radius, radius + 5000.0];
    let cases: Vec<Case> = rs.iter().map(|&r| at(r)).collect();
    let Some(out) = run(&cases) else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    let f: Vec<f32> = out.iter().map(|o| o[3]).collect();
    assert_eq!((f[0], f[1]), (1.0, 1.0), "full cloud before the fade: {f:?}");
    assert!(f[2] < 1.0 && f[2] > f[3] && f[3] > f[4] && f[4] > 0.0, "a smooth fall: {f:?}");
    // Within rounding: the GPU's smoothstep divides through a reciprocal.
    assert!(f[5] < 1e-6 && f[6] < 1e-6, "none past the radius: {f:?}");
}
