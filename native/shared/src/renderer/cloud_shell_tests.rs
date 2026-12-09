//! The cloud shell's geometry (shaders/common/cloud_shell.wgsl), run on the
//! GPU: the functions the march and the shadow map use, fed rays from a
//! camera below, inside and above the band. Expected distances are worked
//! by hand from the sphere: a ray level at the camera reaches height h at
//! sqrt((R + h)^2 - (R + h_cam)^2).

use wgpu::util::DeviceExt;

const SHELL_WGSL: &str = include_str!("../../shaders/common/cloud_shell.wgsl");
const R: f64 = 6_360_000.0;

const HARNESS_WGSL: &str = "
struct Case { cam: vec4<f32>, dir: vec4<f32>, extra: vec4<f32>, p: vec4<f32> };
@group(0) @binding(0) var<storage, read> cases: array<Case>;
@group(0) @binding(1) var<storage, read_write> outs: array<vec4<f32>>;
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let c = cases[id.x];
    // cam.w = max distance, dir.w = base, extra.x = top, extra.y = a
    // distance along the ray for the draw fade.
    let span = vc_shell_span(c.cam.xyz, normalize(c.dir.xyz), c.dir.w, c.extra.x, c.cam.w);
    outs[id.x] = vec4<f32>(span, vc_shell_height(c.p.xyz, c.cam.xyz), vc_draw_fade(c.extra.y));
}
";

/// One case: camera, direction, band, and a point whose height to report.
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
        label: Some("cloud-shell-test"),
        required_limits: wgpu::Limits::downlevel_defaults(),
        ..Default::default()
    }))
    .ok()
}

/// (entry, end, height of `p`, draw fade at `fade_t`) for each case, or None without a GPU.
fn run(cases: &[Case]) -> Option<Vec<[f32; 4]>> {
    let (device, queue) = device()?;
    let src = format!("{SHELL_WGSL}\n{HARNESS_WGSL}");
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("cloud-shell-test"),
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
        label: Some("cloud-shell-test"),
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

/// How far a ray level at height `from` runs before it is at height `to`.
fn level_reach(from: f64, to: f64) -> f32 {
    (((R + to) * (R + to) - (R + from) * (R + from)).sqrt()) as f32
}

fn case(cam: [f32; 3], dir: [f32; 3]) -> Case {
    // The game's band: base 1100 m, top 3100 m.
    Case { cam, dir, base: 1100.0, top: 3100.0, max_dist: 1e7, p: [0.0, 0.0, 0.0], fade_t: 0.0 }
}

fn near(got: f32, want: f32, tol: f32) -> bool {
    (got - want).abs() <= tol
}

#[test]
fn a_level_ray_is_bounded_by_the_shell_from_below_inside_and_above() {
    let level = [1.0, 0.0, 0.0];
    let mut capped = case([0.0, 2.0, 0.0], level);
    capped.max_dist = 60000.0;
    let cases = [
        // From the ground: in at the base's horizon, out through the top's.
        case([0.0, 2.0, 0.0], level),
        // Inside the band: out through the top.
        case([0.0, 2000.0, 0.0], level),
        // Above it: never in.
        case([0.0, 5000.0, 0.0], level),
        // Past the marched range: empty, but its entry is still known.
        capped,
    ];
    let Some(out) = run(&cases) else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    let (enter, leave) = (level_reach(2.0, 1100.0), level_reach(2.0, 3100.0));
    assert!(near(out[0][0], enter, 5.0) && near(out[0][1], leave, 5.0), "from the ground {:?}, want {enter} .. {leave}", out[0]);
    let leave_inside = level_reach(2000.0, 3100.0);
    assert!(out[1][0] == 0.0 && near(out[1][1], leave_inside, 5.0), "inside {:?}, want 0 .. {leave_inside}", out[1]);
    assert!(out[2][1] <= out[2][0], "above, looking level: {:?}", out[2]);
    assert!(out[3][1] <= out[3][0] && near(out[3][0], enter, 5.0), "capped {:?}", out[3]);
}

#[test]
fn a_vertical_ray_crosses_the_band_where_a_flat_slab_would() {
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
            assert!(o[1] <= o[0], "case {i}: {o:?} should be empty");
        } else {
            assert!(near(o[0], w.0, 0.5) && near(o[1], w.1, 0.5), "case {i}: {o:?}, want {w:?}");
        }
    }
}

#[test]
fn a_ray_toward_the_ground_ends_there() {
    let cases = [
        // From the ground, 3 degrees down: on the ground ~40 m out, no cloud.
        case([0.0, 2.0, 0.0], [0.0, -0.0523, 0.9986]),
        // From above the band, 3 degrees down: through the band, then the
        // ground, so the march ends where it leaves the base.
        case([0.0, 5000.0, 0.0], [0.0, -0.0523, 0.9986]),
    ];
    let Some(out) = run(&cases) else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    assert!(out[0][1] <= out[0][0], "from the ground: {:?}", out[0]);
    // A flat slab: in at 1900 / sin(3 deg) = 36.3 km, out at 74.5 km; the
    // shell curves away, so both come a little later.
    let (enter, leave) = (out[1][0], out[1][1]);
    assert!(enter > 36_000.0 && enter < 40_000.0 && leave > 74_000.0 && leave < 90_000.0, "from above: {:?}", out[1]);
}

#[test]
fn distant_cloud_sits_lower_by_the_curvature_and_the_deck_overhead_does_not() {
    let mut far = case([0.0, 2.0, 0.0], [0.0, 1.0, 0.0]);
    far.p = [10000.0, 1100.0, 0.0];
    let mut overhead = case([10000.0, 2.0, 0.0], [0.0, 1.0, 0.0]);
    overhead.p = [10000.0, 1100.0, 0.0];
    let Some(out) = run(&[far, overhead]) else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    // 10 km out a point at y = 1100 stands d^2 / 2R = 7.86 m higher above
    // the planet: the band there is that much lower in the world.
    let rise = (1e8 / (2.0 * R)) as f32;
    assert!(near(out[0][2], 1100.0 + rise, 0.05), "far: {}", out[0][2]);
    assert!(near(out[1][2], 1100.0, 0.01), "overhead: {}", out[1][2]);
}

/// A constant of the shell file, read from its source.
fn shell_const(name: &str) -> f32 {
    let at = SHELL_WGSL.find(&format!("const {name}: f32 = ")).unwrap_or_else(|| panic!("{name} declared"));
    let rest = &SHELL_WGSL[at..];
    let value = &rest[rest.find('=').unwrap() + 1..rest.find(';').unwrap()];
    value.trim().parse().unwrap()
}

#[test]
fn clouds_fade_into_the_haze_by_the_draw_distance_along_the_ray() {
    // Option A (T5): cloud is drawn to about 15-20 km along the ray, then
    // the sky's haze takes over smoothly; measured along the ray, so it
    // holds from inside and above the band too.
    let cap = shell_const("VC_DRAW_DIST");
    let width = shell_const("VC_DRAW_FADE");
    assert!((12_000.0..=25_000.0).contains(&cap) && width > 0.0 && width < cap, "cap {cap}, fade {width}");
    let at = |t: f32| {
        let mut c = case([0.0, 2.0, 0.0], [0.0, 1.0, 0.0]);
        c.fade_t = t;
        c
    };
    let ts = [0.0, cap - width - 1.0, cap - width * 0.75, cap - width * 0.5, cap - width * 0.25, cap, cap + 5000.0];
    let cases: Vec<Case> = ts.iter().map(|&t| at(t)).collect();
    let Some(out) = run(&cases) else {
        eprintln!("skip: no GPU adapter");
        return;
    };
    let f: Vec<f32> = out.iter().map(|o| o[3]).collect();
    assert_eq!((f[0], f[1]), (1.0, 1.0), "full cloud before the fade: {f:?}");
    assert!(f[2] < 1.0 && f[2] > f[3] && f[3] > f[4] && f[4] > 0.0, "a smooth fall: {f:?}");
    // Within rounding: the GPU's smoothstep divides through a reciprocal.
    assert!(f[5] < 1e-6 && f[6] < 1e-6, "none past the cap: {f:?}");
}
