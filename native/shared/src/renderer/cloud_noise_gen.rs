//! The clouds' 3D noise made on the GPU (`cloud_noise_gen.wgsl`): the
//! shape, detail and warp textures of `cloud_noise.rs`, from `VolumeNoise`
//! settings. At startup it fills them with the defaults (the noise the CPU
//! baked before, within a code); a dev panel changes a setting and the
//! textures it touches are made again before the clouds are drawn.
//!
//! The noise is a hash of the lattice coordinates, not drawn from a random
//! stream as the 2D maps' lattices are (`cloud_map_gen.rs`), so there is no
//! table to draw on the CPU and upload: each thread hashes its own cells.
//!
//! Each texel is a byte per channel written into a buffer in the textures'
//! layout (rows padded for the copy); the mips are the 2x2x2 rounded mean of
//! the level above, as the CPU made them, then each level is copied into its
//! texture. The buffer is kept for the bake's read-back.

use super::cloud_noise::{mip_levels, CloudNoise, VolumeNoise, VolumeParams, VOLUME_SIZES};
use super::Renderer;

/// Mip levels of the largest volume: the stride of the WGSL level tables.
const MAX_LEVELS: u32 = 8;
/// A copy's rows are a multiple of 256 bytes: 64 RGBA8 texels.
const MIN_PITCH: u32 = 64;
/// Per-dispatch job, at a 256-byte dynamic offset.
const JOB_STRIDE: u64 = 256;
/// The profiler label of a rebuild frame's pass.
pub(super) const PROFILER_LABEL: &str = "cloud_noise_build";
/// A live rebuild's work per frame, in lattice lookups (`texel_cost`).
/// The whole shape volume is ~580M (3.2 ms on an RTX 3090): at this budget
/// it takes four frames of ~0.8 ms, and detail and warp one together.
pub(super) const FRAME_BUDGET: u64 = 150_000_000;

/// Lattice points one texel of `p` reads: 27 cells for each of a Worley
/// fBm's 3 octaves, 8 corners for each of a Perlin fBm's 4. The GPU time of
/// a volume follows it.
pub(super) fn texel_cost(p: &VolumeParams) -> u64 {
    use super::cloud_noise::{KIND_PERLIN, KIND_PERLIN_WORLEY, KIND_WORLEY};
    p.kind
        .iter()
        .map(|&k| match k {
            KIND_WORLEY => 81,
            KIND_PERLIN => 32,
            KIND_PERLIN_WORLEY => 32,
            _ => 0,
        })
        .sum()
}

/// A volume being made over several frames: its settings as it started,
/// and the next z-slice of level 0 to make.
#[derive(Copy, Clone, Debug, PartialEq)]
struct InFlight {
    volume: usize,
    params: VolumeParams,
    next_z: u32,
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct Job {
    /// volume, level, 0, 0
    a: [u32; 4],
    _pad: [u32; 60],
}

/// Where each level of each volume sits in the output buffer: [volume][level]
/// = (first word, side, row pitch in words).
fn layout() -> Vec<Vec<(u32, u32, u32)>> {
    let mut at = 0;
    VOLUME_SIZES
        .iter()
        .map(|&size| {
            (0..mip_levels(size))
                .map(|l| {
                    let side = size >> l;
                    let pitch = side.max(MIN_PITCH);
                    let level = (at, side, pitch);
                    at += pitch * side * side;
                    level
                })
                .collect()
        })
        .collect()
}

/// The generator's WGSL, with the volume sizes and level tables filled in.
pub(super) fn cloud_noise_gen_wgsl() -> String {
    let levels = layout();
    let table = |f: fn(&(u32, u32, u32)) -> u32| {
        levels
            .iter()
            .flat_map(|v| (0..MAX_LEVELS as usize).map(move |l| v.get(l).map_or(0, f)))
            .map(|x| format!("{x}u"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let entries = 3 * MAX_LEVELS;
    format!(
        "const MAX_LEVELS: u32 = {MAX_LEVELS}u;\nconst VOLUME_SIZE = array<u32, 3>({}u, {}u, {}u);\n\
         const LEVEL_AT = array<u32, {entries}>({});\nconst LEVEL_PITCH = array<u32, {entries}>({});\n{}",
        VOLUME_SIZES[0],
        VOLUME_SIZES[1],
        VOLUME_SIZES[2],
        table(|l| l.0),
        table(|l| l.2),
        include_str!("cloud_noise_gen.wgsl"),
    )
}

pub(super) struct CloudNoiseGen {
    /// What the textures should be made from (the FFI sets it).
    pub(super) settings: VolumeNoise,
    /// Each volume's channels as its texture holds them; None before the first build.
    built: [Option<VolumeParams>; 3],
    /// A live rebuild in progress; its texture keeps the old noise until it is whole.
    in_flight: Option<InFlight>,
    /// A frame has been drawn with the textures (`build_frame`): later changes are time-sliced.
    drawn: bool,
    params: wgpu::Buffer,
    /// Written once at creation; held so it lives as long as bg1, which reads it.
    _jobs: wgpu::Buffer,
    out: wgpu::Buffer,
    bg0: wgpu::BindGroup,
    bg1: wgpu::BindGroup,
    texel: wgpu::ComputePipeline,
    mip: wgpu::ComputePipeline,
}

/// The job of a mip level: [volume, level, 0, 0].
fn job_index(volume: usize, level: u32) -> u32 {
    volume as u32 * MAX_LEVELS + level
}

/// The job of level 0 from slice `z`: [volume, 0, z, 0], after the mip jobs.
fn slab_job(volume: usize, z: u32) -> u32 {
    let before: u32 = VOLUME_SIZES[..volume].iter().sum();
    3 * MAX_LEVELS + before + z
}

impl CloudNoiseGen {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        use wgpu::util::DeviceExt;
        let levels = layout();
        let words: u64 = levels.iter().flatten().map(|l| (l.2 * l.1 * l.1) as u64).sum();
        let out = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cloud_noise_gen_out"),
            size: words * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cloud_noise_gen_params"),
            size: 3 * std::mem::size_of::<VolumeParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut jobs: Vec<Job> = (0..3 * MAX_LEVELS)
            .map(|i| Job { a: [i / MAX_LEVELS, i % MAX_LEVELS, 0, 0], _pad: [0; 60] })
            .collect();
        for (v, &size) in VOLUME_SIZES.iter().enumerate() {
            jobs.extend((0..size).map(|z| Job { a: [v as u32, 0, z, 0], _pad: [0; 60] }));
        }
        let jobs = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cloud_noise_gen_jobs"),
            contents: bytemuck::cast_slice(&jobs),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let uniform = |binding, dynamic| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: dynamic,
                min_binding_size: None,
            },
            count: None,
        };
        let bgl0 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cloud_noise_gen_bgl0"),
            entries: &[
                uniform(0, false),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let bgl1 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cloud_noise_gen_bgl1"),
            entries: &[uniform(0, true)],
        });
        let bg0 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cloud_noise_gen_bg0"),
            layout: &bgl0,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: out.as_entire_binding() },
            ],
        });
        let bg1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cloud_noise_gen_bg1"),
            layout: &bgl1,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &jobs,
                    offset: 0,
                    size: std::num::NonZeroU64::new(std::mem::size_of::<Job>() as u64),
                }),
            }],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cloud_noise_gen"),
            source: wgpu::ShaderSource::Wgsl(cloud_noise_gen_wgsl().into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cloud_noise_gen_layout"),
            bind_group_layouts: &[Some(&bgl0), Some(&bgl1)],
            immediate_size: 0,
        });
        let pipeline = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        Self {
            settings: VolumeNoise::default(),
            built: [None; 3],
            in_flight: None,
            drawn: false,
            params,
            _jobs: jobs,
            out,
            bg0,
            bg1,
            texel: pipeline("noise_texel"),
            mip: pipeline("noise_mip"),
        }
    }

    /// The volumes whose texture no longer matches the settings.
    fn stale(&self) -> [bool; 3] {
        std::array::from_fn(|v| self.built[v] != Some(self.settings.params(v)))
    }

    /// Work is waiting: a setting changed since the last build (or there
    /// was none), or a rebuild is part way.
    pub(super) fn dirty(&self) -> bool {
        self.in_flight.is_some() || self.stale().contains(&true)
    }

    /// Make the volumes whose settings changed into `volumes` (shape,
    /// detail, warp), recorded in `encoder`; nothing when none did. With a
    /// `budget` (lattice lookups, `texel_cost`), stop once this frame's
    /// work would pass it and carry on next frame; a texture is written
    /// only once its volume is whole, so the clouds never draw a part-made
    /// one. A volume started keeps the settings it started with: one that
    /// changes again meanwhile is made again after it.
    pub(super) fn build(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        volumes: &[wgpu::Texture; 3],
        timestamp_writes: Option<wgpu::ComputePassTimestampWrites<'_>>,
        budget: Option<u64>,
    ) {
        if !self.dirty() {
            return;
        }
        let levels = layout();
        let stride = std::mem::size_of::<VolumeParams>() as u64;
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(PROFILER_LABEL),
            timestamp_writes,
        });
        pass.set_bind_group(0, &self.bg0, &[]);
        let mut spent = 0u64;
        // A volume whose params were written this frame: the write lands
        // before every dispatch recorded here, so it may not start again.
        let mut started = [false; 3];
        let mut finished = Vec::new();
        loop {
            let job = match self.in_flight {
                Some(f) => f,
                None => {
                    let stale = self.stale();
                    let Some(v) = (0..3).find(|&v| stale[v] && !started[v] && !finished.contains(&v)) else {
                        break;
                    };
                    let params = self.settings.params(v);
                    queue.write_buffer(&self.params, v as u64 * stride, bytemuck::bytes_of(&params));
                    started[v] = true;
                    InFlight { volume: v, params, next_z: 0 }
                }
            };
            let v = job.volume;
            let n = VOLUME_SIZES[v];
            let slice_cost = (n * n) as u64 * texel_cost(&job.params);
            let slices = match budget {
                Some(b) => ((b / slice_cost.max(1)) as u32).clamp(1, n),
                None => n,
            };
            let z1 = (job.next_z + slices).min(n);
            let cost = (z1 - job.next_z) as u64 * slice_cost;
            if let Some(b) = budget {
                if spent > 0 && spent + cost > b {
                    self.in_flight = Some(job);
                    break;
                }
            }
            spent += cost;
            pass.set_pipeline(&self.texel);
            pass.set_bind_group(1, &self.bg1, &[(slab_job(v, job.next_z) as u64 * JOB_STRIDE) as u32]);
            pass.dispatch_workgroups(((z1 - job.next_z) * n * n).div_ceil(256), 1, 1);
            if z1 < n {
                self.in_flight = Some(InFlight { next_z: z1, ..job });
                if budget.is_some() {
                    continue;
                }
            }
            if z1 == n {
                pass.set_pipeline(&self.mip);
                for (l, &(_, side, _)) in levels[v].iter().enumerate().skip(1) {
                    pass.set_bind_group(1, &self.bg1, &[(job_index(v, l as u32) as u64 * JOB_STRIDE) as u32]);
                    pass.dispatch_workgroups((side * side * side).div_ceil(256), 1, 1);
                }
                self.in_flight = None;
                self.built[v] = Some(job.params);
                finished.push(v);
            }
        }
        drop(pass);
        for &v in &finished {
            for (l, &(at, side, pitch)) in levels[v].iter().enumerate() {
                encoder.copy_buffer_to_texture(
                    wgpu::TexelCopyBufferInfo {
                        buffer: &self.out,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: at as u64 * 4,
                            bytes_per_row: Some(pitch * 4),
                            rows_per_image: Some(side),
                        },
                    },
                    wgpu::TexelCopyTextureInfo {
                        texture: &volumes[v],
                        mip_level: l as u32,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::Extent3d { width: side, height: side, depth_or_array_layers: side },
                );
            }
        }
    }

    /// One drawn frame's share of `build`: all of it on the first frame,
    /// so settings a game sends during its startup (a saved look) are what
    /// that frame draws; at most FRAME_BUDGET a frame after it.
    pub(super) fn build_frame(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        volumes: &[wgpu::Texture; 3],
        timestamp_writes: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) {
        let budget = if self.drawn { Some(FRAME_BUDGET) } else { None };
        self.drawn = true;
        self.build(queue, encoder, volumes, timestamp_writes, budget);
    }

    /// Level `level` of each volume as last built, unpadded RGBA8 bytes
    /// (`size`³ x 4 at level 0: a bake's .raw). Waits for the GPU.
    pub(super) fn read_level(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        level: u32,
    ) -> Result<[Vec<u8>; 3], String> {
        let levels = layout();
        let size = self.out.size();
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cloud_noise_gen_readback"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("cloud_noise_gen_readback"),
        });
        encoder.copy_buffer_to_buffer(&self.out, 0, &staging, 0, size);
        queue.submit(Some(encoder.finish()));
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        device
            .poll(wgpu::PollType::Wait { submission_index: None, timeout: None })
            .map_err(|e| format!("waiting for the GPU: {e}"))?;
        rx.recv()
            .map_err(|e| format!("reading the noise back: {e}"))?
            .map_err(|e| format!("reading the noise back: {e}"))?;
        let words: Vec<u32> = bytemuck::pod_collect_to_vec(&slice.get_mapped_range());
        staging.unmap();
        let result = std::array::from_fn(|v| {
            let (at, side, pitch) = levels[v][level as usize];
            let mut bytes = Vec::with_capacity((side * side * side * 4) as usize);
            for row in 0..side * side {
                let start = (at + row * pitch) as usize;
                bytes.extend_from_slice(bytemuck::cast_slice(&words[start..start + side as usize]));
            }
            bytes
        });
        Ok(result)
    }
}

/// The bake's files, in volume order. Not cloud_shape.raw and friends: a
/// game's offline script may bake noise of its own under those names.
pub(super) const NOISE_FILES: [&str; 3] = ["cloud_noise_shape.raw", "cloud_noise_detail.raw", "cloud_noise_warp.raw"];

impl Renderer {
    /// The 3D noise's settings (see `VolumeNoise::from_args` for the
    /// order). The textures a change touches are made again before the
    /// clouds are next drawn: whole before the first frame, then a share a
    /// frame (`build_frame`). Why not, when a value is bad (nothing changes
    /// then).
    pub fn set_cloud_volume_noise(&mut self, args: [f64; 14]) -> Result<(), String> {
        self.cloud_noise.gen.settings = VolumeNoise::from_args(args)?;
        Ok(())
    }

    /// Before the clouds are drawn: carry on remaking the noise textures
    /// whose settings changed, at most FRAME_BUDGET of work a frame (all of
    /// it before the first frame: `build_frame`). Nothing when none did.
    pub(super) fn build_live_cloud_noise(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        profiler: Option<&mut crate::profiler::Profiler>,
    ) {
        let CloudNoise { gen, volumes, .. } = &mut self.cloud_noise;
        if !gen.dirty() {
            gen.drawn = true;
            return;
        }
        match profiler {
            Some(profiler) => {
                profiler.begin(PROFILER_LABEL);
                let ts = profiler.compute_pass_timestamp_writes(PROFILER_LABEL);
                gen.build_frame(&self.queue, encoder, volumes, ts);
                profiler.end(PROFILER_LABEL);
            }
            None => gen.build_frame(&self.queue, encoder, volumes, None),
        }
    }

    /// Write the noise textures as the clouds draw them (level 0, RGBA8, x
    /// fastest then y then z) into `dir`, which must exist:
    /// cloud_noise_shape.raw (128³), cloud_noise_detail.raw and
    /// cloud_noise_warp.raw (64³). Waits for the GPU.
    pub fn bake_cloud_noise(&mut self, dir: &str) -> Result<(), String> {
        // A volume part-made with older settings is finished first, then
        // made again: at most two rounds.
        while self.cloud_noise.gen.dirty() {
            let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("cloud_noise_bake"),
            });
            let CloudNoise { gen, volumes, .. } = &mut self.cloud_noise;
            gen.build(&self.queue, &mut encoder, volumes, None, None);
            self.queue.submit(Some(encoder.finish()));
        }
        let volumes = self.cloud_noise.gen.read_level(&self.device, &self.queue, 0)?;
        for (name, bytes) in NOISE_FILES.iter().zip(volumes.iter()) {
            let path = std::path::Path::new(dir).join(name);
            std::fs::write(&path, bytes).map_err(|e| format!("{}: {e}", path.display()))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::cloud_noise::{oracle, MAX_NOISE_CELLS};
    use super::*;

    #[test]
    fn levels_pad_rows_for_buffer_copies_and_do_not_overlap() {
        let levels = layout();
        let mut end = 0;
        for (v, volume) in levels.iter().enumerate() {
            assert_eq!(volume.len() as u32, mip_levels(VOLUME_SIZES[v]));
            assert!(volume.len() as u32 <= MAX_LEVELS);
            for &(at, side, pitch) in volume {
                assert!(at >= end, "volume {v} overlaps");
                assert_eq!(pitch * 4 % 256, 0);
                assert!(pitch >= side);
                end = at + pitch * side * side;
            }
        }
    }

    #[test]
    fn the_shader_parses() {
        let src = cloud_noise_gen_wgsl();
        let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&module)
            .unwrap_or_else(|e| panic!("{e:?}"));
        for entry in ["noise_texel", "noise_mip"] {
            assert!(module.entry_points.iter().any(|e| e.name == entry), "{entry} missing");
        }
    }

    // ---- on the GPU (skipped without an adapter)

    fn try_device() -> Option<(wgpu::Device, wgpu::Queue)> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::all(),
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())).ok()?;
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).ok()
    }

    fn volumes(device: &wgpu::Device) -> [wgpu::Texture; 3] {
        std::array::from_fn(|v| {
            let size = VOLUME_SIZES[v];
            device.create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: size },
                mip_level_count: mip_levels(size),
                sample_count: 1,
                dimension: wgpu::TextureDimension::D3,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_DST
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            })
        })
    }

    fn build(device: &wgpu::Device, queue: &wgpu::Queue, gen: &mut CloudNoiseGen, tex: &[wgpu::Texture; 3]) {
        let mut encoder = device.create_command_encoder(&Default::default());
        gen.build(queue, &mut encoder, tex, None, None);
        queue.submit(Some(encoder.finish()));
    }

    /// One frame of a live rebuild; whether work is left.
    fn frame(device: &wgpu::Device, queue: &wgpu::Queue, gen: &mut CloudNoiseGen, tex: &[wgpu::Texture; 3]) -> bool {
        let mut encoder = device.create_command_encoder(&Default::default());
        gen.build(queue, &mut encoder, tex, None, Some(FRAME_BUDGET));
        queue.submit(Some(encoder.finish()));
        gen.dirty()
    }

    #[test]
    fn a_live_rebuild_spreads_over_frames_and_shows_only_whole_volumes() {
        let Some((device, queue)) = try_device() else {
            eprintln!("skip: no GPU adapter in this environment");
            return;
        };
        let tex = volumes(&device);
        let mut gen = CloudNoiseGen::new(&device);
        build(&device, &queue, &mut gen, &tex);
        let mut whole_shape = read_texture_level(&device, &queue, &tex[0], VOLUME_SIZES[0], 0);
        gen.settings.seed = 3;
        let mut frames = 0;
        let mut shape_rounds = 0;
        while frame(&device, &queue, &mut gen, &tex) {
            frames += 1;
            let now = read_texture_level(&device, &queue, &tex[0], VOLUME_SIZES[0], 0);
            if gen.in_flight.map(|f| f.volume) == Some(0) && gen.in_flight.unwrap().next_z > 0 {
                assert!(now == whole_shape, "frame {frames}: the shape texture changed before it was whole");
            } else if now != whole_shape {
                shape_rounds += 1;
                whole_shape = now;
            }
            // Settings moved mid-way: the volume under way still finishes.
            if frames == 1 {
                gen.settings.seed = 4;
            }
            assert!(frames < 20, "never finished");
        }
        eprintln!("seed change, then another: {} frames, shape made {shape_rounds} times before the last", frames + 1);
        // At the budget the shape alone is four frames.
        assert!(frames + 1 >= 4, "{} frames", frames + 1);
        let live = gen.read_level(&device, &queue, 0).unwrap();
        let mut whole = CloudNoiseGen::new(&device);
        whole.settings.seed = 4;
        let tex2 = volumes(&device);
        build(&device, &queue, &mut whole, &tex2);
        let once = whole.read_level(&device, &queue, 0).unwrap();
        for v in 0..3 {
            assert!(live[v] == once[v], "volume {v}: sliced build differs from a whole one");
            let a = read_texture_level(&device, &queue, &tex[v], VOLUME_SIZES[v], 1);
            let b = read_texture_level(&device, &queue, &tex2[v], VOLUME_SIZES[v], 1);
            assert!(a == b, "volume {v}: mip 1 differs");
        }
    }

    /// One drawn frame as the renderer runs it (`build_frame`); whether work is left.
    fn drawn_frame(device: &wgpu::Device, queue: &wgpu::Queue, gen: &mut CloudNoiseGen, tex: &[wgpu::Texture; 3]) -> bool {
        let mut encoder = device.create_command_encoder(&Default::default());
        gen.build_frame(queue, &mut encoder, tex, None);
        queue.submit(Some(encoder.finish()));
        gen.dirty()
    }

    #[test]
    fn settings_sent_before_the_first_drawn_frame_are_made_whole_for_it() {
        // A game's saved look arrives during its startup: the first frame
        // must draw it, not several frames of the default noise.
        let Some((device, queue)) = try_device() else {
            eprintln!("skip: no GPU adapter in this environment");
            return;
        };
        let tex = volumes(&device);
        let mut gen = CloudNoiseGen::new(&device);
        build(&device, &queue, &mut gen, &tex);
        gen.settings.seed = 3;
        assert!(!drawn_frame(&device, &queue, &mut gen, &tex), "the first frame left work for later");
        // From then on a change is spread over frames.
        gen.settings.seed = 4;
        assert!(drawn_frame(&device, &queue, &mut gen, &tex), "a later change was made in one frame");
    }

    #[test]
    fn each_frames_work_stays_within_the_budget_but_always_moves() {
        let d = VolumeNoise::default();
        let shape_slice = (VOLUME_SIZES[0] * VOLUME_SIZES[0]) as u64 * texel_cost(&d.params(0));
        assert!(shape_slice <= FRAME_BUDGET);
        assert_eq!(texel_cost(&d.params(0)), 3 * 81 + 32);
        assert_eq!(texel_cost(&d.params(1)), 3 * 81);
        assert_eq!(texel_cost(&d.params(2)), 4 * 32);
    }

    /// Bytes that differ, and by how much at most.
    fn compare(got: &[u8], want: &[u8]) -> (usize, u8) {
        assert_eq!(got.len(), want.len());
        got.iter().zip(want).fold((0, 0), |(n, worst), (&a, &b)| (n + (a != b) as usize, worst.max(a.abs_diff(b))))
    }

    fn check_against_oracle(settings: VolumeNoise, what: &str) {
        let Some((device, queue)) = try_device() else {
            eprintln!("skip: no GPU adapter in this environment");
            return;
        };
        let tex = volumes(&device);
        let mut gen = CloudNoiseGen::new(&device);
        gen.settings = settings.clone();
        build(&device, &queue, &mut gen, &tex);
        let got = gen.read_level(&device, &queue, 0).expect("read back");
        for v in 0..3 {
            let want = oracle::bake(VOLUME_SIZES[v], &settings.params(v));
            let (n, worst) = compare(&got[v], &want);
            eprintln!("{what}: volume {v}: {n} of {} bytes differ, by up to {worst}", want.len());
            // f32 rounding (the GPU may fuse a multiply-add) moves a value
            // across a code boundary now and then: never by more than one,
            // and rarely (measured: 28 of 8.4M shape bytes, 1 and 6 of 1M).
            assert!(worst <= 1, "{what}: volume {v} differs by {worst}");
            assert!(n * 20_000 <= want.len(), "{what}: volume {v}: {n} bytes differ");
        }
    }

    #[test]
    fn gpu_noise_matches_the_cpu_oracle_at_the_defaults() {
        check_against_oracle(VolumeNoise::default(), "defaults");
    }

    #[test]
    fn gpu_noise_matches_the_cpu_oracle_with_every_setting_moved() {
        let moved = VolumeNoise {
            seed: 5,
            shape_perlin_cells: 3,
            shape_worley_cells: [5, 7, MAX_NOISE_CELLS],
            shape_blend: 0.4,
            detail_cells: [3, 6, 9],
            warp_cells: 5,
            worley_weights: [0.5, 0.4, 0.3],
            perlin_gain: 0.65,
        };
        check_against_oracle(moved, "moved");
    }

    fn read_texture_level(device: &wgpu::Device, queue: &wgpu::Queue, t: &wgpu::Texture, size: u32, level: u32) -> Vec<u8> {
        let side = size >> level;
        let pitch = (side * 4).max(256);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (pitch * side * side) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo { texture: t, mip_level: level, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(pitch), rows_per_image: Some(side) },
            },
            wgpu::Extent3d { width: side, height: side, depth_or_array_layers: side },
        );
        queue.submit(Some(encoder.finish()));
        buffer.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None }).expect("poll");
        let data = buffer.slice(..).get_mapped_range();
        let mut out = Vec::new();
        for row in 0..(side * side) as usize {
            out.extend_from_slice(&data[row * pitch as usize..][..(side * 4) as usize]);
        }
        out
    }

    #[test]
    fn the_textures_hold_the_noise_and_the_cpu_mip_chain_of_it() {
        let Some((device, queue)) = try_device() else {
            eprintln!("skip: no GPU adapter in this environment");
            return;
        };
        let tex = volumes(&device);
        let mut gen = CloudNoiseGen::new(&device);
        build(&device, &queue, &mut gen, &tex);
        let level0 = gen.read_level(&device, &queue, 0).expect("read back");
        for v in 0..3 {
            let size = VOLUME_SIZES[v];
            let chain = oracle::mip_chain(level0[v].clone(), size);
            for l in 0..mip_levels(size) {
                let got = read_texture_level(&device, &queue, &tex[v], size, l);
                assert!(got == chain[l as usize], "volume {v} level {l} differs from the CPU mip");
            }
        }
    }

    #[test]
    fn only_a_changed_volume_is_rebuilt_and_an_old_seed_comes_back() {
        let Some((device, queue)) = try_device() else {
            eprintln!("skip: no GPU adapter in this environment");
            return;
        };
        let tex = volumes(&device);
        let mut gen = CloudNoiseGen::new(&device);
        build(&device, &queue, &mut gen, &tex);
        assert!(!gen.dirty());
        let first = gen.read_level(&device, &queue, 0).unwrap();
        gen.settings.detail_cells[0] = 3;
        assert_eq!(gen.stale(), [false, true, false]);
        gen.settings.seed = 9;
        assert_eq!(gen.stale(), [true, true, true]);
        build(&device, &queue, &mut gen, &tex);
        let moved = gen.read_level(&device, &queue, 0).unwrap();
        for v in 0..3 {
            assert!(moved[v] != first[v], "volume {v} did not change");
        }
        gen.settings = VolumeNoise::default();
        build(&device, &queue, &mut gen, &tex);
        let back = gen.read_level(&device, &queue, 0).unwrap();
        for v in 0..3 {
            assert!(back[v] == first[v], "volume {v} did not come back");
        }
    }

    #[test]
    #[ignore = "timing: run by hand with --ignored --nocapture"]
    fn time_the_gpu_build_against_the_cpu_bake() {
        let Some((device, queue)) = try_device() else { return };
        let tex = volumes(&device);
        let t = std::time::Instant::now();
        let mut gen = CloudNoiseGen::new(&device);
        eprintln!("pipelines: {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
        for round in 0..3 {
            gen.built = [None; 3];
            gen.in_flight = None;
            let t = std::time::Instant::now();
            build(&device, &queue, &mut gen, &tex);
            device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None }).unwrap();
            eprintln!("gpu build {round}: {:.2} ms (record + submit + wait)", t.elapsed().as_secs_f64() * 1e3);
        }
        for v in 0..3 {
            let t = std::time::Instant::now();
            gen.built = [Some(gen.settings.params(0)), Some(gen.settings.params(1)), Some(gen.settings.params(2))];
            gen.built[v] = None;
            build(&device, &queue, &mut gen, &tex);
            device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None }).unwrap();
            eprintln!("volume {v} alone: {:.2} ms", t.elapsed().as_secs_f64() * 1e3);
        }
        let t = std::time::Instant::now();
        let d = VolumeNoise::default();
        for v in 0..3 {
            oracle::mip_chain(oracle::bake(VOLUME_SIZES[v], &d.params(v)), VOLUME_SIZES[v]);
        }
        eprintln!("cpu bake + mips: {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
    }
}
