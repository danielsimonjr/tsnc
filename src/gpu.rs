//! Incremental GPU training with WebGPU on the web and wgpu on native platforms.
//!
//! A step accumulates gradients over a minibatch, then updates both the MLP
//! and BC1 surfaces with Adam. Pause by keeping the trainer between calls,
//! resume by stepping again, and cancel by dropping it. Checkpoints are
//! ordinary v2 bundles plus separate diagnostics, never GPU handles.

use crate::{
    blocks::{decode_bc1_image, encode_bc1_image},
    bundle::{Bundle, Latent, Layer},
    encode::encode,
    filters::mipmaps,
};
use bytemuck::{Pod, Zeroable};
use futures_channel::oneshot;
use half::f16;
use wgpu::{BufferUsages as Usage, util::DeviceExt};

const PER_BLOCK: u32 = 22;
const WORKGROUP: u32 = 64;
const MAX_ITERATIONS: u32 = 100_000;

/// Settings fixed when creating a training session.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(target_arch = "wasm32", derive(serde::Deserialize))]
#[cfg_attr(
    target_arch = "wasm32",
    serde(default, rename_all = "camelCase", deny_unknown_fields)
)]
pub struct Options {
    /// Number of BC1 surfaces, 2–4.
    pub latents: u32,
    /// 0 = ReLU, 1 = SiLU, 2 = GELU.
    pub activation: u8,
    /// Width of both hidden layers, 16 or 32.
    pub hidden: u32,
    /// Texels per optimizer update, 1–4096.
    pub batch_size: u32,
    /// Learning rates in 0..=1. Zero freezes the corresponding parameters.
    pub mlp_rate: f32,
    pub latent_rate: f32,
    /// Per-surface divisors, powers of two up to 16. The first defines
    /// decoded dimensions and must stay at full resolution.
    pub downscale: [u32; 4],
}

impl Default for Options {
    fn default() -> Self {
        Self {
            latents: 2,
            activation: 0,
            hidden: 16,
            batch_size: 256,
            mlp_rate: 0.001,
            latent_rate: 0.01,
            downscale: [1, 1, 2, 4],
        }
    }
}

/// State of one trainable scalar after the latest step.
#[derive(Debug, Default, Clone, Copy)]
pub struct Sample {
    pub value: f32,
    pub gradient: f32,
    pub delta: f32,
    pub first: f32,
    pub second: f32,
}

#[derive(Debug, Clone)]
pub struct Checkpoint {
    pub bundle: Bundle,
    pub iteration: u32,
    /// Last minibatch's mean absolute RGB error before the update. Zero at initialization.
    pub loss: f32,
    /// Each layer's input-major weights followed by its biases.
    pub mlp: Vec<Sample>,
    /// Surface-major base mip BC1 blocks in row-major order. Each group of
    /// 22 samples is two RGB endpoints then 16 row-major interpolation weights.
    pub latents: Vec<Sample>,
}

// These structures mirror training.wgsl. The uniform's array starts at byte 48.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    width: u32,
    height: u32,
    textures: u32,
    latents: u32,
    hidden: u32,
    activation: u32,
    step: u32,
    batch: u32,
    lr_mlp: f32,
    lr_latent: f32,
    inverse_bias1: f32,
    inverse_bias2: f32,
    surfaces: [[u32; 4]; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct Scalar {
    value: f32,
    first: f32,
    second: f32,
    accumulated: i32,
    delta: f32,
    gradient: f32,
}

impl Scalar {
    fn sample(&self) -> Sample {
        Sample {
            value: self.value,
            first: self.first,
            second: self.second,
            delta: self.delta,
            gradient: self.gradient,
        }
    }
}

impl Params {
    fn layout(
        len: usize,
        width: u32,
        height: u32,
        textures: u32,
        options: Options,
    ) -> Result<(Self, u32), String> {
        if !(1..=16384).contains(&width)
            || !(1..=16384).contains(&height)
            || !(2..=4).contains(&textures)
            || len as u64 != u64::from(width * height) * 4 * u64::from(textures)
        {
            return Err("expected 2–4 matching RGBA8 images with dimensions 1–16384".into());
        }
        if !(2..=4).contains(&options.latents)
            || !matches!(options.hidden, 16 | 32)
            || options.activation > 2
            || !(1..=4096).contains(&options.batch_size)
            || !(0.0..=1.0).contains(&options.mlp_rate)
            || !(0.0..=1.0).contains(&options.latent_rate)
            || options.downscale[0] != 1
            || options
                .downscale
                .iter()
                .any(|&d| !d.is_power_of_two() || d > 16)
        {
            return Err("invalid GPU options (check latent count, hidden width, activation, batch, rates and downscale)".into());
        }
        let mut params = Self {
            width,
            height,
            textures,
            latents: options.latents,
            hidden: options.hidden,
            activation: options.activation.into(),
            step: 0,
            batch: options.batch_size,
            lr_mlp: options.mlp_rate,
            lr_latent: options.latent_rate,
            inverse_bias1: 0.,
            inverse_bias2: 0.,
            surfaces: [[0; 4]; 4],
        };
        let h = options.hidden;
        let mut offset = 13 * h + (h + 1) * (h + textures * 3);
        for (surface, d) in params.surfaces[..options.latents as usize]
            .iter_mut()
            .zip(options.downscale)
        {
            let w = (width / d).max(1);
            let h = (height / d).max(1);
            *surface = [w, h, offset, 0];
            offset += w.div_ceil(4) * h.div_ceil(4) * PER_BLOCK;
        }
        Ok((params, offset))
    }

    fn layers(&self) -> [(usize, usize); 3] {
        let h = self.hidden as usize;
        [(12, h), (h, h), (h, self.textures as usize * 3)]
    }
}

// Start at the CPU encoder's inverse projection, before CPU Adam training.
// Widening preserves that solution and gives the extra neurons distinct
// inputs so their outgoing weights can learn independent corrections.
fn initialize(
    p: &Params,
    rgba: &[u8],
    count: u32,
    options: Options,
) -> Result<(Vec<Scalar>, u64), String> {
    let mut scalars = Vec::new();
    scalars
        .try_reserve_exact(count as usize)
        .map_err(|_| "insufficient RAM for GPU parameters")?;
    let seed = encode(
        rgba,
        p.width,
        p.height,
        p.textures,
        p.textures.min(p.latents),
        0,
    )?;
    let mut push = |value: f32| {
        scalars.push(Scalar {
            value,
            ..Scalar::default()
        })
    };
    for (index, ((inputs, outputs), old)) in p.layers().into_iter().zip(&seed.layers).enumerate() {
        for i in 0..=inputs {
            for j in 0..outputs {
                let weight = if j >= old.outputs as usize {
                    match index {
                        0 if i == inputs => -0.1 - 0.04 * (j - 16) as f32,
                        0 if i == j % (p.latents as usize * 3) => 1.,
                        1 if i == j => 1.,
                        _ => 0.,
                    }
                } else if i == inputs {
                    old.biases[j]
                } else if i < old.inputs as usize {
                    old.weights[i * old.outputs as usize + j]
                } else {
                    0.
                };
                push(weight);
            }
        }
    }
    for i in 0..p.latents as usize {
        let source = &seed.latents[i % seed.latents.len()];
        let mip = options.downscale[i].ilog2().min(source.mip_count - 1);
        for block in source.mip(mip)?.as_chunks::<8>().0 {
            for endpoint in block[..4].as_chunks::<2>().0 {
                let color = u16::from_le_bytes(*endpoint);
                // Initialize in the center of each quantization bin.
                for (bits, levels) in [(color >> 11, 32), ((color >> 5) & 63, 64), (color & 31, 32)]
                {
                    push((f32::from(bits) + 0.5) / levels as f32);
                }
            }
            for byte in &block[4..] {
                for shift in [0, 2, 4, 6] {
                    let selector = usize::from((byte >> shift) & 3);
                    push([0.125, 0.875, 0.375, 0.625][selector]);
                }
            }
        }
    }
    debug_assert_eq!(scalars.len(), count as usize);
    Ok((scalars, seed.hash))
}

/// Reorder endpoints and invert selectors together to keep BC1 in opaque
/// four-colour mode. Equal endpoints require selector zero (no transparency).
fn pack(block: &[Scalar]) -> [u8; 8] {
    let q = |i: usize, levels: u16| ((block[i].value * f32::from(levels)) as u16).min(levels - 1);
    let color = |i| (q(i, 32) << 11) | (q(i + 1, 64) << 5) | q(i + 2, 32);
    let (a, b) = (color(0), color(3));
    let mut bits = u64::from(a.max(b)) | (u64::from(a.min(b)) << 16);
    if a != b {
        for i in 0..16 {
            let t = q(i + 6, 4);
            let selector = [0u64, 2, 3, 1][if a > b { t } else { 3 - t } as usize];
            bits |= selector << (32 + i * 2);
        }
    }
    bits.to_le_bytes()
}

fn export_latent(width: u32, height: u32, params: &[Scalar]) -> Result<Latent, String> {
    let mut data = Vec::new();
    for block in params.as_chunks::<22>().0 {
        data.extend_from_slice(&pack(block));
    }
    let mip_count = width.max(height).ilog2() + 1;
    if mip_count > 1 {
        let base = decode_bc1_image(&data, width, height)?;
        let chain = mipmaps(&base, width, height, 4, mip_count - 1, 1, false)?;
        let mut start = 0;
        for mip in 1..mip_count {
            let (w, h) = ((width >> mip).max(1), (height >> mip).max(1));
            let end = start + (w * h * 4) as usize;
            data.extend_from_slice(&encode_bc1_image(&chain[start..end], w, h)?);
            start = end;
        }
    }
    Ok(Latent {
        width,
        height,
        mip_count,
        shift_x: 0,
        shift_y: 0,
        format: 0,
        data,
    })
}

fn snapshot(
    p: &Params,
    seed: u64,
    scalars: &[Scalar],
    metric: u32,
    keep_mlp: bool,
    keep_latents: bool,
) -> Result<Checkpoint, String> {
    let (weights, blocks) = scalars.split_at(p.surfaces[0][2] as usize);
    let mlp: Vec<_> = weights.iter().map(Scalar::sample).collect();

    let mut cursor = 0;
    let mut take = |n: usize| {
        let data = mlp[cursor..cursor + n]
            .iter()
            .map(|s| f16::from_f32(s.value).to_f32())
            .collect();
        cursor += n;
        data
    };
    let mut layers = Vec::new();
    for (inputs, outputs) in p.layers() {
        layers.push(Layer {
            inputs: inputs as u32,
            outputs: outputs as u32,
            weights: take(inputs * outputs),
            biases: take(outputs),
        });
    }
    let mut surfaces = Vec::new();
    for &[w, h, offset, _] in &p.surfaces[..p.latents as usize] {
        let start = (offset - p.surfaces[0][2]) as usize;
        let end = start + (w.div_ceil(4) * h.div_ceil(4) * PER_BLOCK) as usize;
        surfaces.push(export_latent(w, h, &blocks[start..end])?);
    }
    let hash = bytemuck::bytes_of(p).iter().fold(seed, |hash, &b| {
        (hash ^ u64::from(b)).wrapping_mul(1099511628211)
    });
    let bundle = Bundle {
        hash,
        format: 1,
        activation: p.activation as u8,
        layers,
        latents: surfaces,
    };
    bundle.validate()?;
    Ok(Checkpoint {
        bundle,
        iteration: p.step,
        loss: metric as f32 / (65536. * p.batch as f32),
        mlp: if keep_mlp { mlp } else { Vec::new() },
        latents: if keep_latents {
            blocks.iter().map(Scalar::sample).collect()
        } else {
            Vec::new()
        },
    })
}

/// A GPU session with resident model, optimizer state and source images.
pub struct Trainer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    settings: wgpu::Buffer,
    weights: wgpu::Buffer,
    metrics: wgpu::Buffer,
    bindings: wgpu::BindGroup,
    train: wgpu::ComputePipeline,
    optimize: wgpu::ComputePipeline,
    params: Params,
    count: u32,
    seed: u64,
}

async fn request_device(size: u64) -> Result<(wgpu::Device, wgpu::Queue), String> {
    // Instance construction assumes a browser global in the WebGPU backend.
    // Reject Node and unsupported contexts before entering that code.
    #[cfg(target_arch = "wasm32")]
    if !wgpu::util::is_browser_webgpu_supported().await {
        return Err("WebGPU unavailable. Use a WebGPU browser over HTTPS or localhost.".into());
    }
    let instance = wgpu::Instance::default();
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        })
        .await
        .map_err(|err| format!("WebGPU compute adapter unavailable: {err}"))?;
    let limits = adapter.limits();
    let max = u64::from(limits.max_storage_buffer_binding_size)
        .min(limits.max_buffer_size - 4)
        .min(isize::MAX as u64 - 4);
    if size > max {
        return Err(format!(
            "GPU training needs a {size}-byte storage buffer, limit is {max}. Use smaller textures or downscale additional latents."
        ));
    }
    let mut required = wgpu::Limits::default();
    required.max_buffer_size = required.max_buffer_size.max(size + 4);
    required.max_storage_buffer_binding_size =
        required.max_storage_buffer_binding_size.max(size as u32);
    adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("TSNC training"),
            required_limits: required,
            ..Default::default()
        })
        .await
        .map_err(|err| format!("Unable to create GPU training device: {err}"))
}

impl Trainer {
    /// Create a session from 2–4 tightly packed RGBA8 images in texture order.
    pub async fn new(
        rgba: &[u8],
        width: u32,
        height: u32,
        textures: u32,
        options: Options,
    ) -> Result<Self, String> {
        let (params, count) = Params::layout(rgba.len(), width, height, textures, options)?;
        let size = (u64::from(count) * size_of::<Scalar>() as u64).max(rgba.len() as u64);
        let (device, queue) = request_device(size).await?;
        let (scalars, seed) = initialize(&params, rgba, count, options)?;
        device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let shader = device.create_shader_module(wgpu::include_wgsl!("training.wgsl"));
        let binding = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        use wgpu::BufferBindingType::{Storage, Uniform};
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("training buffers"),
            entries: &[
                binding(0, Uniform),
                binding(1, Storage { read_only: true }),
                binding(2, Storage { read_only: false }),
                binding(3, Storage { read_only: false }),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("TSNC"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let pipeline = |name| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let train = pipeline("train");
        let optimize = pipeline("optimize");
        let buffer = |name, contents, usage| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(name),
                contents,
                usage,
            })
        };
        let settings = buffer(
            "settings",
            bytemuck::bytes_of(&params),
            Usage::UNIFORM | Usage::COPY_DST,
        );
        let pixels = buffer("input textures", rgba, Usage::STORAGE);
        let weights = buffer(
            "parameters",
            bytemuck::cast_slice(&scalars),
            Usage::STORAGE | Usage::COPY_SRC,
        );
        let metrics = buffer(
            "error",
            &[0; 4],
            Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST,
        );
        drop(scalars);
        let entries = [&settings, &pixels, &weights, &metrics]
            .into_iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: b.as_entire_binding(),
            })
            .collect::<Vec<_>>();
        let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("training buffers"),
            layout: &layout,
            entries: &entries,
        });
        let validation = device.pop_error_scope().await;
        let oom = device.pop_error_scope().await;
        if let Some(err) = validation.or(oom) {
            return Err(format!("GPU training setup failed: {err}"));
        }
        Ok(Self {
            device,
            queue,
            settings,
            weights,
            metrics,
            bindings,
            train,
            optimize,
            params,
            count,
            seed,
        })
    }

    pub fn iteration(&self) -> u32 {
        self.params.step
    }

    fn dispatch(&mut self) {
        let p = &mut self.params;
        let t = (p.step + 1) as i32;
        p.inverse_bias1 = 1. / (1. - 0.9_f32.powi(t));
        p.inverse_bias2 = 1. / (1. - 0.999_f32.powi(t));
        self.queue
            .write_buffer(&self.settings, 0, bytemuck::bytes_of(p));
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.clear_buffer(&self.metrics, 0, None);
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_bind_group(0, &self.bindings, &[]);
            pass.set_pipeline(&self.train);
            pass.dispatch_workgroups(p.batch.div_ceil(WORKGROUP), 1, 1);
            pass.set_pipeline(&self.optimize);
            let groups = self.count.div_ceil(WORKGROUP);
            let x = groups.min(65535);
            pass.dispatch_workgroups(x, groups.div_ceil(x), 1);
        }
        self.queue.submit([encoder.finish()]);
        p.step += 1;
    }

    /// Advance by exactly count optimizer updates. At most 100000 updates
    /// are allowed across the session. Keep count small for responsive UIs.
    pub async fn step(&mut self, count: u32) -> Result<(), String> {
        if count > MAX_ITERATIONS - self.iteration() {
            return Err("GPU training exceeds 100000 iterations".into());
        }
        // Bound queued work and give the browser an opportunity to render.
        let mut remaining = count;
        while remaining > 0 {
            let chunk = remaining.min(16);
            for _ in 0..chunk {
                self.dispatch();
            }
            remaining -= chunk;
            let (send, recv) = oneshot::channel();
            self.queue.on_submitted_work_done(move || {
                let _ = send.send(());
            });
            self.device
                .poll(wgpu::PollType::Wait)
                .map_err(|e| e.to_string())?;
            recv.await.map_err(|_| "GPU training interrupted")?;
        }
        Ok(())
    }

    /// Snapshot the current bundle with all diagnostics.
    pub async fn checkpoint(&self) -> Result<Checkpoint, String> {
        self.checkpoint_with_history(true, true).await
    }

    /// Omit either diagnostic vector to reduce CPU memory per checkpoint.
    /// Mip zero is optimized directly. Smaller mips are generated from it
    /// using the codec's bilinear filter, so they carry no Adam history.
    pub async fn checkpoint_with_history(
        &self,
        mlp: bool,
        latents: bool,
    ) -> Result<Checkpoint, String> {
        let size = self.weights.size();
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("checkpoint"),
            size: size + 4,
            usage: Usage::MAP_READ | Usage::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&self.weights, 0, &staging, 0, size);
        encoder.copy_buffer_to_buffer(&self.metrics, 0, &staging, size, 4);
        self.queue.submit([encoder.finish()]);
        let (send, recv) = oneshot::channel();
        staging.map_async(wgpu::MapMode::Read, .., move |result| {
            let _ = send.send(result);
        });
        self.device
            .poll(wgpu::PollType::Wait)
            .map_err(|e| e.to_string())?;
        recv.await
            .map_err(|_| "GPU readback interrupted")?
            .map_err(|e| e.to_string())?;
        let data = staging.slice(..).get_mapped_range();
        let (values, metric) = data.split_at(size as usize);
        let scalars =
            bytemuck::try_cast_slice(values).map_err(|_| "invalid GPU parameter layout")?;
        let loss = bytemuck::pod_read_unaligned(metric);
        let checkpoint = snapshot(&self.params, self.seed, scalars, loss, mlp, latents);
        drop(data);
        staging.unmap();
        checkpoint
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blocks::decode_bc1_block;

    #[test]
    fn reject_invalid_shapes_and_rates_before_requesting_adapter() {
        for options in [
            Options {
                hidden: 24,
                ..Default::default()
            },
            Options {
                latents: 5,
                ..Default::default()
            },
            Options {
                batch_size: 4097,
                ..Default::default()
            },
            Options {
                downscale: [2, 2, 1, 1],
                ..Default::default()
            },
            Options {
                mlp_rate: f32::NAN,
                ..Default::default()
            },
        ] {
            assert!(Params::layout(128, 4, 4, 2, options).is_err());
        }
        assert!(Params::layout(0, 4, 4, 2, Options::default()).is_err());
        assert!(Params::layout(128, u32::MAX, u32::MAX, 2, Options::default()).is_err());
    }

    #[test]
    fn checkpoint_keeps_trained_color_when_endpoints_cross() {
        let mut block = [Scalar::default(); 22];
        block[3..6].fill(Scalar {
            value: 1.,
            ..Default::default()
        });
        for (i, sample) in block[6..].iter_mut().enumerate() {
            sample.value = (i % 4) as f32 / 3.;
        }
        let colors = decode_bc1_block(u64::from_le_bytes(pack(&block)));
        for (i, c) in colors.iter().enumerate() {
            assert_eq!(
                *c,
                [
                    85 * (i % 4) as u8,
                    85 * (i % 4) as u8,
                    85 * (i % 4) as u8,
                    255
                ]
            );
        }
        block[..3].fill(Scalar {
            value: 1.,
            ..Default::default()
        });
        assert_eq!(
            decode_bc1_block(u64::from_le_bytes(pack(&block))),
            [[255; 4]; 16]
        );
    }

    #[test]
    fn initialize_downscaled_surfaces_and_wide_network() {
        let options = Options {
            hidden: 32,
            latents: 4,
            downscale: [1, 2, 4, 16],
            ..Default::default()
        };
        let rgba = [124, 98, 153, 255].repeat(5 * 7 * 2);
        let (p, count) = Params::layout(rgba.len(), 5, 7, 2, options).unwrap();
        let (scalars, seed) = initialize(&p, &rgba, count, options).unwrap();
        let result = snapshot(&p, seed, &scalars, 0, true, true).unwrap();
        assert_eq!(result.mlp.len(), 13 * 32 + 33 * (32 + 6));
        assert_eq!(result.latents.len(), 7 * 22);
        let sizes = result
            .bundle
            .latents
            .iter()
            .map(|l| (l.width, l.height, l.mip_count))
            .collect::<Vec<_>>();
        assert_eq!(sizes, [(5, 7, 3), (2, 3, 2), (1, 1, 1), (1, 1, 1)]);
        assert_eq!(
            crate::decode::decode_mip(&result.bundle, 0, 0).unwrap(),
            [123, 97, 156, 255].repeat(35)
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    #[ignore = "requires a compute-capable wgpu adapter"]
    fn gpu_joint_adam() {
        pollster::block_on(async {
            let rgba = [124, 98, 153, 255].repeat(5 * 7 * 2);
            let options = Options {
                batch_size: 35,
                ..Default::default()
            };
            let mut trainer = Trainer::new(&rgba, 5, 7, 2, options).await.unwrap();
            assert!(trainer.step(100_001).await.is_err());
            assert_eq!(trainer.iteration(), 0);
            let initial = trainer.checkpoint().await.unwrap();
            trainer.step(1).await.unwrap();
            let first = trainer.checkpoint().await.unwrap();
            assert_eq!(first.iteration, 1);
            // RGB565 approximates the input as (123,97,156). The six
            // output biases receive the signs of those channel errors.
            assert!((first.loss - 5. / (3. * 255.)).abs() < 1. / 65536.);
            for (sample, grad) in first.mlp[first.mlp.len() - 6..]
                .iter()
                .zip([-1., -1., 1., -1., -1., 1.])
            {
                assert_eq!(sample.gradient, grad);
                assert!((sample.first - 0.1 * grad).abs() < 1e-6);
                assert!((sample.second - 0.001).abs() < 1e-6);
                assert!((sample.delta + options.mlp_rate * grad).abs() < 1e-6);
            }
            assert!(
                first
                    .latents
                    .iter()
                    .zip(initial.latents)
                    .any(|(a, b)| a.value != b.value)
            );
            trainer.step(17).await.unwrap();
            let result = trainer.checkpoint_with_history(false, false).await.unwrap();
            assert!(result.mlp.is_empty() && result.latents.is_empty());
            assert_eq!(result.iteration, 18);
            let bundle = Bundle::from_bytes(&result.bundle.to_bytes().unwrap()).unwrap();
            assert_eq!(
                crate::decode::decode_mip(&bundle, 1, 0).unwrap().len(),
                5 * 7 * 4
            );
        });
    }
}
