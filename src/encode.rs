//! Portable texture-set encoder. The BC1 surfaces are fixed during training.
//! Adam learns the decoder from quantized texels, so training needs no GPU.
use crate::{
    blocks::{decode_bc1_block, encode_bc1_image},
    bundle::{Bundle, Latent, Layer},
    filters::mipmaps,
};
use half::f16;

const CHANNELS: usize = 12;
const WIDTH: usize = 16;
type Pixel = [f32; WIDTH];

struct Images<'a> {
    rgba: &'a [u8],
    area: usize,
    channels: usize,
}

impl Images<'_> {
    fn pixel(&self, index: usize) -> Pixel {
        let mut rgb = [0.; WIDTH];
        for (t, color) in rgb[..self.channels]
            .as_chunks_mut::<3>()
            .0
            .iter_mut()
            .enumerate()
        {
            let offset = (t * self.area + index) * 4;
            for (dst, src) in color.iter_mut().zip(&self.rgba[offset..]) {
                *dst = *src as f32 / 255.;
            }
        }
        rgb
    }
}

// When the latent budget is smaller than the input set, preserve correlated
// features across all textures. Each axis is scaled into BC1's [0,1] range.
struct Projection {
    axes: [Pixel; CHANNELS],
    offsets: Pixel,
    scales: Pixel,
}

fn dot(a: &Pixel, b: &Pixel) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

impl Projection {
    fn new(images: &Images, retained: usize, sample: &[Pixel]) -> Self {
        let n = images.channels;
        let mut axes = [[0.; WIDTH]; CHANNELS];
        for (i, axis) in axes.iter_mut().enumerate() {
            axis[i] = 1.;
        }
        let mut offsets = [0.; WIDTH];
        let mut scales = [1.; WIDTH];
        if retained < n {
            let mut mean = [0.; WIDTH];
            for pixel in sample {
                for i in 0..n {
                    mean[i] += pixel[i] / sample.len() as f32;
                }
            }
            let mut cov = [[0.; WIDTH]; CHANNELS];
            for pixel in sample {
                for i in 0..n {
                    for j in 0..n {
                        cov[i][j] += (pixel[i] - mean[i]) * (pixel[j] - mean[j]);
                    }
                }
            }
            // Jacobi rotations diagonalize the symmetric covariance matrix.
            for _ in 0..12 {
                for p in 0..n {
                    for q in p + 1..n {
                        if cov[p][q].abs() < 1e-7 {
                            continue;
                        }
                        let angle = 0.5 * (2. * cov[p][q]).atan2(cov[p][p] - cov[q][q]);
                        let (s, c) = angle.sin_cos();
                        for row in &mut cov[..n] {
                            (row[p], row[q]) = (c * row[p] + s * row[q], c * row[q] - s * row[p]);
                        }
                        for matrix in [&mut cov, &mut axes] {
                            for k in 0..n {
                                (matrix[p][k], matrix[q][k]) = (
                                    c * matrix[p][k] + s * matrix[q][k],
                                    c * matrix[q][k] - s * matrix[p][k],
                                );
                            }
                        }
                    }
                }
            }
            let mut order: Vec<_> = (0..n).collect();
            order.sort_by(|&a, &b| cov[b][b].total_cmp(&cov[a][a]));
            let basis = axes;
            // BC1 shares one selector across RGB. Distribute the highest
            // variance axes across blocks and give each first use of green
            // (6 bits in RGB565).
            let surfaces = retained / 3;
            for (rank, k) in order.into_iter().enumerate() {
                let i = if rank < retained {
                    (rank % surfaces) * 3 + [1, 0, 2][rank / surfaces]
                } else {
                    rank
                };
                axes[i] = basis[k];
                let mut low = f32::INFINITY;
                let mut high = f32::NEG_INFINITY;
                for pixel in sample {
                    let x = dot(&axes[i], pixel);
                    low = low.min(x);
                    high = high.max(x);
                }
                offsets[i] = if i < retained {
                    low
                } else {
                    dot(&axes[i], &mean)
                };
                scales[i] = if i < retained {
                    (high - low).max(1. / 255.)
                } else {
                    0.
                };
            }
        }
        Self {
            axes,
            offsets,
            scales,
        }
    }

    fn surface(&self, images: &Images, t: usize) -> Result<Vec<u8>, String> {
        let mut rgba = Vec::new();
        rgba.try_reserve_exact(images.area * 4)
            .map_err(|_| "cannot allocate projected surface")?;
        for index in 0..images.area {
            let pixel = images.pixel(index);
            for k in t * 3..t * 3 + 3 {
                let x = (dot(&pixel, &self.axes[k]) - self.offsets[k]) / self.scales[k];
                rgba.push((x * 255.).round() as u8);
            }
            rgba.push(255);
        }
        Ok(rgba)
    }
}

// Store weights input-major like the SDK. The last row holds the biases.
type Parameters = [[f32; WIDTH]; WIDTH + 1];
#[derive(Default, Clone)]
struct Dense {
    params: Parameters,
    grad: Parameters,
    first: Parameters,
    second: Parameters,
}

impl Dense {
    fn forward(&self, input: Pixel, relu: bool) -> Pixel {
        let mut out = self.params[WIDTH];
        for (x, row) in input.iter().zip(&self.params) {
            for (y, w) in out.iter_mut().zip(row) {
                *y += x * w;
            }
        }
        if relu {
            for y in &mut out {
                *y = y.max(0.);
            }
        }
        out
    }

    fn backward(&mut self, input: Pixel, delta: Pixel) -> Pixel {
        let mut prev = [0.; WIDTH];
        for (j, d) in delta.into_iter().enumerate() {
            self.grad[WIDTH][j] += d;
            for i in 0..WIDTH {
                self.grad[i][j] += input[i] * d;
                if input[i] > 0. {
                    prev[i] += self.params[i][j] * d;
                }
            }
        }
        prev
    }

    fn adam(&mut self, rate: f32) {
        for i in 0..=WIDTH {
            for j in 0..WIDTH {
                let g = std::mem::take(&mut self.grad[i][j]);
                let m = &mut self.first[i][j];
                let v = &mut self.second[i][j];
                *m = 0.9 * *m + 0.1 * g;
                *v = 0.999 * *v + 0.001 * g * g;
                self.params[i][j] -= rate * *m / (v.sqrt() + 1e-8);
            }
        }
    }

    fn export(&self, inputs: usize, outputs: usize) -> Layer {
        let round = |x: &f32| f16::from_f32(*x).to_f32();
        Layer {
            inputs: inputs as u32,
            outputs: outputs as u32,
            weights: self.params[..inputs]
                .iter()
                .flat_map(|row| row[..outputs].iter().map(round))
                .collect(),
            biases: self.params[WIDTH][..outputs].iter().map(round).collect(),
        }
    }
}

fn train(
    projection: &Projection,
    inputs: usize,
    outputs: usize,
    samples: &[(Pixel, Pixel)],
    steps: u32,
) -> Vec<Layer> {
    let mut layers: [Dense; 3] = Default::default();
    // Start with the inverse projection. Spare hidden neurons learn nonlinear
    // corrections without perturbing the reconstruction before the first step.
    for i in 0..WIDTH {
        layers[0].params[i % inputs][i] = 1.;
        if i >= inputs {
            layers[0].params[WIDTH][i] = -0.5;
        }
        layers[1].params[i][i] = 1.;
    }
    for i in 0..outputs {
        for j in 0..outputs {
            if i < inputs {
                layers[2].params[i][j] = projection.scales[i] * projection.axes[i][j];
            }
            layers[2].params[WIDTH][j] += projection.offsets[i] * projection.axes[i][j];
        }
    }
    let mut best = layers.clone();
    let mut best_loss = f32::INFINITY;
    let mut seed = 17u32;
    for step in 0..=steps {
        if steps > 0 && (step == steps || step % 16 == 0) {
            let mut loss = 0.;
            for &(x, y) in samples.iter().step_by(samples.len().div_ceil(256)) {
                let a = layers[0].forward(x, true);
                let b = layers[1].forward(a, true);
                let pred = layers[2].forward(b, false);
                for j in 0..outputs {
                    loss += (pred[j] - y[j]).powi(2);
                }
            }
            if loss < best_loss {
                best_loss = loss;
                best.clone_from(&layers);
            }
        }
        if step == steps {
            break;
        }
        for _ in 0..32 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let (x, y) = samples[(seed >> 8) as usize % samples.len()];
            let a = layers[0].forward(x, true);
            let b = layers[1].forward(a, true);
            let mut delta = layers[2].forward(b, false);
            for j in 0..outputs {
                delta[j] -= y[j];
            }
            let db = layers[2].backward(b, delta);
            let da = layers[1].backward(a, db);
            layers[0].backward(x, da);
        }
        let t = (step + 1) as i32;
        let rate = 0.003 * (1. - 0.9 * step as f32 / steps as f32) * (1. - 0.999f32.powi(t)).sqrt()
            / (1. - 0.9f32.powi(t));
        for layer in &mut layers {
            layer.adam(rate);
        }
    }
    vec![
        best[0].export(CHANNELS, WIDTH),
        best[1].export(WIDTH, WIDTH),
        best[2].export(WIDTH, outputs),
    ]
}

// SDK hash primitive with a portable, little-endian encoder parameter prefix.
fn input_hash(settings: [u32; 5], rgba: &[u8]) -> u64 {
    let mut h = 14695981039346656037u64;
    for byte in settings
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .chain(rgba.iter().copied())
    {
        h = (h ^ byte as u64).wrapping_mul(1099511628211);
    }
    h = (h ^ (h >> 33)).wrapping_mul(0xff51afd7ed558ccd);
    h = (h ^ (h >> 33)).wrapping_mul(0xc4ceb9fe1a85ec53);
    h ^ (h >> 33)
}

/// Encode 2–4 equally sized textures, tightly packed in texture-major RGBA8
/// order. Alpha is ignored. Request 2..=texture_count BC1 surfaces. Set
/// steps to 0 to use the initial projection, or e.g. 128 for Adam refinement.
/// Every surface includes a full bilinear mip chain.
pub fn encode(
    rgba: &[u8],
    width: u32,
    height: u32,
    texture_count: u32,
    latent_count: u32,
    steps: u32,
) -> Result<Bundle, String> {
    if !(1..=16384).contains(&width) || !(1..=16384).contains(&height) {
        return Err("texture dimensions must be in 1..=16384".into());
    }
    if !(2..=4).contains(&texture_count) || !(2..=texture_count).contains(&latent_count) {
        return Err("expected 2–4 textures and 2..=texture_count latent surfaces".into());
    }
    if steps > 100_000 {
        return Err("expected at most 100000 training steps".into());
    }
    let area = (width * height) as usize;
    if rgba.len() as u64 != area as u64 * 4 * texture_count as u64 {
        return Err("RGBA length does not match texture count and dimensions".into());
    }
    let images = Images {
        rgba,
        area,
        channels: 3 * texture_count as usize,
    };
    let inputs = 3 * latent_count as usize;
    // Limit training memory independently of image dimensions. Include all
    // texels for small textures and deterministic stratified samples otherwise.
    let count = area.min(8192);
    let indices: Vec<usize> = (0..count)
        .map(|i| {
            let start = i as u64 * area as u64 / count as u64;
            let end = (i + 1) as u64 * area as u64 / count as u64;
            let jitter = (i as u32).wrapping_mul(0x9e3779b9).rotate_left(13);
            (start + jitter as u64 % (end - start)) as usize
        })
        .collect();
    let targets: Vec<_> = indices.iter().map(|&i| images.pixel(i)).collect();
    let projection = Projection::new(&images, inputs, &targets);
    let mut samples: Vec<_> = targets.into_iter().map(|y| ([0.; WIDTH], y)).collect();
    let mut latents = Vec::new();
    let mip_count = width.max(height).ilog2() + 1;
    for t in 0..latent_count as usize {
        let projected;
        let base = if inputs == images.channels {
            &rgba[t * area * 4..(t + 1) * area * 4]
        } else {
            projected = projection.surface(&images, t)?;
            &projected
        };
        let mut data = encode_bc1_image(base, width, height)?;
        if steps != 0 {
            for (&index, (x, _)) in indices.iter().zip(&mut samples) {
                let (u, v) = (index % width as usize, index / width as usize);
                let offset = (v / 4 * width.div_ceil(4) as usize + u / 4) * 8;
                let block = u64::from_le_bytes(data[offset..offset + 8].try_into().unwrap());
                let color = decode_bc1_block(block)[(v % 4) * 4 + u % 4];
                for j in 0..3 {
                    x[t * 3 + j] = color[j] as f32 / 255.;
                }
            }
        }
        if mip_count > 1 {
            let chain = mipmaps(base, width, height, 4, mip_count - 1, 1, false)?;
            let mut offset = 0;
            for level in 1..mip_count {
                let (w, h) = ((width >> level).max(1), (height >> level).max(1));
                let end = offset + (w * h * 4) as usize;
                let mip = encode_bc1_image(&chain[offset..end], w, h)?;
                data.try_reserve(mip.len())
                    .map_err(|_| "cannot allocate BC1 mip chain")?;
                data.extend(mip);
                offset = end;
            }
        }
        latents.push(Latent {
            width,
            height,
            mip_count,
            shift_x: 0,
            shift_y: 0,
            format: 0,
            data,
        });
    }
    let layers = train(&projection, inputs, images.channels, &samples, steps);
    let bundle = Bundle {
        hash: input_hash([width, height, texture_count, latent_count, steps], rgba),
        format: 1,
        activation: 0,
        layers,
        latents,
    };
    bundle.validate()?;
    Ok(bundle)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::decode_mip;

    #[test]
    fn checks_input_before_allocating() {
        for args in [
            (0, 1, 2, 2, 0),
            (1, 1, 4, 5, 0),
            (1, 1, 2, 2, 100001),
            (16384, 16384, 4, 4, 1),
        ] {
            assert!(encode(&[], args.0, args.1, args.2, args.3, args.4).is_err());
        }
    }

    #[test]
    fn untrained_identity_and_odd_mips() {
        let pixels = [[255, 0, 0, 0], [0, 255, 0, 0]]
            .map(|p| p.repeat(21))
            .concat();
        let bundle = encode(&pixels, 7, 3, 2, 2, 0).unwrap();
        for (mip, size) in [21, 3, 1].into_iter().enumerate() {
            assert_eq!(
                decode_mip(&bundle, 0, mip as u32).unwrap(),
                [255, 0, 0, 255].repeat(size)
            );
            assert_eq!(
                decode_mip(&bundle, 1, mip as u32).unwrap(),
                [0, 255, 0, 255].repeat(size)
            );
        }
    }

    #[test]
    fn projection_retains_information_from_last_texture() {
        let mut pixels = vec![0; 4 * 4 * 3 * 4];
        for (index, pixel) in pixels[128..].as_chunks_mut::<4>().0.iter_mut().enumerate() {
            pixel[0] = if index % 2 == 0 { 255 } else { 0 };
        }
        let bundle = encode(&pixels, 4, 4, 3, 2, 4).unwrap();
        let result = decode_mip(&bundle, 2, 0).unwrap();
        assert!(result[0] > 248 && result[4] < 7);
        assert_eq!(bundle, encode(&pixels, 4, 4, 3, 2, 4).unwrap());
    }

    #[test]
    fn adam_corrects_quantization_bias() {
        let pixels = [123, 97, 153, 255].repeat(2);
        let error = |steps| {
            let bundle = encode(&pixels, 1, 1, 2, 2, steps).unwrap();
            decode_mip(&bundle, 0, 0)
                .unwrap()
                .iter()
                .zip(&pixels)
                .map(|(a, b)| a.abs_diff(*b) as u32)
                .sum::<u32>()
        };
        assert!(error(64) < error(0));
    }
}
