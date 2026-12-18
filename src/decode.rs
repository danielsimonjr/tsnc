// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: MIT

//! Portable equivalent of the SDK's CPU decoder (see source/tsnc_decompress).
use crate::blocks::decode_bc1_block;
use crate::bundle::{Bundle, Latent, Layer};
use half::f16;

type Pixel = [u8; 4];

/// Validated network and latent surfaces, reusable across mip levels.
pub struct Decoder<'a> {
    bundle: &'a Bundle,
}

fn activate(function: u8, x: f32) -> f32 {
    match function {
        0 => x.max(0.0),
        1 => x * (1.0 / (1.0 + (-x).exp())),
        // TSNC uses this specific approximation for GELU.
        2 => 0.5 * x * (1.0 + x / (0.544790 + x * x).sqrt()),
        _ => unreachable!("validated activation"),
    }
}

/// Round to binary16 precision while keeping the result in a wasm f32 register.
#[inline]
fn half(x: f32) -> f32 {
    // In binary16's normal range only 13 trailing significand bits differ.
    // Round ties to even. Delegate underflow, overflow and NaNs to half.
    let bits = x.to_bits();
    if (0x3880_0000..=0x477f_e000).contains(&(bits & 0x7fff_ffff)) {
        let lsb = (bits >> 13) & 1;
        f32::from_bits((bits + 0xfff + lsb) & !0x1fff)
    } else if x == 0.0 {
        x
    } else {
        f16::from_f32(x).to_f32()
    }
}

fn dense<const FP16: bool>(
    layer: &Layer,
    input: &[f32],
    output: &mut [f32],
    activation: Option<u8>,
) {
    let width = layer.outputs as usize;
    let output = &mut output[..width];
    let biases = &layer.biases[..width];
    // The FP16 kernel starts with bias, then rounds each multiply and add.
    // The FP32 kernel accumulates the full dot product before adding bias.
    if FP16 {
        output.copy_from_slice(biases);
    } else {
        output.fill(0.0);
    }
    for (&x, row) in input[..layer.inputs as usize]
        .iter()
        .zip(layer.weights.chunks_exact(layer.biases.len()))
    {
        for (sum, weight) in output.iter_mut().zip(row) {
            *sum = if FP16 {
                half(*sum + half(x * weight))
            } else {
                *sum + x * weight
            };
        }
    }
    for (x, bias) in output.iter_mut().zip(biases) {
        if !FP16 {
            *x += bias;
        }
        if let Some(function) = activation {
            let y = activate(function, *x);
            *x = if FP16 { half(y) } else { y };
        }
    }
}

impl<'a> Decoder<'a> {
    pub fn new(bundle: &'a Bundle) -> Result<Self, String> {
        bundle.validate()?;
        if bundle.layers.len() != 3
            || bundle.layers[0].inputs > 16
            || bundle.layers[0].outputs > 64
            || bundle.layers[1].outputs > 64
            || !matches!(bundle.layers[2].outputs, 6 | 9 | 12)
        {
            return Err("unsupported decoder network dimensions".into());
        }
        Ok(Self { bundle })
    }

    fn infer<const FP16: bool>(&self, latent: [Pixel; 4], rounding: f32) -> [Pixel; 4] {
        let mut channels = [0.0; 16];
        for (rgb, sample) in channels.as_chunks_mut::<3>().0.iter_mut().zip(latent) {
            for i in 0..3 {
                rgb[i] = sample[i] as f32 * (1.0 / 255.0);
            }
        }
        let layers = &self.bundle.layers;
        let activation = Some(self.bundle.activation);
        let mut ping = [0.0; 64];
        let mut pong = [0.0; 64];
        let mut output = [0.0; 16];
        dense::<FP16>(&layers[0], &channels, &mut ping, activation);
        dense::<FP16>(&layers[1], &ping, &mut pong, activation);
        dense::<FP16>(&layers[2], &pong, &mut output, None);
        std::array::from_fn(|image| {
            let rgb = &output[image * 3..];
            let quantize = |x: f32| (x.clamp(0.0, 1.0) * 255.0 + rounding) as u8;
            [quantize(rgb[0]), quantize(rgb[1]), quantize(rgb[2]), 255]
        })
    }

    /// Decode four RGBA8 samples. Alpha is ignored. Unused images are opaque black.
    pub fn pixel(&self, latent: [Pixel; 4]) -> [Pixel; 4] {
        if self.bundle.format == 1 {
            self.infer::<true>(latent, 0.5)
        } else {
            self.infer::<false>(latent, 0.5)
        }
    }

    /// Decode little-endian BC1 blocks, returning image-major, row-major pixels.
    /// The SDK block path truncates RGB values, while pixel and mip paths round.
    pub fn block(&self, blocks: [[u8; 8]; 4]) -> [[Pixel; 16]; 4] {
        let samples = blocks.map(|b| decode_bc1_block(u64::from_le_bytes(b)));
        let mut images = [[[0; 4]; 16]; 4];
        for i in 0..16 {
            let input = std::array::from_fn(|j| samples[j][i]);
            let result = if self.bundle.format == 1 {
                self.infer::<true>(input, 0.0)
            } else {
                self.infer::<false>(input, 0.0)
            };
            for (image, pixel) in images.iter_mut().zip(result) {
                image[i] = pixel;
            }
        }
        images
    }

    /// Decode one complete mip as tightly packed, row-major RGBA8.
    pub fn mip(&self, image: u32, level: u32) -> Result<Vec<u8>, String> {
        let [width, height] = self.mip_dimensions(image, level)?;
        self.mip_region(image, level, 0..width, 0..height, 1)
    }

    fn mip_dimensions(&self, image: u32, level: u32) -> Result<[u32; 2], String> {
        let base = &self.bundle.latents[0];
        if level >= base.mip_count || image >= self.bundle.layers[2].outputs / 3 {
            return Err("image or mip index out of range".into());
        }
        Ok([(base.width >> level).max(1), (base.height >> level).max(1)])
    }

    /// Decode a rectangular region of one mip as packed RGBA8. With a stride
    /// of one this returns the exact crop. Larger strides sample every nth
    /// column and row from the region's origin, for progressive previews.
    pub fn mip_region(
        &self,
        image: u32,
        level: u32,
        columns: std::ops::Range<u32>,
        rows: std::ops::Range<u32>,
        stride: u32,
    ) -> Result<Vec<u8>, String> {
        let [width, height] = self.mip_dimensions(image, level)?;
        if stride == 0
            || columns.is_empty()
            || rows.is_empty()
            || columns.end > width
            || rows.end > height
        {
            return Err("invalid mip region or stride".into());
        }
        let base = &self.bundle.latents[0];
        // The host SDK divides by the mip *count*, including level zero.
        let fraction = level as f32 / base.mip_count as f32;
        let mut samplers = Vec::new();
        for latent in &self.bundle.latents {
            let mip = fraction * (latent.mip_count - 1) as f32;
            let low = mip as u32;
            let high = (low + 1).min(latent.mip_count - 1);
            samplers.push((
                Mip::new(latent, low)?,
                Mip::new(latent, high)?,
                mip - low as f32,
            ));
        }
        let size = columns
            .len()
            .div_ceil(stride as usize)
            .checked_mul(rows.len().div_ceil(stride as usize))
            .and_then(|n| n.checked_mul(4))
            .ok_or("output too large")?;
        let mut data = Vec::new();
        data.try_reserve_exact(size)
            .map_err(|_| "cannot allocate output texture")?;
        for y in rows.step_by(stride as usize) {
            let v = (y as f32 + 0.5) / height as f32;
            for x in columns.clone().step_by(stride as usize) {
                let u = (x as f32 + 0.5) / width as f32;
                let mut samples = [[0; 4]; 4];
                for (sample, (low, high, t)) in samples.iter_mut().zip(&mut samplers) {
                    *sample = low.sample(u, v);
                    if *t != 0.0 {
                        let upper = high.sample(u, v);
                        for (channel, b) in sample.iter_mut().zip(upper) {
                            let a = *channel as f32;
                            *channel = (a + (b as f32 - a) * *t + 0.5) as u8;
                        }
                    }
                }
                data.extend_from_slice(&self.pixel(samples)[image as usize]);
            }
        }
        Ok(data)
    }
}

/// Decode one texture from a validated TSNC mip chain.
pub fn decode_mip(bundle: &Bundle, image: u32, level: u32) -> Result<Vec<u8>, String> {
    Decoder::new(bundle)?.mip(image, level)
}

// Only expand one BC1 block at a time, even for full-resolution images.
struct Mip<'a> {
    width: usize,
    height: usize,
    blocks: &'a [[u8; 8]],
    cached: usize,
    pixels: [Pixel; 16],
}

impl<'a> Mip<'a> {
    fn new(latent: &'a Latent, level: u32) -> Result<Self, String> {
        let width = (latent.width >> level).max(1) as usize;
        let height = (latent.height >> level).max(1) as usize;
        let (blocks, _) = latent.mip(level)?.as_chunks::<8>();
        if blocks.len() != width.div_ceil(4) * height.div_ceil(4) {
            return Err("invalid BC1 mip size".into());
        }
        Ok(Self {
            width,
            height,
            blocks,
            cached: usize::MAX,
            pixels: [[0; 4]; 16],
        })
    }

    fn sample(&mut self, u: f32, v: f32) -> Pixel {
        let x = ((u * self.width as f32) as usize).min(self.width - 1);
        let y = ((v * self.height as f32) as usize).min(self.height - 1);
        let index = y / 4 * self.width.div_ceil(4) + x / 4;
        if index != self.cached {
            self.pixels = decode_bc1_block(u64::from_le_bytes(self.blocks[index]));
            self.cached = index;
        }
        self.pixels[y % 4 * 4 + x % 4]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_rounding_at_every_finite_midpoint() {
        for bits in 0..0x7bff {
            let low = f16::from_bits(bits).to_f32();
            let high = f16::from_bits(bits + 1).to_f32();
            let mid = (low + high) * 0.5;
            for v in [mid.next_down(), mid, mid.next_up()] {
                for x in [v, -v] {
                    assert_eq!(half(x).to_bits(), f16::from_f32(x).to_f32().to_bits());
                }
            }
        }
    }

    fn identity(inputs: usize, outputs: usize, stride: usize) -> Layer {
        let mut weights = vec![0.; inputs * stride];
        for i in 0..inputs.min(outputs) {
            weights[i * stride + i] = 1.;
        }
        Layer {
            inputs: inputs as u32,
            outputs: outputs as u32,
            weights,
            biases: vec![0.; stride],
        }
    }

    fn model() -> Bundle {
        let surface = Latent {
            width: 35,
            height: 1,
            mip_count: 2,
            shift_x: 0,
            shift_y: 0,
            format: 0,
            data: [0x00, 0xf8, 0, 0, 0, 0, 0, 0].repeat(14),
        };
        Bundle {
            hash: 0,
            format: 0,
            activation: 0,
            layers: vec![
                identity(12, 16, 16),
                identity(16, 16, 16),
                identity(16, 6, 8),
            ],
            latents: vec![surface],
        }
    }

    #[test]
    fn region_matches_full_mip_samples() {
        let mut b = model();
        b.latents[0].width = 7;
        b.latents[0].height = 5;
        b.latents[0].data = [0x00, 0xf8, 0x1f, 0, 0xab, 0x1f, 0x28, 0x92].repeat(5);
        let d = Decoder::new(&b).unwrap();
        let full = d.mip(0, 0).unwrap();
        for stride in [1, 2, 3, 10] {
            let mut expected = Vec::new();
            for y in (1..5).step_by(stride) {
                for x in (1..6).step_by(stride) {
                    let i = (y * 7 + x) * 4;
                    expected.extend_from_slice(&full[i..i + 4]);
                }
            }
            assert_eq!(
                d.mip_region(0, 0, 1..6, 1..5, stride as u32).unwrap(),
                expected
            );
        }
        assert!(d.mip_region(0, 0, 0..8, 0..1, 1).is_err());
        assert!(d.mip_region(0, 0, 0..1, 1..1, 1).is_err());
        assert!(d.mip_region(0, 0, 0..1, 0..1, 0).is_err());
        assert!(d.mip_region(0, 99, 0..1, 0..1, 1).is_err());
    }

    #[test]
    fn padded_columns_and_partial_blocks() {
        let mut b = model();
        b.latents[0].data[9 * 8..].copy_from_slice(&[0x1f, 0, 0, 0, 0, 0, 0, 0].repeat(5));
        let decoder = Decoder::new(&b).unwrap();
        assert_eq!(decoder.mip(0, 0).unwrap(), [255, 0, 0, 255].repeat(35));
        assert_eq!(decoder.mip(0, 1).unwrap(), [128, 0, 128, 255].repeat(17));
        assert_eq!(decoder.mip(1, 1).unwrap(), [0, 0, 0, 255].repeat(17));
        assert!(decoder.mip(2, 0).is_err());
        assert!(decoder.mip(0, 2).is_err());
    }

    #[test]
    fn canonical_gelu() {
        let mut b = model();
        b.activation = 2;
        b.layers[0].biases[..6].copy_from_slice(&[-4., -2., -1., 1., 2., 4.]);
        b.layers[2].weights.iter_mut().for_each(|w| *w *= 0.1);
        b.layers[2].biases.fill(0.5);
        let out = Decoder::new(&b).unwrap().pixel([[0; 4]; 4]);
        assert_eq!(out[0], [127, 127, 126, 255]);
        assert_eq!(out[1], [148, 175, 228, 255]);
    }

    #[test]
    fn silu_and_invalid_topology() {
        let mut b = model();
        b.activation = 1;
        let input = [[255, 0, 0, 0]; 4];
        assert_eq!(Decoder::new(&b).unwrap().pixel(input)[0], [126, 0, 0, 255]);
        b.layers[0] = identity(17, 16, 16);
        assert!(Decoder::new(&b).is_err());
        b.layers[0] = identity(12, 16, 16);
        b.layers[2] = identity(16, 3, 3);
        assert!(Decoder::new(&b).is_err());
    }

    // Golden vectors from tests/tsnc_decompress/tsnc_test_decompress.cpp.
    #[test]
    #[ignore = "requires Git LFS test2.tsnc"]
    fn sdk_pixel_and_block() {
        let dir = std::env::var_os("TSNC_TEST_DATA").unwrap_or_else(|| "tests/data".into());
        let bytes = std::fs::read(std::path::PathBuf::from(dir).join("test2.tsnc")).unwrap();
        let bundle = Bundle::from_bytes(&bytes).unwrap();
        let decoder = Decoder::new(&bundle).unwrap();
        let blocks =
            std::array::from_fn(|i| bundle.latents[i].mip(0).unwrap()[..8].try_into().unwrap());
        let pixels = decoder.pixel(blocks.map(|b: [u8; 8]| [b[0], b[1], b[2], 255]));
        assert_eq!(
            pixels.map(u32::from_le_bytes),
            [4288122996, 4294934398, 4278207988, 4278190080]
        );
        let images = decoder.block(blocks);
        assert_eq!(
            &images[0].map(u32::from_le_bytes)[..10],
            &[
                4288715642, 4285486869, 4286475306, 4285486609, 4289118922, 4287333173, 4286013977,
                4290365643, 4288386902, 4287992132
            ]
        );
    }
}
