// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: MIT

//! Portable equivalents of the TSNC prefilter and RGB ISPC kernels.

/// Interleaved pixel component. Byte normals use `[0,255]`, float normals `[-1,1]`.
pub trait Sample: Copy + Default + Into<f32> {
    const BYTE: bool;
    fn from_value(value: f32) -> Self;
}

impl Sample for u8 {
    const BYTE: bool = true;
    fn from_value(value: f32) -> Self {
        (value + 0.5) as u8
    }
}

impl Sample for f32 {
    const BYTE: bool = false;
    fn from_value(value: f32) -> Self {
        value
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Filter {
    Point,
    Bilinear,
    Triangle,
    Gaussian,
    Lanczos2,
    Lanczos3,
    Kaiser,
    Toksvig,
    Bicubic,
    Sharpen,
}
use Filter::*;

fn sinc(x: f32) -> f32 {
    let a = x * std::f32::consts::PI;
    if a == 0. { 1. } else { a.sin() / a }
}

fn bessel_i0(x: f32) -> f32 {
    let mut term = 1.;
    let mut sum = 1.;
    for k in 1..=10 {
        term *= (0.5 * x) / k as f32;
        sum += term * term;
    }
    sum
}

type Tap = (usize, f32);

// Cache tap coordinates and weights per axis, including clamped edge taps.
fn axis(src: usize, dst: usize, filter: Filter, rgb: bool) -> Vec<Vec<Tap>> {
    let scale = src as f32 / dst as f32;
    let sigma = (scale * 0.288_675_13).max(0.5);
    (0..dst)
        .map(|i| {
            let x = (i as f32 + 0.5) * scale - 0.5;
            let origin = if matches!(filter, Point | Triangle | Gaussian | Toksvig | Sharpen) {
                x.round()
            } else {
                x.floor()
            };
            let tap = |offset: i32, weight| {
                (
                    (origin as i32 + offset).clamp(0, src as i32 - 1) as usize,
                    weight,
                )
            };
            let f = x - origin;
            match filter {
                Point => vec![tap(0, 1.)],
                Sharpen => vec![tap(-1, -1.), tap(0, 5.), tap(1, -1.)],
                Toksvig => vec![tap(0, 0.5), tap(1, 0.5)],
                Bilinear => vec![tap(0, 1. - f), tap(1, f)],
                Triangle | Gaussian | Kaiser => {
                    let radius = match filter {
                        Triangle => scale.ceil() as i32,
                        Gaussian => (3. * sigma).ceil() as i32,
                        _ => 3,
                    };
                    (-radius..=radius)
                        .map(|j| {
                            let d = j as f32;
                            let w = match filter {
                                Triangle => (1. - d.abs() / scale).max(0.),
                                Gaussian => (-(d * d) / (2. * sigma * sigma)).exp(),
                                _ => {
                                    let a = 1. - (d / 3.) * (d / 3.);
                                    if a > 0. {
                                        bessel_i0(6. * a.sqrt()) / bessel_i0(6.)
                                    } else {
                                        0.
                                    }
                                }
                            };
                            tap(j, w)
                        })
                        .collect()
                }
                Lanczos2 | Lanczos3 => {
                    let r = if filter == Lanczos2 { 2 } else { 3 };
                    (1 - r..=r)
                        .map(|j| {
                            let d = j as f32 - f;
                            tap(j, sinc(d) * sinc(d / r as f32))
                        })
                        .collect()
                }
                Bicubic => {
                    let f2 = f * f;
                    let f3 = f2 * f;
                    let a = -0.5 * f3 + f2 - 0.5 * f;
                    let b = 1.5 * f3 - 2.5 * f2 + 1.;
                    let c = -1.5 * f3 + 2. * f2 + 0.5 * f;
                    let d = 0.5 * f3 - 0.5 * f2;
                    if rgb {
                        // ISPC collapses each Catmull-Rom pair into one rounded tap.
                        let left = if a + b == 0. { 0. } else { -1. + b / (a + b) };
                        let right = if c + d == 0. { 1. } else { 1. + d / (c + d) };
                        let pos = |offset: f32| (origin + offset + 0.5) as i32 - origin as i32;
                        vec![tap(pos(left), a + b), tap(pos(right), c + d)]
                    } else {
                        vec![tap(-1, a), tap(0, b), tap(1, c), tap(2, d)]
                    }
                }
            }
        })
        .collect()
}

fn downsample<T: Sample>(
    pixels: &[T],
    src: (usize, usize),
    output: &mut [T],
    dst: (usize, usize),
    channels: usize,
    filter: Filter,
) {
    let rgb = channels == 3;
    let xs = axis(src.0, dst.0, filter, rgb);
    let ys = axis(src.1, dst.1, filter, rgb);
    for (row, line) in ys.iter().zip(output.chunks_exact_mut(dst.0 * channels)) {
        for (col, pixel) in xs.iter().zip(line.chunks_exact_mut(channels)) {
            let mut sums = [0.0f32; 4];
            let mut total = 0.;
            for (j, &(y, wy)) in row.iter().enumerate() {
                for (i, &(x, wx)) in col.iter().enumerate() {
                    let w = if filter == Sharpen {
                        match (i, j) {
                            (_, 1) => wx,
                            (1, _) => wy,
                            _ => continue,
                        }
                    } else {
                        wx * wy
                    };
                    let start = (y * src.0 + x) * channels;
                    for (sum, sample) in sums.iter_mut().zip(&pixels[start..start + channels]) {
                        let mut value = (*sample).into();
                        if filter == Toksvig && T::BYTE {
                            value = value / 127.5 - 1.;
                        }
                        *sum += value * w;
                    }
                    total += w;
                }
            }
            let multiplier = match filter {
                Toksvig => {
                    let length = sums.iter().map(|v| v * v).sum::<f32>().sqrt();
                    if length > 1e-4 { length.recip() } else { 0. }
                }
                Triangle | Gaussian | Lanczos2 | Lanczos3 | Kaiser => total.recip(),
                _ => 1.,
            };
            for (target, sum) in pixel.iter_mut().zip(sums) {
                let value = sum * multiplier;
                *target = T::from_value(match filter {
                    Toksvig if T::BYTE => (value + 1.) * 127.5,
                    Bicubic if rgb => value.max(0.),
                    Lanczos2 | Lanczos3 | Kaiser | Sharpen if !T::BYTE => {
                        if rgb {
                            value.max(0.)
                        } else {
                            value.clamp(0., 1.)
                        }
                    }
                    _ => value,
                });
            }
        }
    }
}

/// Generate packed mip levels 1 through `levels` (base excluded). Each dimension
/// halves with integer truncation down to one. Direct mode samples the original
/// image at every level, recursive mode uses the preceding level.
///
/// Filter IDs follow TsncPrefilterType in SDK order, starting at zero. Toksvig
/// requires RGB. All other filters accept one through four interleaved channels.
pub fn mipmaps<T: Sample>(
    pixels: &[T],
    width: u32,
    height: u32,
    channels: u32,
    levels: u32,
    filter: u32,
    direct: bool,
) -> Result<Vec<T>, String> {
    let filter = *[
        Point, Bilinear, Triangle, Gaussian, Lanczos2, Lanczos3, Kaiser, Toksvig, Bicubic, Sharpen,
    ]
    .get(filter as usize)
    .ok_or("unknown prefilter")?;
    if !(1..=16384).contains(&width) || !(1..=16384).contains(&height) {
        return Err("texture dimensions must be in 1..=16384".into());
    }
    if !(1..=4).contains(&channels) || (filter == Toksvig && channels != 3) {
        return Err("expected 1–4 channels, or exactly 3 for Toksvig".into());
    }
    if pixels.len() != (width * height * channels) as usize {
        return Err("pixel count does not match dimensions and channels".into());
    }
    if levels == 0 || levels > width.max(height).ilog2() {
        return Err("invalid number of mip levels".into());
    }

    let dimensions = |level: u32| {
        (
            (width >> level).max(1) as usize,
            (height >> level).max(1) as usize,
        )
    };
    let channels = channels as usize;
    let size = |(w, h): (usize, usize)| w * h * channels;
    let len = (1..=levels).map(dimensions).map(size).sum();
    let mut packed = Vec::new();
    packed
        .try_reserve_exact(len)
        .map_err(|_| "mipmap allocation failed")?;
    packed.resize(len, T::default());
    let mut offset = 0;
    for level in 1..=levels {
        let dst = dimensions(level);
        let (previous, rest) = packed.split_at_mut(offset);
        let (source, src) = if direct || level == 1 {
            (pixels, dimensions(0))
        } else {
            let src = dimensions(level - 1);
            (&previous[offset - size(src)..], src)
        };
        downsample(source, src, &mut rest[..size(dst)], dst, channels, filter);
        offset += size(dst);
    }
    Ok(packed)
}

#[cfg(test)]
mod tests {
    use super::*;

    // PrefiltersMatchBaseline in tests/tsnc_shared/tsnc_test_ispc_output.cpp.
    fn rgb8_fixture() -> Vec<u8> {
        (0..9 * 7 * 3)
            .map(|i| {
                let (x, y, c) = ((i / 3) % 9, i / 27, i % 3);
                (x * 37 + y * 61 + c * 83 + x * y * 7) as u8
            })
            .collect()
    }

    #[test]
    fn ispc_rgb8_baseline() {
        let pixels = rgb8_fixture();
        let expected = [
            [
                14386770544606393569,
                9746725188814035187,
                9988304817285110092,
                2140544606219995065,
                14772486722355454551,
                3183338342162429859,
                11847694555320047396,
                272229451412116914,
                14424527966038764590,
                1360769540356221655,
            ],
            [
                14353416784217199619,
                15398307719581623422,
                3475232805334771164,
                6806148581813255610,
                14822193849485081418,
                9579149354749906352,
                13543858196601679262,
                1608056017592268635,
                18379401452876857733,
                4729194762243869722,
            ],
        ];
        for (mode, hashes) in expected.into_iter().enumerate() {
            for (filter, expected) in hashes.into_iter().enumerate() {
                let out = mipmaps(&pixels, 9, 7, 3, 3, filter as u32, mode == 1).unwrap();
                let hash = out.iter().fold(14695981039346656037u64, |h, &b| {
                    (h ^ b as u64).wrapping_mul(1099511628211)
                });
                assert_eq!(hash, expected, "generation mode {mode}, filter {filter}");
            }
        }
    }

    #[test]
    fn ispc_float_baseline() {
        // Final RGB pixel after three recursive levels in the original ISPC
        // kernels. Fused multiply-adds can change the last few bits.
        let expected = [
            [0.30078125, 0.625, 0.94921875],
            [0.58984375, 0.4453125, 0.45703125],
            [0.4987444, 0.5176411, 0.5064257],
            [0.4724138, 0.5167226, 0.5264243],
            [0.6165888, 0.4303365, 0.454887],
            [0.6312154, 0.4251034, 0.4535274],
            [0.4597226, 0.4665102, 0.5109016],
            [0.6296778, 0.578103, 0.5189439],
            [0.6000977, 0.4453125, 0.4541016],
            [0., 0.53125, 16.984375],
        ];
        let pixels: Vec<_> = rgb8_fixture()
            .into_iter()
            .map(|p| f32::from(p) / 256.)
            .collect();
        for (filter, rgb) in expected.into_iter().enumerate() {
            let out = mipmaps(&pixels, 9, 7, 3, 3, filter as u32, false).unwrap();
            for (actual, reference) in out[out.len() - 3..].iter().zip(rgb) {
                assert!((actual - reference).abs() < 1e-6, "filter {filter}");
            }
        }
    }

    #[test]
    fn interleaved_channels_and_rounding() {
        let values = [1u8, 10, 2, 20, 3, 30, 4, 40];
        assert_eq!(
            mipmaps(&values, 4, 1, 2, 2, 1, false).unwrap(),
            [2, 15, 4, 35, 3, 25]
        );
        assert_eq!(
            mipmaps(&values, 4, 1, 2, 2, 1, true).unwrap(),
            [2, 15, 4, 35, 3, 25]
        );
        assert_eq!(
            mipmaps(&values.map(f32::from), 4, 1, 2, 2, 1, false).unwrap(),
            [1.5, 15., 3.5, 35., 2.5, 25.]
        );
    }

    #[test]
    fn normal_maps() {
        let source = [0., 0., 0., 1., 0., 0., 0., -1., 0., 0., 0., 0.];
        let result = mipmaps(&source, 4, 1, 3, 1, 7, true).unwrap();
        let n = std::f32::consts::FRAC_1_SQRT_2;
        assert_eq!(result, [n, -n, 0., 0., 0., 0.]);
    }

    #[test]
    fn validate_before_allocation() {
        for (w, h, c, n, f) in [
            (0, 1, 1, 1, 0),
            (u32::MAX, 2, 1, 1, 0),
            (2, 2, 0, 1, 0),
            (2, 2, 1, 2, 0),
            (2, 2, 1, 0, 0),
            (2, 2, 1, 1, 10),
            (2, 2, 1, 1, 7),
            (3, 2, 1, 1, 1),
        ] {
            assert!(mipmaps(&[0u8; 4], w, h, c, n, f, false).is_err());
        }
    }
}
