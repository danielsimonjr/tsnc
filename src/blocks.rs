// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: MIT

//! BC1 storage used by the TSNC latent surfaces. Blocks are little-endian.

type Pixel = [u8; 4];

fn unpack(color: u16) -> Pixel {
    let r = (color >> 11) as u8;
    let g = ((color >> 5) & 63) as u8;
    let b = (color & 31) as u8;
    [
        (r << 3) | (r >> 2),
        (g << 2) | (g >> 4),
        (b << 3) | (b >> 2),
        255,
    ]
}

fn palette(c0: u16, c1: u16, black_alpha: u8) -> [Pixel; 4] {
    let a = unpack(c0);
    let b = unpack(c1);
    let mix = |wa: u16, wb: u16| {
        std::array::from_fn(|i| ((wa * a[i] as u16 + wb * b[i] as u16) / (wa + wb)) as u8)
    };
    if c0 > c1 {
        [a, b, mix(2, 1), mix(1, 2)]
    } else {
        [a, b, mix(1, 1), [0, 0, 0, black_alpha]]
    }
}

fn decode(block: u64, black_alpha: u8) -> [Pixel; 16] {
    let colors = palette(block as u16, (block >> 16) as u16, black_alpha);
    std::array::from_fn(|i| colors[((block >> (32 + 2 * i)) & 3) as usize])
}

/// Decode one latent block as 16 row-major RGBA8 pixels. The SDK's single-block
/// path always outputs opaque pixels, even for the black entry in three-color mode.
pub fn decode_bc1_block(block: u64) -> [Pixel; 16] {
    decode(block, 255)
}

/// Total number of 4×4 blocks through the requested mip levels, stopping at 1×1.
pub fn block_count(mut width: u32, mut height: u32, mip_levels: u32) -> u64 {
    let mut count = 0;
    for _ in 0..mip_levels {
        count += u64::from(width.div_ceil(4).max(1)) * u64::from(height.div_ceil(4).max(1));
        if width == 1 && height == 1 {
            break;
        }
        width = (width / 2).max(1);
        height = (height / 2).max(1);
    }
    count
}

fn sizes(width: u32, height: u32) -> Result<(usize, usize), String> {
    if width == 0 || height == 0 {
        return Err("image dimensions must be positive".into());
    }
    let pixels = (width as usize)
        .checked_mul(height as usize)
        .and_then(|p| p.checked_mul(4))
        .ok_or("RGBA8 image too large")?;
    let bytes =
        usize::try_from(block_count(width, height, 1) * 8).map_err(|_| "BC1 image too large")?;
    Ok((pixels, bytes))
}

/// Decode tightly packed BC1 into RGBA8. In image mode the SDK interprets
/// selector 3 in three-color blocks as transparent black. Crop partial blocks.
pub fn decode_bc1_image(data: &[u8], width: u32, height: u32) -> Result<Vec<u8>, String> {
    let (pixels, bytes) = sizes(width, height)?;
    if data.len() != bytes {
        return Err("invalid BC1 byte count".into());
    }
    let (w, h) = (width as usize, height as usize);
    let mut out = Vec::new();
    out.try_reserve_exact(pixels)
        .map_err(|_| "cannot allocate RGBA8 image")?;
    out.resize(pixels, 0);
    for (index, block) in data.as_chunks::<8>().0.iter().enumerate() {
        let x = index % w.div_ceil(4) * 4;
        let y = index / w.div_ceil(4) * 4;
        let colors = decode(u64::from_le_bytes(*block), 0);
        for row in 0..4.min(h - y) {
            let start = ((y + row) * w + x) * 4;
            let n = (w - x).min(4) * 4;
            out[start..start + n].copy_from_slice(&colors.as_flattened()[row * 16..row * 16 + n]);
        }
    }
    Ok(out)
}

fn pack([r, g, b, _]: Pixel) -> u16 {
    let scale = |v: u8, max: u16| (v as u16 * max + 127) / 255;
    (scale(r, 31) << 11) | (scale(g, 63) << 5) | scale(b, 31)
}

fn distance(a: Pixel, b: Pixel) -> i32 {
    (0..3).map(|i| (a[i] as i32 - b[i] as i32).pow(2)).sum()
}

// Fit both endpoints to fixed selectors via a two-variable least squares
// solve per channel. The endpoint weights are expressed in thirds.
fn fit(pixels: &[Pixel; 16], selectors: u32) -> Option<(u16, u16)> {
    let (mut aa, mut ab, mut bb) = (0, 0, 0);
    let (mut ax, mut bx) = ([0; 3], [0; 3]);
    for (i, p) in pixels.iter().enumerate() {
        let a = [3, 0, 2, 1][((selectors >> (2 * i)) & 3) as usize];
        let b = 3 - a;
        aa += a * a;
        ab += a * b;
        bb += b * b;
        for j in 0..3 {
            ax[j] += 3 * a * p[j] as i32;
            bx[j] += 3 * b * p[j] as i32;
        }
    }
    let det = aa * bb - ab * ab;
    if det == 0 {
        return None;
    }
    let color = |a: i32, b: i32| {
        let mut pixel = [0; 4];
        for i in 0..3 {
            pixel[i] = ((a * ax[i] + b * bx[i] + det / 2) / det).clamp(0, 255) as u8;
        }
        pack(pixel)
    };
    Some((color(bb, -ab), color(-ab, aa)))
}

/// Encode RGB as one opaque BC1 block. Alpha is ignored for TSNC latents.
pub fn encode_bc1_block(pixels: &[Pixel; 16]) -> u64 {
    // Start with the most distant pair, so complementary colors retain
    // their orientation even when their luminances are nearly equal.
    let mut endpoints = (pack(pixels[0]), pack(pixels[0]));
    let mut largest = 0;
    for (i, &p) in pixels.iter().enumerate() {
        for &q in &pixels[..i] {
            let d = distance(p, q);
            if d > largest {
                largest = d;
                endpoints = (pack(p), pack(q));
            }
        }
    }
    let mut best = 0;
    let mut best_error = i32::MAX;
    for _ in 0..3 {
        let c0 = endpoints.0.max(endpoints.1);
        let c1 = endpoints.0.min(endpoints.1);
        let colors = palette(c0, c1, 255);
        let mut selectors = 0u32;
        let mut error = 0;
        for (i, &p) in pixels.iter().enumerate() {
            let (d, index) = colors
                .iter()
                .take(if c0 == c1 { 1 } else { 4 })
                .enumerate()
                .map(|(j, &c)| (distance(p, c), j as u32))
                .min()
                .unwrap();
            selectors |= index << (2 * i);
            error += d;
        }
        if error >= best_error {
            break;
        }
        best_error = error;
        best = u64::from(c0) | (u64::from(c1) << 16) | (u64::from(selectors) << 32);
        if error == 0 {
            break;
        }
        let Some(next) = fit(pixels, selectors) else {
            break;
        };
        if next == (c0, c1) {
            break;
        }
        endpoints = next;
    }
    best
}

/// Encode tightly packed RGBA8 to opaque BC1. Repeat edge texels for partial blocks.
pub fn encode_bc1_image(data: &[u8], width: u32, height: u32) -> Result<Vec<u8>, String> {
    let (pixels, bytes) = sizes(width, height)?;
    if data.len() != pixels {
        return Err("invalid RGBA8 byte count".into());
    }
    let (w, h) = (width as usize, height as usize);
    let mut out = Vec::new();
    out.try_reserve_exact(bytes)
        .map_err(|_| "cannot allocate BC1 image")?;
    for y in (0..h).step_by(4) {
        for x in (0..w).step_by(4) {
            let block = std::array::from_fn(|i| {
                let offset = ((y + i / 4).min(h - 1) * w + (x + i % 4).min(w - 1)) * 4;
                data[offset..offset + 4].try_into().unwrap()
            });
            out.extend_from_slice(&encode_bc1_block(&block).to_le_bytes());
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sdk_reference_blocks() {
        // Fixed selectors from tests/tsnc_shared/tsnc_test_ispc_output.cpp.
        let black = [0, 0, 0, 255];
        let white = [255; 4];
        let vectors = [
            (
                0xe4e4_e4e4_0000_ffff,
                [white, black, [170, 170, 170, 255], [85, 85, 85, 255]],
            ),
            (
                0xe4e4_e4e4_ffff_0000,
                [black, white, [127, 127, 127, 255], black],
            ),
            (
                0x1b1b_1b1b_07e0_f81f,
                [
                    [85, 170, 85, 255],
                    [170, 85, 170, 255],
                    [0, 255, 0, 255],
                    [255, 0, 255, 255],
                ],
            ),
            (
                0xb1b1_b1b1_07ff_001f,
                [
                    [0, 255, 255, 255],
                    [0, 0, 255, 255],
                    black,
                    [0, 127, 255, 255],
                ],
            ),
        ];
        for (block, row) in vectors {
            for decoded in decode_bc1_block(block).as_chunks::<4>().0 {
                assert_eq!(*decoded, row);
            }
        }
        let image = decode_bc1_image(&vectors[1].0.to_le_bytes(), 4, 4).unwrap();
        assert_eq!(&image[12..16], &[0; 4]);
        assert_eq!(decode_bc1_block(0x8410)[0], [132, 130, 132, 255]);
    }

    #[test]
    fn opaque_color_gradient() {
        let block = 0xe4e4_e4e4_001f_f800;
        let mut pixels = decode_bc1_block(block);
        pixels[0][3] = 0;
        assert_eq!(encode_bc1_block(&pixels), block);
    }

    #[test]
    fn partial_blocks_and_mips() {
        let mut image = vec![];
        for y in 0..5 {
            for x in 0..7 {
                image.extend_from_slice(&[
                    if x < 4 { 255 } else { 0 },
                    if y < 4 { 255 } else { 0 },
                    0,
                    255,
                ]);
            }
        }
        let bytes = encode_bc1_image(&image, 7, 5).unwrap();
        assert_eq!(bytes.len(), 32);
        assert_eq!(decode_bc1_image(&bytes, 7, 5).unwrap(), image);
        assert_eq!(block_count(7, 5, 32), 6);
        assert_eq!(block_count(1, 1, 0), 0);
    }

    #[test]
    fn invalid_buffers() {
        assert!(decode_bc1_image(&[0; 7], 4, 4).is_err());
        assert!(decode_bc1_image(&[0; 9], 4, 4).is_err());
        assert!(encode_bc1_image(&[0; 3], 1, 1).is_err());
        assert!(decode_bc1_image(&[], 0, 1).is_err());
        assert!(decode_bc1_image(&[], u32::MAX, u32::MAX).is_err());
    }
}
