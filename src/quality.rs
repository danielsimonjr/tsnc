// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: MIT

//! Texture quality measurements equivalent to the TSNC quality kernels.

/// Returns peak signal-to-noise ratio in dB, or `-1.0` for identical images
/// as in `tsncQualityGetPsnr`. All channels, including alpha, have equal weight.
///
/// Supply exactly one tightly packed mip of unsigned bytes per image. Width
/// and height must be positive and the channel count must be in `1..=4`.
pub fn psnr(
    image: &[u8],
    reference: &[u8],
    width: u32,
    height: u32,
    channels: u32,
) -> Result<f32, &'static str> {
    if width == 0 || height == 0 || !(1..=4).contains(&channels) {
        return Err("PSNR requires positive dimensions and 1 to 4 channels");
    }
    let count = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(channels as usize))
        .ok_or("PSNR sample count overflow")?;
    if image.len() != count || reference.len() != count {
        return Err("PSNR input lengths must equal width × height × channels");
    }

    let error: f64 = image
        .iter()
        .zip(reference)
        .map(|(&a, &b)| {
            let diff = i32::from(a) - i32::from(b);
            f64::from(diff * diff)
        })
        .sum();
    if error == 0.0 {
        return Ok(-1.0);
    }
    let mse = error / count as f64;
    Ok((10.0 * (255.0 * 255.0 / mse).log10()) as f32)
}

#[cfg(test)]
mod tests {
    use super::psnr;

    #[test]
    fn packed_rgb_matches_sdk() {
        let db = psnr(&[0; 3], &[10; 3], 1, 1, 3).unwrap();
        assert!((db - 28.130804).abs() < 0.0001);
    }

    #[test]
    fn includes_alpha_and_all_rows() {
        let mut reference = [0; 16];
        reference[15] = 255;
        let db = psnr(&[0; 16], &reference, 2, 2, 4).unwrap();
        assert!((db - 12.0412).abs() < 0.0001);
    }

    #[test]
    fn identical_and_maximum_error() {
        assert_eq!(psnr(&[42], &[42], 1, 1, 1), Ok(-1.0));
        assert_eq!(psnr(&[255, 0], &[0, 255], 1, 1, 2), Ok(0.0));
    }

    #[test]
    fn rejects_invalid_layouts() {
        for (w, h, c) in [
            (0, 1, 1),
            (1, 0, 1),
            (1, 1, 0),
            (1, 1, 5),
            (u32::MAX, u32::MAX, 4),
        ] {
            assert!(psnr(&[], &[], w, h, c).is_err());
        }
        assert!(psnr(&[0], &[], 1, 1, 1).is_err());
        assert!(psnr(&[0, 0], &[0], 1, 1, 1).is_err());
    }
}
