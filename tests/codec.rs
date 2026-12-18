//! Cross-module checks using complete SDK files and the portable encoder.
use tsnc::{bundle::Bundle, decode::Decoder, encode::encode, metadata, quality::psnr};

#[test]
fn roundtrip_all_texture_and_latent_counts() {
    let (w, h) = (19u32, 11u32);
    let size = (w * h * 4) as usize;
    let mut source = Vec::new();
    for count in 1..=4 {
        for y in 0..h {
            for x in 0..w {
                source.extend_from_slice(&[(x * 8) as u8, (y * 16) as u8, (count * 48) as u8, 255]);
            }
        }
        for latents in 2..=count {
            let bytes = encode(&source, w, h, count, latents, 16)
                .unwrap()
                .to_bytes()
                .unwrap();
            let bundle = Bundle::from_bytes(&bytes).unwrap();
            assert_eq!(metadata(&bundle)["textureCount"], count);
            assert_eq!(bundle.latents.len(), latents as usize);
            let decoder = Decoder::new(&bundle).unwrap();
            for (i, original) in source.chunks_exact(size).enumerate() {
                let output = decoder.mip(i as u32, 0).unwrap();
                let score = psnr(&output, original, w, h, 4).unwrap();
                assert!(
                    score > 20. || score == -1.,
                    "{count} textures, {latents} latents, image {i}: {score}"
                );
                for level in 1..=w.ilog2() {
                    let expected = (w >> level).max(1) * (h >> level).max(1) * 4;
                    assert_eq!(
                        decoder.mip(i as u32, level).unwrap().len(),
                        expected as usize
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "requires Git LFS test1.tsnc and test2.tsnc"]
fn sdk_file_compatibility() {
    let dir = std::env::var_os("TSNC_TEST_DATA").unwrap_or_else(|| "tests/data".into());
    for name in ["test1.tsnc", "test2.tsnc"] {
        let bytes = std::fs::read(std::path::Path::new(&dir).join(name)).unwrap();
        let bundle = Bundle::from_bytes(&bytes).unwrap();
        assert!(
            bundle.to_bytes().unwrap() == bytes,
            "{name} changed during round trip"
        );
        let decoder = Decoder::new(&bundle).unwrap();
        let base = &bundle.latents[0];
        for image in 0..bundle.layers.last().unwrap().outputs / 3 {
            for level in base.mip_count.saturating_sub(5)..base.mip_count {
                let width = (base.width >> level).max(1);
                let height = (base.height >> level).max(1);
                let rgba = decoder.mip(image, level).unwrap();
                assert_eq!(rgba.len(), (width * height * 4) as usize);
                assert!(rgba.as_chunks::<4>().0.iter().all(|pixel| pixel[3] == 255));
            }
        }
    }
}
