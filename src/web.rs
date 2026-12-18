//! Browser bindings. All byte buffers crossing the boundary are owned copies.
use crate::{blocks, bundle::Bundle, decode, encode, filters, metadata, quality};
use wasm_bindgen::prelude::*;

fn error(message: impl AsRef<str>) -> JsError {
    JsError::new(message.as_ref())
}

/// A parsed TSNC file. Call free() when done to release the latent surfaces.
#[wasm_bindgen]
pub struct TextureSet(Bundle);

#[wasm_bindgen]
impl TextureSet {
    /// Parse and validate a complete TSNC file.
    #[wasm_bindgen(constructor)]
    pub fn new(bytes: &[u8]) -> Result<TextureSet, JsError> {
        Bundle::from_bytes(bytes).map(Self).map_err(error)
    }

    /// Encode concatenated, tightly packed RGBA8 images. Alpha is discarded.
    #[wasm_bindgen]
    pub fn encode(
        rgba: &[u8],
        width: u32,
        height: u32,
        textures: u32,
        latents: u32,
        steps: u32,
    ) -> Result<TextureSet, JsError> {
        encode::encode(rgba, width, height, textures, latents, steps)
            .map(Self)
            .map_err(error)
    }

    /// Network and surface metadata as JSON. The hash is a hexadecimal string.
    pub fn info(&self) -> String {
        metadata(&self.0).to_string()
    }

    /// Serialize to a TSNC file.
    #[wasm_bindgen(js_name = toBytes)]
    pub fn to_bytes(&self) -> Result<Vec<u8>, JsError> {
        self.0.to_bytes().map_err(error)
    }

    /// Decode one image and mip level as tightly packed RGBA8. Indices start at zero.
    pub fn decode(&self, image: u32, level: u32) -> Result<Vec<u8>, JsError> {
        decode::decode_mip(&self.0, image, level).map_err(error)
    }

    /// Decode four RGBA8 latent samples into four RGBA8 pixels.
    #[wasm_bindgen(js_name = decodePixel)]
    pub fn decode_pixel(&self, rgba: &[u8]) -> Result<Vec<u8>, JsError> {
        if rgba.len() != 16 {
            return Err(error("expected 16 bytes"));
        }
        let samples = std::array::from_fn(|i| rgba.as_chunks::<4>().0[i]);
        Ok(decode::Decoder::new(&self.0)
            .map_err(error)?
            .pixel(samples)
            .as_flattened()
            .to_vec())
    }

    /// Decode four BC1 blocks into four consecutive 4x4 RGBA8 images.
    #[wasm_bindgen(js_name = decodeBlock)]
    pub fn decode_block(&self, data: &[u8]) -> Result<Vec<u8>, JsError> {
        if data.len() != 32 {
            return Err(error("expected 32 bytes"));
        }
        let blocks = std::array::from_fn(|i| data.as_chunks::<8>().0[i]);
        Ok(decode::Decoder::new(&self.0)
            .map_err(error)?
            .block(blocks)
            .as_flattened()
            .as_flattened()
            .to_vec())
    }

    /// Copy one compressed latent mip, for example for GPU upload.
    pub fn latent(&self, index: u32, level: u32) -> Result<Vec<u8>, JsError> {
        let surface = self
            .0
            .latents
            .get(index as usize)
            .ok_or_else(|| error("invalid latent index"))?;
        Ok(surface.mip(level).map_err(error)?.to_vec())
    }
}

/// Convert packed RGBA8 to RGB BC1 blocks.
#[wasm_bindgen(js_name = encodeBc1)]
pub fn encode_bc1(rgba: &[u8], width: u32, height: u32) -> Result<Vec<u8>, JsError> {
    blocks::encode_bc1_image(rgba, width, height).map_err(error)
}

/// Decode BC1 blocks to packed RGBA8.
#[wasm_bindgen(js_name = decodeBc1)]
pub fn decode_bc1(data: &[u8], width: u32, height: u32) -> Result<Vec<u8>, JsError> {
    blocks::decode_bc1_image(data, width, height).map_err(error)
}

/// Generate tightly packed mip levels, excluding the input level.
#[wasm_bindgen]
pub fn mipmaps(
    pixels: &[u8],
    width: u32,
    height: u32,
    channels: u32,
    levels: u32,
    filter: u32,
    direct: bool,
) -> Result<Vec<u8>, JsError> {
    filters::mipmaps(pixels, width, height, channels, levels, filter, direct).map_err(error)
}

/// Peak signal-to-noise ratio in dB. Identical images return -1.
#[wasm_bindgen]
pub fn psnr(
    image: &[u8],
    reference: &[u8],
    width: u32,
    height: u32,
    channels: u32,
) -> Result<f32, JsError> {
    quality::psnr(image, reference, width, height, channels).map_err(error)
}

/// Generate mip levels for floating-point pixels.
#[wasm_bindgen(js_name = mipmapsFloat)]
pub fn mipmaps_float(
    pixels: &[f32],
    width: u32,
    height: u32,
    channels: u32,
    levels: u32,
    filter: u32,
    direct: bool,
) -> Result<Vec<f32>, JsError> {
    filters::mipmaps(pixels, width, height, channels, levels, filter, direct).map_err(error)
}

#[cfg(feature = "gpu")]
mod gpu {
    use super::error;
    use crate::gpu::{Checkpoint, Options, Sample, Trainer};
    use wasm_bindgen::prelude::*;

    #[wasm_bindgen(typescript_custom_section)]
    const OPTIONS_TS: &str = r#"
export interface GpuOptions {
    latents?: 2 | 3 | 4;
    /** 0 = ReLU, 1 = SiLU, 2 = GELU. */
    activation?: 0 | 1 | 2;
    hidden?: 16 | 32;
    batchSize?: number;
    mlpRate?: number;
    latentRate?: number;
    /** One power of two per surface, up to 16. The first surface is full resolution. */
    downscale?: [1, number, number, number];
}
"#;

    #[wasm_bindgen]
    extern "C" {
        #[wasm_bindgen(typescript_type = "GpuOptions")]
        pub type GpuOptions;
    }

    /// Live WebGPU training session. Await each operation before starting another.
    /// Pause by withholding steps, or call free() to release the GPU resources.
    #[wasm_bindgen]
    pub struct GpuTrainer(Trainer);

    #[wasm_bindgen]
    impl GpuTrainer {
        /// Train on concatenated RGBA8 textures. Requires WebGPU in a secure context.
        #[wasm_bindgen]
        pub async fn create(
            rgba: &[u8],
            width: u32,
            height: u32,
            textures: u32,
            options: Option<GpuOptions>,
        ) -> Result<GpuTrainer, JsError> {
            let options = match options {
                Some(value) => {
                    let json = js_sys::JSON::stringify(&value)
                        .ok()
                        .and_then(|s| s.as_string())
                        .ok_or_else(|| error("GPU options must be JSON serializable"))?;
                    serde_json::from_str(&json)
                        .map_err(|err| error(format!("Invalid GPU options: {err}")))?
                }
                None => Options::default(),
            };
            Trainer::new(rgba, width, height, textures, options)
                .await
                .map(Self)
                .map_err(error)
        }

        /// Number of completed optimizer updates.
        #[wasm_bindgen(getter)]
        pub fn iteration(&self) -> u32 {
            self.0.iteration()
        }

        /// Advance the optimizer. Use short chunks for interactive progress.
        pub async fn step(&mut self, count: u32) -> Result<(), JsError> {
            self.0.step(count).await.map_err(error)
        }

        /// Read back an independent snapshot of the current model and optimizer.
        /// Pass false for either diagnostics flag to omit that history. Both default to true.
        pub async fn checkpoint(
            &self,
            mlp: Option<bool>,
            latents: Option<bool>,
        ) -> Result<GpuCheckpoint, JsError> {
            self.0
                .checkpoint_with_history(mlp.unwrap_or(true), latents.unwrap_or(true))
                .await
                .map(GpuCheckpoint)
                .map_err(error)
        }
    }

    /// A training snapshot. Call free() after exporting the desired data.
    #[wasm_bindgen]
    pub struct GpuCheckpoint(Checkpoint);

    fn diagnostics(samples: &[Sample]) -> Result<Vec<f32>, JsError> {
        let mut data = Vec::new();
        data.try_reserve_exact(samples.len() * 5)
            .map_err(|_| error("Insufficient memory for training diagnostics"))?;
        for sample in samples {
            data.extend_from_slice(&[
                sample.value,
                sample.gradient,
                sample.first,
                sample.second,
                sample.delta,
            ]);
        }
        Ok(data)
    }

    #[wasm_bindgen]
    impl GpuCheckpoint {
        #[wasm_bindgen(getter)]
        pub fn iteration(&self) -> u32 {
            self.0.iteration
        }

        #[wasm_bindgen(getter)]
        pub fn loss(&self) -> f32 {
            self.0.loss
        }

        /// Export a TSNC file suitable for the TextureSet constructor.
        #[wasm_bindgen(js_name = toBytes)]
        pub fn to_bytes(&self) -> Result<Vec<u8>, JsError> {
            self.0.bundle.to_bytes().map_err(error)
        }

        /// Value, gradient, Adam first and second moments, delta per scalar.
        /// Each layer stores input-major weights, then biases.
        pub fn mlp(&self) -> Result<Vec<f32>, JsError> {
            diagnostics(&self.0.mlp)
        }

        /// Same five fields as mlp() per scalar. Each base-level BC1 block stores
        /// six RGB endpoint components then sixteen row-major interpolation values.
        pub fn latents(&self) -> Result<Vec<f32>, JsError> {
            diagnostics(&self.0.latents)
        }
    }
}
