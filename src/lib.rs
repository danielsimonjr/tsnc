//! Portable codec for Intel Texture Set Neural Compression bundles.
#![forbid(unsafe_code)]

pub mod blocks;
pub mod bundle;
pub mod decode;
pub mod encode;
pub mod filters;
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod quality;

#[cfg(target_arch = "wasm32")]
mod web;

use serde_json::{Value, json};

/// Summarize a bundle without copying the network parameters or latent data.
/// Represent the 64-bit identifier as hex to avoid losing precision in JS.
pub fn metadata(bundle: &bundle::Bundle) -> Value {
    let layers: Vec<_> = bundle
        .layers
        .iter()
        .map(|l| {
            json!({
                "inputs": l.inputs, "outputs": l.outputs
            })
        })
        .collect();
    let latents: Vec<_> = bundle
        .latents
        .iter()
        .map(|l| {
            json!({
                "width": l.width, "height": l.height, "mipCount": l.mip_count,
                "shiftX": l.shift_x, "shiftY": l.shift_y, "format": l.format,
                "bytes": l.data.len()
            })
        })
        .collect();
    json!({
        "hash": format!("{:016x}", bundle.hash),
        "textureCount": bundle.layers.last().map_or(0, |l| l.outputs / 3),
        "format": bundle.format,
        "activation": bundle.activation,
        "layers": layers, "latents": latents
    })
}
