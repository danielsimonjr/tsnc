// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: MIT

//! TSNC v1/v2 little-endian file format. See docs/programming_guide/file_format.md.
//! File offsets are u64 even on wasm32. No data is borrowed from the input
//! after parsing, and untrusted counts are checked before allocating buffers.

use half::f16;

#[derive(Debug, Clone, PartialEq)]
pub struct Bundle {
    /// Informational identifier supplied by the author. Zero for v1 files.
    pub hash: u64,
    /// Network precision on disk (0 = float32, 1 = float16).
    pub format: u8,
    /// 0 = ReLU, 1 = SiLU, 2 = GELU.
    pub activation: u8,
    pub layers: Vec<Layer>,
    pub latents: Vec<Latent>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Layer {
    pub inputs: u32,
    pub outputs: u32,
    /// Column-major matrix with biases.len() rows per input including padding.
    pub weights: Vec<f32>,
    pub biases: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Latent {
    pub width: u32,
    pub height: u32,
    pub mip_count: u32,
    /// Reserved by the SDK. Preserve without using for addressing.
    pub shift_x: u32,
    pub shift_y: u32,
    /// The SDK header defines BC1 as 0.
    pub format: u8,
    /// Concatenated BC1 mip chain, largest first.
    pub data: Vec<u8>,
}

impl Latent {
    fn check_header(&self) -> Result<(), String> {
        if self.format != 0 {
            return Err("only BC1 latent surfaces are supported".into());
        }
        if !(1..=16384).contains(&self.width) || !(1..=16384).contains(&self.height) {
            return Err("invalid latent dimensions".into());
        }
        if !(1..=self.width.max(self.height).ilog2() + 1).contains(&self.mip_count) {
            return Err("invalid mip count".into());
        }
        Ok(())
    }

    // Called after check_header, so even a full 16384² chain fits in u32.
    fn mip_size(&self, level: u32) -> usize {
        let blocks = |dim: u32| (dim >> level).max(1).div_ceil(4);
        (blocks(self.width) * blocks(self.height) * 8) as usize
    }

    fn size(&self) -> Result<usize, String> {
        self.check_header()?;
        Ok((0..self.mip_count).map(|i| self.mip_size(i)).sum())
    }

    pub fn mip(&self, level: u32) -> Result<&[u8], String> {
        self.check_header()?;
        if level >= self.mip_count {
            return Err("mip level out of range".into());
        }
        let start: usize = (0..level).map(|i| self.mip_size(i)).sum();
        self.data
            .get(start..start + self.mip_size(level))
            .ok_or_else(|| "truncated mip data".into())
    }
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, len: usize) -> Result<&'a [u8], String> {
        let (data, rest) = self.0.split_at_checked(len).ok_or("truncated TSNC data")?;
        self.0 = rest;
        Ok(data)
    }

    fn byte(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    fn word(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn long(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn offset(&mut self) -> Result<usize, String> {
        usize::try_from(self.long()?).map_err(|_| "file offset exceeds address space".into())
    }

    fn values(&mut self, count: u32, format: u8) -> Result<Vec<f32>, String> {
        let size = if format == 0 { 4 } else { 2 };
        let bytes = self.take(
            (count as usize)
                .checked_mul(size)
                .ok_or("layer size overflow")?,
        )?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(count as usize)
            .map_err(|_| "layer too large")?;
        values.extend(bytes.chunks_exact(size).map(|chunk| {
            if format == 0 {
                f32::from_le_bytes(chunk.try_into().unwrap())
            } else {
                f16::from_le_bytes(chunk.try_into().unwrap()).to_f32()
            }
        }));
        Ok(values)
    }
}

fn check_shape(inputs: u32, outputs: u32, weights: u32, biases: u32) -> Result<(), String> {
    if inputs == 0
        || outputs == 0
        || biases < outputs
        || inputs.checked_mul(biases) != Some(weights)
    {
        return Err("inconsistent layer dimensions or padding".into());
    }
    Ok(())
}

impl Bundle {
    /// Validate the storage layout. Individual inference backends can impose
    /// additional limits on the network topology and output channels.
    pub fn validate(&self) -> Result<(), String> {
        if self.format > 1 || self.activation > 2 {
            return Err("unknown network format or activation".into());
        }
        if !(1..=3).contains(&self.layers.len()) || !(1..=4).contains(&self.latents.len()) {
            return Err("invalid layer or latent count".into());
        }
        for layer in &self.layers {
            check_shape(
                layer.inputs,
                layer.outputs,
                layer
                    .weights
                    .len()
                    .try_into()
                    .map_err(|_| "too many weights")?,
                layer
                    .biases
                    .len()
                    .try_into()
                    .map_err(|_| "too many biases")?,
            )?;
        }
        if self
            .layers
            .windows(2)
            .any(|pair| pair[0].outputs != pair[1].inputs)
        {
            return Err("adjacent network layers have incompatible shapes".into());
        }
        for latent in &self.latents {
            if latent.data.len() != latent.size()? {
                return Err("inconsistent BC1 payload length".into());
            }
        }
        Ok(())
    }

    /// Read a v1 or v2 texture bundle. Offsets may include gaps, but chunks
    /// must appear in order and must not overlap.
    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        let mut header = Reader(data);
        if header.take(4)? != b"TSNC" {
            return Err("invalid TSNC magic".into());
        }
        let version = header.byte()?;
        let hash = match version {
            1 => 0,
            2 => header.long()?,
            _ => return Err("unsupported TSNC version".into()),
        };
        let network_offset = header.offset()?;
        let count = header.word()?;
        if !(1..=4).contains(&count) {
            return Err("invalid latent count".into());
        }
        let mut offsets = (0..count)
            .map(|_| header.offset())
            .collect::<Result<Vec<_>, _>>()?;
        offsets.push(data.len());
        if network_offset < data.len() - header.0.len()
            || network_offset >= offsets[0]
            || offsets.windows(2).any(|p| p[0] >= p[1])
        {
            return Err("invalid TSNC chunk offsets".into());
        }
        let mut net = Reader(&data[network_offset..offsets[0]]);
        let layer_count = net.word()?;
        let format = net.byte()?;
        let activation = net.byte()?;
        if !(1..=3).contains(&layer_count) || format > 1 || activation > 2 {
            return Err("invalid network header".into());
        }
        let mut layers = Vec::new();
        for _ in 0..layer_count {
            let outputs = net.word()?;
            let inputs = net.word()?;
            let (weights, biases) = if version == 1 {
                (
                    inputs.checked_mul(outputs).ok_or("layer size overflow")?,
                    outputs,
                )
            } else {
                (net.word()?, net.word()?)
            };
            check_shape(inputs, outputs, weights, biases)?;
            layers.push(Layer {
                inputs,
                outputs,
                weights: net.values(weights, format)?,
                biases: net.values(biases, format)?,
            });
        }
        let mut latents = Vec::new();
        for pair in offsets.windows(2) {
            let mut chunk = Reader(&data[pair[0]..pair[1]]);
            let mut latent = Latent {
                width: chunk.word()?,
                height: chunk.word()?,
                mip_count: chunk.word()?,
                shift_x: chunk.word()?,
                shift_y: chunk.word()?,
                format: chunk.byte()?,
                data: Vec::new(),
            };
            chunk.byte()?; // reserved sampler
            let pixels = chunk.take(latent.size()?)?;
            latent
                .data
                .try_reserve_exact(pixels.len())
                .map_err(|_| "latent too large")?;
            latent.data.extend_from_slice(pixels);
            latents.push(latent);
        }
        let bundle = Self {
            hash,
            format,
            activation,
            layers,
            latents,
        };
        bundle.validate()?;
        Ok(bundle)
    }

    /// Size of the packed v2 file, including headers, without copying its payload.
    pub fn serialized_size(&self) -> Result<u64, String> {
        self.validate()?;
        let network_offset = 25 + self.latents.len() * 8;
        // Compute the complete size in u64 before reserving on wasm32. This
        // also avoids repeated reallocations of large BC1 mip chains.
        let value_size = if self.format == 0 { 4 } else { 2 };
        let mut size = network_offset as u64 + 6;
        for layer in &self.layers {
            size += 16 + (layer.weights.len() as u64 + layer.biases.len() as u64) * value_size;
        }
        for latent in &self.latents {
            size += 22 + latent.data.len() as u64;
        }
        Ok(size)
    }

    /// Write a packed v2 bundle, rounding values to the selected precision.
    pub fn to_bytes(&self) -> Result<Vec<u8>, String> {
        let size = self.serialized_size()?;
        let network_offset = 25 + self.latents.len() * 8;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(
                size.try_into()
                    .map_err(|_| "bundle exceeds address space")?,
            )
            .map_err(|_| "cannot allocate serialized bundle")?;
        bytes.extend_from_slice(b"TSNC\x02");
        bytes.extend(self.hash.to_le_bytes());
        bytes.extend((network_offset as u64).to_le_bytes());
        bytes.extend((self.latents.len() as u32).to_le_bytes());
        bytes.resize(network_offset, 0); // Fill latent offsets as each chunk is written.
        bytes.extend((self.layers.len() as u32).to_le_bytes());
        bytes.extend([self.format, self.activation]);
        for layer in &self.layers {
            for n in [
                layer.outputs,
                layer.inputs,
                layer.weights.len() as u32,
                layer.biases.len() as u32,
            ] {
                bytes.extend(n.to_le_bytes());
            }
            for &value in layer.weights.iter().chain(&layer.biases) {
                if self.format == 0 {
                    bytes.extend(value.to_le_bytes());
                } else {
                    bytes.extend(f16::from_f32(value).to_le_bytes());
                }
            }
        }
        for (index, latent) in self.latents.iter().enumerate() {
            let offset = bytes.len() as u64;
            let slot = 25 + index * 8;
            bytes[slot..slot + 8].copy_from_slice(&offset.to_le_bytes());
            for n in [
                latent.width,
                latent.height,
                latent.mip_count,
                latent.shift_x,
                latent.shift_y,
            ] {
                bytes.extend(n.to_le_bytes());
            }
            bytes.extend([latent.format, 0]);
            bytes.extend_from_slice(&latent.data);
        }
        Ok(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Hand-assembled v1 file, independent of the v2 serializer. One 1×1
    // matrix in float32 followed by a 5×3 surface with two mip levels.
    const V1: &[u8] = &[
        84, 83, 78, 67, 1, 25, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 47, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0,
        0, 0, 2, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 128, 63, 0, 0, 0, 191, 5, 0, 0, 0, 3, 0, 0, 0, 2, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
        16, 17, 18, 19, 20, 21, 22, 23,
    ];

    #[test]
    fn reads_v1_and_upgrades_to_v2() {
        let bundle = Bundle::from_bytes(V1).unwrap();
        assert_eq!(bundle.hash, 0);
        assert_eq!(bundle.activation, 2);
        assert_eq!(bundle.layers[0].weights, [1.0]);
        assert_eq!(bundle.layers[0].biases, [-0.5]);
        let latent = &bundle.latents[0];
        assert_eq!(latent.mip(0).unwrap(), &V1[69..85]);
        assert_eq!(latent.mip(1).unwrap(), &V1[85..]);
        assert!(latent.mip(2).is_err());
        let bytes = bundle.to_bytes().unwrap();
        assert_eq!(bundle.serialized_size().unwrap(), bytes.len() as u64);
        assert_eq!(&bytes[..5], b"TSNC\x02");
        assert_eq!(Bundle::from_bytes(&bytes).unwrap(), bundle);
    }

    #[test]
    fn roundtrips_padded_half_and_multiple_latents() {
        let mut bundle = Bundle::from_bytes(V1).unwrap();
        bundle.format = 1;
        bundle.hash = u64::MAX;
        bundle.latents.push(bundle.latents[0].clone());
        bundle.layers[0].weights.push(0.0);
        bundle.layers[0].biases.push(0.0);
        let bytes = bundle.to_bytes().unwrap();
        assert_eq!(bundle.serialized_size().unwrap(), bytes.len() as u64);
        assert_eq!(&bytes[63..71], &[0, 60, 0, 0, 0, 184, 0, 0]);
        assert_eq!(Bundle::from_bytes(&bytes).unwrap(), bundle);
        bundle.layers[0].weights.pop();
        assert!(bundle.to_bytes().is_err());
    }

    #[test]
    fn rejects_truncation_overlaps_bad_metadata_and_overflow() {
        let v2 = Bundle::from_bytes(V1).unwrap().to_bytes().unwrap();
        for bytes in [V1, v2.as_slice()] {
            for n in 0..bytes.len() {
                assert!(Bundle::from_bytes(&bytes[..n]).is_err(), "length {n}");
            }
        }
        for i in [
            0, 4, 13, 20, 21, 25, 32, 33, 37, 38, 39, 43, 47, 51, 65, 67, 71, 83,
        ] {
            let mut corrupt = v2.clone();
            corrupt[i] = 255;
            assert!(Bundle::from_bytes(&corrupt).is_err(), "offset {i}");
        }
        let mut corrupt = v2;
        corrupt[25] = 62; // overlap network bias
        assert!(Bundle::from_bytes(&corrupt).is_err());
    }
}
