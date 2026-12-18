[Intel(R) TSNC SDK Documentation](../index.md) > [Intel(R) TSNC SDK programming guide](index.md) > Intel(R) TSNC file format

# Intel(R) TSNC file format

This document describes the on-disk layout of a `.tsnc` file as consumed by `tsncTextureBundleCreateFromBuffer` and produced by `tsncTextureBundleSerializeToBuffer`. It is the authoritative reference for version `0x2` and supersedes the version `0x1` document. The read path still loads version `0x1` files; the differences are called out in [Version history](#version-history).

---

## 1. Overview

A TSNC bundle contains three logical parts:

| Part      | Purpose                                                                 |
|-----------|-------------------------------------------------------------------------|
| Header    | Magic, version, integrity hash, and offsets to the other sections.      |
| Network   | The MLP that reconstructs texel data: layer dimensions, weights, biases.|
| Latents   | One or more BC1-compressed latent surfaces sampled by the network.      |

At runtime the latent surfaces are uploaded as textures, and the per-layer weights and biases are uploaded as buffers and fed into the MLP that reconstructs the original texture set.

---

## 2. Conventions

- **Endianness:** all multi-byte fields are little-endian.
- **Packing:** every section is byte-packed. There is no implicit alignment or padding between fields, so 64-bit fields routinely start on unaligned byte offsets. Parse the stream sequentially; do not `memcpy` a C struct over it.
- **Offsets:** `network_offset` and every `latent_offsets[i]` are absolute, measured in bytes from the start of the file (the first byte of `magic`).
- **Value type `T`:** the network weight/bias element type is selected once for the whole network by `valuesType` (see [ValueType](#valuetype)). `float32` is 4 bytes, `float16` is 2 bytes.
- **Derived tables are not stored:** mip-level byte offsets and the total pixel-data size for a latent are recomputed on load, not read from the file.

---

## 3. Version history

| Version | Change |
|---------|--------|
| `0x1`   | Original layout. Header had no `hash`. Each network layer stored only `width` and `height`; weight and bias counts were derived as `width * height` and `width`. Weight matrix was documented as row-major. |
| `0x2`   | Adds `hash` (uint64) to the header. Each network layer additionally stores explicit `weightCount` and `biasCount` fields, which allows the stored weight/bias arrays to be padded independently of `width` and `height`. The reference consumer treats the weight matrix as column-major (see [Weight and bias data layout](#6-weight-and-bias-data-layout)). |

Load-time behaviour that keys off the version byte:

- `majorVersion > 1`: the header `hash` field is present and is read; each layer's `weightCount` and `biasCount` are read from the file.
- `majorVersion == 1`: no `hash` field; `weightCount = width * height` and `biasCount = width` are computed.

The writer always emits the current version (`0x2`), including `hash`, `weightCount`, and `biasCount`.

---

## 4. File layout

A TSNC bundle is a byte-packed stream made up of four kinds of chunk:

| Chunk            | Count            | Located by                     |
|------------------|------------------|--------------------------------|
| File header      | 1                | Start of file (offset 0).      |
| Network header   | 1                | `network_offset`.              |
| Network layer    | `n_layers`       | Immediately after network header, packed back-to-back. |
| Latent surface   | `n_latents`      | `latent_offsets[i]` (absolute).|

All chunks are byte-packed with no inter-field or inter-chunk padding, so multi-byte fields frequently begin on unaligned byte offsets. Parse the stream sequentially; do not overlay a C struct. All multi-byte fields are little-endian. The `Offset` column in the tables below is the byte offset from the start of that chunk, not from the start of the file. `sizeof(T)` is the network value size selected by `valuesType`: 4 for `float32`, 2 for `float16`.

```
+-------------------------------------+  file offset 0
|            FILE HEADER              |
+-------------------------------------+  file offset network_offset
|           NETWORK HEADER            |
+-------------------------------------+
|          NETWORK LAYER [0]          |
|          NETWORK LAYER [1]          |
|                ...                  |
|       NETWORK LAYER [n_layers-1]    |
+-------------------------------------+  file offset latent_offsets[i]
|         LATENT SURFACE [i]          |
+-------------------------------------+
```

---

### 4.1 File header chunk

One per file, at offset 0. Fixed layout except for the trailing `latent_offsets` array, whose length is `n_latents`.

| Field            | Offset | Size (bytes)  | Type                | Ver | Description |
|------------------|--------|---------------|---------------------|-----|-------------|
| `magic`          | 0      | 4             | `uint8[4]`          | 1+  | ASCII `TSNC` (`0x54 0x53 0x4E 0x43`). Read and compared as a little-endian `uint32` against `TSNC_FILE_FORMAT_MAGIC`. A mismatch is rejected as an invalid format. |
| `version`        | 4      | 1             | `uint8`             | 1+  | Format version. Current value is `0x2`. Controls whether `hash` and the per-layer count fields are present. |
| `hash`           | 5      | 8             | `uint64`            | 2+  | Content hash / identity of the bundle. Present only when `version > 1`. Informational only; not validated against the payload on load. For version 1 files this field does not exist and the in-memory hash is set to 0. |
| `network_offset` | 13     | 8             | `uint64`            | 1+  | Absolute byte offset (from file start) of the network header chunk. Must be `< bufferSize`. |
| `n_latents`      | 21     | 4             | `uint32`            | 1+  | Number of latent surface chunks. Must be `<= TSNC_TEXTURE_BUNDLE_MAX_LATENTS`. |
| `latent_offsets` | 25     | `8 * n_latents` | `uint64[n_latents]` | 1+  | Absolute byte offset (from file start) of each latent surface chunk, in index order. |

**Chunk size (v2):** `25 + 8 * n_latents` bytes.

> Version 1 note: in version 1 there is no `hash` field. `network_offset` then begins at offset 5, `n_latents` at 13, and `latent_offsets` at 17, giving a chunk size of `17 + 8 * n_latents` bytes.

---

### 4.2 Network header chunk

One per file, located at `network_offset`. Fixed 6-byte layout. Immediately followed by the first network layer chunk.

| Field            | Offset | Size (bytes) | Type     | Ver | Description |
|------------------|--------|--------------|----------|-----|-------------|
| `n_layers`       | 0      | 4            | `uint32` | 1+  | Number of network layer chunks that follow. Must be `<= TSNC_TEXTURE_BUNDLE_MAX_LAYERS`. |
| `valuesType`     | 4      | 1            | `uint8`  | 1+  | Element type `T` used by every weight and bias in every layer. `0 = float32`, `1 = float16`. See [ValueType](#valuetype). |
| `activationType` | 5      | 1            | `uint8`  | 1+  | Activation function applied between layers. `0 = relu`, `1 = silu`, `2 = gelu`. Validated on load. See [Activation](#activation). |

**Chunk size:** 6 bytes.

---

### 4.3 Network layer chunk

Repeated `n_layers` times, packed back-to-back with no padding. Each chunk is a 16-byte metadata block followed by the weight array and then the bias array.

The layer computes `output = W * input + bias`, where `W` is a `width x height` matrix (`width` output rows `M`, `height` input columns `K`). The weight array is stored column-major; see [Weight and bias data layout](#7-weight-and-bias-data-layout) for major-ness and padding.

| Field         | Offset            | Size (bytes)          | Type             | Ver | Description |
|---------------|-------------------|-----------------------|------------------|-----|-------------|
| `width`       | 0                 | 4                     | `uint32`         | 1+  | Logical output size of the layer (matrix rows, `M`). |
| `height`      | 4                 | 4                     | `uint32`         | 1+  | Logical input size of the layer (matrix columns, `K`). |
| `weightCount` | 8                 | 4                     | `uint32`         | 2+  | Number of stored weight elements, **including any padding**. For an unpadded layer this equals `width * height`; for a padded layer it equals `paddedWidth * height`. |
| `biasCount`   | 12                | 4                     | `uint32`         | 2+  | Number of stored bias elements, **including padding**. Equals the padded output dimension of the layer. |
| `weights`     | 16                | `weightCount * sizeof(T)` | `T[weightCount]` | 1+  | Weight matrix, column-major, type `T` from `valuesType`. |
| `bias`        | 16 + `weightCount * sizeof(T)` | `biasCount * sizeof(T)` | `T[biasCount]` | 1+  | Bias vector, one element per output feature (padded), type `T`. |

**Chunk size (v2):** `16 + weightCount * sizeof(T) + biasCount * sizeof(T)` bytes.

> Version 1 note: in version 1 there are no `weightCount` or `biasCount` fields. The metadata block is 8 bytes (`width`, `height` only), the weight array begins at offset 8, and the counts are derived as `weightCount = width * height` and `biasCount = width`. Chunk size is then `8 + (width * height + width) * sizeof(T)` bytes.

---

### 4.4 Latent surface chunk

Repeated `n_latents` times. Each chunk starts at its absolute `latent_offsets[i]` and is a 22-byte metadata block followed by the concatenated BC1 pixel data for all mip levels.

| Field     | Offset | Size (bytes)     | Type       | Ver | Description |
|-----------|--------|------------------|------------|-----|-------------|
| `width`   | 0      | 4                | `uint32`   | 1+  | Width in texels of mip level 0. |
| `height`  | 4      | 4                | `uint32`   | 1+  | Height in texels of mip level 0. |
| `n_mips`  | 8      | 4                | `uint32`   | 1+  | Number of mip levels stored in `data`. Must be `<= tsncTextureGetMaximumMipLevelsForResolution(width, height)`. |
| `shiftX`  | 12     | 4                | `uint32`   | 1+  | Horizontal UV sampling shift applied at reconstruction time. |
| `shiftY`  | 16     | 4                | `uint32`   | 1+  | Vertical UV sampling shift applied at reconstruction time. |
| `format`  | 20     | 1                | `uint8`    | 1+  | Texture format of `data`. Validated on load; latent data must be BC1. See [Texture format](#texture-format). |
| `sampler` | 21     | 1                | `uint8`    | 1+  | Reserved / unused. Written as `0` and ignored on read. |
| `data`    | 22     | `pixelDataSize`  | `uint8[]`  | 1+  | Concatenated mip data as BC1 blocks (`4 x 4` texels, 8 bytes per block), mip 0 first. `pixelDataSize` is recomputed on load (see below), not stored. |

**Chunk size:** `22 + pixelDataSize` bytes.

**`data` internal layout.** The payload is a single run of mip levels concatenated from mip 0 upward. Per-mip offsets and the total size are derived on load and are not present in the file:

- For mip level `m`:
  - `mipWidth  = max(1, width  >> m)`
  - `mipHeight = max(1, height >> m)`
  - `blocksX   = (mipWidth  + 3) / 4`
  - `blocksY   = (mipHeight + 3) / 4`
  - `mipSize   = blocksX * blocksY * 8`
- `mipOffset[m]` is the running sum of all preceding `mipSize` values.
- `pixelDataSize` is the sum of `mipSize` over all `n_mips` levels.

Within a mip, BC1 blocks are stored row-major by block: block row stride is `blocksX * 8` bytes, and the block at `(bx, by)` is at byte offset `(by * blocksX + bx) * 8` from the start of that mip.

---

## 7. Weight and bias data layout

This is the part most likely to bite an integrator, so it is spelled out in full.

### 7.1 Matrix dimensions

Each layer computes `output = W * input + bias`, where:

- `input` has `height` elements (`K`),
- `output` has `width` elements (`M`),
- `W` is an `M x K` matrix: `width` rows by `height` columns,
- `bias` has one element per output feature.

### 7.2 Major-ness: column-major

In version 2 the stored weight array is **column-major**. The array is a flat sequence of `weightCount` values of type `T`, grouped by input column: all output-row values for input column 0, then all for input column 1, and so on.

For an element at output row `r` (`0 <= r < width`) and input column `c` (`0 <= c < height`), the linear element index is:

```
index = c * rowStride + r
```

where `rowStride` is the number of rows physically stored per column. For an unpadded layer `rowStride == width`, so:

```
index          = c * width + r        (unpadded layer)
byteOffset     = index * sizeof(T)
weightCount    = width * height
```

The column stride (in bytes) is therefore `rowStride * sizeof(T)`; consecutive columns are `rowStride` elements apart, and the fastest-varying axis in memory is the output row `r`.

### 7.3 Bias layout

The bias is a plain vector of `biasCount` elements of type `T`, one per output feature, padded to match the layer's padded output dimension. It follows the weight block immediately. When uploaded to the GPU the bias buffer is sized up to a 4-byte (`uint32`) multiple; that alignment is a runtime buffer requirement, not a change to the on-disk element count.

---

## 8. Consuming weights in D3D12 with the Linear Algebra API

The `hello_tsnc` sample shows both supported consumption paths. Which one is
used depends on `D3D12_FEATURE_LINEAR_ALGEBRA_SUPPORT`
(`LinearAlgebraTier != NOT_SUPPORTED`) and native 16-bit shader op support.

### 8.1 LinAlg path

Used when the HLSL Linear Algebra tier is supported. The selected shader model is `*s_6_10`, with the define `TSNC_LINALG_IMPLEMENTATION`.

1. The raw file weights are copied into an `UPLOAD` staging buffer.
2. `ID3D12DevicePreview::GetLinearAlgebraMatrixConversionDestinationInfo` computes the destination size for the hardware-optimal layout.
3. `ConvertLinearAlgebraMatrix` converts the weights on the GPU into a `DEFAULT`-heap buffer.

The conversion is described as:

| Conversion field | Value                                              |
|------------------|--------------------------------------------------- |
| `SrcDataType`    | `FLOAT16`                                          |
| `SrcLayout`      | `COLUMN_MAJOR`                                     |
| `SrcStride`      | `width * sizeof(T)`                                |
| `NumRows`        | `width`  (logical output count `M`)                |
| `NumColumns`     | `height` (input count `K`)                         |
| `DestLayout`     | `MUL_OPTIMAL` (hardware-dependent matrix packing)  |
| `DestDataType`   | `FLOAT16`                                          |
| `DestStride`     | `0` (chosen by the driver for optimal layout)      |

> Key point: the hardware-optimal matrix packing is produced at runtime by the driver. It is *not* stored in the file. On disk the weights are always the plain column-major array described in Section 7; `SrcStride` is exactly the mechanism used to skip the per-column output padding of the final layer.

The final layer's logical output count contains the packed RGB channels for all
output textures. Applications should query `tsncTextureBundleGetOutputTextureCount`
instead of deriving the texture count from this network dimension.

The converted weight buffer and the bias buffer are bound as raw byte-address buffers (`R32_TYPELESS`, `BUFFER_SRV_FLAG_RAW`).

### 8.2 Fallback FMA path

Used when Linear Algebra is not supported. Selected shader model is `*s_6_2`, and the define `TSNC_FMA_IMPLEMENTATION`.

Layout conversion should be performed on the layer's weight data using the `tsncNetworkLayerConvert` function. 

Weights and biases are bound as structured buffers with `StructureByteStride = sizeof(T)` and `NumElements` equal to `weightCount` / `biasCount`, and the shader indexes the converted layout directly.

## 9. Latents

Each latent surface starts at its absolute `latent_offsets[i]`.

| Field     | Type     | Description |
|-----------|----------|-------------|
| `width`   | `uint32` | Width in texels of the latent surface (mip 0). |
| `height`  | `uint32` | Height in texels of the latent surface (mip 0). |
| `n_mips`  | `uint32` | Number of mip levels stored. Must be `<= tsncTextureGetMaximumMipLevelsForResolution(width, height)`. |
| `shiftX`  | `uint32` | Horizontal sampling shift applied to UVs (stored as a 32-bit value). |
| `shiftY`  | `uint32` | Vertical sampling shift applied to UVs (stored as a 32-bit value). |
| `format`  | `uint8`  | Texture format. See [Texture format](#texture-format). Latent data must be BC1. |
| `sampler` | `uint8`  | Reserved / unused. Written as `0` and ignored on read. |
| `data`    | `uint8[]`| Concatenated mip data (BC1 blocks). |

### 9.1 Pixel data and mip layout

The latent payload is a single run of concatenated mip levels, mip 0 first. The per-mip byte offsets and the total size are computed on load and are not stored:

- BC1 uses `4 x 4` texel blocks at 8 bytes per block.
- For mip level `m`:
  - `mipWidth  = max(1, width  >> m)`
  - `mipHeight = max(1, height >> m)`
  - `blocksX   = (mipWidth  + 3) / 4`
  - `blocksY   = (mipHeight + 3) / 4`
  - `mipSize   = blocksX * blocksY * 8`
- `mipLevelOffsets[m]` is the running sum of preceding `mipSize` values; the
  total pixel-data size is the sum over all mips.

Within a mip, BC1 blocks are laid out row-major by block. The block row stride is `blocksX * 8` bytes; a rectilinear tile at block `(bx, by)` sits at byte offset `(by * blocksX + bx) * 8` within that mip.

When creating the DirectX(R)12 texture the sample uses `DXGI_FORMAT_BC1_UNORM`, a point sampler (`MIN_MAG_MIP_POINT`), and wrap addressing.

---

## 10. Enums

### 10.1 ValueType

Selects the element type `T` for all network weights and biases. Stored in the `valuesType` field of the network header.

| Name                        | Value | Element size | Description |
|-----------------------------|-------|--------------|-------------|
| `TSNC_VALUE_FORMAT_FLOAT32` | 0     | 4 bytes      | 32-bit IEEE float weights and biases. |
| `TSNC_VALUE_FORMAT_FLOAT16` | 1     | 2 bytes      | 16-bit half-float weights and biases. |

### 10.2 Activation

Activation function applied between layers. Stored in the `activationType` field of the network header and validated on load.

| Name                             | Value | Description |
|----------------------------------|-------|-------------|
| `TSNC_ACTIVATION_FUNCTION_RELU`  | 0     | Rectified linear unit. See [11.1](#111-relu). |
| `TSNC_ACTIVATION_FUNCTION_SILU`  | 1     | Sigmoid linear unit (swish). See [11.2](#112-silu). |
| `TSNC_ACTIVATION_FUNCTION_GELU`  | 2     | Gaussian error linear unit (approximation). See [11.3](#113-gelu). |

### 10.3 Texture format

Stored in the `format` field of each latent surface chunk and validated on load.

| Name                              | Value | Description |
|-----------------------------------| ----- | -------------|
| `TSNC_TEXTURE_FORMAT_UNCOMPRESSED`| 1     | Uncompressed texel data. Accepted by the format validator. |
| `TSNC_TEXTURE_FORMAT_BC1`         | 0     | BC1 blocks (`4 x 4` texels, 8 bytes per block). Required for latent surfaces: the mip-offset calculation asserts BC1. |

Both values pass validation, but latent surfaces in a TSNC bundle must currently be `BC1`.

### 10.4 Sampler

The `sampler` byte in each latent surface chunk is reserved and unused in version 2. It is written as `0` and ignored on read. Sampling state is chosen by the host application (the reference sample uses point filtering with wrap addressing).

---

## 11. Activation reference implementations

The following are reference implementations for each activation function. All operate per-element on the layer output before it is passed to the next layer.

### 11.1 Rectified linear unit (ReLU)

```C
float relu(float x)
{
    return max(x, 0.0f);
}
```

### 11.2 Sigmoid linear unit (SILU)

```C
float silu(float x)
{
    return x * (1.0f / (1.0f + exp(-x)));
}
```

### 11.3 Gaussian error linear unit (GELU)

```C
float gelu(float x)
{
    const float p = 0.544790f;
    return 0.5f * x * (1.0f + x / sqrt(p + x * x));
}
```
