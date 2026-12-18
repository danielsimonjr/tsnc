# TSNC for Rust and WebAssembly

Encode two to four related RGB textures into a single TSNC file, inspect a bundle, or decode an individual image and mip. The CPU codec runs in a native Rust application, a browser worker, or Node.js. An optional WebGPU training session can also optimize BC1 parameters. The CPU API works without GPU support.

## Browser

Serve the contents of `pkg/` over HTTP, keeping `tsnc.js` and `tsnc_bg.wasm` together. Serve Wasm as `application/wasm`. In an ES module next to those files, load an existing bundle like this.

```js
import init, { TextureSet } from './tsnc.js'

await init()
const response = await fetch('./material.tsnc')
if (!response.ok) throw new Error(response.statusText)
const textures = new TextureSet(new Uint8Array(await response.arrayBuffer()))
try {
  const info = JSON.parse(textures.info())
  const { width, height } = info.latents[0]
  const rgba = textures.decode(0, 0)
  const image = new ImageData(new Uint8ClampedArray(rgba.buffer), width, height)
  // Transfer image to the rendering thread or display it on a canvas.
} finally {
  textures.free()
}
```

CPU codec calls are synchronous after initialization. Use a Web Worker for training or large mips. Input and output arrays are copied across the Wasm boundary. Budget memory for both copies and release each set when done. Decoding a 4096 × 4096 mip produces 64 MiB of RGBA8 for one image.

## Node.js

Install the generated tarball with `npm install ./danielsimonjr-tsnc-0.1.0.tgz`. In Node 22 or newer, initialize the module with the local binary.

```js
import { readFile, writeFile } from 'node:fs/promises'
import init, { TextureSet } from '@danielsimonjr/tsnc'

const url = import.meta.resolve('@danielsimonjr/tsnc/tsnc_bg.wasm')
await init({ module_or_path: await readFile(new URL(url)) })

// Concatenate three 256 × 256 RGBA8 images in texture order.
const pixels = Buffer.concat(await Promise.all(
  ['albedo.rgba', 'normal.rgba', 'arm.rgba'].map(path => readFile(path))
))
const set = TextureSet.encode(pixels, 256, 256, 3, 2, 128)
try {
  await writeFile('material.tsnc', set.toBytes())
} finally {
  set.free()
}
```

## GPU training

Use a browser with WebGPU enabled over HTTPS or localhost. Initialize the module as above and import `GpuTrainer` alongside `TextureSet`. Supply tightly packed RGBA8 bytes, one complete image after another.

```js
async function train(pixels, width, height) {
  const trainer = await GpuTrainer.create(pixels, width, height, 3, {
    latents: 3, downscale: [1, 2, 4, 8], hidden: 16, activation: 0,
    batchSize: 512, mlpRate: 0.001, latentRate: 0.01
  })
  try {
    for (let i = 0; i < 10; i++) await trainer.step(10)
    const snapshot = await trainer.checkpoint(false, false)
    try {
      console.log(snapshot.iteration, snapshot.loss)
      return snapshot.toBytes()
    } finally {
      snapshot.free()
    }
  } finally {
    trainer.free()
  }
}
```

Await one operation at a time. Pause between calls, advance a single step with `await trainer.step(1)`, and cancel by freeing the trainer after the current operation finishes. A session supports up to 100000 updates. Valid settings include 2–4 textures, 2–4 latents, widths 16 or 32, activations 0–2 (ReLU, SiLU, GELU), batch sizes 1–4096 and learning rates 0–1. Supply four power-of-two divisors from 1 to 16, starting with 1.

`checkpoint()` reads the current FP16 bundle and diagnostic data. Its two optional booleans enable network and latent diagnostics respectively. Each defaults to true. `mlp()` and `latents()` return Float32Arrays with five numbers per parameter in order of value, gradient, first moment, second moment and delta. Network parameters are input-major weights then biases for each layer. Each base-level BC1 block has six endpoint components followed by sixteen interpolation parameters. The reported loss is the last pre-update minibatch mean absolute RGB error.

The GPU trainer jointly updates the network and BC1 endpoints and selectors using Adam. Lower mips are regenerated at checkpoints. Each base-level block needs 528 bytes of parameter storage, subject to adapter limits. The editor and the JS API use the same Rust backend and WGSL kernels.

## API and format

All indices start at zero. Supply unsigned integers for dimensions, counts, steps, and indices. Pass tightly packed row-major bytes in a `Uint8Array`. Invalid files, incompatible dimensions, and unavailable images or levels throw errors.

| Operation | Behavior |
| --- | --- |
| `new TextureSet(bytes)` | Read TSNC v1 or v2 with BC1 latent surfaces. |
| `TextureSet.encode(rgba, w, h, textures, latents, steps)` | Accept 2–4 equal-sized textures, 2 through `textures` latents, and 0–100000 Adam steps. Alpha is discarded. Zero skips training. |
| `set.info()` | JSON string with hex hash, texture count, layer shapes, precision, activation, and latent descriptors. |
| `set.toBytes()` | Serialize a packed v2 file. |
| `set.decode(image, level)` | Return RGBA8 at the dimensions of latent 0 shifted right by level, with each dimension at least one. |
| `set.latent(index, level)` | Copy raw BC1 blocks for a latent mip. |
| `set.decodePixel(samples)` | Four RGBA8 latent samples in, four RGBA8 pixels out. |
| `set.decodeBlock(blocks)` | Four little-endian BC1 blocks in, four consecutive 4 × 4 RGBA8 images out. |
| `encodeBc1(rgba, w, h)`, `decodeBc1(bytes, w, h)` | Convert between RGBA8 and BC1. Encoding ignores alpha. |
| `mipmaps(data, w, h, channels, levels, filter, direct)` | Return concatenated levels 1 through levels. Use `mipmapsFloat` for Float32Array. Direct mode samples the original at every level. |
| `psnr(a, b, w, h, channels)` | PSNR in dB for 1–4 channels, or −1 for identical buffers. |

Filter IDs 0–9 select point, bilinear, triangle, Gaussian, Lanczos2, Lanczos3, Kaiser, Toksvig (RGB only), bicubic, and sharpen. The RGB8 reference cases match the SDK. Floating-point filtering can differ slightly from ISPC.

The decoder handles three-layer FP16 and FP32 networks with ReLU, SiLU, or GELU and 2–4 RGB outputs. The CPU encoder builds a bilinear mip chain and fixed BC1 surfaces. With fewer latents than images it uses principal component analysis to retain correlated channels. It fits a ReLU network to sampled base-level texels and writes FP16 weights. The encoder has its own settings hash. Training time, compression quality, and output bytes can differ from the SDK's Direct3D joint optimization. The [original Windows SDK](https://github.com/danielsimonjr/tsnc/tree/36d994ae983f498a7c32dc63e65a80ea7866103b) contains the legacy Direct3D editor, shader integration and C++ session APIs.

## Build from the repository

Use current stable Rust with rustup, Bash, and Node.js 22+ with npm.

```sh
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.130 --locked
cargo test --locked
bash wasm/build.sh
node wasm/test.mjs
npm pack ./pkg
```

The tarball includes ES module bindings, TypeScript declarations, the Wasm binary, and the license. To exercise the SDK reference tests, fetch both Git LFS objects in `tests/data/` or point `TSNC_TEST_DATA` to a directory containing the two actual files. The workflow verifies their SHA-256 hashes against the tracked pointers.

```sh
export TSNC_TEST_DATA=tests/data
cargo test --locked -- --include-ignored
node wasm/test.mjs
```

## Native Rust

Use `tsnc::bundle::Bundle::from_bytes`, `tsnc::decode::Decoder`, and `tsnc::encode::encode` directly, or run the PNG example. Choose new output paths. The example refuses to overwrite files.

```sh
cargo run --release --example tsnc -- encode material.tsnc --latents 2 --steps 128 albedo.png normal.png arm.png
cargo run --release --example tsnc -- inspect material.tsnc
cargo run --release --example tsnc -- decode material.tsnc albedo-decoded.png 0 0
```
