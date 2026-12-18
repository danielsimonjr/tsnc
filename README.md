# Texture Set Neural Compression in Rust

TSNC packs related RGB textures into a single file. The Rust codec reads TSNC
v1 and v2 bundles and writes v2. It runs on desktop, in browsers and in Node.js.
GPU training is available on desktop and in browsers with WebGPU support.
The WebAssembly package includes TypeScript declarations.

## Build and test

Install stable Rust with rustup, Bash and Node.js 22 or later with npm.

```sh
cargo test --locked
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.130 --locked
bash wasm/build.sh
node wasm/test.mjs
npm pack ./pkg
```

The build writes the ES module, declarations and Wasm binary to `pkg/`.
See the [Rust and WebAssembly guide](docs/wasm.md) for browser and Node.js
examples, the PNG command-line tool, and tests with the original SDK bundles.

## Texture editor and GPU training

Run the [Rust texture editor](docs/rust-editor.md) on desktop with
`cargo run --locked --release -p tsnc-editor`. To build the browser edition,
run `bash editor/build.sh` after installing the Wasm tools above. The editor can
import images, train a model, compare checkpoints, inspect parameters and export
TSNC files. The Rust library exposes `tsnc::gpu::Trainer` with the `gpu` feature.
The JavaScript package includes [`GpuTrainer` for WebGPU](docs/wasm.md#gpu-training).

## Compatibility

The CPU encoder trains a network on fixed BC1 surfaces. The GPU trainer updates
the network and BC1 surfaces together at mip zero and regenerates lower mips
at checkpoints. Compression quality and output bytes can differ from the
original Direct3D implementation. For the legacy C++ API, Windows editor,
GPU trainer and shaders, see the [original Windows SDK](https://github.com/danielsimonjr/tsnc/tree/36d994ae983f498a7c32dc63e65a80ea7866103b).
