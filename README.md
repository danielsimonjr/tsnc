# Texture Set Neural Compression in Rust

TSNC packs related RGB textures into a single file. The Rust codec runs on the CPU
and builds for native applications, browsers and Node.js. It reads TSNC v1 and v2
bundles and writes v2. The WebAssembly package includes TypeScript declarations.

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

## Compatibility

The Rust encoder trains a neural decoder on fixed BC1 surfaces. Compression
quality and output bytes can differ from Direct3D training. The Windows editor,
GPU trainer, C++ API and shaders are available in the
[original Windows SDK](https://github.com/danielsimonjr/tsnc/tree/36d994ae983f498a7c32dc63e65a80ea7866103b).
