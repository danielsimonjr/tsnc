# Texture Set Neural Compression (TSNC) SDK

## Rust and WebAssembly

The [portable codec](docs/wasm.md) builds with Cargo on native platforms and
as a browser and Node.js package with TypeScript declarations. It supports
TSNC bundle I/O, CPU training, neural decompression, BC1, mipmaps, and PSNR.

```sh
cargo test --locked
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.130 --locked
bash wasm/build.sh
node wasm/test.mjs
npm pack ./pkg
```

The [Rust guide](docs/wasm.md) covers the JavaScript API, PNG command-line
example, compatibility tests, and differences from GPU training.

### Texture editor and GPU training

Run the [Rust texture editor](docs/rust-editor.md) on desktop with
`cargo run --locked --release -p tsnc-editor` or build the browser edition with
`bash editor/build.sh`. The editor can import images, train a model, compare
checkpoints, inspect parameters and export TSNC files. The Rust library exposes
`tsnc::gpu::Trainer` with the `gpu` feature. The JS package includes `GpuTrainer`
for WebGPU.

# Original Windows SDK
## Setting up environment (Windows)
- Visual Studio 2022 with the following packages from the installer options:
  - Workloads
    - **Desktop Development for C++**
  - Individual Components
    - SDKs, libraries, and frameworks
      - **Windows 11 SDK (10.0.22621.0) for Desktop C++ x86 and x64**
- CMake 4.0+
- Latest GPU drivers with Shader Model 6.10 support

## Building
```bash
# Clone
git clone https://github.com/intel/tsnc
cd ./tsnc
git submodule update --init --recursive
# Generate and build
cmake -B _build
cmake --build _build --config Release --parallel
```

## Running tests
```bash
cd ./_build
# Run unit tests
ctest -C Release -L Unit
```

# Documentation
The SDK has extensive documentation which you can find in the [docs](./docs) folder.

# Known issues
- There is currently an issue which produces lower texture set quality when training on AMD GPU hardware.
