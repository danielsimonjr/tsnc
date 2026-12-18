# TSNC texture editor

This editor shares its Rust interface and training code between desktop and WebAssembly. The desktop build uses OpenGL for drawing and a compute adapter supported by wgpu for training. The browser build uses WebGL 2 for drawing and WebGPU for training. You can open, inspect and save bundles without a compute adapter.

## Run on desktop

Use current stable Rust from the repository root.

```sh
cargo run --locked --release -p tsnc-editor
```

The native build needs a graphical session and the platform's graphics drivers. Linux uses X11 or Wayland, with the desktop portal for file dialogs.

## Run in a browser

```sh
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.130 --locked
bash editor/build.sh
python3 -m http.server 8000 --bind 127.0.0.1 --directory editor/dist
```

Open `http://127.0.0.1:8000/`. To deploy, copy the contents of `editor/dist/` to a static HTTPS host serving Wasm as `application/wasm`. Training requires a secure context with WebGPU enabled. Files stay on the device.

## Train a material

1. Choose **Try sample material**, or open two to four equal-sized images. You can also drop files onto the editor. PNG, JPEG, BMP, GIF, TGA, HDR, PNM, WebP and TIFF are supported. Images are converted to RGB8 and alpha is discarded.
2. Select a texture, reorder the inputs and choose the storage formats used for comparison. These formats affect the footprint estimate only.
3. Start with the **Preview** preset. Choose a hidden width, activation, batch size, learning rates, latent count and downscale factors as needed. The first latent stays at full resolution.
4. Choose **Train on GPU**. **Pause** stops after the current group of up to eight updates. **Step** performs one update and takes a checkpoint while paused. **Checkpoint** captures the current state without advancing it. **Resume** continues and **Cancel** stops the session. The last preview remains available after cancellation.
5. Compare input, reconstructed output and error in the viewport. Drag the split control, zoom with the mouse wheel and pan with the middle button. RGB PSNR is available at the base level. Large previews refine in passes, with sampled PSNR labeled when the preview is downscaled.
6. Use the inspector to select a neuron, bias, connection or latent block. Inspect parameter values, gradients, Adam moments, deltas and stability across recorded checkpoints.
7. Choose **Save .tsnc** to export the latest preview or final bundle. **Open…** accepts a standalone bundle. Only the model and latent surfaces are serialized. Source images, optimizer state and diagnostic history are session data.

## Scope and resource limits

- The GPU backend trains a network and quantized BC1 surfaces together at mip zero. Checkpoints regenerate lower mips with the bilinear filter. Training behavior differs from the Windows SDK's multi-level Direct3D pipeline.
- Each base-level BC1 block uses 22 trainable scalars at 24 bytes each. The adapter's storage-buffer limit applies to the aggregate parameters. Increase downscale factors, reduce the surface count or use smaller images if allocation fails.
- The inspector keeps up to 64 checkpoints per category, bounded by 16 MiB for the network and 48 MiB for latents. When one latent snapshot exceeds 24 MiB the inspector tracks the selected block. Clearing history releases the recorded data. Disable either recording option to reduce checkpoint memory.
- The desktop editor trains on a background thread. In browsers, GPU work runs asynchronously and the Rust task yields between groups. File decoding, initial projection and checkpoint packing use the browser thread and may pause interaction on large materials.
- This edition uses resizable side panels and a progressive preview capped at 4096 texels per dimension or the device limit. For the dockable layout, disk-backed full history and Direct3D workflow, see the [original Windows editor](https://github.com/danielsimonjr/tsnc/tree/36d994ae983f498a7c32dc63e65a80ea7866103b/tools/tsnc_editor) and its [reference guide](tools/tsnc_editor.md).

See the [Wasm guide](wasm.md) for the programmable training API.
