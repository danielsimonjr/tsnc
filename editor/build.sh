#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
cargo build --locked -p tsnc-editor --lib --release --target wasm32-unknown-unknown --target-dir target
wasm-bindgen target/wasm32-unknown-unknown/release/tsnc_editor.wasm --target web --out-dir editor/dist --no-typescript
cp editor/index.html LICENSE.txt editor/dist/
