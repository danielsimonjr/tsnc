#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
cargo build --locked --features gpu --lib --release --target wasm32-unknown-unknown --target-dir target
wasm-bindgen target/wasm32-unknown-unknown/release/tsnc.wasm --target web --out-dir pkg
cp wasm/package.json LICENSE.txt pkg/
cp docs/wasm.md pkg/README.md
