#!/bin/sh
# Rebuild the playground: WASM module + the example files it loads.
set -e
cd "$(dirname "$0")/../.."
cargo build --release --target wasm32-unknown-unknown --lib --no-default-features
cp target/wasm32-unknown-unknown/release/tensorplot.wasm docs/playground/
rm -rf docs/playground/examples
cp -R examples docs/playground/examples
