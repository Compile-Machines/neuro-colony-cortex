// Compiles the Rust engine to WebAssembly and copies it where Vite can import it.
import { execSync } from 'node:child_process';
import { copyFileSync, mkdirSync } from 'node:fs';

execSync('cargo build --release --target wasm32-unknown-unknown --manifest-path engine/Cargo.toml', { stdio: 'inherit' });
mkdirSync('src/engine', { recursive: true });
copyFileSync('engine/target/wasm32-unknown-unknown/release/cortex_engine.wasm', 'src/engine/cortex_engine.wasm');
console.log('engine -> src/engine/cortex_engine.wasm');
