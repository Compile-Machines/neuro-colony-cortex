// Compiles the Rust engine (../engine) to WebAssembly and copies it where Vite can import it.
import { execSync } from 'node:child_process';
import { copyFileSync, mkdirSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

const engine = fileURLToPath(new URL('../../engine/', import.meta.url));
const outDir = fileURLToPath(new URL('../src/engine/', import.meta.url));

execSync(`cargo build --release --target wasm32-unknown-unknown --manifest-path "${engine}Cargo.toml"`, { stdio: 'inherit' });
mkdirSync(outDir, { recursive: true });
copyFileSync(`${engine}target/wasm32-unknown-unknown/release/cortex_engine.wasm`, `${outDir}cortex_engine.wasm`);
console.log('engine -> ui/src/engine/cortex_engine.wasm');
