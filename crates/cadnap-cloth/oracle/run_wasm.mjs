// Runs the oracle scene through cadnap-wasm's Cloth (see compare.py).
//   node run_wasm.mjs <pkg dir built with wasm-bindgen --target nodejs> <scene dir> <frames> <out file>
// Writes every frame's vertices (f32, frame 0 first) and prints the stepping time as JSON.
import { readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { resolve } from "node:path";

const [pkg, dir, framesArg, out] = process.argv.slice(2);
const { Cloth } = createRequire(import.meta.url)(resolve(pkg, "cadnap_wasm.js"));
const read = (name, Type) => {
  const b = readFileSync(`${dir}/${name}`);
  return new Type(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
};
const frames = Number(framesArg);
let friction = 0.0;
try { friction = read("friction.f32", Float32Array)[0]; } catch {}
// The material ppf runs in run_ppf_scene.py.
const cloth = new Cloth(read("V.f32", Float32Array), read("F.u32", Uint32Array), read("pin.u32", Uint32Array),
  1.0, 5500.0, 0.35, 4.3, 1e-3, 0.0, friction, read("BV.f32", Float32Array), read("BF.u32", Uint32Array));
const all = [cloth.frame(0)];
const start = performance.now();
for (let f = 1; f <= frames; f++) all.push(cloth.frame(f));
const seconds = (performance.now() - start) / 1000;
const flat = new Float32Array(all.reduce((n, a) => n + a.length, 0));
let at = 0;
for (const a of all) { flat.set(a, at); at += a.length; }
writeFileSync(out, Buffer.from(flat.buffer));
console.log(JSON.stringify({ seconds }));
