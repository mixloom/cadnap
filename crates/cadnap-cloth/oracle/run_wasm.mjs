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
const optional = (name, Type) => { try { return read(name, Type); } catch { return new Type(0); } };
// The scene's material (else the cotton of run_ppf_scene.py).
const m = optional("material.f32", Float32Array);
const [density, young, poisson, bend, sx, sy, warp = 0, weft = 0, pressure = 0] = m.length ? m : [1.0, 5500.0, 0.35, 4.3, 1.0, 1.0];
const V = read("V.f32", Float32Array), F = read("F.u32", Uint32Array);
const cloth = new Cloth(V, F, optional("UV.f32", Float32Array), new Uint32Array([V.length / 3, F.length / 3]),
  new Float32Array([density, young, poisson, bend, warp, weft, sx, sy, pressure, 1e-3, 0]), read("pin.u32", Uint32Array),
  read("BV.f32", Float32Array), read("BF.u32", Uint32Array), new Float32Array([1e-3, 0]),
  optional("stitch.u32", Uint32Array), optional("stitch_k.f32", Float32Array));
const all = [cloth.frame(0)];
const start = performance.now();
for (let f = 1; f <= frames; f++) all.push(cloth.frame(f));
const seconds = (performance.now() - start) / 1000;
const flat = new Float32Array(all.reduce((n, a) => n + a.length, 0));
let at = 0;
for (const a of all) { flat.set(a, at); at += a.length; }
writeFileSync(out, Buffer.from(flat.buffer));
console.log(JSON.stringify({ seconds }));
