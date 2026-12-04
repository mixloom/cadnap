//! Runs the oracle scene natively (see oracle/compare.py): a pinned sheet onto a static mesh.
//!   cargo run --release -p cadnap-cloth --example sheet -- <scene dir> <frames> <out file>
//! The scene dir holds raw little-endian arrays: V.f32 F.u32 pin.u32, and optionally BV.f32 +
//! BF.u32 (a static mesh), pin_delta.f32 + pin_time.f32 (the pins move linearly by their delta
//! between the two times), wall.f32 (a point and a normal), sphere.f32 (a center and a radius),
//! material.f32 (density, young, poisson, bend, shrink-x, shrink-y, and optionally bend-warp,
//! bend-weft and pressure; else the cotton of run_ppf_scene.py), UV.f32 (per vertex) and
//! stitch.u32 + stitch_k.f32 (two vertices and a
//! stiffness per stitch). Writes every frame's vertices (f32, frame 0
//! first) to <out file> and prints the stepping time as JSON.

use cadnap_cloth::{Collider, Material, Motion, Pin, Scene, Shell, Solver, Sphere, Stitch, Wall};
use std::time::Instant;

fn read<T>(dir: &str, name: &str, from: fn([u8; 4]) -> T) -> Option<Vec<T>> {
    let bytes = std::fs::read(format!("{dir}/{name}")).ok()?;
    Some(
        bytes
            .chunks_exact(4)
            .map(|b| from(b.try_into().unwrap()))
            .collect(),
    )
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let [_, dir, frames, out] = args.as_slice() else {
        panic!("usage: sheet <scene dir> <frames> <out file>")
    };
    let frames: usize = frames.parse().expect("frames");
    let f32s = |name| read(dir, name, f32::from_le_bytes).unwrap_or_else(|| panic!("{name}"));
    let u32s = |name| read(dir, name, u32::from_le_bytes).unwrap_or_else(|| panic!("{name}"));
    let delta = read(dir, "pin_delta.f32", f32::from_le_bytes);
    let time = read(dir, "pin_time.f32", f32::from_le_bytes);
    let xyz = |v: Vec<f32>| v.chunks_exact(3).map(|p| [p[0], p[1], p[2]]).collect();
    let tri = |v: Vec<u32>| v.chunks_exact(3).map(|t| [t[0], t[1], t[2]]).collect();
    let m = read(dir, "material.f32", f32::from_le_bytes)
        .unwrap_or_else(|| vec![1.0, 5500.0, 0.35, 4.3, 1.0, 1.0]);
    let material = Material {
        density: m[0],
        young: m[1],
        poisson: m[2],
        bend: m[3],
        bend_warp: m.get(6).copied().unwrap_or(0.0),
        bend_weft: m.get(7).copied().unwrap_or(0.0),
        pressure: m.get(8).copied().unwrap_or(0.0),
        shrink_x: m[4],
        shrink_y: m[5],
        contact_gap: 1e-3,
        contact_offset: 0.0,
    };
    let stitches = match read(dir, "stitch.u32", u32::from_le_bytes) {
        None => Vec::new(),
        Some(v) => {
            let k = f32s("stitch_k.f32");
            (0..k.len())
                .map(|i| Stitch {
                    vertices: [v[2 * i], v[2 * i + 1]],
                    stiffness: k[i],
                })
                .collect()
        }
    };
    let scene = Scene {
        shells: vec![Shell {
            vertices: xyz(f32s("V.f32")),
            faces: tri(u32s("F.u32")),
            uv: read(dir, "UV.f32", f32::from_le_bytes)
                .map(|v| v.chunks_exact(2).map(|p| [p[0], p[1]]).collect()),
            material,
        }],
        stitches,
        colliders: read(dir, "BV.f32", f32::from_le_bytes)
            .map(|v| Collider {
                vertices: xyz(v),
                faces: tri(u32s("BF.u32")),
                contact_gap: 1e-3,
                contact_offset: 0.0,
            })
            .into_iter()
            .collect(),
        pins: u32s("pin.u32")
            .into_iter()
            .enumerate()
            .map(|(k, vertex)| Pin {
                vertex,
                motion: delta.as_ref().zip(time.as_ref()).map(|(d, t)| Motion {
                    delta: [d[3 * k], d[3 * k + 1], d[3 * k + 2]],
                    t_start: f64::from(t[0]),
                    t_end: f64::from(t[1]),
                }),
            })
            .collect(),
        walls: read(dir, "wall.f32", f32::from_le_bytes)
            .map(|w| Wall {
                point: [w[0], w[1], w[2]],
                normal: [w[3], w[4], w[5]],
                contact_gap: 1e-3,
            })
            .into_iter()
            .collect(),
        spheres: read(dir, "sphere.f32", f32::from_le_bytes)
            .map(|s| Sphere {
                center: [s[0], s[1], s[2]],
                radius: s[3],
                contact_gap: 1e-3,
            })
            .into_iter()
            .collect(),
        ..Scene::default()
    };
    let mut solver = Solver::new(&scene).expect("scene");
    let start = Instant::now();
    let (mut steps, mut newton, mut pcg) = (0u32, 0u32, 0u32);
    while solver.frames().len() <= frames {
        solver
            .advance()
            .unwrap_or_else(|e| panic!("step {steps} at t = {}: {e}", solver.time()));
        steps += 1;
        newton += solver.last_newton;
        pcg += solver.last_pcg;
    }
    let seconds = start.elapsed().as_secs_f64();
    let bytes: Vec<u8> = solver.frames()[..=frames]
        .iter()
        .flatten()
        .flatten()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    std::fs::write(out, bytes).expect("write frames");
    println!(
        "{{\"seconds\": {seconds}, \"steps\": {steps}, \"newton\": {newton}, \"pcg\": {pcg}}}"
    );
}
