//! Settles a scene the way Mixloom's app does (frame by frame until no vertex moves 0.5 mm in a
//! frame for three frames running, at most 240 frames) and prints, per frame, the time and the
//! solver's work.
//!   cargo run --release -p cadnap-cloth --example settle -- <scene dir> [out file]
//! The scene dir holds the arguments of cadnap-wasm's `Cloth` constructor, one raw little-endian
//! file each: vertices.bin uv.bin materials.bin colliderVertices.bin reach.bin stiffness.bin (f32),
//! faces.bin shells.bin pins.bin colliderFaces.bin stitches.bin (u32). Writes the settled
//! vertices (f32) to [out file] when given.

use cadnap_cloth::{Collider, Material, Pin, Scene, Shell, Solver, Stitch};
use std::time::Instant;

fn read<T>(dir: &str, name: &str, from: fn([u8; 4]) -> T) -> Vec<T> {
    let bytes = std::fs::read(format!("{dir}/{name}")).unwrap_or_else(|e| panic!("{name}: {e}"));
    bytes
        .chunks_exact(4)
        .map(|b| from(b.try_into().unwrap()))
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = args.get(1).expect("usage: settle <scene dir> [out file]");
    let f32s = |name| read(dir, name, f32::from_le_bytes);
    let u32s = |name| read(dir, name, u32::from_le_bytes);
    let (vertices, faces, uv, materials) = (
        f32s("vertices.bin"),
        u32s("faces.bin"),
        f32s("uv.bin"),
        f32s("materials.bin"),
    );
    let (mut v, mut f) = (0, 0);
    let shells = u32s("shells.bin")
        .chunks_exact(2)
        .zip(materials.chunks_exact(11))
        .map(|(c, m)| {
            let (nv, nf) = (c[0] as usize, c[1] as usize);
            let shell = Shell {
                vertices: vertices[3 * v..3 * (v + nv)]
                    .chunks_exact(3)
                    .map(|p| [p[0], p[1], p[2]])
                    .collect(),
                faces: faces[3 * f..3 * (f + nf)]
                    .chunks_exact(3)
                    .map(|t| [t[0], t[1], t[2]])
                    .collect(),
                uv: (!uv.is_empty()).then(|| {
                    uv[2 * v..2 * (v + nv)]
                        .chunks_exact(2)
                        .map(|p| [p[0], p[1]])
                        .collect()
                }),
                material: Material {
                    density: m[0],
                    young: m[1],
                    poisson: m[2],
                    bend: m[3],
                    bend_warp: m[4],
                    bend_weft: m[5],
                    shrink_x: m[6],
                    shrink_y: m[7],
                    pressure: m[8],
                    contact_gap: m[9],
                    contact_offset: m[10],
                },
            };
            (v, f) = (v + nv, f + nf);
            shell
        })
        .collect();
    let reach = f32s("reach.bin");
    let stiffness = f32s("stiffness.bin");
    let scene = Scene {
        shells,
        colliders: vec![Collider {
            vertices: f32s("colliderVertices.bin")
                .chunks_exact(3)
                .map(|p| [p[0], p[1], p[2]])
                .collect(),
            faces: u32s("colliderFaces.bin")
                .chunks_exact(3)
                .map(|t| [t[0], t[1], t[2]])
                .collect(),
            contact_gap: reach[0],
            contact_offset: reach[1],
        }],
        pins: u32s("pins.bin")
            .into_iter()
            .map(|vertex| Pin {
                vertex,
                motion: None,
            })
            .collect(),
        stitches: u32s("stitches.bin")
            .chunks_exact(2)
            .zip(&stiffness)
            .map(|(v, &stiffness)| Stitch {
                vertices: [v[0], v[1]],
                stiffness,
            })
            .collect(),
        ..Scene::default()
    };
    let start = Instant::now();
    let mut solver = Solver::new(&scene).expect("scene");
    println!("frame    ms  steps newton    pcg  cuts contacts  moved_mm");
    let (mut still, mut frame) = (0, 0);
    while still < 3 && frame < 240 {
        frame += 1;
        let (t, before) = (Instant::now(), solver.stats);
        solver
            .run_to_frame(frame)
            .unwrap_or_else(|e| panic!("frame {frame}: {e}"));
        let s = solver.stats;
        let (a, b) = (&solver.frames()[frame - 1], &solver.frames()[frame]);
        let moved = a
            .iter()
            .zip(b)
            .flat_map(|(p, q)| (0..3).map(move |d| (p[d] - q[d]).abs()))
            .fold(0.0f32, f32::max)
            * 1e3;
        still = if moved < 0.5 { still + 1 } else { 0 };
        println!(
            "{frame:5} {:5.0} {:6} {:6} {:6} {:5} {:8} {moved:9.3}",
            t.elapsed().as_secs_f64() * 1e3,
            s.steps - before.steps,
            s.newton - before.newton,
            s.pcg - before.pcg,
            s.cuts - before.cuts,
            s.contacts - before.contacts,
        );
    }
    let s = solver.stats;
    println!(
        "{{\"settled\": {}, \"frames\": {frame}, \"seconds\": {:.3}, \"steps\": {}, \"newton\": {}, \"pcg\": {}, \"cuts\": {}, \"contacts\": {}}}",
        still >= 3,
        start.elapsed().as_secs_f64(),
        s.steps,
        s.newton,
        s.pcg,
        s.cuts,
        s.contacts
    );
    if let Some(out) = args.get(2) {
        let bytes: Vec<u8> = solver.frames()[frame]
            .iter()
            .flatten()
            .flat_map(|c| c.to_le_bytes())
            .collect();
        std::fs::write(out, bytes).expect("out file");
    }
}
