//! One cloth simulation (`cadnap_cloth::Solver`): shells, each its own material, with fixed pins and
//! stitches falling under gravity onto one static mesh, stepped frame by frame.

use cadnap_cloth::{Collider, Material, Pin, Scene, Shell, Solver, Stitch};
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub struct Cloth(Solver);

fn points(xyz: &[f32]) -> Vec<[f32; 3]> {
    xyz.chunks_exact(3).map(|p| [p[0], p[1], p[2]]).collect()
}

fn triangles(ids: &[u32]) -> Vec<[u32; 3]> {
    ids.chunks_exact(3).map(|t| [t[0], t[1], t[2]]).collect()
}

#[wasm_bindgen]
impl Cloth {
    /// Shells (`vertices` x, y, z; `faces` three indices each, into its own shell's vertices; `uv`
    /// two numbers per vertex, or empty), one after another, each taking the vertex and face count
    /// `shells` gives it in turn and its eleven `materials` numbers: density, young, poisson, bend,
    /// bend-warp, bend-weft, shrink-x, shrink-y, pressure, contact gap and contact offset, in ppf's
    /// units (`cadnap_cloth::Material`).
    /// `pins` (vertices across all shells) are held in place; it falls onto a static `collider` mesh
    /// whose contact gap and offset are `collider_reach`. Each stitch is two `stitch_vertices`
    /// (across all shells) and one `stitch_stiffness` (`cadnap_cloth::Stitch`).
    #[wasm_bindgen(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        vertices: &[f32],
        faces: &[u32],
        uv: &[f32],
        shells: &[u32],
        materials: &[f32],
        pins: &[u32],
        collider_vertices: &[f32],
        collider_faces: &[u32],
        collider_reach: &[f32],
        stitch_vertices: &[u32],
        stitch_stiffness: &[f32],
    ) -> Result<Cloth, JsError> {
        let counts: Vec<[usize; 2]> = shells
            .chunks_exact(2)
            .map(|c| [c[0] as usize, c[1] as usize])
            .collect();
        let (vertex_count, face_count) =
            counts.iter().fold((0, 0), |(v, f), c| (v + c[0], f + c[1]));
        if shells.len() % 2 != 0
            || materials.len() != 11 * counts.len()
            || vertices.len() != 3 * vertex_count
            || faces.len() != 3 * face_count
            || !(uv.is_empty() || uv.len() == 2 * vertex_count)
        {
            return Err(JsError::new(
                "each shell takes a vertex and a face count and eleven material numbers, which its vertices, faces and uv must fill",
            ));
        }
        let [contact_gap, contact_offset] = collider_reach
            .try_into()
            .map_err(|_| JsError::new("collider_reach takes a gap and an offset"))?;
        if stitch_vertices.len() != 2 * stitch_stiffness.len() {
            return Err(JsError::new(
                "each stitch takes two vertices and a stiffness",
            ));
        }
        let (mut v, mut f) = (0, 0);
        let shells = counts
            .iter()
            .zip(materials.chunks_exact(11))
            .map(|(&[nv, nf], m)| {
                let shell = Shell {
                    vertices: points(&vertices[3 * v..3 * (v + nv)]),
                    faces: triangles(&faces[3 * f..3 * (f + nf)]),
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
        let scene = Scene {
            shells,
            colliders: vec![Collider {
                vertices: points(collider_vertices),
                faces: triangles(collider_faces),
                contact_gap,
                contact_offset,
            }],
            pins: pins
                .iter()
                .map(|&vertex| Pin {
                    vertex,
                    motion: None,
                })
                .collect(),
            stitches: stitch_vertices
                .chunks_exact(2)
                .zip(stitch_stiffness)
                .map(|(v, &stiffness)| Stitch {
                    vertices: [v[0], v[1]],
                    stiffness,
                })
                .collect(),
            ..Scene::default()
        };
        Solver::new(&scene)
            .map(Cloth)
            .map_err(|e| JsError::new(&e.to_string()))
    }

    /// What a step carries to the next, as bytes (`cadnap_cloth::Solver::state`): `restore` on a
    /// `Cloth` made from the same arguments goes on with the same frames, bytes for bytes.
    pub fn state(&self) -> Vec<u8> {
        self.0.state()
    }

    /// Goes on from `state` (`state` of a `Cloth` made from the same arguments).
    pub fn restore(&mut self, state: &[u8]) -> Result<(), JsError> {
        self.0
            .restore(state)
            .map_err(|e| JsError::new(&e.to_string()))
    }

    /// Every shell's vertices at `frame` (60 per second), stepping until it is reached.
    pub fn frame(&mut self, frame: u32) -> Result<Vec<f32>, JsError> {
        self.0
            .run_to_frame(frame as usize)
            .map_err(|e| JsError::new(&e.to_string()))?;
        Ok(self.0.frames()[frame as usize]
            .iter()
            .flatten()
            .copied()
            .collect())
    }
}
