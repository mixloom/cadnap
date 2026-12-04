//! One cloth simulation (`cadnap_cloth::Solver`): a shell with fixed pins and stitches falling
//! under gravity onto one static mesh, stepped frame by frame. Enough to run a scene from
//! JavaScript; the app's API comes later.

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
    /// A shell (`vertices` x, y, z; `faces` three indices each; `uv` two numbers per vertex, or
    /// empty) with `pins` held in place, falling onto a static `collider` mesh. `material` is
    /// density, young, poisson, bend, shrink-x, shrink-y, contact gap and contact offset, in ppf's
    /// units (`cadnap_cloth::Material`); the gap and offset apply to the collider too. Each stitch
    /// is two `stitch_vertices` and one `stitch_stiffness` (`cadnap_cloth::Stitch`).
    #[wasm_bindgen(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        vertices: &[f32],
        faces: &[u32],
        uv: &[f32],
        pins: &[u32],
        material: &[f32],
        collider_vertices: &[f32],
        collider_faces: &[u32],
        stitch_vertices: &[u32],
        stitch_stiffness: &[f32],
    ) -> Result<Cloth, JsError> {
        let [density, young, poisson, bend, shrink_x, shrink_y, contact_gap, contact_offset] =
            material
                .try_into()
                .map_err(|_| JsError::new("material takes 8 numbers"))?;
        let material = Material {
            density,
            young,
            poisson,
            bend,
            shrink_x,
            shrink_y,
            contact_gap,
            contact_offset,
        };
        if stitch_vertices.len() != 2 * stitch_stiffness.len() {
            return Err(JsError::new(
                "each stitch takes two vertices and a stiffness",
            ));
        }
        let stitches = stitch_vertices
            .chunks_exact(2)
            .zip(stitch_stiffness)
            .map(|(v, &stiffness)| Stitch {
                vertices: [v[0], v[1]],
                stiffness,
            })
            .collect();
        let uv = (!uv.is_empty()).then(|| uv.chunks_exact(2).map(|p| [p[0], p[1]]).collect());
        let scene = Scene {
            shells: vec![Shell {
                vertices: points(vertices),
                faces: triangles(faces),
                uv,
                material,
            }],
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
            stitches,
            ..Scene::default()
        };
        Solver::new(&scene)
            .map(Cloth)
            .map_err(|e| JsError::new(&e.to_string()))
    }

    /// The shell's vertices at `frame` (60 per second), stepping until it is reached.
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
