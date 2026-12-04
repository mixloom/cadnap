//! One cloth simulation (`cadnap_cloth::Solver`): a shell with fixed pins falling under gravity
//! onto one static mesh, stepped frame by frame. Enough to run a scene from JavaScript; the app's
//! API comes later.

use cadnap_cloth::{Collider, Material, Pin, Scene, Shell, Solver};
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
    /// A shell (`vertices` x, y, z; `faces` three indices each) with `pins` held in place, its
    /// material in ppf's units (`cadnap_cloth::Material`), and a static `collider` mesh; the
    /// contact gap, offset and friction coefficient apply to both.
    #[wasm_bindgen(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        vertices: &[f32],
        faces: &[u32],
        pins: &[u32],
        density: f32,
        young: f32,
        poisson: f32,
        bend: f32,
        contact_gap: f32,
        contact_offset: f32,
        friction: f32,
        collider_vertices: &[f32],
        collider_faces: &[u32],
    ) -> Result<Cloth, JsError> {
        let material = Material {
            density,
            young,
            poisson,
            bend,
            contact_gap,
            contact_offset,
            friction,
        };
        let scene = Scene {
            shells: vec![Shell {
                vertices: points(vertices),
                faces: triangles(faces),
                material,
            }],
            colliders: vec![Collider {
                vertices: points(collider_vertices),
                faces: triangles(collider_faces),
                contact_gap,
                contact_offset,
                friction,
            }],
            pins: pins
                .iter()
                .map(|&vertex| Pin {
                    vertex,
                    motion: None,
                })
                .collect(),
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
