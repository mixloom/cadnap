//! cadnap's one WebAssembly module: each generic crate's queries exported through wasm-bindgen.
//!   cargo build --profile wasm-release --target wasm32-unknown-unknown -p cadnap-wasm
//!   wasm-bindgen --target web --out-dir pkg target/wasm32-unknown-unknown/wasm-release/cadnap_wasm.wasm

use cadnap_query::{Body, Pose};
use wasm_bindgen::prelude::*;

mod cloth;
mod solid;
pub use cloth::Cloth;
pub use solid::{Corners, Solid};

/// A set of closed bodies (`cadnap_query::Body`), each query naming them by their index.
#[wasm_bindgen]
#[derive(Default)]
pub struct Bodies(Vec<Body>);

fn pose(rows: &Option<Vec<f64>>) -> Option<Pose> {
    rows.as_deref().and_then(|r| r.try_into().ok())
}

#[wasm_bindgen]
impl Bodies {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a body: `triangles`, nine numbers each, a closed solid starting at each triangle index in `solids`; answers its index.
    pub fn add(&mut self, triangles: &[f32], solids: &[u32]) -> u32 {
        self.0.push(Body::new(triangles, solids));
        self.0.len() as u32 - 1
    }

    /// The volume bodies `i` and `j` share, each moved by its pose (the rows of a rigid 3x4, 12
    /// numbers) where given, then its box: `[volume, x0, x1, y0, y1, z0, z1]`.
    pub fn overlap(&self, i: u32, pose_i: Option<Vec<f64>>, j: u32, pose_j: Option<Vec<f64>>) -> Vec<f64> {
        let (volume, b) = cadnap_query::overlap(&self.0[i as usize], pose(&pose_i).as_ref(), &self.0[j as usize], pose(&pose_j).as_ref());
        vec![volume, b.min.x, b.max.x, b.min.y, b.max.y, b.min.z, b.max.z]
    }

    /// Half the surface bodies `i` and `j` lose when unioned (`cadnap_query::contact_area`).
    #[wasm_bindgen(js_name = contactArea)]
    pub fn contact_area(&self, i: u32, j: u32) -> f64 {
        cadnap_query::contact_area(&self.0[i as usize], &self.0[j as usize])
    }

    /// Whether bodies `i` and `j` come within `distance`, one inside the other included.
    pub fn within(&self, i: u32, j: u32, distance: f64) -> bool {
        cadnap_query::within(&self.0[i as usize], &self.0[j as usize], distance)
    }

    /// Body `i`'s volume and centroid: `[volume, x, y, z]`.
    pub fn mass(&self, i: u32) -> Vec<f64> {
        let (volume, c) = cadnap_query::mass(&self.0[i as usize]);
        vec![volume, c.x, c.y, c.z]
    }
}
