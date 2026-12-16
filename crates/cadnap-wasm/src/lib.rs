//! cadnap's one WebAssembly module: each generic crate's queries exported through wasm-bindgen.
//!   cargo build --profile wasm-release --target wasm32-unknown-unknown -p cadnap-wasm
//!   wasm-bindgen --target web --out-dir pkg target/wasm32-unknown-unknown/wasm-release/cadnap_wasm.wasm

use cadnap_query::{Body, Pose};
use sculta_core::math::Vec3;
use solid::err;
use wasm_bindgen::prelude::*;

mod cloth;
mod solid;
mod surface;
pub use cloth::Cloth;
pub use solid::{Corners, Solid};
pub use surface::{Hit, Surface};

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

    /// The least distance between bodies `i` and `j`: 0 when they touch, overlap or one holds the other.
    pub fn distance(&self, i: u32, j: u32) -> f64 {
        cadnap_query::distance(&self.0[i as usize], &self.0[j as usize])
    }

    /// Body `i`'s volume and centroid: `[volume, x, y, z]`.
    pub fn mass(&self, i: u32) -> Vec<f64> {
        let (volume, c) = cadnap_query::mass(&self.0[i as usize]);
        vec![volume, c.x, c.y, c.z]
    }
}

/// One shading normal per corner of the triangles (`positions` x, y, z per vertex; `indices` three
/// per triangle): x, y, z per index. Corners sharing a vertex index shade as one where their
/// faces meet at under `smooth` degrees (`sculta_core::PolyMesh::compute_corner_normals`).
#[wasm_bindgen(js_name = cornerNormals)]
pub fn corner_normals(positions: &[f64], indices: &[u32], smooth: f64) -> Result<Vec<f32>, JsError> {
    let mut mesh = surface::triangle_mesh(positions, indices)?;
    mesh.smooth_angle_deg = Some(smooth);
    Ok(mesh.compute_corner_normals().into_iter().flatten().flat_map(|n| [n.x as f32, n.y as f32, n.z as f32]).collect())
}

/// A polyline of `points` (`dimensions` 2: x, y pairs; 3: x, y, z) with each corner rounded to an
/// arc of `radii` (one for every corner, or one per point; 0 keeps it sharp), in the same
/// dimensions; a `closed` one rounds every point, an open one keeps its ends
/// (`sculta_core::curves::fillet_polyline`).
#[wasm_bindgen(js_name = filletPolyline)]
pub fn fillet_polyline(points: &[f64], dimensions: u32, radii: &[f64], closed: bool) -> Result<Vec<f64>, JsError> {
    let d = dimensions as usize;
    if !(d == 2 || d == 3) || !points.len().is_multiple_of(d) {
        return Err(err(format!("fillet needs points of 2 or 3 numbers each: got {} numbers in {dimensions}", points.len())));
    }
    let path: Vec<Vec3> = points.chunks_exact(d).map(|p| Vec3::new(p[0], p[1], if d == 3 { p[2] } else { 0.0 })).collect();
    let round = sculta_core::curves::fillet_polyline(&path, radii, closed).map_err(err)?;
    Ok(round.iter().flat_map(|p| p.to_array().into_iter().take(d)).collect())
}

/// The convex hull of x, y `points`, counter-clockwise from its lowest-x point, collinear points
/// left out (`sculta_core::math::convex_hull_2d`).
#[wasm_bindgen(js_name = convexHull2d)]
pub fn convex_hull_2d(points: &[f64]) -> Vec<f64> {
    let pts: Vec<(f64, f64)> = points.chunks_exact(2).map(|p| (p[0], p[1])).collect();
    sculta_core::math::convex_hull_2d(&pts).into_iter().flat_map(|(x, y)| [x, y]).collect()
}
