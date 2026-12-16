//! Triangles to query (sculta-core's `TriBvh`, a `Bvh4` over them): the nearest point on them to a
//! point, and where a ray meets them; and the tree's boxes as a flat buffer for a GPU tracer.

use crate::solid::err;
use sculta_core::bvh4::{f64_to_f32_down, f64_to_f32_up, Bvh4, EMPTY_CHILD};
use sculta_core::math::{Aabb, Vec3};
use sculta_core::tri_bvh::{RayHit, TriBvh};
use sculta_core::PolyMesh;
use wasm_bindgen::prelude::*;

/// `positions` (x, y, z per vertex) and `indices` (three per triangle) as a mesh of triangle faces,
/// face `t` being triangle `t`.
pub(crate) fn triangle_mesh(positions: &[f64], indices: &[u32]) -> Result<PolyMesh, JsError> {
    if !positions.len().is_multiple_of(3) || !indices.len().is_multiple_of(3) {
        return Err(err(format!("needs three numbers a position and three indices a triangle: got {} and {}", positions.len(), indices.len())));
    }
    let mut mesh = PolyMesh::new();
    mesh.verts = positions.chunks_exact(3).map(|p| Vec3::new(p[0], p[1], p[2])).collect();
    for t in indices.chunks_exact(3) {
        if let Some(&i) = t.iter().find(|&&i| i as usize >= mesh.verts.len()) {
            return Err(err(format!("triangle {} names vertex {i} of {}", mesh.faces.len(), mesh.verts.len())));
        }
        mesh.add_face(&[t[0] as usize, t[1] as usize, t[2] as usize][..], 0, None);
    }
    Ok(mesh)
}

/// Where a query met the triangles: the point, the triangle's normal (by its winding), which
/// triangle (its index, three `indices` each), and how far from the query point or along the ray.
#[wasm_bindgen]
pub struct Hit {
    point: Vec3,
    normal: Vec3,
    #[wasm_bindgen(readonly)]
    pub triangle: u32,
    #[wasm_bindgen(readonly)]
    pub distance: f64,
}

#[wasm_bindgen]
impl Hit {
    #[wasm_bindgen(getter)]
    pub fn point(&self) -> Vec<f64> {
        self.point.to_array().to_vec()
    }
    #[wasm_bindgen(getter)]
    pub fn normal(&self) -> Vec<f64> {
        self.normal.to_array().to_vec()
    }
}

impl From<RayHit> for Hit {
    fn from(h: RayHit) -> Self {
        Hit { point: h.point, normal: h.normal, triangle: h.face_idx as u32, distance: h.t }
    }
}

/// Triangles to query. Ones of no area are left out of every answer.
#[wasm_bindgen]
pub struct Surface(TriBvh);

fn vec3(p: &[f64], what: &str) -> Result<Vec3, JsError> {
    match p {
        &[x, y, z] if p.iter().all(|v| v.is_finite()) => Ok(Vec3::new(x, y, z)),
        _ => Err(err(format!("{what} needs three finite numbers: got {p:?}"))),
    }
}

impl Surface {
    pub(crate) fn of(mesh: &PolyMesh) -> Surface {
        Surface(TriBvh::build(mesh))
    }
}

#[wasm_bindgen]
impl Surface {
    /// Over `positions` (x, y, z per vertex) and `indices` (three per triangle).
    #[wasm_bindgen(constructor)]
    pub fn new(positions: &[f64], indices: &[u32]) -> Result<Surface, JsError> {
        Ok(Surface::of(&triangle_mesh(positions, indices)?))
    }

    /// The nearest point on the triangles to `point` (x, y, z); none when there are none.
    pub fn nearest(&self, point: &[f64]) -> Result<Option<Hit>, JsError> {
        Ok(self.0.closest_point(vec3(point, "nearest")?).map(|h| Hit { point: h.point, normal: h.normal, triangle: h.face_idx as u32, distance: h.dist }))
    }

    /// The first triangle the ray from `origin` along `direction` (any length; distances are along
    /// it made unit) meets within `max` of `origin`, front or back; none when it meets none.
    pub fn raycast(&self, origin: &[f64], direction: &[f64], max: f64) -> Result<Option<Hit>, JsError> {
        let hit = self.0.raycast(vec3(origin, "raycast")?, vec3(direction, "raycast")?, None);
        Ok(hit.filter(|h| h.t <= max).map(Hit::from))
    }

    /// Every triangle the ray meets within `max` (as `raycast`), nearest first.
    #[wasm_bindgen(js_name = raycastAll)]
    pub fn raycast_all(&self, origin: &[f64], direction: &[f64], max: f64) -> Result<Vec<Hit>, JsError> {
        Ok(self.0.raycast_all(vec3(origin, "raycast")?, vec3(direction, "raycast")?, max).into_iter().map(Hit::from).collect())
    }

    /// The tree as a stackless list, eight 32-bit words a node: `lo` x, y, z (f32), `endOrFirst`
    /// (u32), `hi` x, y, z (f32), `count` (u32), in depth-first order. Node 0 bounds them all. A
    /// leaf (`count` > 0) holds `count` triangles from `order()[endOrFirst]`; a branch (`count` 0)
    /// points past its subtree, where a ray that misses its box goes on.
    pub fn nodes(&self) -> Vec<f32> {
        let bvh = self.0.bvh();
        let mut out = Vec::new();
        if bvh.is_empty() {
            return out;
        }
        push(&mut out, &bvh.root_aabb);
        lanes(bvh, 0, &mut out);
        out[3] = f32::from_bits((out.len() / 8) as u32);
        out
    }

    /// Which triangle sits at each place a leaf of `nodes()` names.
    pub fn order(&self) -> Vec<u32> {
        let tris = self.0.tris();
        self.0.bvh().indices.iter().map(|&i| tris[i as usize].face_idx as u32).collect()
    }
}

/// A node with box `b`, its link and count left 0.
fn push(out: &mut Vec<f32>, b: &Aabb) {
    out.extend([f64_to_f32_down(b.min.x), f64_to_f32_down(b.min.y), f64_to_f32_down(b.min.z), 0.0]);
    out.extend([f64_to_f32_up(b.max.x), f64_to_f32_up(b.max.y), f64_to_f32_up(b.max.z), 0.0]);
}

/// Bvh4 node `n`'s lanes, each a node; a lane holding a node is followed by that node's lanes.
fn lanes(bvh: &Bvh4, n: u32, out: &mut Vec<f32>) {
    let node = &bvh.nodes[n as usize];
    for lane in 0..4 {
        let child = node.child[lane];
        if child == EMPTY_CHILD {
            continue;
        }
        let at = out.len();
        // Lane boxes are already rounded outward to f32.
        out.extend([node.min_x[lane], node.min_y[lane], node.min_z[lane], 0.0, node.max_x[lane], node.max_y[lane], node.max_z[lane], 0.0]);
        if node.count[lane] > 0 {
            out[at + 3] = f32::from_bits(child);
            out[at + 7] = f32::from_bits(node.count[lane]);
        } else {
            lanes(bvh, child, out);
            out[at + 3] = f32::from_bits((out.len() / 8) as u32);
        }
    }
}
