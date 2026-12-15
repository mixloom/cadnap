//! One closed solid (sculta-core's `PolyMesh`): made, moved, combined, bevelled and measured by
//! sculta-core and `cadnap_solid`, checked closed, its faces cut along planes, its triangles handed
//! back (bare, or one vertex per face corner with normals).

use sculta_core::boolean::{boolean_op, BoolOp};
use sculta_core::math::Vec3;
use sculta_core::ops::{bevel_edges, bevel_edges_masked};
use sculta_core::primitives::{make_box, make_cone, make_extrude_2d};
use sculta_core::{EdgeSelector, MeshInvariants, PolyMesh};
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
#[derive(Clone)]
pub struct Solid(PolyMesh);

// Ignore coplanar seams introduced by triangulation and boolean cuts.
const CREASES: EdgeSelector = EdgeSelector::Sharp { min_deg: 0.001 };

/// A solid's triangles, one vertex per face corner (`Solid::corners`): x, y, z positions and
/// normals per vertex, three vertex indices per triangle.
#[wasm_bindgen]
pub struct Corners {
    positions: Vec<f32>,
    normals: Vec<f32>,
    indices: Vec<u32>,
}

#[wasm_bindgen]
impl Corners {
    #[wasm_bindgen(getter)]
    pub fn positions(&self) -> Vec<f32> {
        self.positions.clone()
    }
    #[wasm_bindgen(getter)]
    pub fn normals(&self) -> Vec<f32> {
        self.normals.clone()
    }
    #[wasm_bindgen(getter)]
    pub fn indices(&self) -> Vec<u32> {
        self.indices.clone()
    }
}

fn err(message: impl AsRef<str>) -> JsError {
    JsError::new(message.as_ref())
}

impl Solid {
    fn boolean(&self, other: &Solid, op: BoolOp) -> Result<Solid, JsError> {
        boolean_op(&self.0, &other.0, op, None, 0).map(Solid).map_err(err)
    }
}

#[wasm_bindgen]
impl Solid {
    /// An upright prism on a plan outline (x, y pairs), from `z0` to `z1`.
    pub fn prism(outline: &[f64], z0: f64, z1: f64) -> Result<Solid, JsError> {
        let points: Vec<(f64, f64)> = outline.chunks_exact(2).map(|p| (p[0], p[1])).collect();
        make_extrude_2d(&points, z0, z1, 0).map(Solid).map_err(err)
    }

    /// An axis-aligned box between two corners: `[x0, y0, z0, x1, y1, z1]`.
    pub fn cuboid(corners: &[f64]) -> Result<Solid, JsError> {
        let [x0, y0, z0, x1, y1, z1] = <[f64; 6]>::try_from(corners).map_err(|_| err("cuboid needs 6 numbers"))?;
        let mut mesh = make_box(x1 - x0, y1 - y0, z1 - z0, 0);
        if mesh.faces.is_empty() {
            return Err(err(format!("cuboid needs a size above 0 each way: got {corners:?}")));
        }
        mesh.translate(Vec3::new((x0 + x1) / 2.0, (y0 + y1) / 2.0, (z0 + z1) / 2.0));
        Ok(Solid(mesh))
    }

    /// A solid from triangles (x, y, z per vertex; three vertex indices each), welded and wound outward.
    #[wasm_bindgen(js_name = fromTriangles)]
    pub fn from_triangles(positions: &[f64], triangles: &[u32]) -> Result<Solid, JsError> {
        cadnap_solid::from_triangles(positions, triangles).map(Solid).map_err(err)
    }

    /// Moved by a 4x4 column-major matrix (a turn and a move).
    pub fn moved(&self, m: &[f64]) -> Result<Solid, JsError> {
        let m: &[f64; 16] = m.try_into().map_err(|_| err("moved needs a 4x4 matrix"))?;
        Ok(Solid(cadnap_solid::moved(&self.0, m)))
    }

    pub fn union(&self, other: &Solid) -> Result<Solid, JsError> {
        self.boolean(other, BoolOp::Union)
    }

    /// Less `tool` (one at a time: a JS array of solids would be moved into Rust and spent).
    pub fn cut(&self, tool: &Solid) -> Result<Solid, JsError> {
        self.boolean(tool, BoolOp::Difference)
    }

    /// What it shares with `other`; empty when they share nothing.
    pub fn intersect(&self, other: &Solid) -> Result<Solid, JsError> {
        self.boolean(other, BoolOp::Intersect)
    }

    pub fn volume(&self) -> f64 {
        self.0.signed_volume()
    }

    /// `[xMin, yMin, zMin, xMax, yMax, zMax]`; all NaN when it is empty.
    pub fn bounds(&self) -> Vec<f64> {
        if self.0.faces.is_empty() {
            return vec![f64::NAN; 6];
        }
        let b = self.0.aabb();
        vec![b.min.x, b.min.y, b.min.z, b.max.x, b.max.y, b.max.z]
    }

    /// Its faces cut along planes, four numbers each (`nx, ny, nz, d`: `n · x = d`), so each piece
    /// lies on one side of every plane (`cadnap_solid::split`).
    pub fn split(&self, planes: &[f64]) -> Solid {
        Solid(planes.chunks_exact(4).fold(self.0.clone(), |mesh, p| cadnap_solid::split(&mesh, Vec3::new(p[0], p[1], p[2]), p[3])))
    }

    /// Where the plane `z` crosses it: four numbers a segment (`x0, y0, x1, y1`; `cadnap_solid::section`).
    pub fn section(&self, z: f64) -> Vec<f64> {
        cadnap_solid::section(&self.0, z).concat()
    }

    /// Its connected pieces, each a solid.
    pub fn components(&self) -> Vec<Solid> {
        cadnap_solid::components(&self.0).into_iter().map(Solid).collect()
    }

    /// A cone (a cylinder when `r0 = r1`) round the z axis from z = 0 (radius `r0`) to z = `h`
    /// (radius `r1`), its round made of `segments` sides.
    pub fn cone(r0: f64, r1: f64, h: f64, segments: u32) -> Result<Solid, JsError> {
        let mut mesh = make_cone(r0, r1, h, segments as usize, 0);
        if mesh.faces.is_empty() {
            return Err(err(format!("cone needs a height above 0 and a radius: got r0 {r0}, r1 {r1}, h {h}")));
        }
        mesh.translate(Vec3::new(0.0, 0.0, h / 2.0));
        Ok(Solid(mesh))
    }

    /// Its edges that `edges` picks (`all`, `vertical`, `horizontal`, `top_rim`, `bottom_rim`,
    /// `outer_rim`, `sharp:<degrees>`) bevelled `width`, in `segments` steps.
    pub fn bevel(&self, edges: &str, width: f64, segments: u32) -> Result<Solid, JsError> {
        let selector = EdgeSelector::parse_simple(edges).map_err(err)?;
        bevel_edges(&self.0, &selector, width, segments as usize, 0).map(Solid).map_err(err)
    }

    /// Why it is no closed solid (open, inside out, non-manifold, or of no volume); none when it is one.
    #[wasm_bindgen(js_name = whyNotSolid)]
    pub fn why_not_solid(&self) -> Option<String> {
        if self.0.faces.is_empty() {
            return Some("it is empty".into());
        }
        let inv = MeshInvariants::compute(&self.0);
        (!inv.is_valid_solid()).then(|| inv.summary_line("it").trim_start_matches("- ").to_string())
    }

    /// Its triangles with one vertex per face corner, each with its shading normal (as Blender's
    /// loops): what a renderer and a GLB take.
    pub fn corners(&self) -> Corners {
        let normals = self.0.compute_corner_normals();
        let mut out = Corners { positions: Vec::new(), normals: Vec::new(), indices: Vec::new() };
        for (fi, face) in self.0.faces.iter().enumerate() {
            let start = (out.positions.len() / 3) as u32;
            for (ci, &vi) in face.verts.iter().enumerate() {
                let (p, n) = (self.0.verts[vi], normals[fi][ci]);
                out.positions.extend([p.x as f32, p.y as f32, p.z as f32]);
                out.normals.extend([n.x as f32, n.y as f32, n.z as f32]);
            }
            for tri in self.0.triangulate_face_corners(fi) {
                out.indices.extend(tri.iter().map(|&c| start + c as u32));
            }
        }
        out
    }

    /// Non-flat edges in mask order, two xyz endpoints per edge.
    #[wasm_bindgen(js_name = bevelEdges)]
    pub fn bevel_edges(&self) -> Vec<f64> {
        let edges = CREASES.select(&self.0);
        let mut out = Vec::with_capacity(edges.len() * 6);
        for (a, b) in edges {
            out.extend(self.0.verts[a].to_array());
            out.extend(self.0.verts[b].to_array());
        }
        out
    }

    /// One byte per edge from bevelEdges on this solid.
    #[wasm_bindgen(js_name = bevelSelected)]
    pub fn bevel_selected(&self, mask: &[u8], width: f64, segments: u32) -> Result<Solid, JsError> {
        bevel_edges_masked(&self.0, &CREASES, mask, width, segments as usize, 0)
            .map(Solid)
            .map_err(err)
    }

    /// Its triangles, wound outward: nine numbers each (three corners, x, y, z).
    pub fn triangles(&self) -> Vec<f64> {
        let mut out = Vec::new();
        for fi in 0..self.0.faces.len() {
            for tri in self.0.triangulate_face(fi) {
                for i in tri {
                    out.extend(self.0.verts[i].to_array());
                }
            }
        }
        out
    }
}
