//! One closed solid (forma-core's `PolyMesh`): made, moved, combined and measured by forma-core
//! and `cadnap_solid`, its faces cut along planes, its triangles handed back.

use forma_core::boolean::{boolean_op, BoolOp};
use forma_core::math::Vec3;
use forma_core::primitives::{make_box, make_extrude_2d};
use forma_core::PolyMesh;
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
#[derive(Clone)]
pub struct Solid(PolyMesh);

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
