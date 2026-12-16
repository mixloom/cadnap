//! One closed solid (sculta-core's `PolyMesh`): made, moved, combined, bevelled and measured by
//! sculta-core and `cadnap_solid`, checked closed, its faces cut along planes, its triangles handed
//! back (bare, or one vertex per face corner with normals).

use sculta_core::boolean::{boolean_op, BoolOp};
use sculta_core::math::Vec3;
use sculta_core::curves::make_extrude_2d_with_holes;
use sculta_core::deform::solidify_mesh_open;
use sculta_core::ops::{bevel_edges, shell_solid_open};
use sculta_core::primitives::{make_box, make_cone, make_extrude_2d, make_loft_ext, make_revolve, make_sweep_sections, make_tube_rounded};
use sculta_core::{EdgeSelector, MeshInvariants, PolyMesh};
use crate::surface::{triangle_mesh, Surface};
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
#[derive(Clone)]
pub struct Solid(PolyMesh);

/// A solid's triangles, one vertex per face corner (`Solid::corners`): x, y, z positions and
/// normals per vertex, u, v per vertex when every face carries UVs (a loft's or sweep's fabric
/// UVs; none after an op that drops them), three vertex indices per triangle.
#[wasm_bindgen]
pub struct Corners {
    positions: Vec<f32>,
    normals: Vec<f32>,
    uvs: Vec<f32>,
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
    pub fn uvs(&self) -> Vec<f32> {
        self.uvs.clone()
    }
    #[wasm_bindgen(getter)]
    pub fn indices(&self) -> Vec<u32> {
        self.indices.clone()
    }
}

pub(crate) fn err(message: impl AsRef<str>) -> JsError {
    JsError::new(message.as_ref())
}

/// x, y pairs.
fn pairs(flat: &[f64]) -> Vec<(f64, f64)> {
    flat.chunks_exact(2).map(|p| (p[0], p[1])).collect()
}

/// x, y, z triples.
fn points(flat: &[f64]) -> Vec<Vec3> {
    flat.chunks_exact(3).map(|p| Vec3::new(p[0], p[1], p[2])).collect()
}

/// `flat` x, y pairs cut into outlines, one starting at each point index in `starts`.
fn outlines(flat: &[f64], starts: &[u32]) -> Result<Vec<Vec<(f64, f64)>>, JsError> {
    let all = pairs(flat);
    let ends = starts.iter().skip(1).map(|&s| s as usize).chain([all.len()]);
    starts
        .iter()
        .zip(ends)
        .map(|(&a, b)| all.get(a as usize..b).map(<[_]>::to_vec).ok_or_else(|| err(format!("outline starts {starts:?} do not fit {} points", all.len()))))
        .collect()
}

/// Outward axes by name: `+x`, `-x`, `+y`, `-y`, `+z`, `-z`.
fn sides(what: &str, open: &[String]) -> Result<Vec<Vec3>, JsError> {
    open.iter()
        .map(|name| match name.as_str() {
            "+x" => Ok(Vec3::X),
            "-x" => Ok(-Vec3::X),
            "+y" => Ok(Vec3::Y),
            "-y" => Ok(-Vec3::Y),
            "+z" => Ok(Vec3::Z),
            "-z" => Ok(-Vec3::Z),
            _ => Err(err(format!("{what} opens sides +x, -x, +y, -y, +z or -z, not '{name}'"))),
        })
        .collect()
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
        make_extrude_2d(&pairs(outline), z0, z1, 0).map(Solid).map_err(err)
    }

    /// An upright prism on a plan outline (x, y pairs) less its `holes` (x, y pairs, a hole starting
    /// at each point index in `hole_starts`), from `z0` to `z1`.
    pub fn extrude2d(outline: &[f64], holes: &[f64], hole_starts: &[u32], z0: f64, z1: f64) -> Result<Solid, JsError> {
        let holes = outlines(holes, hole_starts)?;
        if holes.is_empty() {
            return Solid::prism(outline, z0, z1);
        }
        make_extrude_2d_with_holes(&pairs(outline), &holes, z0, z1, 0).map(Solid).map_err(err)
    }

    /// A solid through level sections, each an outline (x, y pairs, one starting at each point index
    /// in `starts`) at its `zs`, ruled straight between them, or on a spline through them when
    /// `smooth`. Sections of one point count join point to point (each ring turned to best fit the
    /// one below when `align`); others are resampled to `segments` points (8 to 128). Its faces carry
    /// fabric UVs.
    pub fn loft(zs: &[f64], outline_points: &[f64], starts: &[u32], segments: u32, smooth: bool, align: bool) -> Result<Solid, JsError> {
        let rings = outlines(outline_points, starts)?;
        if rings.len() != zs.len() {
            return Err(err(format!("loft needs one z per section: got {} z and {} sections", zs.len(), rings.len())));
        }
        let sections: Vec<(f64, Vec<(f64, f64)>)> = zs.iter().copied().zip(rings).collect();
        make_loft_ext(&sections, segments as usize, 0.0, align, smooth, 0).map(Solid).map_err(err)
    }

    /// Closed sections (x, y pairs, one starting at each point index in `starts`: one for the whole
    /// path, or one per path point, all of one point count) swept along `path` (x, y, z per point)
    /// on rotation-minimising frames, mitred at its corners; `width` (x, y, z) is the sections' x
    /// axis at the start. A `closed` path (or one ending where it starts) joins its last point to its
    /// first. Its faces carry fabric UVs.
    pub fn sweep(sections: &[f64], starts: &[u32], path: &[f64], closed: bool, width: Option<Vec<f64>>) -> Result<Solid, JsError> {
        let width = match width.as_deref() {
            None => None,
            Some(&[x, y, z]) => Some(Vec3::new(x, y, z)),
            Some(w) => return Err(err(format!("sweep needs a width of 3 numbers: got {}", w.len()))),
        };
        make_sweep_sections(&outlines(sections, starts)?, &points(path), closed, width, 0).map(Solid).map_err(err)
    }

    /// A (radius, z) `profile` turned round the z axis in `segments` (3 to 128); an open profile
    /// closes to the axis, one repeating its first point is a ring.
    pub fn revolve(profile: &[f64], segments: u32) -> Result<Solid, JsError> {
        make_revolve(&pairs(profile), segments as usize, 0).map(Solid).map_err(err)
    }

    /// A round tube `radius` along `path` (x, y, z per point; up to 256 once its corners are bent),
    /// its round `segments` sides (6 to 64); `closed` (or a path ending where it starts) makes a loop.
    /// Each corner bends on an arc of centreline radius `fillet` (one, or one per point; 0 or none
    /// keeps it a mitred corner).
    pub fn tube(path: &[f64], radius: f64, segments: u32, closed: bool, fillet: &[f64]) -> Result<Solid, JsError> {
        let fillet = if fillet.is_empty() { &[0.0][..] } else { fillet };
        make_tube_rounded(&points(path), radius, fillet, segments as usize, closed, 0).map(Solid).map_err(err)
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

    /// Hollowed to walls `thickness` thick, open on each side `open` names (`+x`, `-x`, `+y`, `-y`,
    /// `+z`, `-z`).
    pub fn shell(&self, thickness: f64, open: Vec<String>) -> Result<Solid, JsError> {
        shell_solid_open(&self.0, thickness, &sides("shell", &open)?, 0).map(Solid).map_err(err)
    }

    /// A sheet of triangles (`positions` x, y, z per vertex; `indices` three per triangle) made a
    /// solid `thickness` thick along its vertex normals (`sculta_core::deform::solidify_mesh_open`):
    /// `offset` -1 grows it behind the sheet, 0 about it, 1 in front; a closed mesh is first opened
    /// on each side `open` names (as `shell`).
    pub fn solidify(positions: &[f64], indices: &[u32], thickness: f64, offset: f64, open: Vec<String>) -> Result<Solid, JsError> {
        solidify_mesh_open(&triangle_mesh(positions, indices)?, thickness, offset, &sides("solidify", &open)?, 0).map(Solid).map_err(err)
    }

    /// The least distance between its surface and `other`'s: 0 when they touch, overlap or one holds the other.
    pub fn clearance(&self, other: &Solid) -> f64 {
        sculta_core::spatial::clearance(&self.0, &other.0).min_distance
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
    /// loops): what a renderer and a GLB take. Faces meeting at under `smooth` degrees shade as one
    /// where given; else as the solid was made (35 by default).
    pub fn corners(&self, smooth: Option<f64>) -> Corners {
        let normals = match smooth {
            Some(deg) => {
                let mut mesh = self.0.clone();
                mesh.smooth_angle_deg = Some(deg);
                mesh.compute_corner_normals()
            }
            None => self.0.compute_corner_normals(),
        };
        let with_uvs = self.0.faces.iter().all(|f| f.uvs.len() == f.verts.len());
        let mut out = Corners { positions: Vec::new(), normals: Vec::new(), uvs: Vec::new(), indices: Vec::new() };
        for (fi, face) in self.0.faces.iter().enumerate() {
            let start = (out.positions.len() / 3) as u32;
            for (ci, &vi) in face.verts.iter().enumerate() {
                let (p, n) = (self.0.verts[vi], normals[fi][ci]);
                out.positions.extend([p.x as f32, p.y as f32, p.z as f32]);
                out.normals.extend([n.x as f32, n.y as f32, n.z as f32]);
                if with_uvs {
                    out.uvs.extend(face.uvs[ci]);
                }
            }
            for tri in self.0.triangulate_face_corners(fi) {
                out.indices.extend(tri.iter().map(|&c| start + c as u32));
            }
        }
        out
    }

    /// Its triangles (`triangles()`, triangle `t` there being triangle `t` of each hit) to query.
    pub fn surface(&self) -> Surface {
        let flat = self.triangles();
        let indices: Vec<u32> = (0..(flat.len() / 3) as u32).collect();
        Surface::of(&triangle_mesh(&flat, &indices).expect("whole triangles"))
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
