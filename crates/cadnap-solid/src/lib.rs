//! cadnap-solid: the generic solid ops sculta-core lacks, on its closed `PolyMesh`: read one from
//! triangles, move it by a 4x4 matrix, cut its faces along planes so each piece of a face lies on
//! one side of every plane (to give the pieces different finishes), its section at a height as
//! segments, and its connected pieces. `cadnap-wasm` exports them with sculta-core's own (prism,
//! box, booleans, volume, bounds) as one `Solid`.

use sculta_core::math::Vec3;
use sculta_core::PolyMesh;

/// Where the plane `z` crosses `mesh`'s faces: one segment `[x0, y0, x1, y1]` per face it crosses,
/// a corner on the plane counted above it (so a face lying in the plane gives none).
pub fn section(mesh: &PolyMesh, z: f64) -> Vec<[f64; 4]> {
    let mut out = Vec::new();
    for fi in 0..mesh.faces.len() {
        for tri in mesh.triangulate_face(fi) {
            let v = tri.map(|i| mesh.verts[i]);
            let mut ends = Vec::with_capacity(2);
            for k in 0..3 {
                let (p, q) = (v[k], v[(k + 1) % 3]);
                if (p.z >= z) != (q.z >= z) {
                    let x = p.lerp(q, (z - p.z) / (q.z - p.z));
                    ends.push((x.x, x.y));
                }
            }
            if let [a, b] = ends[..] {
                if (a.0 - b.0).hypot(a.1 - b.1) > 1e-9 {
                    out.push([a.0, a.1, b.0, b.1]);
                }
            }
        }
    }
    out
}

/// `mesh`'s connected pieces (faces joined through shared vertices), each its own mesh.
pub fn components(mesh: &PolyMesh) -> Vec<PolyMesh> {
    let mut parent: Vec<usize> = (0..mesh.verts.len()).collect();
    fn root(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    for face in &mesh.faces {
        for w in face.verts.windows(2) {
            let (a, b) = (root(&mut parent, w[0]), root(&mut parent, w[1]));
            parent[a] = b;
        }
    }
    let mut pieces: Vec<(usize, PolyMesh, Vec<Option<usize>>)> = Vec::new();
    for face in &mesh.faces {
        let Some(&first) = face.verts.first() else { continue };
        let r = root(&mut parent, first);
        let k = match pieces.iter().position(|(id, ..)| *id == r) {
            Some(k) => k,
            None => {
                pieces.push((r, PolyMesh::new(), vec![None; mesh.verts.len()]));
                pieces.len() - 1
            }
        };
        let (_, piece, map) = &mut pieces[k];
        let ids: Vec<usize> = face
            .verts
            .iter()
            .map(|&v| *map[v].get_or_insert_with(|| piece.add_vert(mesh.verts[v])))
            .collect();
        piece.add_face(ids, 0, None);
    }
    pieces.into_iter().map(|(_, piece, _)| piece).collect()
}

/// Vertices closer than this are one when a solid is read from triangles or its faces are cut.
pub const WELD: f64 = 1e-6;

/// A solid from triangles (x, y, z per vertex; three vertex indices each), welded and wound outward.
pub fn from_triangles(positions: &[f64], triangles: &[u32]) -> Result<PolyMesh, String> {
    let mut mesh = PolyMesh::new();
    for p in positions.chunks_exact(3) {
        mesh.add_vert(Vec3::new(p[0], p[1], p[2]));
    }
    let count = mesh.verts.len();
    for t in triangles.chunks_exact(3) {
        if t.iter().any(|&i| i as usize >= count) {
            return Err("a triangle names a vertex past the positions".into());
        }
        mesh.add_face(t.iter().map(|&i| i as usize).collect::<Vec<_>>(), 0, None);
    }
    mesh.weld_and_clean(WELD);
    mesh.ensure_outward_winding();
    Ok(mesh)
}

/// `mesh` moved by a 4x4 column-major matrix (a turn and a move); a mirror turns its faces back out.
pub fn moved(mesh: &PolyMesh, m: &[f64; 16]) -> PolyMesh {
    let mut out = mesh.clone();
    for v in &mut out.verts {
        let (x, y, z) = (v.x, v.y, v.z);
        *v = Vec3::new(
            m[0] * x + m[4] * y + m[8] * z + m[12],
            m[1] * x + m[5] * y + m[9] * z + m[13],
            m[2] * x + m[6] * y + m[10] * z + m[14],
        );
    }
    let det = m[0] * (m[5] * m[10] - m[9] * m[6]) - m[4] * (m[1] * m[10] - m[9] * m[2]) + m[8] * (m[1] * m[6] - m[5] * m[2]);
    if det < 0.0 {
        out.flip_winding();
    }
    out
}

/// `mesh` as triangles, each cut where it crosses a plane `n · x = d`, so none is on both sides of it.
pub fn split(mesh: &PolyMesh, n: Vec3, d: f64) -> PolyMesh {
    let tri = mesh.triangulated();
    let mut out = PolyMesh::new();
    // A corner within float noise of the plane is on it, so a face along the plane is not cut.
    let eps = 1e-9;
    for face in &tri.faces {
        let v: Vec<Vec3> = face.verts.iter().map(|&i| tri.verts[i]).collect();
        let s: Vec<f64> = v.iter().map(|&p| p.dot(n) - d).collect();
        let (above, below) = (s.iter().any(|&x| x > eps), s.iter().any(|&x| x < -eps));
        let polys = if above && below {
            // Walk the triangle, adding the plane's crossing on each edge it cuts: two polygons.
            let (mut up, mut down) = (Vec::new(), Vec::new());
            for k in 0..3 {
                let (p, q, sp, sq) = (v[k], v[(k + 1) % 3], s[k], s[(k + 1) % 3]);
                if sp >= -eps {
                    up.push(p);
                }
                if sp <= eps {
                    down.push(p);
                }
                if (sp > eps && sq < -eps) || (sp < -eps && sq > eps) {
                    let x = p.lerp(q, sp / (sp - sq));
                    up.push(x);
                    down.push(x);
                }
            }
            vec![up, down]
        } else {
            vec![v]
        };
        for poly in polys {
            for k in 1..poly.len() - 1 {
                let ids = [out.add_vert(poly[0]), out.add_vert(poly[k]), out.add_vert(poly[k + 1])];
                out.add_face(ids.to_vec(), 0, None);
            }
        }
    }
    out.weld_and_clean(WELD);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use sculta_core::primitives::make_box;

    #[test]
    fn split_keeps_the_solid_and_cuts_every_face_at_the_plane() {
        let n = Vec3::new(0.3, 0.0, 1.0).normalized();
        let mesh = split(&make_box(2.0, 2.0, 2.0, 0), n, 0.25);
        assert!((mesh.signed_volume() - 8.0).abs() < 1e-9);
        for face in &mesh.faces {
            let s: Vec<f64> = face.verts.iter().map(|&i| mesh.verts[i].dot(n) - 0.25).collect();
            assert!(!(s.iter().any(|&x| x > 1e-9) && s.iter().any(|&x| x < -1e-9)), "a face crosses the plane");
        }
    }

    #[test]
    fn two_apart_boxes_are_two_pieces_and_a_section_runs_round_each() {
        let mut both = make_box(2.0, 2.0, 2.0, 0);
        let mut other = make_box(2.0, 2.0, 2.0, 0);
        other.translate(Vec3::new(5.0, 0.0, 0.0));
        both.append_mesh(&other);
        assert_eq!(components(&both).len(), 2);
        let length: f64 = section(&both, 0.25).iter().map(|s| (s[2] - s[0]).hypot(s[3] - s[1])).sum();
        assert!((length - 16.0).abs() < 1e-9);
    }
}
