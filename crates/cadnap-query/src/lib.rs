//! Geometry queries over many closed meshes on the cadnap kernel (sculta-core).
//!
//! The volume two bodies share at given rigid poses and its box, their contact area (how much
//! surface they lose when unioned), whether they come within a distance, and a body's volume and
//! centroid. A body is one or
//! more closed solids of triangles; solids of one body may overlap each other, so every pairwise
//! measure is summed over the two bodies' solids. Touching is not overlap: faces that lie on each
//! other enclose no volume (`sculta_core::boolean::contact`).
//! Built to WebAssembly by `cadnap-wasm`.

use sculta_core::boolean::contact;
use sculta_core::math::{Aabb, Vec3};
use sculta_core::spatial::clearance;
use sculta_core::PolyMesh;

/// A body: its closed solids, each with its box.
pub struct Body(Vec<(PolyMesh, Aabb)>);

/// The rows of a rigid 3x4 transform.
pub type Pose = [f64; 12];

impl Body {
    /// From `triangles` (nine numbers each), a solid starting at each triangle index in `starts`.
    pub fn new(triangles: &[f32], starts: &[u32]) -> Self {
        let count = triangles.len() / 9;
        let mut ends: Vec<usize> = starts.iter().map(|&s| s as usize).filter(|&s| s > 0 && s < count).collect();
        ends.push(count);
        let mut from = 0;
        let mut solids = Vec::with_capacity(ends.len());
        for to in ends {
            let mut mesh = PolyMesh::new();
            for t in triangles[from * 9..to * 9].chunks_exact(9) {
                let v: Vec<usize> = (0..3).map(|k| mesh.add_vert(Vec3::new(t[k * 3] as f64, t[k * 3 + 1] as f64, t[k * 3 + 2] as f64))).collect();
                mesh.add_face(v, 0, None);
            }
            let bounds = mesh.aabb();
            solids.push((mesh, bounds));
            from = to;
        }
        Body(solids)
    }

    /// Its solids moved by `pose`; as they are without one.
    fn at(&self, pose: Option<&Pose>) -> Vec<(PolyMesh, Aabb)> {
        let Some(m) = pose else { return self.0.clone() };
        self.0
            .iter()
            .map(|(mesh, _)| {
                let mut moved = mesh.clone();
                for v in &mut moved.verts {
                    let p = *v;
                    *v = Vec3::new(
                        m[0] * p.x + m[1] * p.y + m[2] * p.z + m[3],
                        m[4] * p.x + m[5] * p.y + m[6] * p.z + m[7],
                        m[8] * p.x + m[9] * p.y + m[10] * p.z + m[11],
                    );
                }
                let bounds = moved.aabb();
                (moved, bounds)
            })
            .collect()
    }
}

/// The volume bodies `a` and `b` share at their poses, summed over each two of their solids whose
/// boxes meet, and the box round where they share it (empty when they share none).
pub fn overlap(a: &Body, pa: Option<&Pose>, b: &Body, pb: Option<&Pose>) -> (f64, Aabb) {
    let (sa, sb) = (a.at(pa), b.at(pb));
    let (mut shared, mut bounds) = (0.0, Aabb::empty());
    for (p, pbox) in &sa {
        for (q, qbox) in &sb {
            if !pbox.overlaps(qbox, 0.0) {
                continue;
            }
            let c = contact(p, q);
            if c.shared <= 0.0 {
                continue;
            }
            shared += c.shared;
            bounds.include(c.shared_box.min);
            bounds.include(c.shared_box.max);
        }
    }
    (shared, bounds)
}

/// Half the surface two bodies lose when unioned: the area where they touch, plus the surface of
/// each inside the other. Bodies apart, or meeting only along an edge or at a point, lose none.
pub fn contact_area(a: &Body, b: &Body) -> f64 {
    let mut lost = 0.0;
    for (p, pbox) in &a.0 {
        for (q, qbox) in &b.0 {
            if !pbox.overlaps(qbox, 0.0) {
                continue;
            }
            let c = contact(p, q);
            // A union keeps faces both have facing the same way once, and none they touch across.
            lost += c.a.inside + c.a.opposite + c.b.inside + c.b.same + c.b.opposite;
        }
    }
    lost / 2.0
}

/// Whether two bodies come within `distance` of each other, one inside the other included.
pub fn within(a: &Body, b: &Body, distance: f64) -> bool {
    a.0.iter().any(|(p, pbox)| {
        b.0.iter().any(|(q, qbox)| pbox.overlaps(qbox, distance) && {
            let c = clearance(p, q);
            c.intersecting || c.min_distance <= distance
        })
    })
}

/// The least distance between two bodies' surfaces (`sculta_core::spatial::clearance` over each
/// two of their solids): 0 when they touch, overlap or one holds the other.
pub fn distance(a: &Body, b: &Body) -> f64 {
    let mut best = f64::INFINITY;
    for (p, pbox) in &a.0 {
        for (q, qbox) in &b.0 {
            // Boxes at least `best` apart hold solids at least that far apart.
            let gap = (pbox.min - qbox.max).max(qbox.min - pbox.max).max(Vec3::ZERO);
            if gap.len() < best {
                best = best.min(clearance(p, q).min_distance);
            }
        }
    }
    best
}

/// A body's volume and centroid, its solids summed.
pub fn mass(a: &Body) -> (f64, Vec3) {
    let (mut volume, mut moment) = (0.0, Vec3::ZERO);
    for (mesh, bounds) in &a.0 {
        // Tetrahedra from the box's centre, which keeps the sums small against the body.
        let o = bounds.center();
        for t in mesh.faces.iter().map(|f| [f.verts[0], f.verts[1], f.verts[2]].map(|i| mesh.verts[i] - o)) {
            let v = t[0].dot(t[1].cross(t[2])) / 6.0;
            volume += v;
            moment = moment + (t[0] + t[1] + t[2] + o * 4.0) * (v / 4.0);
        }
    }
    (volume, if volume != 0.0 { moment / volume } else { Vec3::ZERO })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A box's twelve triangles, wound outward.
    fn block(lo: [f32; 3], hi: [f32; 3]) -> Body {
        let c = |k: usize| [0, 1, 2].map(|a| if (k >> a) & 1 == 1 { hi[a] } else { lo[a] });
        let quads = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]];
        let tris: Vec<f32> = quads.iter().flat_map(|q| [q[0], q[1], q[2], q[0], q[2], q[3]]).flat_map(c).collect();
        Body::new(&tris, &[0])
    }

    #[test]
    fn boxes_that_touch_share_no_volume_and_meet_across_a_face() {
        let lower = block([0.0, 0.0, 0.0], [100.0, 100.0, 18.0]);
        let upper = block([0.0, 50.0, 18.0], [100.0, 150.0, 36.0]);
        assert_eq!(overlap(&lower, None, &upper, None).0, 0.0);
        assert!((contact_area(&lower, &upper) - 5000.0).abs() < 1e-6);
        // Moved 1 down, they share 100 x 50 x 1.
        let down = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, -1.0];
        let (shared, b) = overlap(&lower, None, &upper, Some(&down));
        assert!((shared - 5000.0).abs() < 1e-6, "{shared}");
        for (got, want) in [b.min.y, b.max.y, b.min.z, b.max.z].into_iter().zip([50.0, 100.0, 17.0, 18.0]) {
            assert!((got - want).abs() < 1e-9, "{got} {want}");
        }
        // A box 0.3 off is within 0.51, not within 0.2; one inside is within any distance.
        let beside = block([100.3, 40.0, 0.0], [110.0, 60.0, 18.0]);
        assert!(within(&lower, &beside, 0.51) && !within(&lower, &beside, 0.2));
        assert!(within(&lower, &block([20.0, 20.0, 5.0], [30.0, 30.0, 13.0]), 0.0));
        assert!((distance(&lower, &beside) - 0.3).abs() < 1e-5);
        assert_eq!(distance(&lower, &upper), 0.0);
        assert_eq!(distance(&lower, &block([20.0, 20.0, 5.0], [30.0, 30.0, 13.0])), 0.0);
        let (volume, centroid) = mass(&lower);
        assert!((volume - 180000.0).abs() < 1e-6 && (centroid.z - 9.0).abs() < 1e-9);
    }

    #[test]
    fn boxes_side_by_side_share_no_volume_where_their_bottoms_lie_in_one_plane() {
        let left = block([0.0, 0.0, 0.0], [2.0, 100.0, 10.0]);
        // A box against its side, its bottom split with a needle from (2, 50) whose long edges meet
        // at 1e-5 rad: past that corner, inside `left`'s bottom, they lie within 1e-7 of each other.
        let mut right = block([2.0, 50.0, 0.0], [100.0, 60.0, 10.0]).0.remove(0).0;
        right.faces.retain(|f| f.verts.iter().any(|&v| right.verts[v].z != 0.0));
        let [c0, c1, c2, c3, p, q] = [[2.0, 50.0], [100.0, 50.0], [100.0, 60.0], [2.0, 60.0], [90.0, 53.0], [90.0, 53.001]].map(|[x, y]| right.add_vert(Vec3::new(x, y, 0.0)));
        for t in [[c0, c1, p], [c1, c2, p], [p, c2, q], [q, c2, c3], [c0, q, c3], [c0, p, q]] {
            right.add_face(vec![t[0], t[2], t[1]], 0, None);
        }
        let bounds = right.aabb();
        let right = Body(vec![(right, bounds)]);
        assert_eq!(overlap(&left, None, &right, None).0, 0.0);
        // Moved 1 into it, they share 1 x 10 x 10.
        let into = [1.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let shared = overlap(&left, None, &right, Some(&into)).0;
        assert!((shared - 100.0).abs() < 1e-6, "{shared}");
    }
}
