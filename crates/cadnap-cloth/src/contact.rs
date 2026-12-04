//! Ported from ppf-contact-solver (ZOZO Research, Apache-2.0),
//! crates/ppf-cts-solver/src/kernels/contact/contact_narrow.kernel.cpp,
//! crates/ppf-cts-solver/src/kernels/contact/collision_narrow.kernel.cpp,
//! crates/ppf-cts-solver/src/kernels/contact/ccd_sweep.kernel.cpp,
//! crates/ppf-cts-solver/src/kernels/contact/vertex_constraint.kernel.cpp (walls and spheres),
//! crates/ppf-cts-solver/src/kernels/contact/pair_filter.kernel.cpp and
//! crates/ppf-cts-solver/src/driver/contact.rs.
//!
//! Contact forces at a Newton iterate, and the largest penetration-free fraction of a step:
//! self contact between shell elements, shells against the static meshes, walls and spheres.
//! Each contact also records its friction for the step (`friction.rs` applies it).

use crate::accd;
use crate::barrier;
use crate::build::{Mesh, Reach, StaticMesh};
use crate::distance;
use crate::friction::{self, Friction, Key, Pair};
use crate::lbvh::{leaf_margin, Aabb, Bvh};
use crate::math::{M3, V3};
use crate::matrix::{BlockCsr, System};
use crate::sphere::{self, Region};
use crate::{Sphere, Wall};

/// The colliders that are formulas, not meshes.
pub struct Analytic {
    pub walls: Vec<Wall>,
    pub spheres: Vec<Sphere>,
}

/// The broad phase: one tree per element kind of the shells, and of the static meshes.
pub struct Trees {
    face: Bvh,
    edge: Bvh,
    vert: Bvh,
    static_face: Bvh,
    static_edge: Bvh,
    static_vert: Bvh,
    stack: Vec<u32>,
}

/// Where contact is evaluated: `x0` at the step start, `x` the iterate.
pub struct Eval<'a> {
    pub mesh: &'a Mesh,
    pub stat: &'a StaticMesh,
    pub analytic: &'a Analytic,
    pub x0: &'a [V3],
    pub x: &'a [V3],
    /// The elastic Hessian alone, read for the contact stiffness.
    pub reference: &'a BlockCsr,
}

fn centroid(x: &[V3], idx: &[u32]) -> V3 {
    let s = 1.0 / idx.len() as f32;
    let mut c = V3::ZERO;
    for &i in idx {
        c += x[i as usize];
    }
    // ppf divides the sum; the tree topology does not change any result.
    V3(c.0.map(|v| v * s))
}

fn pts<const N: usize>(x: &[V3], idx: [u32; N]) -> [V3; N] {
    idx.map(|i| x[i as usize])
}

impl Trees {
    pub fn new(mesh: &Mesh, stat: &StaticMesh) -> Trees {
        let mut t = Trees {
            face: Bvh::build(&[]),
            edge: Bvh::build(&[]),
            vert: Bvh::build(&[]),
            static_face: Bvh::build(
                &stat
                    .faces
                    .iter()
                    .map(|f| centroid(&stat.verts, f))
                    .collect::<Vec<_>>(),
            ),
            static_edge: Bvh::build(
                &stat
                    .edges
                    .iter()
                    .map(|e| centroid(&stat.verts, e))
                    .collect::<Vec<_>>(),
            ),
            static_vert: Bvh::build(&stat.verts),
            stack: Vec::new(),
        };
        let v = &stat.verts;
        t.static_face.refit(|i| {
            Aabb::around(
                &pts(v, stat.faces[i]),
                leaf_margin(stat.face_reach[i].ghat, stat.face_reach[i].offset),
            )
        });
        t.static_edge.refit(|i| {
            Aabb::around(
                &pts(v, stat.edges[i]),
                leaf_margin(stat.edge_reach[i].ghat, stat.edge_reach[i].offset),
            )
        });
        t.static_vert.refit(|i| {
            Aabb::around(
                &[v[i]],
                leaf_margin(stat.vert_reach[i].ghat, stat.vert_reach[i].offset),
            )
        });
        let _ = mesh;
        t
    }

    /// Rebuilds the shells' trees around `x` (once per step).
    pub fn rebuild(&mut self, mesh: &Mesh, x: &[V3]) {
        self.face = Bvh::build(
            &mesh
                .faces
                .iter()
                .map(|f| centroid(x, f))
                .collect::<Vec<_>>(),
        );
        self.edge = Bvh::build(
            &mesh
                .edges
                .iter()
                .map(|e| centroid(x, e))
                .collect::<Vec<_>>(),
        );
        self.vert = Bvh::build(x);
    }

    /// Leaf boxes around the motion from `a` to `a + scale (b - a)`.
    fn refit(&mut self, mesh: &Mesh, a: &[V3], b: &[V3], scale: f32) {
        let m = |r: Reach| leaf_margin(r.ghat, r.offset);
        self.face.refit(|i| {
            Aabb::swept(
                &pts(a, mesh.faces[i]),
                &pts(b, mesh.faces[i]),
                scale,
                m(mesh.face_reach[i]),
            )
        });
        self.edge.refit(|i| {
            Aabb::swept(
                &pts(a, mesh.edges[i]),
                &pts(b, mesh.edges[i]),
                scale,
                m(mesh.edge_reach[i]),
            )
        });
        self.vert
            .refit(|i| Aabb::swept(&[a[i]], &[b[i]], scale, m(mesh.vert_reach[i])));
    }
}

fn pinned(mesh: &Mesh, v: usize) -> bool {
    mesh.vert_pin[v].is_some()
}

/// Adds one contact's force and Hessian, spread over its vertices by `weight`.
fn deposit<const N: usize>(
    sys: &mut System,
    force: &mut [V3],
    index: [u32; N],
    weight: [f32; N],
    scale: f32,
    f: V3,
    h: M3,
) {
    for i in 0..N {
        force[index[i] as usize] += (scale * weight[i]) * f;
    }
    for i in 0..N {
        for j in 0..N {
            sys.add(
                index[i] as usize,
                index[j] as usize,
                (scale * (weight[i] * weight[j])) * h,
            );
        }
    }
}

fn local<const N: usize>(e: &Eval, index: [u32; N]) -> ([[M3; N]; N], [f32; N]) {
    let blocks = std::array::from_fn(|i| {
        std::array::from_fn(|j| e.reference.get(index[i] as usize, index[j] as usize))
    });
    (blocks, index.map(|i| e.mesh.vert_mass[i as usize]))
}

const OVERLAP: &str = "two elements start a step inside their contact offset";

/// A shell element against a static mesh (ppf's `embed_collision`, push barrier).
fn collision<const N: usize>(
    e: &Eval,
    fr: &mut Friction,
    sys: &mut System,
    force: &mut [V3],
    key: Key,
    index: [u32; N],
    weight: [f32; N],
    sep: V3,
    reach: Reach,
) -> Result<(), String> {
    let (blocks, mass) = local(e, index);
    if !(sep.sq() > reach.offset * reach.offset) {
        return Err(OVERLAP.into());
    }
    let normal = sep.normalized();
    let stiffness = barrier::contact_stiffness(&blocks, &weight, &mass, sep, reach.offset);
    let signed = (sep - (reach.offset + reach.ghat) * normal).dot(normal);
    let (g, h) = barrier::push(signed, normal, reach.ghat);
    let (g, h) = (stiffness * g, stiffness * h);
    fr.record(Pair::new(
        key,
        &index,
        &weight,
        normal,
        -normal.dot(g),
        reach.friction,
        1.0,
    ));
    deposit(sys, force, index, weight, 1.0, g, h);
    Ok(())
}

/// Two shell elements (ppf's `embed_contact`, cubic barrier); `key` is `None` where the pair
/// carries no friction.
fn self_contact<const N: usize>(
    e: &Eval,
    fr: &mut Friction,
    sys: &mut System,
    force: &mut [V3],
    key: Option<Key>,
    index: [u32; N],
    weight: [f32; N],
    reach: Reach,
    multiplicity: u32,
) -> Result<(), String> {
    let sep = |x: &[V3]| {
        let anchor = x[index[0] as usize];
        let mut s = V3::ZERO;
        for i in 0..N {
            s += weight[i] * (x[index[i] as usize] - anchor);
        }
        s
    };
    let (ex0, ex) = (sep(e.x0), sep(e.x));
    let off2 = reach.offset * reach.offset;
    if !(ex0.sq() > off2) || !(ex.sq() > off2) {
        return Err(OVERLAP.into());
    }
    let (blocks, mass) = local(e, index);
    let stiffness = barrier::contact_stiffness(&blocks, &weight, &mass, ex, reach.offset);
    let (g, h) = barrier::cubic_edge(ex, reach.ghat, reach.offset);
    let (g, h) = (stiffness * g, stiffness * h);
    if let Some(key) = key {
        let normal = ex.normalized();
        let pair = Pair::new(
            key,
            &index,
            &weight,
            normal,
            -normal.dot(g),
            reach.friction,
            multiplicity as f32,
        );
        fr.record(pair);
    }
    deposit(sys, force, index, weight, multiplicity as f32, g, h);
    Ok(())
}

fn pair(a: Reach, b: Reach) -> Reach {
    Reach {
        ghat: 0.5 * (a.ghat + b.ghat),
        offset: a.offset + b.offset,
        friction: a.friction.min(b.friction),
    }
}

fn within(v: V3, r: Reach) -> bool {
    let reach = r.ghat + r.offset;
    v.sq() < reach * reach
}

/// Adds every contact force at `e.x` to the system and to `force` (energy gradients), and
/// records each contact's friction in `fr`.
pub fn assemble(
    trees: &mut Trees,
    e: &Eval,
    fr: &mut Friction,
    sys: &mut System,
    force: &mut [V3],
) -> Result<(), String> {
    let (mesh, stat, x) = (e.mesh, e.stat, e.x);
    analytic(e, fr, sys, force);
    sphere_features(e, fr, sys, force);
    trees.refit(mesh, x, x, 1.0);
    let mut stack = std::mem::take(&mut trees.stack);
    let mut hits = Vec::new();
    let point_box = |i: usize| {
        Aabb::around(
            &[x[i]],
            leaf_margin(mesh.vert_reach[i].ghat, mesh.vert_reach[i].offset),
        )
    };
    let edge_box = |i: usize| {
        let r = mesh.edge_reach[i];
        Aabb::around(&pts(x, mesh.edges[i]), leaf_margin(r.ghat, r.offset))
    };

    // Shells against the static meshes.
    for v in 0..x.len() {
        if pinned(mesh, v) || !(mesh.vert_mass[v] > 0.0) {
            continue;
        }
        collect(&trees.static_face, &point_box(v), &mut stack, &mut hits);
        for &f in &hits {
            let t = pts(&stat.verts, stat.faces[f]);
            let p = x[v];
            let c = distance::point_triangle_closest(p, t[0], t[1], t[2]);
            let sep = c[0] * (p - t[0]) + c[1] * (p - t[1]) + c[2] * (p - t[2]);
            let r = pair(mesh.vert_reach[v], stat.face_reach[f]);
            if within(sep, r) {
                let key = friction::key(friction::MESH_TO_COLLIDER, v as u32, 0);
                collision(e, fr, sys, force, key, [v as u32], [1.0], sep, r)?;
            }
        }
    }
    for s in 0..stat.verts.len() {
        let y = stat.verts[s];
        let q = Aabb::around(
            &[y],
            leaf_margin(stat.vert_reach[s].ghat, stat.vert_reach[s].offset),
        );
        collect(&trees.face, &q, &mut stack, &mut hits);
        for &f in &hits {
            let fc = mesh.faces[f];
            if mesh.face_fixed[f]
                || !(mesh.face_mass[f] > 0.0
                    || fc.iter().any(|&v| mesh.vert_mass[v as usize] > 0.0))
            {
                continue;
            }
            let t = pts(x, fc);
            let c = distance::point_triangle_closest(y, t[0], t[1], t[2]);
            let sep = c[0] * (t[0] - y) + c[1] * (t[1] - y) + c[2] * (t[2] - y);
            let r = pair(mesh.face_reach[f], stat.vert_reach[s]);
            if within(sep, r) {
                let object = mesh.vert_object[fc[0] as usize];
                let key = friction::key(friction::COLLIDER_TO_MESH, s as u32, object);
                collision(e, fr, sys, force, key, fc, c, sep, r)?;
            }
        }
    }
    for i in 0..mesh.edges.len() {
        let me = mesh.edges[i];
        if mesh.edge_fixed[i] || !me.iter().any(|&v| mesh.vert_mass[v as usize] > 0.0) {
            continue;
        }
        collect(&trees.static_edge, &edge_box(i), &mut stack, &mut hits);
        for &o in &hits {
            let ce = stat.edges[o];
            let (q0, q1) = (stat.verts[ce[0] as usize], stat.verts[ce[1] as usize]);
            let cog = 0.5 * q0 + 0.5 * q1;
            let (p0c, p1c, q0c, q1c) = (
                x[me[0] as usize] - cog,
                x[me[1] as usize] - cog,
                q0 - cog,
                q1 - cog,
            );
            let c = distance::edge_edge(p0c, p1c, q0c, q1c);
            let sep = (c[0] * p0c + c[1] * p1c) - (c[2] * q0c + c[3] * q1c);
            let r = pair(mesh.edge_reach[i], stat.edge_reach[o]);
            if within(sep, r) {
                let key = friction::key(friction::EDGE_COLLIDER_EDGE, i as u32, 0);
                collision(e, fr, sys, force, key, me, [c[0], c[1]], sep, r)?;
            }
        }
    }

    // Self contact, ppf's order: point-face, point-edge, edge-edge, point-point.
    for v in 0..x.len() {
        collect(&trees.face, &point_box(v), &mut stack, &mut hits);
        for &f in &hits {
            let fc = mesh.faces[f];
            if (pinned(mesh, v) && mesh.face_fixed[f]) || fc.contains(&(v as u32)) {
                continue;
            }
            let (p, t) = (x[v], pts(x, fc));
            let c = distance::point_triangle(p, t[0], t[1], t[2]);
            if !distance::interior(&c) {
                continue;
            }
            let sep = c[0] * (p - t[0]) + c[1] * (p - t[1]) + c[2] * (p - t[2]);
            let r = pair(mesh.vert_reach[v], mesh.face_reach[f]);
            if within(sep, r) {
                // A vertex slides across a surface's faces alike: the key names its object and side.
                let kind = friction::surface_kind((t[1] - t[0]).cross(t[2] - t[0]), p - t[0]);
                let key = friction::key(kind, v as u32, mesh.vert_object[fc[0] as usize]);
                self_contact(
                    e,
                    fr,
                    sys,
                    force,
                    Some(key),
                    [v as u32, fc[0], fc[1], fc[2]],
                    [1.0, -c[0], -c[1], -c[2]],
                    r,
                    1,
                )?;
            }
        }
    }
    for v in 0..x.len() {
        collect(&trees.edge, &point_box(v), &mut stack, &mut hits);
        for &k in &hits {
            let ed = mesh.edges[k];
            if (pinned(mesh, v) && mesh.edge_fixed[k]) || ed.contains(&(v as u32)) {
                continue;
            }
            let (p, t) = (x[v], pts(x, ed));
            let c = distance::point_edge(p, t[0], t[1]);
            if !distance::interior(&c) {
                continue;
            }
            let sep = c[0] * (p - t[0]) + c[1] * (p - t[1]);
            let r = pair(mesh.vert_reach[v], mesh.edge_reach[k]);
            if !within(sep, r) {
                continue;
            }
            let faces = mesh.edge_faces.of(k);
            let mut multiplicity = if faces.is_empty() { 1 } else { 0 };
            let mut frictional = true;
            for &g in faces {
                let gf = mesh.faces[g as usize];
                if gf.contains(&(v as u32)) {
                    multiplicity += 1;
                    frictional = false;
                    continue;
                }
                let gt = pts(x, gf);
                if !distance::interior(&distance::point_triangle(p, gt[0], gt[1], gt[2])) {
                    multiplicity += 1;
                }
            }
            if multiplicity > 0 {
                // The side comes from a face the edge bounds, so it agrees with that face's key.
                let kind = match faces.first() {
                    Some(&g) => {
                        let gt = pts(x, mesh.faces[g as usize]);
                        friction::surface_kind((gt[1] - gt[0]).cross(gt[2] - gt[0]), p - gt[0])
                    }
                    None => friction::POINT_SURFACE,
                };
                let key = friction::key(kind, v as u32, mesh.vert_object[ed[0] as usize]);
                self_contact(
                    e,
                    fr,
                    sys,
                    force,
                    frictional.then_some(key),
                    [v as u32, ed[0], ed[1]],
                    [1.0, -c[0], -c[1]],
                    r,
                    multiplicity,
                )?;
            }
        }
    }
    for k in 0..mesh.edges.len() {
        collect(&trees.edge, &edge_box(k), &mut stack, &mut hits);
        for &o in &hits {
            let (e0, e1) = (mesh.edges[k], mesh.edges[o]);
            if k >= o
                || e0.iter().any(|v| e1.contains(v))
                || (mesh.edge_fixed[k] && mesh.edge_fixed[o])
            {
                continue;
            }
            let (p, q) = (pts(x, e0), pts(x, e1));
            let c = distance::edge_edge(p[0], p[1], q[0], q[1]);
            if !distance::interior(&c) {
                continue;
            }
            let sep = (c[0] * p[0] + c[1] * p[1]) - (c[2] * q[0] + c[3] * q[1]);
            let r = pair(mesh.edge_reach[k], mesh.edge_reach[o]);
            if within(sep, r) {
                let key = friction::key(
                    friction::EDGE_EDGE,
                    k as u32,
                    mesh.vert_object[e1[0] as usize],
                );
                self_contact(
                    e,
                    fr,
                    sys,
                    force,
                    Some(key),
                    [e0[0], e0[1], e1[0], e1[1]],
                    [c[0], c[1], -c[2], -c[3]],
                    r,
                    1,
                )?;
            }
        }
    }
    for v in 0..x.len() {
        collect(&trees.vert, &point_box(v), &mut stack, &mut hits);
        for &o in &hits {
            if o >= v || (pinned(mesh, v) && pinned(mesh, o)) {
                continue;
            }
            let p = x[v];
            let r = pair(mesh.vert_reach[v], mesh.vert_reach[o]);
            if !within(p - x[o], r) {
                continue;
            }
            let edges = mesh.vert_edges.of(o);
            let mut multiplicity = 0;
            let mut frictional = true;
            if edges.is_empty() {
                multiplicity = 1;
            } else {
                for &g in edges {
                    let ge = mesh.edges[g as usize];
                    if ge.contains(&(v as u32)) {
                        multiplicity += 1;
                        frictional = false;
                        continue;
                    }
                    let gt = pts(x, ge);
                    if !distance::interior(&distance::point_edge(p, gt[0], gt[1])) {
                        multiplicity += 1;
                    }
                }
                for &g in mesh.vert_faces.of(o) {
                    let gf = mesh.faces[g as usize];
                    if gf.contains(&(v as u32)) {
                        multiplicity += 1;
                        frictional = false;
                        continue;
                    }
                    let gt = pts(x, gf);
                    if !distance::interior(&distance::point_triangle(p, gt[0], gt[1], gt[2])) {
                        multiplicity += 1;
                    }
                }
            }
            if multiplicity > 0 {
                let key = friction::key(friction::POINT_POINT, v as u32, o as u32);
                self_contact(
                    e,
                    fr,
                    sys,
                    force,
                    frictional.then_some(key),
                    [v as u32, o as u32],
                    [1.0, -1.0],
                    r,
                    multiplicity,
                )?;
            }
        }
    }
    trees.stack = stack;
    Ok(())
}

fn collect(tree: &Bvh, q: &Aabb, stack: &mut Vec<u32>, hits: &mut Vec<usize>) {
    hits.clear();
    tree.query(q, stack, |i| hits.push(i));
}

/// Free vertices against the spheres, then the walls (ppf's `vertex_constraint`).
fn analytic(e: &Eval, fr: &mut Friction, sys: &mut System, force: &mut [V3]) {
    for (i, &x) in e.x.iter().enumerate() {
        let mass = e.mesh.vert_mass[i];
        if pinned(e.mesh, i) || !(mass > 0.0) {
            continue;
        }
        let local = e.reference.get(i, i);
        let (mut f, mut h, mut any) = (V3::ZERO, M3::ZERO, false);
        let own = e.mesh.vert_reach[i].friction;
        for (j, s) in e.analytic.spheres.iter().enumerate() {
            let center = V3(s.center);
            let o = x - center;
            let reach = s.radius + s.contact_gap;
            if !(o.sq() < reach * reach) {
                continue;
            }
            let normal = o.normalized();
            let signed = (o - reach * normal).dot(normal);
            let gap = o.norm() - s.radius;
            if let Some((fs, hs)) =
                barrier::analytic(local, normal, signed, gap, s.contact_gap, mass)
            {
                let key = friction::key(friction::SPHERE, i as u32, j as u32);
                let mu = s.friction.min(own);
                fr.record(Pair::new(
                    key,
                    &[i as u32],
                    &[1.0],
                    normal,
                    -normal.dot(fs),
                    mu,
                    1.0,
                ));
                f += fs;
                h += hs;
                any = true;
            }
        }
        for (j, w) in e.analytic.walls.iter().enumerate() {
            let (up, ground) = (V3(w.normal), V3(w.point));
            let lifted = ground + w.contact_gap * up;
            let d = x - lifted;
            if d.dot(up) < 0.0 {
                let projected = -d.dot(up) * up;
                let gap = (x - ground).dot(up);
                if let Some((fw, hw)) =
                    barrier::analytic(local, up, (-projected).dot(up), gap, w.contact_gap, mass)
                {
                    let key = friction::key(friction::FLOOR, i as u32, j as u32);
                    let mu = w.friction.min(own);
                    fr.record(Pair::new(
                        key,
                        &[i as u32],
                        &[1.0],
                        up,
                        -up.dot(fw),
                        mu,
                        1.0,
                    ));
                    f += fw;
                    h += hw;
                    any = true;
                }
            }
        }
        if any {
            force[i] += f;
            sys.diag[i] += h;
        }
    }
}

/// The vertices of feature `k`: the faces, then the edges.
fn feature(mesh: &Mesh, k: usize) -> ([u32; 3], usize) {
    match mesh.faces.get(k) {
        Some(&f) => (f, 3),
        None => {
            let e = mesh.edges[k - mesh.faces.len()];
            ([e[0], e[1], e[0]], 2)
        }
    }
}

fn moves(mesh: &Mesh, index: &[u32]) -> bool {
    index
        .iter()
        .any(|&v| !pinned(mesh, v as usize) && mesh.vert_mass[v as usize] > 0.0)
}

/// Triangle and edge interiors against the spheres (ppf's `sphere_feature_constraint`).
fn sphere_features(e: &Eval, fr: &mut Friction, sys: &mut System, force: &mut [V3]) {
    let mesh = e.mesh;
    if e.analytic.spheres.is_empty() {
        return;
    }
    for k in 0..mesh.faces.len() + mesh.edges.len() {
        let (index, n) = feature(mesh, k);
        let index = &index[..n];
        if !moves(mesh, index) {
            continue;
        }
        let p: Vec<V3> = index.iter().map(|&v| e.x[v as usize]).collect();
        for (j, s) in e.analytic.spheres.iter().enumerate() {
            let center = V3(s.center);
            let fg = sphere::feature_gap(&p, center, s.radius);
            if fg.region != Region::Interior || !(fg.gap < s.contact_gap) {
                continue;
            }
            let dist = fg.delta.norm();
            if !(fg.gap > 0.0) || !(dist > 0.0) {
                continue;
            }
            let mut multiplicity = 1.0f32;
            if k >= mesh.faces.len() {
                let faces = mesh.edge_faces.of(k - mesh.faces.len());
                if !faces.is_empty() {
                    let outside = faces
                        .iter()
                        .filter(|&&g| {
                            let t = pts(e.x, mesh.faces[g as usize]);
                            let mut w = [0.0f32; 3];
                            sphere::triangle_weights(
                                t[1] - t[0],
                                t[2] - t[0],
                                center - t[0],
                                &mut w,
                            ) != Region::Interior
                        })
                        .count();
                    multiplicity = outside as f32;
                }
            }
            if !(multiplicity > 0.0) {
                continue;
            }
            let normal = (1.0 / dist) * fg.delta;
            let (mut local, mut mass, mut mu, mut weight) = (M3::ZERO, 0.0f32, 0.0f32, 0.0f32);
            for (a, &v) in index.iter().enumerate() {
                if !pinned(mesh, v as usize) && mesh.vert_mass[v as usize] > 0.0 {
                    local += fg.w[a] * e.reference.get(v as usize, v as usize);
                    mass += fg.w[a] * mesh.vert_mass[v as usize];
                    mu += fg.w[a] * mesh.vert_reach[v as usize].friction;
                    weight += fg.w[a];
                }
            }
            if !(weight > 0.0) {
                continue;
            }
            let inverse = 1.0 / weight;
            let Some((f, h)) = barrier::analytic(
                inverse * local,
                normal,
                fg.gap - s.contact_gap,
                fg.gap,
                s.contact_gap,
                mass * inverse,
            ) else {
                continue;
            };
            let key = friction::key(friction::SPHERE_FEATURE, k as u32, j as u32);
            let mu = s.friction.min(mu * inverse);
            fr.record(Pair::new(
                key,
                index,
                &fg.w[..n],
                normal,
                -normal.dot(f),
                mu,
                multiplicity,
            ));
            for (a, &va) in index.iter().enumerate() {
                force[va as usize] += (multiplicity * fg.w[a]) * f;
                for (b, &vb) in index.iter().enumerate() {
                    sys.add_fixed(
                        va as usize,
                        vb as usize,
                        (multiplicity * fg.w[a] * fg.w[b]) * h,
                    );
                }
            }
        }
    }
}

/// The largest fraction of the move `a → b` in `[0, 1]` that stays penetration-free, searched
/// over `[0, max_t]` of the move and divided by `max_t`, as ppf's line search does.
pub fn line_search(
    trees: &mut Trees,
    mesh: &Mesh,
    stat: &StaticMesh,
    analytic: &Analytic,
    a: &[V3],
    b: &[V3],
    max_t: f32,
    eps: f32,
) -> Result<f32, String> {
    trees.refit(mesh, a, b, max_t);
    let mut stack = std::mem::take(&mut trees.stack);
    let mut hits = Vec::new();
    let mut overlap = false;
    let mut smallest = max_t;
    let mut fold = |toi: &mut f32, (t, o): (f32, bool)| {
        overlap |= o;
        if t < *toi || t.is_nan() {
            *toi = t;
        }
    };
    let vmargin = |i: usize| leaf_margin(mesh.vert_reach[i].ghat, mesh.vert_reach[i].offset);
    for i in 0..a.len() {
        let mut toi = max_t;
        let q = Aabb::swept(&[a[i]], &[b[i]], max_t, vmargin(i));
        let rv = mesh.vert_reach[i];
        collect(&trees.face, &q, &mut stack, &mut hits);
        for &f in &hits {
            let fc = mesh.faces[f];
            if pinned(mesh, i) && mesh.face_fixed[f] {
                continue;
            }
            match fc.iter().position(|&v| v as usize == i) {
                None => {
                    let r = pair(rv, mesh.face_reach[f]);
                    let hit = accd::point_triangle(
                        a[i],
                        b[i],
                        pts(a, fc),
                        pts(b, fc),
                        r.offset,
                        r.ghat,
                        max_t,
                        toi,
                        eps,
                    );
                    fold(&mut toi, hit);
                }
                Some(dup) => {
                    let (j, k) = (fc[(dup + 1) % 3], fc[(dup + 2) % 3]);
                    let ends = |x: &[V3]| [x[j as usize], x[k as usize]];
                    let hit = accd::point_edge(
                        a[i],
                        b[i],
                        ends(a),
                        ends(b),
                        2.0 * rv.offset,
                        rv.ghat,
                        max_t,
                        toi,
                        eps,
                    );
                    fold(&mut toi, hit);
                }
            }
        }
        collect(&trees.vert, &q, &mut stack, &mut hits);
        for &o in &hits {
            if o >= i || (pinned(mesh, i) && pinned(mesh, o)) {
                continue;
            }
            let r = pair(rv, mesh.vert_reach[o]);
            let hit = accd::point_point(a[i], b[i], a[o], b[o], r.offset, r.ghat, max_t, toi, eps);
            fold(&mut toi, hit);
        }
        if mesh.vert_mass[i] != 0.0 {
            collect(&trees.static_face, &q, &mut stack, &mut hits);
            for &f in &hits {
                let t = pts(&stat.verts, stat.faces[f]);
                let r = pair(rv, stat.face_reach[f]);
                let hit = accd::point_triangle(a[i], b[i], t, t, r.offset, r.ghat, max_t, toi, eps);
                fold(&mut toi, hit);
            }
        }
        smallest = smallest.min(toi);
    }
    for s in 0..stat.verts.len() {
        let mut toi = max_t;
        let y = stat.verts[s];
        let q = Aabb::around(
            &[y],
            leaf_margin(stat.vert_reach[s].ghat, stat.vert_reach[s].offset),
        );
        collect(&trees.face, &q, &mut stack, &mut hits);
        for &f in &hits {
            let fc = mesh.faces[f];
            if mesh.face_fixed[f]
                || !(mesh.face_mass[f] > 0.0
                    || fc.iter().any(|&v| mesh.vert_mass[v as usize] > 0.0))
            {
                continue;
            }
            let r = pair(mesh.face_reach[f], stat.vert_reach[s]);
            let hit = accd::point_triangle(
                y,
                y,
                pts(a, fc),
                pts(b, fc),
                r.offset,
                r.ghat,
                max_t,
                toi,
                eps,
            );
            fold(&mut toi, hit);
        }
        smallest = smallest.min(toi);
    }
    let seed = smallest;
    for k in 0..mesh.edges.len() {
        let mut toi = seed;
        let e0 = mesh.edges[k];
        let r0 = mesh.edge_reach[k];
        let q = Aabb::swept(
            &pts(a, e0),
            &pts(b, e0),
            max_t,
            leaf_margin(r0.ghat, r0.offset),
        );
        collect(&trees.edge, &q, &mut stack, &mut hits);
        for &o in &hits {
            let e1 = mesh.edges[o];
            if k >= o || (mesh.edge_fixed[k] && mesh.edge_fixed[o]) {
                continue;
            }
            let r = pair(r0, mesh.edge_reach[o]);
            if !e0.iter().any(|v| e1.contains(v)) {
                let hit = accd::edge_edge(
                    pts(a, e0),
                    pts(b, e0),
                    pts(a, e1),
                    pts(b, e1),
                    r.offset,
                    r.ghat,
                    max_t,
                    toi,
                    eps,
                );
                fold(&mut toi, hit);
            } else {
                // Shared vertex: each far end against the other edge.
                let (i, j) = if e0[0] == e1[0] {
                    (0, 0)
                } else if e0[0] == e1[1] {
                    (0, 1)
                } else if e0[1] == e1[0] {
                    (1, 0)
                } else {
                    (1, 1)
                };
                let (s, p1, p2) = (e0[i] as usize, e0[1 - i] as usize, e1[1 - j] as usize);
                let t0 = accd::point_edge(
                    a[p1],
                    b[p1],
                    [a[s], a[p2]],
                    [b[s], b[p2]],
                    r.offset,
                    r.ghat,
                    max_t,
                    toi,
                    eps,
                );
                let t1 = accd::point_edge(
                    a[p2],
                    b[p2],
                    [a[s], a[p1]],
                    [b[s], b[p1]],
                    r.offset,
                    r.ghat,
                    max_t,
                    toi,
                    eps,
                );
                fold(&mut toi, t0);
                fold(&mut toi, t1);
            }
        }
        if !mesh.edge_fixed[k] && e0.iter().any(|&v| mesh.vert_mass[v as usize] > 0.0) {
            collect(&trees.static_edge, &q, &mut stack, &mut hits);
            for &o in &hits {
                let ce = pts(&stat.verts, stat.edges[o]);
                let r = pair(r0, stat.edge_reach[o]);
                let hit = accd::edge_edge(
                    pts(a, e0),
                    pts(b, e0),
                    ce,
                    ce,
                    r.offset,
                    r.ghat,
                    max_t,
                    toi,
                    eps,
                );
                fold(&mut toi, hit);
            }
        }
        smallest = smallest.min(toi);
    }
    trees.stack = stack;
    if overlap {
        return Err(OVERLAP.into());
    }
    smallest = smallest.min(analytic_sweep(mesh, analytic, a, b, max_t, eps));
    Ok((smallest / max_t).min(1.0))
}

/// ppf's sweeps of free vertices against the spheres and walls, and of triangles and edges
/// against the spheres.
fn analytic_sweep(
    mesh: &Mesh,
    analytic: &Analytic,
    a: &[V3],
    b: &[V3],
    max_t: f32,
    eps: f32,
) -> f32 {
    let mut toi = max_t;
    let mut fold = |t: f32| {
        if t < toi || t.is_nan() {
            toi = t;
        }
    };
    for i in 0..a.len() {
        if pinned(mesh, i) || !(mesh.vert_mass[i] > 0.0) {
            continue;
        }
        let p1 = max_t * (b[i] - a[i]) + a[i];
        for s in &analytic.spheres {
            let center = V3(s.center);
            let (r0, r1) = ((a[i] - center).norm(), (p1 - center).norm());
            let (c0, c1) = (r0 - s.radius, r1 - s.radius);
            let park = accd::park_gap_analytic(c0, s.contact_gap, eps);
            let crossed = if c0 > 0.0 {
                c1 < park
            } else if c0 == 0.0 {
                c1 < 0.0
            } else {
                c0 * c1 <= 0.0
            };
            if crossed {
                fold(max_t * accd::park_crossing_analytic(c0, c1, park));
            }
            let gap0 = sphere::gap(a[i], center, s.radius);
            if c0 > 0.0 && gap0 > 0.0 {
                let level = accd::park_gap_analytic(gap0, s.contact_gap, eps);
                let t = sphere::level_crossing(a[i] - center, p1 - a[i], s.radius, gap0, level);
                if t <= 1.0 || t.is_nan() {
                    fold(max_t * t);
                }
            }
        }
        for w in &analytic.walls {
            let (up, ground) = (V3(w.normal), V3(w.point));
            let h0 = up.dot(a[i] - ground);
            let h1 = up.dot(p1 - ground);
            let park = accd::park_gap_analytic(h0, w.contact_gap, eps);
            if h1 < park {
                fold(max_t * accd::park_crossing_analytic(h0, h1, park));
            }
        }
    }
    if !analytic.spheres.is_empty() {
        for k in 0..mesh.faces.len() + mesh.edges.len() {
            let (index, n) = feature(mesh, k);
            let index = &index[..n];
            if !moves(mesh, index) {
                continue;
            }
            let q0: Vec<V3> = index.iter().map(|&v| a[v as usize]).collect();
            let q1: Vec<V3> = index
                .iter()
                .map(|&v| max_t * (b[v as usize] - a[v as usize]) + a[v as usize])
                .collect();
            let mut t = 2.0f32;
            for s in &analytic.spheres {
                let c =
                    sphere::feature_crossing(&q0, &q1, V3(s.center), s.radius, s.contact_gap, eps);
                if c < t || c.is_nan() {
                    t = c;
                }
            }
            if t <= 1.0 || t.is_nan() {
                fold(max_t * t);
            }
        }
    }
    toi
}
