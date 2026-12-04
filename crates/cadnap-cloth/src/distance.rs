//! Ported from ppf-contact-solver (ZOZO Research, Apache-2.0),
//! crates/ppf-cts-solver/src/kernels/contact/distance.hpp.
//!
//! Closest-point weights between points, edges and triangles.

use crate::math::V3;

pub fn point_edge(p: V3, e0: V3, e1: V3) -> [f32; 2] {
    let r = e1 - e0;
    let d = r.dot(r);
    if d > 0.0 {
        let t = r.dot(p - e0) / d;
        [1.0 - t, t]
    } else {
        [0.5, 0.5]
    }
}

/// Weights of the point's projection on the triangle's plane (may lie outside the triangle).
pub fn point_triangle(p: V3, t0: V3, t1: V3, t2: V3) -> [f32; 3] {
    let r0 = t1 - t0;
    let r1 = t2 - t0;
    let d = p - t0;
    let nrm = r0.cross(r1);
    let nn = nrm.dot(nrm);
    if nn > 0.0 {
        let inv = 1.0 / nn;
        let u = d.cross(r1).dot(nrm) * inv;
        let v = r0.cross(d).dot(nrm) * inv;
        [1.0 - u - v, u, v]
    } else {
        let e1 = t2 - t1;
        let e2 = t0 - t2;
        let (l0, l1, l2) = (r0.dot(r0), e1.dot(e1), e2.dot(e2));
        if l0 >= l1 && l0 >= l2 {
            let w = point_edge(p, t0, t1);
            [w[0], w[1], 0.0]
        } else if l1 >= l2 {
            let w = point_edge(p, t1, t2);
            [0.0, w[0], w[1]]
        } else {
            let w = point_edge(p, t2, t0);
            [w[1], 0.0, w[0]]
        }
    }
}

fn clamp_unit(v: f32) -> f32 {
    if v > 0.0 {
        if v < 1.0 {
            v
        } else {
            1.0
        }
    } else {
        0.0
    }
}

/// Weights `[1-s, s, 1-t, t]` of the closest points between two segments.
pub fn edge_edge(ea0: V3, ea1: V3, eb0: V3, eb1: V3) -> [f32; 4] {
    let r0 = ea1 - ea0;
    let r1 = eb1 - eb0;
    let d = ea0 - eb0;
    let a = r0.dot(r0);
    let e = r1.dot(r1);
    let b = r0.dot(r1);
    let c = r0.dot(d);
    let f = r1.dot(d);
    let inv_a = if a > 0.0 { 1.0 / a } else { 0.0 };
    let inv_e = if e > 0.0 { 1.0 / e } else { 0.0 };
    let n = r0.cross(r1);
    let nn = n.dot(n);
    let inv_nn = if nn > 0.0 { 1.0 / nn } else { 0.0 };
    let s_stat = clamp_unit(n.dot(r1.cross(d)) * inv_nn);
    let t_stat = clamp_unit((b * s_stat + f) * inv_e);
    let t_a0 = clamp_unit(f * inv_e);
    let t_a1 = clamp_unit((f + b) * inv_e);
    let s_b0 = clamp_unit(-c * inv_a);
    let s_b1 = clamp_unit((b - c) * inv_a);
    let cs = [s_stat, 0.0, 1.0, s_b0, s_b1];
    let ct = [t_stat, t_a0, t_a1, 0.0, 1.0];
    let (mut bs, mut bt, mut best) = (0.0f32, 0.0f32, f32::MAX);
    for i in 0..5 {
        let v = d + cs[i] * r0 - ct[i] * r1;
        let dist = v.dot(v);
        if dist < best {
            best = dist;
            bs = cs[i];
            bt = ct[i];
        }
    }
    [1.0 - bs, bs, 1.0 - bt, bt]
}

/// Weights of the closest point on the (closed) triangle.
pub fn point_triangle_closest(p: V3, t0: V3, t1: V3, t2: V3) -> [f32; 3] {
    let r0 = t1 - t0;
    let r1 = t2 - t0;
    let d = p - t0;
    let c0 = point_triangle(p, t0, t1, t2);
    let inside = c0[0].min(c0[1]).min(c0[2]) >= 0.0;
    let s01 = clamp_unit(point_edge(p, t0, t1)[1]);
    let s12 = clamp_unit(point_edge(p, t1, t2)[1]);
    let s20 = clamp_unit(point_edge(p, t2, t0)[1]);
    let cand = [
        c0,
        [1.0 - s01, s01, 0.0],
        [0.0, 1.0 - s12, s12],
        [s20, 0.0, 1.0 - s20],
    ];
    let mut best = cand[1];
    let mut best_d = f32::MAX;
    for (i, c) in cand.iter().enumerate() {
        if i == 0 && !inside {
            continue;
        }
        let v = d - c[1] * r0 - c[2] * r1;
        let dist = v.dot(v);
        if dist < best_d {
            best_d = dist;
            best = *c;
        }
    }
    best
}

/// Weights of the closest point on the (closed) segment.
pub fn point_edge_closest(p: V3, e0: V3, e1: V3) -> [f32; 2] {
    let c = point_edge(p, e0, e1);
    if c[0] >= 0.0 && c[0] <= 1.0 {
        c
    } else if c[0] > 1.0 {
        [1.0, 0.0]
    } else {
        [0.0, 1.0]
    }
}

/// True when every weight is strictly inside (0, 1).
pub fn interior(c: &[f32]) -> bool {
    c.iter().all(|&w| w > 0.0 && w < 1.0)
}
