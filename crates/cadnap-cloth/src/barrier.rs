//! Ported from ppf-contact-solver (ZOZO Research, Apache-2.0),
//! crates/ppf-cts-solver/src/kernels/barrier/cubic.hpp,
//! crates/ppf-cts-solver/src/kernels/barrier/contact_barrier.kernel.cpp,
//! crates/ppf-cts-solver/src/kernels/barrier/contact_stiffness.kernel.cpp,
//! crates/ppf-cts-solver/src/kernels/energy/model/push.kernel.cpp and
//! crates/ppf-cts-solver/src/kernels/contact/analytic_contact.kernel.cpp.
//!
//! The cubic barrier between moving elements, the push barrier against colliders, and the
//! stiffness that scales both from the local elastic Hessian and the masses.

use crate::math::{M3, V3};

/// `n^T K n` over the pair's stacked dofs plus the inertia term, along the weighted separation.
/// `local` holds the 3x3 blocks of the elastic Hessian between the pair's vertices.
pub fn contact_stiffness<const N: usize>(
    local: &[[M3; N]; N],
    weight: &[f32; N],
    mass: &[f32; N],
    edge: V3,
    offset: f32,
) -> f32 {
    let gap = edge.norm() - offset;
    let gap2 = gap * gap;
    let max_mass = mass.iter().fold(0.0f32, |m, &v| if v > m { v } else { m });
    let mut dir = [[0.0f32; 3]; N];
    let mut sq = 0.0f32;
    for i in 0..N {
        for d in 0..3 {
            dir[i][d] = weight[i] * edge[d];
            sq += dir[i][d] * dir[i][d];
        }
    }
    normalize_stacked(&mut dir, sq);
    let mut result = 0.0f32;
    for i in 0..N {
        for r in 0..3 {
            let mut product = 0.0f32;
            for j in 0..N {
                for c in 0..3 {
                    product += local[i][j].0[r][c] * dir[j][c];
                }
            }
            result += product * dir[i][r];
        }
    }
    for i in 0..N {
        let m = if mass[i] > 0.0 { mass[i] } else { max_mass };
        let inertia = m / gap2;
        for d in 0..3 {
            result += inertia * dir[i][d] * dir[i][d];
        }
    }
    result
}

/// ppf's guarded normalize over a stacked vector whose squared norm is `sq`.
fn normalize_stacked<const N: usize>(v: &mut [[f32; 3]; N], sq: f32) {
    if sq >= 1.175_494_35e-38 {
        let n = sq.sqrt();
        v.iter_mut().flatten().for_each(|c| *c /= n);
        return;
    }
    let mx = v
        .iter()
        .flatten()
        .fold(0.0f32, |m, c| if c.abs() > m { c.abs() } else { m });
    if !(mx > 0.0) {
        return;
    }
    let acc = v
        .iter()
        .flatten()
        .fold(0.0f32, |s, c| s + (c / mx) * (c / mx));
    let n = acc.sqrt();
    if n > 0.0 {
        v.iter_mut().flatten().for_each(|c| *c = (*c / mx) / n);
    }
}

/// Cubic barrier: gradient along `edge` and its Hessian, both per unit stiffness.
pub fn cubic_edge(edge: V3, ghat: f32, offset: f32) -> (V3, M3) {
    let norm = edge.norm();
    let normal = (1.0 / norm) * edge;
    let g = norm - offset;
    let y = g - ghat;
    let gradient = if y < 0.0 { -2.0 * y * y / ghat } else { 0.0 };
    let curvature = if g - ghat < 0.0 {
        4.0 * (1.0 - g / ghat)
    } else {
        0.0
    };
    (
        normal * gradient,
        (curvature / edge.sq()) * edge.outer(edge),
    )
}

/// Push barrier against a collider: gradient and Hessian per unit stiffness.
pub fn push(signed_distance: f32, normal: V3, ghat: f32) -> (V3, M3) {
    if signed_distance < 0.0 {
        let g = -(signed_distance * signed_distance) / ghat * normal;
        let h = (-2.0 * signed_distance / ghat) * normal.outer(normal);
        (g, h)
    } else {
        (V3::ZERO, M3::ZERO)
    }
}

/// The analytic collider force on one vertex (walls), frictionless: `None` when out of reach.
pub fn analytic(
    local: M3,
    normal: V3,
    signed_distance: f32,
    physical_gap: f32,
    ghat: f32,
    mass: f32,
) -> Option<(V3, M3)> {
    if signed_distance >= 0.0 || physical_gap < 0.0 {
        return None;
    }
    let stiffness = normal.dot(local * normal) + mass / (physical_gap * physical_gap);
    let (g, h) = push(signed_distance, normal, ghat);
    Some((stiffness * g, stiffness * h))
}
