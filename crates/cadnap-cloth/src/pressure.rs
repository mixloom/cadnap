//! Ported from ppf-contact-solver (ZOZO Research, Apache-2.0),
//! crates/ppf-cts-solver/src/kernels/energy/model/face_pressure.kernel.cpp,
//! crates/ppf-cts-solver/src/kernels/energy/face_force.kernel.cpp (`face_pressure_force_hessian`),
//! crates/ppf-cts-solver/src/kernels/utility/svd3x3.kernel.cpp and
//! crates/ppf-cts-solver/src/kernels/linalg/eigsolve.hpp (`symm3x3`).
//!
//! Pressure inside a closed shell: each face's share `-p/6 x0 . (x1 x x2)` of `-p` times the
//! enclosed volume, with a positive semi-definite part of its Hessian.

use crate::math::{M3, V3};

fn det(m: M3) -> f32 {
    let a = m.0;
    a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
}

/// One-sided Jacobi SVD, singular values ascending: `a = u diag(sigma) v^T`.
fn svd(input: M3) -> (M3, V3, M3) {
    let mut a = input.0;
    let mut v = M3::identity().0;
    for _ in 0..5 {
        for p in 0..3 {
            for q in p + 1..3 {
                let (mut aa, mut bb, mut gamma) = (0.0f32, 0.0f32, 0.0f32);
                for row in &a {
                    aa += row[p] * row[p];
                    bb += row[q] * row[q];
                    gamma += row[p] * row[q];
                }
                let zeta = (bb - aa) / (2.0 * gamma);
                let t = if gamma == 0.0 {
                    0.0
                } else {
                    zeta.signum() / (zeta.abs() + (1.0 + zeta * zeta).sqrt())
                };
                let cosine = 1.0 / (1.0 + t * t).sqrt();
                let sine = cosine * t;
                for m in [&mut a, &mut v] {
                    for row in m.iter_mut() {
                        let (rp, rq) = (row[p], row[q]);
                        row[p] = cosine * rp - sine * rq;
                        row[q] = sine * rp + cosine * rq;
                    }
                }
            }
        }
    }
    let mut value = [0.0f32; 3];
    let mut unit = [[0.0f32; 3]; 3];
    for c in 0..3 {
        let norm = (a[0][c] * a[0][c] + a[1][c] * a[1][c] + a[2][c] * a[2][c]).sqrt();
        value[c] = norm;
        let inverse = if norm > 0.0 { 1.0 / norm } else { 0.0 };
        for r in 0..3 {
            unit[r][c] = a[r][c] * inverse;
        }
    }
    let mut index = [0, 1, 2];
    for i in 0..3 {
        for j in i + 1..3 {
            if value[index[j]] < value[index[i]] {
                index.swap(i, j);
            }
        }
    }
    let u = M3(std::array::from_fn(|r| {
        std::array::from_fn(|c| unit[r][index[c]])
    }));
    let v = M3(std::array::from_fn(|r| {
        std::array::from_fn(|c| v[r][index[c]])
    }));
    (u, V3(index.map(|i| value[i])), v)
}

/// `svd` with both factors rotations: the smallest singular value takes the sign.
fn svd_rotation(input: M3) -> (M3, V3, M3) {
    let (mut u, mut sigma, mut v) = svd(input);
    let (du, dv) = (det(u), det(v));
    let mut min = 0;
    if sigma[1] < sigma[min] {
        min = 1;
    }
    if sigma[2] < sigma[min] {
        min = 2;
    }
    if (du < 0.0 && dv > 0.0) || (du > 0.0 && dv < 0.0) {
        let flip = if du < 0.0 { &mut u } else { &mut v };
        for row in flip.0.iter_mut() {
            row[min] = -row[min];
        }
        sigma[min] = -sigma[min];
    }
    (u, sigma, v)
}

/// Cyclic Jacobi eigen-decomposition of a symmetric matrix, eigenvalues ascending.
fn eigen(a: M3) -> (V3, M3) {
    let scale = a.max_abs();
    if scale <= 0.0 {
        return (V3::ZERO, M3::identity());
    }
    let mut d = ((1.0 / scale) * a).0;
    for p in 0..3 {
        for q in p + 1..3 {
            let s = 0.5 * (d[p][q] + d[q][p]);
            d[p][q] = s;
            d[q][p] = s;
        }
    }
    let mut v = M3::identity().0;
    for _ in 0..8 {
        for p in 0..2 {
            for q in p + 1..3 {
                let apq = d[p][q];
                if apq.abs() <= 1e-20 {
                    continue;
                }
                let theta = 0.5 * (d[q][q] - d[p][p]) / apq;
                let sign = if theta >= 0.0 { 1.0 } else { -1.0 };
                let t = sign / (theta.abs() + (theta * theta + 1.0).sqrt());
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for row in d.iter_mut().chain(v.iter_mut()) {
                    let (kp, kq) = (row[p], row[q]);
                    row[p] = c * kp - s * kq;
                    row[q] = s * kp + c * kq;
                }
                let (rp, rq) = (d[p], d[q]);
                for k in 0..3 {
                    d[p][k] = c * rp[k] - s * rq[k];
                    d[q][k] = s * rp[k] + c * rq[k];
                }
            }
        }
    }
    let mut value = [scale * d[0][0], scale * d[1][1], scale * d[2][2]];
    for i in 0..2 {
        let mut smallest = i;
        for j in i + 1..3 {
            if value[j] < value[smallest] {
                smallest = j;
            }
        }
        if smallest != i {
            value.swap(i, smallest);
            for row in v.iter_mut() {
                row.swap(i, smallest);
            }
        }
    }
    (V3(value), M3(v))
}

/// One face's pressure gradient per vertex and Hessian blocks per vertex pair.
pub fn force_hessian(x: [V3; 3], pressure: f32) -> ([V3; 3], [[M3; 3]; 3]) {
    let v0 = x[0];
    let (e1, e2) = (x[1] - x[0], x[2] - x[0]);
    let c = -pressure / 6.0;
    let gradient = [
        c * (e1.cross(e2) + (e1 - e2).cross(v0)),
        c * e2.cross(v0),
        c * v0.cross(e1),
    ];
    let (u, sigma, v) = svd_rotation(M3::from_cols(v0, v0 + e1, v0 + e2));
    let (s0, s1, s2) = (sigma[0], sigma[1], sigma[2]);
    let (values, vectors) = eigen(M3([[0.0, s2, s1], [s2, 0.0, s0], [s1, s0, 0.0]]));
    let c = pressure / 6.0;
    let mut hessian = [[M3::ZERO; 3]; 3];
    let mut add = |weight: f32, col: [V3; 3]| {
        for a in 0..3 {
            for b in 0..3 {
                hessian[a][b] += weight * col[a].outer(col[b]);
            }
        }
    };
    for (i, j, s) in [(1, 0, s2), (2, 0, s1), (2, 1, s0)] {
        let weight = c * s;
        if weight > 0.0 {
            let (ui, uj) = (u.col(i), u.col(j));
            let r = 0.707_106_77;
            add(
                weight,
                std::array::from_fn(|k| r * (v.0[k][j] * ui + v.0[k][i] * uj)),
            );
        }
    }
    for mode in 0..3 {
        if values[mode] < -1e-12 {
            let weight = c * values[mode].abs();
            if weight > 0.0 {
                let abc = vectors.col(mode);
                add(
                    weight,
                    std::array::from_fn(|k| {
                        abc[0] * v.0[k][0] * u.col(0)
                            + abc[1] * v.0[k][1] * u.col(1)
                            + abc[2] * v.0[k][2] * u.col(2)
                    }),
                );
            }
        }
    }
    (gradient, hessian)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The gradient is minus `p` times the enclosed volume's, and the Hessian part is positive
    /// semi-definite: on a closed tetrahedron, summed over faces.
    #[test]
    fn pressure_pushes_out_with_a_psd_hessian() {
        let x = [
            V3::new(0.1, 0.2, 0.3),
            V3::new(1.1, 0.2, 0.3),
            V3::new(0.1, 1.2, 0.3),
            V3::new(0.1, 0.2, 1.3),
        ];
        let faces = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]];
        let mut g = [V3::ZERO; 4];
        for f in faces {
            let (fg, fh) = force_hessian(f.map(|i| x[i]), 2.0);
            for a in 0..3 {
                g[f[a]] += fg[a];
                for b in 0..3 {
                    let h = fh[a][b];
                    if a == b {
                        let d = h.0;
                        assert!(d[0][0] >= 0.0 && d[1][1] >= 0.0 && d[2][2] >= 0.0);
                    }
                }
            }
        }
        // d(volume)/d(x3) of this tetrahedron is (0, 0, 1/6): pressure 2 pulls with -1/3.
        assert!(
            (g[3] - V3::new(0.0, 0.0, -1.0 / 3.0)).norm() < 1e-5,
            "{:?}",
            g[3]
        );
        let total = g.iter().fold(V3::ZERO, |s, &v| s + v);
        assert!(total.norm() < 1e-5);
    }
}
