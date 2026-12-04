//! Ported from ppf-contact-solver (ZOZO Research, Apache-2.0),
//! crates/ppf-cts-solver/src/kernels/energy/model/baraffwitkin.hpp,
//! crates/ppf-cts-solver/src/kernels/utility/face_convert.kernel.cpp and
//! crates/ppf-cts-solver/src/kernels/energy/face_force.kernel.cpp.
//!
//! Baraff-Witkin stretch and shear on one triangle, scaled by the triangle's mass.

use crate::math::{M2, M3, V3};

type M6 = [[f32; 6]; 6];

/// The membrane force (one vector per corner) and 3x3 Hessian blocks of a face.
pub fn face_force_hessian(
    x: [V3; 3],
    inv_rest: M2,
    mu: f32,
    lambda: f32,
    mass: f32,
) -> ([V3; 3], [[M3; 3]; 3]) {
    let e1 = x[1] - x[0];
    let e2 = x[2] - x[0];
    let r = inv_rest.0;
    // F = [e1 e2] * inv_rest, as two columns.
    let fu = e1 * r[0][0] + e2 * r[1][0];
    let fv = e1 * r[0][1] + e2 * r[1][1];
    let (su, sv) = stretch_gradient(fu, fv, mu);
    let (hu, hv) = shear_gradient(fu, fv, lambda);
    let gu = su + hu;
    let gv = sv + hv;
    let hs = stretch_hessian(fu, fv, mu);
    let hh = shear_hessian(fu, fv, lambda);
    let h: M6 = std::array::from_fn(|i| std::array::from_fn(|j| hs[i][j] + hh[i][j]));
    let g = [
        [-r[0][0] - r[1][0], -r[0][1] - r[1][1]],
        [r[0][0], r[0][1]],
        [r[1][0], r[1][1]],
    ];
    let force: [V3; 3] = std::array::from_fn(|a| mass * (gu * g[a][0] + gv * g[a][1]));
    let hess = std::array::from_fn(|a| {
        std::array::from_fn(|b| {
            let mut block = M3::ZERO;
            for d in 0..2 {
                for e in 0..2 {
                    let w = g[a][d] * g[b][e];
                    for i in 0..3 {
                        for j in 0..3 {
                            block.0[i][j] += w * h[3 * d + i][3 * e + j];
                        }
                    }
                }
            }
            mass * block
        })
    });
    (force, hess)
}

fn stretch_gradient(fu: V3, fv: V3, mu: f32) -> (V3, V3) {
    let nu = fu.norm();
    let nv = fv.norm();
    (
        mu * (fu * (nu - 1.0) * (1.0 / nu)),
        mu * (fv * (nv - 1.0) * (1.0 / nv)),
    )
}

/// One column's 3x3 stretch block: eigen-decomposed and clamped to PSD.
fn stretch_block(f: V3) -> M3 {
    let n = f.norm();
    let q1 = f;
    let c1 = V3::new(f[2], 0.0, -f[0]).cross(q1);
    let c2 = V3::new(0.0, f[2], -f[1]).cross(q1);
    let c3 = V3::new(f[1], -f[0], 0.0).cross(q1);
    let q2 = pick(c1, c2, c3);
    let q3 = q1.cross(q2).normalized();
    let q1 = q1.normalized();
    let q2 = q2.normalized();
    let l2 = (1.0 - 1.0 / n).max(0.0);
    q1.outer(q1) + l2 * q2.outer(q2) + l2 * q3.outer(q3)
}

/// The candidate with the largest squared norm, ties going to the last (as ppf picks).
fn pick<T: Copy + Sq>(a: T, b: T, c: T) -> T {
    let (na, nb, nc) = (a.sq(), b.sq(), c.sq());
    if na > nb && na > nc {
        a
    } else if nb > na && nb > nc {
        b
    } else {
        c
    }
}

trait Sq {
    fn sq(self) -> f32;
}
impl Sq for V3 {
    fn sq(self) -> f32 {
        V3::sq(self)
    }
}
impl Sq for [f32; 6] {
    fn sq(self) -> f32 {
        dot6(self, self)
    }
}

fn stretch_hessian(fu: V3, fv: V3, mu: f32) -> M6 {
    let h1 = stretch_block(fu);
    let h2 = stretch_block(fv);
    let mut h = [[0.0; 6]; 6];
    for i in 0..3 {
        for j in 0..3 {
            h[i][j] = mu * h1.0[i][j];
            h[3 + i][3 + j] = mu * h2.0[i][j];
        }
    }
    h
}

fn shear_gradient(fu: V3, fv: V3, lmd: f32) -> (V3, V3) {
    let w = fu.dot(fv);
    (lmd * (w * fv), lmd * (w * fu))
}

fn dot6(a: [f32; 6], b: [f32; 6]) -> f32 {
    (0..6).fold(0.0, |s, i| s + a[i] * b[i])
}
fn axpy6(terms: &[(f32, [f32; 6])]) -> [f32; 6] {
    std::array::from_fn(|i| terms.iter().fold(0.0, |s, (a, v)| s + a * v[i]))
}
fn normalized6(v: [f32; 6]) -> [f32; 6] {
    let sq = dot6(v, v);
    if sq >= 1.175_494_35e-38 {
        let n = sq.sqrt();
        return v.map(|c| c / n);
    }
    let mx = v
        .iter()
        .fold(0.0f32, |m, c| if c.abs() > m { c.abs() } else { m });
    if !(mx > 0.0) {
        return v;
    }
    let q = v.map(|c| c / mx);
    let n = dot6(q, q).sqrt();
    if n > 0.0 {
        q.map(|c| c / n)
    } else {
        v
    }
}

fn shear_hessian(fu: V3, fv: V3, lmd: f32) -> M6 {
    let i6 = fu.dot(fv);
    let i2 = fu.sq() + fv.sq();
    let g = [fv[0], fv[1], fv[2], fu[0], fu[1], fu[2]];
    let hg = [fu[0], fu[1], fu[2], fv[0], fv[1], fv[2]];
    let root = (i2 * i2 + 12.0 * i6 * i6).sqrt();
    let lmd0 = i2 + root;
    let q0 = axpy6(&[(2.0 * i6, hg), (lmd0, g)]);
    let (z, lmd12, w1, w2, w3);
    if i6 > 0.0 {
        z = q0;
        lmd12 = 2.0 * i6;
        w1 = [1.0, 1.0, 0.0, 0.0, 0.0, 0.0];
        w2 = [0.0, 0.0, 1.0, 1.0, 0.0, 0.0];
        w3 = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0];
    } else {
        lmd12 = -2.0 * i6;
        z = axpy6(&[(2.0 * i6, hg), (i2 - root, g)]);
        w1 = [1.0, -1.0, 0.0, 0.0, 0.0, 0.0];
        w2 = [0.0, 0.0, 1.0, -1.0, 0.0, 0.0];
        w3 = [0.0, 0.0, 0.0, 0.0, 1.0, -1.0];
    }
    let (a1, a2, a3) = (dot6(z, w1), dot6(z, w2), dot6(z, w3));
    let q1 = pick(
        axpy6(&[(a3, w1), (a3, w2), (-(a1 - a2), w3)]),
        axpy6(&[(a2, w1), (-(a1 - a3), w2), (a2, w3)]),
        axpy6(&[(-(a2 - a3), w1), (a1, w2), (a1, w3)]),
    );
    let (b1, b2, b3) = (dot6(q1, w1), dot6(q1, w2), dot6(q1, w3));
    let a_1 = M2([[a2, a3], [b2, b3]]);
    let a_2 = M2([[a3, a1], [b3, b1]]);
    let a_3 = M2([[a1, a2], [b1, b2]]);
    let adj = |m: M2, r: [f32; 2]| {
        let a = [[m.0[1][1], -m.0[0][1]], [-m.0[1][0], m.0[0][0]]];
        [
            a[0][0] * r[0] + a[0][1] * r[1],
            a[1][0] * r[0] + a[1][1] * r[1],
        ]
    };
    let c45 = adj(a_3, [-a3, -b3]);
    let c56 = adj(a_1, [-a1, -b1]);
    let c64 = adj(a_2, [-a2, -b2]);
    let q2 = pick(
        axpy6(&[(c45[0], w1), (c45[1], w2), (a_3.det(), w3)]),
        axpy6(&[(a_1.det(), w1), (c56[0], w2), (c56[1], w3)]),
        axpy6(&[(c64[1], w1), (a_2.det(), w2), (c64[0], w3)]),
    );
    let q0 = normalized6(q0);
    let q1 = normalized6(q1);
    let q2 = normalized6(q2);
    let (l0, l12) = (lmd0.max(0.0), lmd12.max(0.0));
    std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            0.5 * lmd * (l0 * (q0[i] * q0[j]) + l12 * (q1[i] * q1[j]) + l12 * (q2[i] * q2[j]))
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    // The force must be the gradient of mass·(μ/2·Σ(|F col| - 1)² + λ/2·(Fu·Fv)²).
    #[test]
    fn force_is_the_energy_gradient() {
        let inv_rest = M2([[12.0, -3.0], [0.0, 9.0]]);
        let (mu, lambda, mass) = (2000.0, 3000.0, 2e-4);
        let x = [
            V3::new(0.0, 0.0, 0.0),
            V3::new(0.09, 0.01, 0.0),
            V3::new(0.03, 0.02, 0.11),
        ];
        let energy = |x: [V3; 3]| {
            let (e1, e2) = (x[1] - x[0], x[2] - x[0]);
            let r = inv_rest.0;
            let fu = e1 * r[0][0] + e2 * r[1][0];
            let fv = e1 * r[0][1] + e2 * r[1][1];
            let s = |f: V3| (f64::from(f.norm()) - 1.0).powi(2);
            f64::from(mass)
                * (0.5 * f64::from(mu) * (s(fu) + s(fv))
                    + 0.5 * f64::from(lambda) * f64::from(fu.dot(fv)).powi(2))
        };
        let (force, _) = face_force_hessian(x, inv_rest, mu, lambda, mass);
        let h = 1e-4;
        for v in 0..3 {
            for d in 0..3 {
                let (mut a, mut b) = (x, x);
                a[v].0[d] += h;
                b[v].0[d] -= h;
                let fd = (energy(a) - energy(b)) / (2.0 * f64::from(h));
                assert!(
                    (fd - f64::from(force[v][d])).abs() < 1e-2 * (1e-3 + fd.abs()),
                    "vertex {v} axis {d}: {fd} vs {}",
                    force[v][d]
                );
            }
        }
    }
}
