//! Ported from ppf-contact-solver (ZOZO Research, Apache-2.0),
//! crates/ppf-cts-solver/src/driver/pcg.rs (the block-Jacobi path),
//! crates/ppf-cts-solver/src/kernels/solver/block_jacobi.kernel.cpp and
//! crates/ppf-cts-solver/src/kernels/linalg/eigsolve.hpp (symm3x3).
//!
//! Preconditioned conjugate gradients on the Newton system, stopping at the first iterate whose
//! L1 residual falls below `tol` times the starting one.

use crate::math::{M3, V3};
use crate::matrix::System;

/// Jacobi eigen-decomposition of a symmetric 3x3: ascending eigenvalues, eigenvectors as columns.
fn symm3x3(a: M3) -> ([f32; 3], M3) {
    let scale = a.max_abs();
    if scale <= 0.0 {
        return ([0.0; 3], M3::identity());
    }
    let mut d = if scale < 1.175_494_35e-38 {
        (1.0 / (scale * 1.267_650_6e30)) * (1.267_650_6e30 * a)
    } else {
        (1.0 / scale) * a
    };
    for p in 0..3 {
        for q in p + 1..3 {
            let s = 0.5 * (d.0[p][q] + d.0[q][p]);
            d.0[p][q] = s;
            d.0[q][p] = s;
        }
    }
    let mut v = M3::identity();
    for _ in 0..8 {
        for p in 0..2 {
            for q in p + 1..3 {
                let apq = d.0[p][q];
                if apq.abs() > 1.0e-20 {
                    let app = d.0[p][p];
                    let aqq = d.0[q][q];
                    let theta = 0.5 * (aqq - app) / apq;
                    let sign = if theta >= 0.0 { 1.0 } else { -1.0 };
                    let t = sign / (theta.abs() + (theta * theta + 1.0).sqrt());
                    let c = 1.0 / (t * t + 1.0).sqrt();
                    let s = t * c;
                    for k in 0..3 {
                        let (dkp, dkq) = (d.0[k][p], d.0[k][q]);
                        d.0[k][p] = c * dkp - s * dkq;
                        d.0[k][q] = s * dkp + c * dkq;
                    }
                    for k in 0..3 {
                        let (dpk, dqk) = (d.0[p][k], d.0[q][k]);
                        d.0[p][k] = c * dpk - s * dqk;
                        d.0[q][k] = s * dpk + c * dqk;
                    }
                    for k in 0..3 {
                        let (vkp, vkq) = (v.0[k][p], v.0[k][q]);
                        v.0[k][p] = c * vkp - s * vkq;
                        v.0[k][q] = s * vkp + c * vkq;
                    }
                }
            }
        }
    }
    let mut ev = [scale * d.0[0][0], scale * d.0[1][1], scale * d.0[2][2]];
    for i in 0..2 {
        let mut smallest = i;
        for j in i + 1..3 {
            if ev[j] < ev[smallest] {
                smallest = j;
            }
        }
        if smallest != i {
            ev.swap(i, smallest);
            for k in 0..3 {
                let t = v.0[k][i];
                v.0[k][i] = v.0[k][smallest];
                v.0[k][smallest] = t;
            }
        }
    }
    (ev, v)
}

/// The inverse of a diagonal block through its eigenvalues, floored at `1e-6` of the largest.
fn block_inverse(m: M3) -> Result<M3, String> {
    let mut sym = m;
    for a in 0..3 {
        for b in a + 1..3 {
            let s = 0.5 * (m.0[a][b] + m.0[b][a]);
            sym.0[a][b] = s;
            sym.0[b][a] = s;
        }
    }
    let (lambda, q) = symm3x3(sym);
    let lmax = lambda[0].max(lambda[1].max(lambda[2]));
    if !(m.0.iter().flatten().all(|c| c.is_finite()) && lmax.is_finite() && lmax > 0.0) {
        return Err("the Newton system has a block that is not positive".into());
    }
    let floor = lmax * 1.0e-6;
    let mut inv = M3::ZERO;
    for k in 0..3 {
        let il = 1.0 / lambda[k].max(floor);
        let (q0, q1, q2) = (q.0[0][k], q.0[1][k], q.0[2][k]);
        inv.0[0][0] += il * q0 * q0;
        inv.0[0][1] += il * q0 * q1;
        inv.0[0][2] += il * q0 * q2;
        inv.0[1][1] += il * q1 * q1;
        inv.0[1][2] += il * q1 * q2;
        inv.0[2][2] += il * q2 * q2;
    }
    inv.0[1][0] = inv.0[0][1];
    inv.0[2][0] = inv.0[0][2];
    inv.0[2][1] = inv.0[1][2];
    Ok(inv)
}

fn dot(a: &[V3], b: &[V3]) -> f32 {
    a.iter().zip(b).fold(0.0, |s, (x, y)| s + x.dot(*y))
}

fn l1(a: &[V3]) -> f32 {
    a.iter()
        .fold(0.0, |s, v| s + v[0].abs() + v[1].abs() + v[2].abs())
}

/// An early stop for a solve whose direction the line search is expected to cut (ppf's
/// `cut_solve.rs`): `bound` holds each row's `dt^2 / mass` (1 on a prescribed row), so that
/// `r . bound r` bounds the model decrease the iterate still misses, and `start`, when given,
/// is where the solve starts instead of the seed.
pub struct Early<'a> {
    pub bound: &'a [f32],
    pub start: Option<&'a [V3]>,
}

/// The most of the direction's energy an early-stopped solve may still miss, as a fraction of
/// what it holds.
const MISSED_ENERGY_RATIO: f32 = 0.1;
/// Iterations between two looks at the early stop's bound.
const LOOK_STRIDE: u32 = 4;

/// Solves `A x = b` from the seed in `x`; answers the iteration count and whether it stopped
/// early (`early`: on the bound, or at `tol` from a carried start, which is not a solve from the
/// seed and is never taken whole).
pub fn solve(
    a: &System,
    b: &[V3],
    x: &mut [V3],
    tol: f32,
    max_iter: u32,
    early: Option<Early>,
) -> Result<(u32, bool), String> {
    let n = b.len();
    let minv = (0..n)
        .map(|i| block_inverse(a.diagonal(i)))
        .collect::<Result<Vec<_>, _>>()?;
    let mut ap = vec![V3::ZERO; n];
    a.apply(x, &mut ap);
    let mut r: Vec<V3> = (0..n).map(|i| b[i] - ap[i]).collect();
    let err0 = l1(&r);
    if err0 == 0.0 {
        return Ok((0, false));
    }
    // The model's decrease is counted from the seed: `x . (b + r)` there.
    let held_at_seed = early.as_ref().map_or(0.0, |_| held(x, b, &r));
    let carried = early.as_ref().and_then(|e| e.start).is_some();
    if let Some(start) = early.as_ref().and_then(|e| e.start) {
        x.copy_from_slice(start);
        a.apply(x, &mut ap);
        for i in 0..n {
            r[i] = b[i] - ap[i];
        }
    }
    let mut z: Vec<V3> = (0..n).map(|i| minv[i] * r[i]).collect();
    let mut p = z.clone();
    let mut rz0 = dot(&r, &z);
    if !(rz0 > 0.0) {
        return Err("the preconditioner is not positive definite".into());
    }
    for iter in 1..=max_iter {
        a.apply(&p, &mut ap);
        let pap = dot(&p, &ap);
        if !(pap > 0.0) {
            return Err("the Newton system is not positive definite".into());
        }
        let alpha = rz0 / pap;
        for i in 0..n {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        if l1(&r) / err0 < tol {
            return Ok((iter, carried));
        }
        if let Some(e) = early.as_ref().filter(|_| iter % LOOK_STRIDE == 0) {
            let gained = held(x, b, &r) - held_at_seed;
            let missing = (0..n).fold(0.0, |s, i| s + e.bound[i] * r[i].sq());
            if gained > 0.0 && missing > 0.0 && missing <= MISSED_ENERGY_RATIO * gained {
                return Ok((iter, true));
            }
        }
        for i in 0..n {
            z[i] = minv[i] * r[i];
        }
        let rz1 = dot(&r, &z);
        let beta = rz1 / rz0;
        for i in 0..n {
            p[i] = z[i] + beta * p[i];
        }
        rz0 = rz1;
    }
    Err(format!("PCG did not converge in {max_iter} iterations"))
}

/// Twice the quadratic model's decrease from zero to `x`, whose residual is `r`.
fn held(x: &[V3], b: &[V3], r: &[V3]) -> f32 {
    (0..x.len()).fold(0.0, |s, i| s + x[i].dot(b[i] + r[i]))
}
