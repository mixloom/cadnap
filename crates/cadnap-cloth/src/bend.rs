//! Ported from ppf-contact-solver (ZOZO Research, Apache-2.0),
//! crates/ppf-cts-solver/src/kernels/energy/model/shell_bend.kernel.cpp,
//! crates/ppf-cts-solver/src/kernels/energy/model/shell_bend_stiffness.kernel.cpp and
//! crates/ppf-cts-solver/src/kernels/linalg/eigsolve.hpp (psd_project_symmetric).
//!
//! Isotropic dihedral bending on one hinge with its analytic, PSD Hessian.

use crate::math::{M3, V3};

pub type M12 = [[f32; 12]; 12];

/// Mean mass per area over the hinge's four vertices (mesh order).
pub fn areal_density(mass: [f32; 4], area: [f32; 4]) -> f32 {
    let (mut sum, mut count) = (0.0f32, 0);
    for k in 0..4 {
        if area[k] > 0.0 {
            sum += mass[k] / area[k];
            count += 1;
        }
    }
    if count > 0 {
        sum / count as f32
    } else {
        sum
    }
}

pub fn stiffness(bend: f32, length: f32, area: f32, areal_density: f32) -> f32 {
    const BEND_SCALE: f32 = 1.28e-5;
    if area > 1e-12 {
        BEND_SCALE * bend * (length * length / area) * areal_density
    } else {
        0.0
    }
}

fn angle(v0: V3, v1: V3, v2: V3, v3: V3) -> f32 {
    let normal1 = (v1 - v0).cross(v2 - v0);
    let normal2 = (v2 - v3).cross(v1 - v3);
    let shared = v1 - v2;
    let edge_norm = shared.norm();
    if edge_norm <= 0.0 {
        return 0.0;
    }
    libm::atan2f(
        normal2.cross(normal1).dot(shared) / edge_norm,
        normal1.dot(normal2),
    )
}

/// The angle's gradient; ppf names the arguments (v2, v0, v1, v3).
fn angle_gradient(v2: V3, v0: V3, v1: V3, v3: V3) -> Option<[V3; 4]> {
    let edge0 = v1 - v0;
    let edge1 = v2 - v0;
    let edge2 = v3 - v0;
    let edge3 = v2 - v1;
    let edge4 = v3 - v1;
    let normal1 = edge0.cross(edge1);
    let normal2 = edge2.cross(edge0);
    let n1 = normal1.sq();
    let n2 = normal2.sq();
    let en = edge0.norm();
    if n1 <= 0.0 || n2 <= 0.0 || en <= 0.0 {
        return None;
    }
    Some([
        -(en / n1) * normal1,
        -(edge0.dot(edge3) / (en * n1)) * normal1 - (edge0.dot(edge4) / (en * n2)) * normal2,
        (edge0.dot(edge1) / (en * n1)) * normal1 + (edge0.dot(edge2) / (en * n2)) * normal2,
        -(en / n2) * normal2,
    ])
}

fn accumulate_mode(
    ev: f32,
    qa: V3,
    qb: V3,
    m0: M3,
    m1: M3,
    e2t: M3,
    e3t: M3,
    proj: M3,
    h: &mut M12,
) {
    if ev <= 0.0 {
        return;
    }
    let ns = qa.dot(qa) + qb.dot(qb);
    if ns <= 1.0e-20 {
        return;
    }
    let b0 = m0 * qa + m1 * qb;
    let b1 = e2t * qa + e3t * qb;
    let b2 = proj * qa;
    let b3 = proj * qb;
    let mut v = [0.0f32; 12];
    for c in 0..3 {
        v[c] = b0[c];
        v[3 + c] = b1[c];
        v[6 + c] = b2[c];
        v[9 + c] = b3[c];
    }
    let scale = ev / ns;
    for r in 0..12 {
        for c in 0..12 {
            h[r][c] += scale * v[r] * v[c];
        }
    }
}

fn div_v(v: V3, d: f32) -> V3 {
    V3::new(v[0] / d, v[1] / d, v[2] / d)
}

/// Force (energy gradient, one column per vertex) and Hessian of the unit-stiffness hinge energy
/// at `x` = the hinge's vertices in ppf's (2, 1, 0, 3) order. None when the hinge is degenerate.
/// `moved`: whether any of the four vertices has left its rest position (see the flat case).
pub fn force_hessian(x: [V3; 4], rest_angle: f32, moved: bool) -> Option<([V3; 4], M12)> {
    let [x0, x1, x2, x3] = x;
    let ang = angle(x0, x1, x2, x3);
    let grad = angle_gradient(x0, x1, x2, x3)?;
    let force = grad.map(|g| (ang - rest_angle) * g);
    let mut hessian = [[0.0f32; 12]; 12];
    let y1 = x1 - x2;
    let y2 = x0 - x2;
    let y3 = x3 - x2;
    let y1n = y1.norm();
    if y1n <= 1.0e-9 {
        return Some((force, hessian));
    }
    let tangent = div_v(y1, y1n);
    let proj = M3::identity() - tangent.outer(tangent);
    let z0 = y2 - tangent * tangent.dot(y2);
    let z1 = y3 - tangent * tangent.dot(y3);
    let z0n = z0.norm();
    let z1n = z1.norm();
    let bc = z0.cross(z1);
    let bcn = bc.norm();
    if z0n <= 1.0e-9 || z1n <= 1.0e-9 {
        return Some((force, hessian));
    }
    // A flat hinge has no binormal of its own: ppf takes it from rounding noise in z0 x z1. That
    // is exactly zero on the input mesh, so no Hessian, and out of plane once the sheet has moved,
    // which puts the binormal along the edge. Without FMA the port's noise is often exactly zero
    // where ppf's is not, so a moved flat hinge takes that limit explicitly.
    let flat = bcn <= 1.0e-9 * z0n * z1n;
    if flat && !moved {
        return Some((force, hessian));
    }
    let binormal = if flat { tangent } else { div_v(bc, bcn) };
    let geometry_sign = if binormal.dot(tangent) >= 0.0 {
        1.0
    } else {
        -1.0
    };
    let angle_difference = ang - rest_angle;
    let mut paper = [[0.0f32; 12]; 12];
    let e0p = z0.cross(binormal);
    let e1p = z1.cross(binormal);
    let sad = -geometry_sign * angle_difference;
    let gamma = (z1n * z1n) / (z0n * z0n);
    let gm = gamma - 1.0;
    let gp = gamma + 1.0;
    let radical = (4.0 * sad * sad * (gm / gp) * (gm / gp) + 1.0).sqrt();
    let root_minus = (2.0 * (2.0 * sad * sad + 1.0 - radical)).max(0.0).sqrt();
    let root_plus = (2.0 * (2.0 * sad * sad + 1.0 + radical)).max(0.0).sqrt();
    let length_hessian = 1.0 / (z0n * z0n) + 1.0 / (z1n * z1n);
    let coupling = (4.0 * sad) / gp;
    let eta2 = (-(1.0 / y1n)) * (tangent.dot(y2) * proj + tangent.outer(z0));
    let eta3 = (-(1.0 / y1n)) * (tangent.dot(y3) * proj + tangent.outer(z1));
    let e2t = eta2.transpose();
    let e3t = eta3.transpose();
    let map0 = -e2t - proj;
    let map1 = -e3t - proj;
    let radical_sign = [-1.0f32, -1.0, 1.0, 1.0];
    let root = [root_minus, root_minus, root_plus, root_plus];
    let root_sign = [-1.0f32, 1.0, -1.0, 1.0];
    for m in 0..4 {
        let rv = root[m];
        let a = sad * ((gm * gm) / gp + radical_sign[m] * gp * radical + root_sign[m] * gm * rv);
        let b = -0.5 * gamma * rv * rv + 2.0 * sad * sad
            - root_sign[m] * 0.5 * (gm + radical_sign[m] * gp * radical) * rv;
        let d = 1.0 + radical_sign[m] * radical + root_sign[m] * rv;
        accumulate_mode(
            0.25 * length_hessian * d,
            a * z0 + b * e0p,
            coupling * z1 + d * e1p,
            map0,
            map1,
            e2t,
            e3t,
            proj,
            &mut paper,
        );
    }
    let cosine = z0.dot(z1) / (z0n * z1n);
    let sine = bcn / (z0n * z1n);
    let beta = (z1n / z0n - z0n / z1n) * cosine;
    let alpha = 0.5 * (-beta + (beta * beta + 4.0).sqrt());
    let isa = if flat { 0.0 } else { sad / sine };
    accumulate_mode(
        isa * (cosine / (z1n * z1n) - alpha / (z0n * z1n)),
        alpha * binormal,
        binormal,
        map0,
        map1,
        e2t,
        e3t,
        proj,
        &mut paper,
    );
    accumulate_mode(
        isa * (cosine / (z1n * z1n) + 1.0 / (alpha * z0n * z1n)),
        binormal,
        (-alpha) * binormal,
        map0,
        map1,
        e2t,
        e3t,
        proj,
        &mut paper,
    );
    let tau0 = div_v(z0, z0n);
    let tau1 = div_v(z1, z1n);
    let tau1p = tau1.cross(binormal);
    let a0 = tangent.dot(y2) / (y1n * z0n);
    let a1 = tangent.dot(y3) / (y1n * z1n);
    let c0 = 1.0 / z0n;
    let c1 = 1.0 / z1n;
    let kappa0 = -((4.0 * tau0.dot(tau1p)) / (y1n * y1n));
    let kappa1 = (2.0 * tau0.dot(tau1p)) / y1n;
    let ts = tau0 + tau1;
    let td = tau0 - tau1;
    let mut basis = [[0.0f32; 12]; 4];
    for c in 0..3 {
        basis[0][c] = ts[c];
        basis[0][3 + c] = -ts[c];
        basis[1][c] = td[c];
        basis[1][3 + c] = -td[c];
        basis[2][c] = (-a1 - a0 + c1 + c0) * tangent[c];
        basis[2][3 + c] = (a1 + a0) * tangent[c];
        basis[2][6 + c] = -c0 * tangent[c];
        basis[2][9 + c] = -c1 * tangent[c];
        basis[3][c] = (-a1 + a0 + c1 - c0) * tangent[c];
        basis[3][3 + c] = (a1 - a0) * tangent[c];
        basis[3][6 + c] = c0 * tangent[c];
        basis[3][9 + c] = -c1 * tangent[c];
    }
    let mut gd = [0.0f32; 4];
    for r in 0..4 {
        let mut sum = 0.0f32;
        for e in 0..12 {
            sum += basis[r][e] * basis[r][e];
        }
        gd[r] = sum;
    }
    let mut g23 = 0.0f32;
    for e in 0..12 {
        g23 += basis[2][e] * basis[3][e];
    }
    let det23 = gd[2] * gd[3] - g23 * g23;
    if gd[0] > 1.0e-5 && gd[1] > 1.0e-5 && det23 > 1.0e-6 * gd[2] * gd[3] {
        let w = -angle_difference * geometry_sign;
        let mut en = [[0.0f32; 4]; 4];
        en[0][0] = w * (-kappa0 * gd[0]);
        en[1][1] = w * (kappa0 * gd[1]);
        en[0][2] = w * (kappa1 * gd[2]);
        en[2][0] = en[0][2];
        en[0][3] = w * (kappa1 * g23);
        en[3][0] = en[0][3];
        en[1][2] = w * (kappa1 * g23);
        en[2][1] = en[1][2];
        en[1][3] = w * (kappa1 * gd[3]);
        en[3][1] = en[1][3];
        let mut li = [[0.0f32; 4]; 4];
        li[0][0] = 1.0 / gd[0].sqrt();
        li[1][1] = 1.0 / gd[1].sqrt();
        let l22 = gd[2].sqrt();
        let l32 = g23 / l22;
        let l33 = (gd[3] - l32 * l32).max(1.0e-30).sqrt();
        li[2][2] = 1.0 / l22;
        li[3][3] = 1.0 / l33;
        li[3][2] = -(l32 / (l22 * l33));
        let le = mat4(|r, c| (0..4).fold(0.0, |s, i| s + li[r][i] * en[i][c]));
        let mut sym = mat4(|r, c| (0..4).fold(0.0, |s, i| s + le[r][i] * li[c][i]));
        psd_project_symmetric(&mut sym, 0.0);
        let lts = mat4(|r, c| (0..4).fold(0.0, |s, i| s + li[i][r] * sym[i][c]));
        let core = mat4(|r, c| (0..4).fold(0.0, |s, i| s + lts[r][i] * li[i][c]));
        let mut bc = [[0.0f32; 4]; 12];
        for e in 0..12 {
            for c in 0..4 {
                bc[e][c] = (0..4).fold(0.0, |s, r| s + basis[r][e] * core[r][c]);
            }
        }
        for r in 0..12 {
            for c in 0..12 {
                paper[r][c] += (0..4).fold(0.0, |s, i| s + bc[r][i] * basis[i][c]);
            }
        }
    }
    let perm = [2usize, 1, 0, 3];
    for br in 0..4 {
        for bcol in 0..4 {
            for r in 0..3 {
                for c in 0..3 {
                    hessian[3 * perm[br] + r][3 * perm[bcol] + c] = paper[3 * br + r][3 * bcol + c];
                }
            }
        }
    }
    Some((force, hessian))
}

fn mat4(f: impl Fn(usize, usize) -> f32) -> [[f32; 4]; 4] {
    std::array::from_fn(|r| std::array::from_fn(|c| f(r, c)))
}

/// Jacobi eigen-decomposition of a symmetric 4x4, eigenvalues clamped to `floor`, rebuilt.
fn psd_project_symmetric(a: &mut [[f32; 4]; 4], floor: f32) {
    const N: usize = 4;
    let mut v = mat4(|r, c| if r == c { 1.0 } else { 0.0 });
    let mut scale = 0.0f32;
    for i in 0..N {
        for j in 0..N {
            scale = scale.max(a[i][j].abs());
        }
    }
    if scale == 0.0 {
        if floor > 0.0 {
            for i in 0..N {
                a[i][i] = floor;
            }
        }
        return;
    }
    let tiny = 1e-7 * scale;
    for _ in 0..24 {
        let mut off = 0.0f32;
        for p in 0..N {
            for q in p + 1..N {
                off = off.max(a[p][q].abs());
            }
        }
        if off <= tiny {
            break;
        }
        for p in 0..N {
            for q in p + 1..N {
                let apq = a[p][q];
                if apq.abs() <= tiny {
                    continue;
                }
                let app = a[p][p];
                let aqq = a[q][q];
                let tau = (aqq - app) / (2.0 * apq);
                let t =
                    (if tau >= 0.0 { 1.0 } else { -1.0 }) / (tau.abs() + (1.0 + tau * tau).sqrt());
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                a[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
                a[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
                a[p][q] = 0.0;
                a[q][p] = 0.0;
                for k in 0..N {
                    if k == p || k == q {
                        continue;
                    }
                    let akp = a[k][p];
                    let akq = a[k][q];
                    let np = c * akp - s * akq;
                    let nq = s * akp + c * akq;
                    a[k][p] = np;
                    a[p][k] = np;
                    a[k][q] = nq;
                    a[q][k] = nq;
                }
                for k in 0..N {
                    let vkp = v[k][p];
                    let vkq = v[k][q];
                    v[k][p] = c * vkp - s * vkq;
                    v[k][q] = s * vkp + c * vkq;
                }
            }
        }
    }
    let lam: [f32; N] = std::array::from_fn(|i| a[i][i].max(floor));
    for i in 0..N {
        for j in i..N {
            let mut sum = 0.0f32;
            for k in 0..N {
                sum += v[i][k] * lam[k] * v[j][k];
            }
            a[i][j] = sum;
            a[j][i] = sum;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // The force must be the gradient of ½(θ - θ₀)², or bending pushes the wrong way.
    #[test]
    fn force_is_the_energy_gradient() {
        let x = [
            V3::new(0.1, 0.03, 0.9),
            V3::new(0.0, 0.0, 0.0),
            V3::new(1.0, 0.1, 0.05),
            V3::new(0.6, -0.2, -0.8),
        ];
        let rest = 0.3;
        let energy = |x: [V3; 4]| {
            let d = f64::from(angle(x[0], x[1], x[2], x[3]) - rest);
            0.5 * d * d
        };
        let (force, _) = force_hessian(x, rest, true).unwrap();
        let h = 1e-3;
        for v in 0..4 {
            for d in 0..3 {
                let (mut a, mut b) = (x, x);
                a[v].0[d] += h;
                b[v].0[d] -= h;
                let fd = (energy(a) - energy(b)) / (2.0 * f64::from(h));
                assert!(
                    (fd - f64::from(force[v][d])).abs() < 2e-3 * (1.0 + fd.abs()),
                    "vertex {v} axis {d}: {fd} vs {}",
                    force[v][d]
                );
            }
        }
    }

    // A moved flat hinge must get the Hessian a barely bent one has, not none.
    #[test]
    fn a_flat_hinge_takes_the_bent_limit() {
        let hinge = |lift: f32| {
            [
                V3::new(0.5, lift, 1.0),
                V3::new(0.0, 0.0, 0.0),
                V3::new(1.0, 0.0, 0.0),
                V3::new(0.4, 0.0, -1.0),
            ]
        };
        let (_, flat) = force_hessian(hinge(0.0), 0.0, true).unwrap();
        let (_, bent) = force_hessian(hinge(1e-4), 0.0, true).unwrap();
        let (_, rest) = force_hessian(hinge(0.0), 0.0, false).unwrap();
        let size = bent.iter().flatten().fold(0.0f32, |m, v| m.max(v.abs()));
        for r in 0..12 {
            for c in 0..12 {
                assert!((flat[r][c] - bent[r][c]).abs() < 1e-3 * size, "{r},{c}");
                assert_eq!(rest[r][c], 0.0);
            }
        }
    }
}
