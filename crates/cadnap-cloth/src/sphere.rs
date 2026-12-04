//! Ported from ppf-contact-solver (ZOZO Research, Apache-2.0),
//! crates/ppf-cts-solver/src/kernels/contact/vertex_constraint.kernel.cpp (the sphere half).
//!
//! Static solid spheres: the gap of a point, a triangle or an edge to the sphere, and how far a
//! straight move can go before it reaches the parked level. A vertex barrier alone lets a flat
//! triangle sag into the sphere between its vertices (about edge^2 / 8R), so triangle and edge
//! interiors carry the barrier too.

use crate::accd;
use crate::math::V3;

const UNIT_ROUNDOFF: f32 = 5.960_464_5e-8;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Region {
    Interior,
    Boundary,
    Vertex,
}

pub fn gap(x: V3, center: V3, radius: f32) -> f32 {
    (x - center).norm() - radius
}

/// The first fraction `t` of `p0 + t d` (`r0 = p0 - center`) at which the gap reaches `level`,
/// or 2 when it never does.
pub fn level_crossing(r0: V3, d: V3, radius: f32, gap0: f32, level: f32) -> f32 {
    let a = d.sq();
    if a <= 0.0 {
        return 2.0;
    }
    let b = 2.0 * r0.dot(d);
    let c = (gap0 - level) * (2.0 * radius + gap0 + level);
    let disc = b * b - 4.0 * a * c;
    if disc < 0.0 {
        return 2.0;
    }
    let root = disc.sqrt();
    let q = if b < 0.0 {
        -0.5 * (b - root)
    } else {
        -0.5 * (b + root)
    };
    let mut t = 2.0f32;
    if q != 0.0 {
        let (t1, t2) = (q / a, c / q);
        if t1 > 0.0 {
            t = t.min(t1);
        }
        if t2 > 0.0 {
            t = t.min(t2);
        }
    }
    t
}

pub fn triangle_weights(e1: V3, e2: V3, p: V3, w: &mut [f32; 3]) -> Region {
    let d1 = e1.dot(p);
    let d2 = e2.dot(p);
    if d1 <= 0.0 && d2 <= 0.0 {
        *w = [1.0, 0.0, 0.0];
        return Region::Vertex;
    }
    let bp = p - e1;
    let d3 = e1.dot(bp);
    let d4 = e2.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        *w = [0.0, 1.0, 0.0];
        return Region::Vertex;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        *w = [1.0 - v, v, 0.0];
        return Region::Boundary;
    }
    let cp = p - e2;
    let d5 = e1.dot(cp);
    let d6 = e2.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        *w = [0.0, 0.0, 1.0];
        return Region::Vertex;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let v = d2 / (d2 - d6);
        *w = [1.0 - v, 0.0, v];
        return Region::Boundary;
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let v = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        *w = [0.0, 1.0 - v, v];
        return Region::Boundary;
    }
    let inverse = 1.0 / (va + vb + vc);
    w[1] = vb * inverse;
    w[2] = vc * inverse;
    w[0] = 1.0 - w[1] - w[2];
    if !(w[0] > 0.0 && w[1] > 0.0 && w[2] > 0.0) {
        w.iter_mut().for_each(|v| *v = v.max(0.0));
        let total = w[0] + w[1] + w[2];
        w.iter_mut().for_each(|v| *v /= total);
        return Region::Boundary;
    }
    Region::Interior
}

fn segment_weights(e1: V3, p: V3, w: &mut [f32; 3]) -> Region {
    let length2 = e1.sq();
    let along = e1.dot(p);
    if !(along > 0.0) || !(length2 > 0.0) {
        *w = [1.0, 0.0, 0.0];
        return Region::Vertex;
    }
    if along >= length2 {
        *w = [0.0, 1.0, 0.0];
        return Region::Vertex;
    }
    w[1] = along / length2;
    w[0] = 1.0 - w[1];
    w[2] = 0.0;
    Region::Interior
}

/// How far the rounded closest point may sit from the feature.
fn point_error(p: &[V3], w: &[f32; 3], region: Region) -> f32 {
    if region == Region::Vertex {
        return 0.0;
    }
    let mut spread = 0.0f32;
    for k in 1..p.len() {
        if w[k] != 0.0 {
            spread += w[k] * (p[k] - p[0]).max_abs();
        }
    }
    let scale = p[0].max_abs() + (p.len() + 1) as f32 * spread;
    2.0 * 1.732_050_8 * UNIT_ROUNDOFF * scale
}

/// A triangle's (3 points) or an edge's (2 points) gap to the sphere, its closest-point weights
/// and region, and the closest point minus the center.
pub struct FeatureGap {
    pub gap: f32,
    pub w: [f32; 3],
    pub region: Region,
    pub delta: V3,
}

pub fn feature_gap(p: &[V3], center: V3, radius: f32) -> FeatureGap {
    let mut w = [0.0f32; 3];
    let to_center = center - p[0];
    let e1 = p[1] - p[0];
    let region = if p.len() == 3 {
        triangle_weights(e1, p[2] - p[0], to_center, &mut w)
    } else {
        segment_weights(e1, to_center, &mut w)
    };
    let y = if region == Region::Vertex {
        (0..p.len()).fold(p[0], |y, k| if w[k] == 1.0 { p[k] } else { y })
    } else {
        let mut offset = V3::ZERO;
        for k in 1..p.len() {
            if w[k] != 0.0 {
                offset += w[k] * (p[k] - p[0]);
            }
        }
        p[0] + offset
    };
    FeatureGap {
        gap: gap(y, center, radius) - point_error(p, &w, region),
        w,
        region,
        delta: y - center,
    }
}

/// The first fraction of the move `q0 → q1` at which the feature reaches its parked level, or 2.
pub fn feature_crossing(q0: &[V3], q1: &[V3], center: V3, radius: f32, ghat: f32, eps: f32) -> f32 {
    let n = q0.len();
    let mut d = [V3::ZERO; 3];
    let mut dmax = 0.0f32;
    for k in 0..n {
        d[k] = q1[k] - q0[k];
        dmax = dmax.max(d[k].norm());
    }
    if !(dmax > 0.0) {
        return 2.0;
    }
    let mut fg = feature_gap(q0, center, radius);
    let g0 = fg.gap;
    if !(g0 > 0.0) {
        return 0.0;
    }
    let level = accd::park_gap_analytic(g0, ghat, eps);
    if g0 - dmax > level {
        return 2.0;
    }
    let mut tau = 0.0f32;
    let mut p = [V3::ZERO; 3];
    p[..n].copy_from_slice(q0);
    for iteration in 0..48 {
        if iteration > 0 {
            for k in 0..n {
                p[k] = tau * (q1[k] - q0[k]) + q0[k];
            }
            fg = feature_gap(&p[..n], center, radius);
            if !(fg.gap - level > 0.0625 * level) {
                return tau;
            }
        }
        let (g, w, delta) = (fg.gap, fg.w, fg.delta);
        let remaining = 1.0 - tau;
        let mut v = V3::ZERO;
        for k in 0..n {
            v += w[k] * d[k];
        }
        let vnorm = v.norm();
        let dist = delta.norm();
        let error = point_error(&p[..n], &w, fg.region);
        let slope = 2.0 * delta.dot(v) - 2.0 * vnorm * (dist * 4.0e-6 + error);
        let mut second = -1.0f32;
        let mut curvature = 0.0f32;
        let e1 = p[1] - p[0];
        let f1 = d[1] - d[0];
        let mut c = V3::ZERO;
        if n == 3 {
            let e2 = p[2] - p[0];
            let f2 = d[2] - d[0];
            let (g11, g12, g22) = (e1.dot(e1), e1.dot(e2), e2.dot(e2));
            let det = g11 * g22 - g12 * g12;
            if det > 1.0e-6 * g11 * g22 {
                let inv = 1.0 / det;
                let (i11, i12, i22) = (g22 * inv, -g12 * inv, g11 * inv);
                let (a1, a2) = (f1.dot(delta), f2.dot(delta));
                c = (i11 * a1 + i12 * a2) * e1 + (i12 * a1 + i22 * a2) * e2;
                let trace = i11 * f1.dot(f1) + 2.0 * i12 * f1.dot(f2) + i22 * f2.dot(f2);
                curvature = trace.max(0.0).sqrt();
                second = 1.0;
            }
        } else {
            let g11 = e1.dot(e1);
            if g11 > 0.0 {
                c = (f1.dot(delta) / g11) * e1;
                curvature = (f1.dot(f1) / g11).sqrt();
                second = 1.0;
            }
        }
        let room = (g - level) * (2.0 * radius + g + level);
        let h;
        if second < 0.0 {
            h = (g - level) / dmax;
        } else {
            let mut hmax = remaining;
            if curvature > 0.0 {
                hmax = hmax.min(0.25 / curvature);
            }
            let hk = hmax * curvature;
            let kappa = (1.5 * hk) / (1.0 - hk);
            let lead = (c + v).norm() + kappa * c.norm();
            let qc = (lead * lead - vnorm * vnorm).max(0.0) * 1.001;
            let step = if qc > 0.0 {
                let disc = (slope * slope + 4.0 * qc * room).sqrt();
                if slope >= 0.0 {
                    (slope + disc) / (2.0 * qc)
                } else {
                    (2.0 * room) / (disc - slope)
                }
            } else if slope < 0.0 {
                room / -slope
            } else {
                2.0 * hmax + 1.0
            };
            if step >= hmax {
                tau += hmax;
                if tau >= 1.0 {
                    return 2.0;
                }
                continue;
            }
            h = step;
        }
        if !(h > 0.0) {
            return tau;
        }
        tau += h;
        if tau >= 1.0 {
            return 2.0;
        }
        if h < 1.0e-7 {
            return tau;
        }
    }
    tau
}

#[cfg(test)]
mod tests {
    use super::*;

    // A triangle whose vertices all miss the sphere must still stop before its middle enters it.
    #[test]
    fn a_wide_triangle_stops_outside_the_sphere() {
        let (center, radius, ghat) = (V3::ZERO, 0.05, 1e-3);
        let q0 = [
            V3::new(-0.1, 0.06, -0.1),
            V3::new(0.1, 0.06, -0.1),
            V3::new(0.0, 0.06, 0.1),
        ];
        let q1 = q0.map(|p| p - V3::new(0.0, 0.03, 0.0));
        let t = feature_crossing(&q0, &q1, center, radius, ghat, 1e-7);
        assert!(t > 0.0 && t < 1.0, "{t}");
        let at = q0.map(|p| p + t * (q1[0] - q0[0]));
        let g = feature_gap(&at, center, radius).gap;
        assert!(g > 0.0 && g < ghat, "{g}");
    }
}
