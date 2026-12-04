//! Ported from ppf-contact-solver (ZOZO Research, Apache-2.0),
//! crates/ppf-cts-solver/src/kernels/contact/accd.hpp and
//! crates/ppf-cts-solver/src/kernels/contact/park.hpp.
//!
//! Additive continuous collision detection: the largest fraction of a linear motion that keeps
//! a pair apart, parked a little short of the contact offset.

use crate::distance;
use crate::math::V3;

const FOUR_ULP: f32 = 2.384_185_791e-7;

pub fn park_floor(ghat: f32) -> f32 {
    1e-2 * ghat
}

/// The clearance a parked analytic contact keeps.
pub fn park_gap_analytic(clearance0: f32, ghat: f32, eps: f32) -> f32 {
    if !(clearance0 > 0.0) {
        return 0.0;
    }
    let floor_clear = (2.0 * eps).max(park_floor(ghat));
    let allowance = if eps > 0.0 {
        0.5 * eps
    } else {
        0.5 * clearance0
    };
    floor_clear.min(clearance0 - allowance.min(0.5 * clearance0))
}

pub fn park_crossing_analytic(clearance0: f32, clearance1: f32, park: f32) -> f32 {
    (clearance0 - park) / (clearance0 - clearance1)
}

/// The pair's squared distance and the direction it is measured along.
#[derive(Clone, Copy)]
enum Kind {
    PointTriangle,
    PointEdge,
    PointPoint,
    EdgeEdge,
}

fn sq_dist<const C: usize>(kind: Kind, x: &[V3; C]) -> (f32, V3) {
    let dir = match kind {
        Kind::PointTriangle => {
            let c = distance::point_triangle_closest(x[0], x[1], x[2], x[3]);
            c[0] * (x[1] - x[0]) + c[1] * (x[2] - x[0]) + c[2] * (x[3] - x[0])
        }
        Kind::PointEdge => {
            let c = distance::point_edge_closest(x[0], x[1], x[2]);
            (c[0] * x[1] + c[1] * x[2]) - x[0]
        }
        Kind::PointPoint => x[1] - x[0],
        Kind::EdgeEdge => {
            let c = distance::edge_edge(x[0], x[1], x[2], x[3]);
            (c[2] * x[2] + c[3] * x[3]) - (c[0] * x[0] + c[1] * x[1])
        }
    };
    (dir.dot(dir), dir)
}

fn centerize<const C: usize>(x: &mut [V3; C]) {
    let scale = 1.0 / C as f32;
    let mut mov = V3::ZERO;
    for k in 0..C {
        mov += scale * x[k];
    }
    for k in 0..C {
        x[k] -= mov;
    }
}

/// Scales both so the motion fits in [-0.99, 0.99]; 0 when the pair is coincident.
fn rescale<const C: usize>(x: &mut [V3; C], dx: &mut [V3; C], max_t: f32) -> f32 {
    let mut max_entry = 0.0f32;
    let mut max_end = 0.0f32;
    for k in 0..C {
        max_entry = max_entry.max(x[k].max_abs());
        max_end = max_end.max((x[k] + max_t * dx[k]).max_abs());
    }
    let mut scale = 0.99 / max_entry.max(max_end);
    if !(scale > 0.0) || scale > f32::MAX {
        return 0.0;
    }
    let mut scaled = 1.0f32;
    let s = 8.0f32;
    loop {
        let f = if scale > s { s } else { scale };
        for k in 0..C {
            x[k] = x[k] * f;
            dx[k] = dx[k] * f;
        }
        scaled *= f;
        if scale > s {
            scale /= s;
        } else {
            break;
        }
    }
    scaled
}

fn max_relative_u<const C: usize, const SPLIT: usize>(u: &[V3; C]) -> f32 {
    let mut m = 0.0f32;
    for i in 0..SPLIT {
        for j in SPLIT..C {
            m = m.max((u[i] - u[j]).sq());
        }
    }
    m.sqrt()
}

fn abs3(v: V3) -> V3 {
    V3(v.0.map(f32::abs))
}

fn directional_advance<const C: usize, const SPLIT: usize>(
    x: &[V3; C],
    dx: &[V3; C],
    w: V3,
    w_norm: f32,
    dip: f32,
    park: f32,
    max_t: f32,
) -> f32 {
    let rescale_slack = 2.5822e-8f32;
    let wa = abs3(w);
    let dip_w = dip * w_norm;
    let park_w = park * w_norm;
    let mut step = f32::MAX;
    for i in 0..SPLIT {
        for j in SPLIT..C {
            let gap = x[j] - x[i];
            let rel = dx[i] - dx[j];
            let err = FOUR_ULP * (wa.dot(abs3(gap)) + max_t * wa.dot(abs3(rel)) + park_w)
                + rescale_slack * w_norm;
            let projected = w.dot(gap) - err;
            if !(projected - dip_w > 0.0) {
                return 0.0;
            }
            let rate = w.dot(rel);
            if rate > 0.0 {
                step = step.min((projected - park_w).max(0.0) / rate);
            }
        }
    }
    step
}

fn next_down(v: f32) -> f32 {
    // nextafterf(v, 0) for v > 0
    if v > 0.0 {
        f32::from_bits(v.to_bits() - 1)
    } else {
        v
    }
}

/// Returns `(toi, overlapped)`.
#[allow(clippy::too_many_arguments)]
fn helper<const C: usize, const SPLIT: usize>(
    kind: Kind,
    x0: &[V3; C],
    dx: &[V3; C],
    u_max: f32,
    offset: f32,
    eps: f32,
    floor_gap: f32,
    max_t: f32,
    cap: f32,
) -> (f32, bool) {
    let mut x = *x0;
    let mut lower_t = 0.0f32;
    let mut toi = 0.0f32;
    let (mut d2, mut w) = sq_dist(kind, x0);
    if !(d2 > offset * offset) {
        return (0.0, true);
    }
    let clearance = d2.sqrt() - offset;
    let floor_clear = (2.0 * eps).max(floor_gap);
    let park = offset + floor_clear.min((clearance - 0.5 * eps).max(0.5 * clearance));
    let overshoot = ((park - offset) - 0.5 * floor_clear).max(0.0);
    let dip = park - overshoot;
    let park2 = (park * park).min(next_down(d2));
    let inv_u_max = 1.0 / u_max;
    let mut probes = 0u32;
    loop {
        if !(d2 > park2) {
            break;
        }
        if toi > 0.0 && toi >= cap {
            return (cap, false);
        }
        lower_t = toi;
        let dist = d2.sqrt();
        let mut step = (dist - dip) * inv_u_max;
        if toi + step <= max_t {
            step = step.max(directional_advance::<C, SPLIT>(
                &x,
                dx,
                w,
                dist * (1.0 + FOUR_ULP),
                dip,
                park,
                max_t,
            ));
        }
        toi += step;
        if toi > max_t {
            return (max_t, false);
        }
        probes += 1;
        if probes > 4096 {
            return (lower_t, false);
        }
        for k in 0..C {
            x[k] = x0[k] + toi * dx[k];
        }
        (d2, w) = sq_dist(kind, &x);
    }
    let mut upper_t = toi;
    let mut window = upper_t - lower_t;
    loop {
        toi = 0.5 * (upper_t + lower_t);
        for k in 0..C {
            x[k] = x0[k] + toi * dx[k];
        }
        d2 = sq_dist(kind, &x).0;
        if d2 > park2 {
            lower_t = toi;
        } else {
            upper_t = toi;
        }
        let nw = upper_t - lower_t;
        if nw == window {
            break;
        }
        window = nw;
    }
    if !(lower_t > 0.0) {
        return (0.0, true);
    }
    (lower_t, false)
}

/// ppf's conservative "cannot meet within max_t" test.
fn far_pair(a0: &[V3], a1: &[V3], b0: &[V3], b1: &[V3], reach: f32, max_t: f32) -> bool {
    let (mut sep, mut extent, mut disp, mut magnitude) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    for k in 0..3 {
        let (mut lo, mut hi) = (f32::MAX, -f32::MAX);
        let (mut emin, mut emax) = (0.0f32, 0.0f32);
        for a in a0 {
            for b in b0 {
                let d = b[k] - a[k];
                lo = lo.min(d);
                hi = hi.max(d);
            }
        }
        sep = sep.max(lo.max(-hi));
        let o = a0[0][k];
        for (p0, p1) in a0.iter().zip(a1).chain(b0.iter().zip(b1)) {
            let p = p0[k] - o;
            let q = p1[k] - o;
            let m = p1[k] - p0[k];
            emin = emin.min(p.min(q));
            emax = emax.max(p.max(q));
            disp = disp.max(m.max(-m));
            magnitude = magnitude.max(p0[k].max(-p0[k]).max(p1[k].max(-p1[k])));
        }
        extent = extent.max(emax - emin);
    }
    let mut u2 = 0.0f32;
    for (p0, p1) in a0.iter().zip(a1) {
        for (q0, q1) in b0.iter().zip(b1) {
            let r = (*p1 - *p0) - (*q1 - *q0);
            u2 = u2.max(r.sq());
        }
    }
    let u = u2.sqrt();
    let span = extent + 2.0 * max_t * disp + magnitude;
    max_t <= 4.0 && sep > (reach + max_t * u) * 1.0625 + span * 6.103_515_625e-5
}

/// One sweep of `C` moving points split into two sides at `SPLIT`.
#[allow(clippy::too_many_arguments)]
fn advance<const C: usize, const SPLIT: usize>(
    kind: Kind,
    start: [V3; C],
    end: [V3; C],
    offset: f32,
    ghat: f32,
    max_t: f32,
    cap: f32,
    eps: f32,
) -> (f32, bool) {
    let reach = offset + 0.5 * (2.0 * eps).max(park_floor(ghat));
    if far_pair(
        &start[..SPLIT],
        &end[..SPLIT],
        &start[SPLIT..],
        &end[SPLIT..],
        reach,
        max_t,
    ) {
        return (max_t, false);
    }
    let mut x0 = start;
    let mut dx: [V3; C] = std::array::from_fn(|k| end[k] - start[k]);
    centerize(&mut x0);
    centerize(&mut dx);
    let scale = rescale(&mut x0, &mut dx, max_t);
    if !(scale > 0.0) {
        return (0.0, true);
    }
    let u_max = max_relative_u::<C, SPLIT>(&dx);
    if u_max != 0.0 {
        helper::<C, SPLIT>(
            kind,
            &x0,
            &dx,
            u_max,
            scale * offset,
            scale * eps,
            scale * park_floor(ghat),
            max_t,
            cap,
        )
    } else {
        (max_t, false)
    }
}

/// Point `p` against triangle `t`, each moving from `*0` to `*1`.
#[allow(clippy::too_many_arguments)]
pub fn point_triangle(
    p0: V3,
    p1: V3,
    t0: [V3; 3],
    t1: [V3; 3],
    offset: f32,
    ghat: f32,
    max_t: f32,
    cap: f32,
    eps: f32,
) -> (f32, bool) {
    advance::<4, 1>(
        Kind::PointTriangle,
        [p0, t0[0], t0[1], t0[2]],
        [p1, t1[0], t1[1], t1[2]],
        offset,
        ghat,
        max_t,
        cap,
        eps,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn point_edge(
    p0: V3,
    p1: V3,
    e0: [V3; 2],
    e1: [V3; 2],
    offset: f32,
    ghat: f32,
    max_t: f32,
    cap: f32,
    eps: f32,
) -> (f32, bool) {
    advance::<3, 1>(
        Kind::PointEdge,
        [p0, e0[0], e0[1]],
        [p1, e1[0], e1[1]],
        offset,
        ghat,
        max_t,
        cap,
        eps,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn point_point(
    p0: V3,
    p1: V3,
    q0: V3,
    q1: V3,
    offset: f32,
    ghat: f32,
    max_t: f32,
    cap: f32,
    eps: f32,
) -> (f32, bool) {
    advance::<2, 1>(
        Kind::PointPoint,
        [p0, q0],
        [p1, q1],
        offset,
        ghat,
        max_t,
        cap,
        eps,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn edge_edge(
    a0: [V3; 2],
    a1: [V3; 2],
    b0: [V3; 2],
    b1: [V3; 2],
    offset: f32,
    ghat: f32,
    max_t: f32,
    cap: f32,
    eps: f32,
) -> (f32, bool) {
    advance::<4, 2>(
        Kind::EdgeEdge,
        [a0[0], a0[1], b0[0], b0[1]],
        [a1[0], a1[1], b1[0], b1[1]],
        offset,
        ghat,
        max_t,
        cap,
        eps,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::V3;

    // A point driven through a triangle must stop short of it, still out of contact range.
    #[test]
    fn a_point_stops_before_a_triangle() {
        let t = [
            V3::new(-1.0, 0.0, -1.0),
            V3::new(1.0, 0.0, -1.0),
            V3::new(0.0, 0.0, 1.0),
        ];
        let (p0, p1) = (V3::new(0.1, 0.1, 0.0), V3::new(0.1, -0.1, 0.0));
        let (ghat, offset) = (1e-3, 0.0);
        let (toi, overlap) = point_triangle(p0, p1, t, t, offset, ghat, 1.0, 1.0, 1e-7);
        assert!(!overlap);
        assert!(toi > 0.4 && toi < 0.5, "toi {toi}");
        let stop = p0 + toi * (p1 - p0);
        assert!(stop[1] > 0.0, "stopped at height {}", stop[1]);
    }
}
