//! Ported from ppf-contact-solver (ZOZO Research, Apache-2.0),
//! crates/ppf-cts-solver/src/kernels/contact/friction_memory.kernel.cpp,
//! crates/ppf-cts-solver/src/kernels/energy/model/friction.kernel.cpp (`friction_evaluate`),
//! crates/ppf-cts-solver/src/kernels/contact/contact_narrow.kernel.cpp (`friction_frozen_embed`)
//! and crates/ppf-cts-solver/src/driver/friction_memory.rs.
//!
//! Lagged Coulomb friction with a memory. A step's first Newton iteration RECORDS every contact
//! that carries friction: its vertices and weights, normal, normal force and coefficient, and
//! the slip it carried out of the last step. Every iteration of the step then applies friction
//! from that record alone (the frozen pass), so one step assembles one friction potential. When
//! the step commits, each pair's slip at the new pose is return-mapped to the stick range
//! `friction_eps` and kept in the MEMORY, sorted by key, for the next step's contacts to carry; a
//! pair the step did not record is forgotten.
//!
//! ppf's anchored law, its per-vertex cone shares and lagged loads only change the friction a
//! sand grain applies; for every other pair ppf evaluates them and throws the result away, so
//! they are not ported. Nor are the Cosserat frames, which shells do not have.

use crate::math::{M3, V3};
use crate::matrix::System;

/// What a pair's key says it is, and so what its slip is measured against.
pub const POINT_SURFACE: u32 = 1;
pub const POINT_SURFACE_BACK: u32 = 2;
pub const POINT_POINT: u32 = 3;
pub const EDGE_EDGE: u32 = 4;
pub const MESH_TO_COLLIDER: u32 = 5;
pub const COLLIDER_TO_MESH: u32 = 6;
pub const EDGE_COLLIDER_EDGE: u32 = 7;
pub const SPHERE: u32 = 8;
pub const FLOOR: u32 = 9;
pub const SPHERE_FEATURE: u32 = 10;
const SHIFT: u32 = 28;

pub type Key = (u32, u32);

/// A pair's key: its kind and element `a`, and `b`, what `a` slides against.
pub fn key(kind: u32, a: u32, b: u32) -> Key {
    ((kind << SHIFT) | (a & ((1 << SHIFT) - 1)), b)
}

/// The side of a surface (normal `normal`) a point at `offset` from it touches.
pub fn surface_kind(normal: V3, offset: V3) -> u32 {
    if normal.dot(offset) < 0.0 {
        POINT_SURFACE_BACK
    } else {
        POINT_SURFACE
    }
}

pub fn tangential(v: V3, normal: V3) -> V3 {
    v - normal * normal.dot(v)
}

/// A recorded contact. `vertices[..n]` with `weights[..n]` give the pair's relative motion.
#[derive(Clone, Copy, Debug)]
pub struct Pair {
    pub key: Key,
    pub vertices: [u32; 4],
    pub weights: [f32; 4],
    pub n: usize,
    /// The slip carried into the step, in this step's tangent plane.
    pub carried: V3,
    pub normal: V3,
    pub normal_force: f32,
    pub friction: f32,
    pub multiplicity: f32,
}

impl Pair {
    /// A contact pressing with `normal_force` along `normal`, its carried slip still to look up.
    pub fn new(
        key: Key,
        index: &[u32],
        weight: &[f32],
        normal: V3,
        normal_force: f32,
        friction: f32,
        multiplicity: f32,
    ) -> Pair {
        let mut p = Pair {
            key,
            vertices: [0; 4],
            weights: [0.0; 4],
            n: index.len(),
            carried: V3::ZERO,
            normal,
            normal_force,
            friction,
            multiplicity,
        };
        p.vertices[..p.n].copy_from_slice(index);
        p.weights[..p.n].copy_from_slice(weight);
        p
    }

    /// How a pair of two shell elements turns: the frame its slip removes ("a pair that turns as
    /// one body does not slip"), by kind and vertex count; pairs against colliders have none.
    fn frame(&self) -> Frame {
        match (self.key.0 >> SHIFT, self.n) {
            (EDGE_EDGE, 4) => Frame::EdgeEdge,
            (POINT_SURFACE | POINT_SURFACE_BACK, 4) => Frame::PointFace,
            (POINT_SURFACE | POINT_SURFACE_BACK, 3) => Frame::PointEdge,
            _ => Frame::None,
        }
    }

    /// The step's slip from `x0` to `x` (relative motion less the pair's turn, read at `x0`) and
    /// its Jacobian per vertex, constant over the step (`friction_entry_step`).
    fn step(&self, x0: &[V3], x: &[V3]) -> (V3, [M3; 4]) {
        let (v, w, n) = (&self.vertices, &self.weights, self.n);
        let dx = |k: usize| x[v[k] as usize] - x0[v[k] as usize];
        let turn = self.frame().turn(x0, v);
        let mut lever = V3::ZERO;
        for k in 1..n {
            lever += w[k] * (x0[v[k] as usize] - x0[v[0] as usize]);
        }
        let lever = M3::cross(lever - self.carried);
        let jacobian: [M3; 4] = std::array::from_fn(|k| M3::diag(w[k]) + lever * turn[k]);
        let mut moved = V3::ZERO;
        for k in 0..n {
            moved += w[k] * dx(k);
        }
        if self.frame() != Frame::None {
            for k in 0..n {
                moved += (lever * turn[k]) * dx(k);
            }
        }
        (moved, jacobian)
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Frame {
    None,
    EdgeEdge,
    PointFace,
    PointEdge,
}

impl Frame {
    /// The coefficients `W_k` of the pair's turn over the step, `sum_k W_k (x_k - x0_k)`, at
    /// `x0` (`friction_frame_turn`). Vertex order: (a0, a1, b0, b1), (vertex, f0, f1, f2) or
    /// (vertex, e0, e1).
    fn turn(self, x0: &[V3], v: &[u32; 4]) -> [M3; 4] {
        let mut t = [M3::ZERO; 4];
        let edge = |i: usize, j: usize| x0[v[j] as usize] - x0[v[i] as usize];
        match self {
            Frame::None => {}
            Frame::EdgeEdge => {
                let (ea, eb) = (edge(0, 1), edge(2, 3));
                let (la, lb) = (ea.norm(), eb.norm());
                let (ta, tb) = (ea * (1.0 / la), eb * (1.0 / lb));
                // The best-fit turn of both edges, its blind direction (the bisector) counted at
                // strength 1 so it never divides by the angle between them.
                let cosine = ta.dot(tb);
                let bisector = if cosine >= 0.0 { ta + tb } else { ta - tb };
                let u = bisector * (1.0 / bisector.norm());
                let fit = M3::diag(2.0) - ta.outer(ta) - tb.outer(tb) + cosine.abs() * u.outer(u);
                let inverse = fit.inverse();
                t[1] = (1.0 / la) * (inverse * M3::cross(ta));
                t[0] = -1.0 * t[1];
                t[3] = (1.0 / lb) * (inverse * M3::cross(tb));
                t[2] = -1.0 * t[3];
            }
            Frame::PointFace => {
                // The face normal's turn plus its spin about the normal.
                let (e1, e2) = (edge(1, 2), edge(1, 3));
                let c = e1.cross(e2);
                let (area2, l1) = (c.norm(), e1.norm());
                let n = c * (1.0 / area2);
                let tangent = e1 * (1.0 / l1);
                let nx = M3::cross(n);
                let spin = (1.0 / l1) * (n.outer(n) * M3::cross(tangent));
                t[2] = (-1.0 / area2) * (nx * M3::cross(e2)) + spin;
                t[3] = (1.0 / area2) * (nx * M3::cross(e1));
                t[1] = -1.0 * (t[2] + t[3]);
            }
            Frame::PointEdge => {
                let e = edge(1, 2);
                let l = e.norm();
                t[2] = (1.0 / l) * M3::cross(e * (1.0 / l));
                t[1] = -1.0 * t[2];
            }
        }
        t
    }
}

/// A pair kept between steps.
#[derive(Clone, Copy, Debug)]
struct Held {
    key: Key,
    slip: V3,
    slide: f32,
}

#[derive(Default)]
pub struct Friction {
    memory: Vec<Held>,
    record: Vec<Pair>,
    recording: bool,
}

impl Friction {
    /// Starts an iteration; the step's first one records.
    pub fn open(&mut self, first: bool) {
        self.recording = first;
        if first {
            self.record.clear();
        }
    }

    /// The slip and slide pair `key` carried out of the last step; zero if it was not there.
    pub fn lookup(&self, key: Key) -> (V3, f32) {
        match self.memory.binary_search_by(|h| h.key.cmp(&key)) {
            Ok(i) => (self.memory[i].slip, self.memory[i].slide),
            Err(_) => (V3::ZERO, 0.0),
        }
    }

    /// Records a contact (while recording) when it can carry friction, with the slip its key
    /// carried out of the last step.
    pub fn record(&mut self, mut pair: Pair) {
        if self.recording && pair.friction * pair.normal_force > 0.0 {
            pair.carried = tangential(self.lookup(pair.key).0, pair.normal);
            self.record.push(pair);
        }
    }

    /// The step's friction at the iterate `x`, from the record (`friction_frozen_embed`):
    /// `mu N t / max(eps, |t|)` on the slip `t`, and its majorizer `mu N / max(eps, |t|)` across
    /// the tangent plane, spread over the vertices through the slip's Jacobian.
    pub fn embed(&self, x0: &[V3], x: &[V3], eps: f32, sys: &mut System, force: &mut [V3]) {
        for p in &self.record {
            let (moved, jacobian) = p.step(x0, x);
            let slip = p.carried + moved;
            let normal = p.normal;
            let contact = -normal.dot(-p.normal_force * normal);
            let tangent = slip - normal * normal.dot(slip);
            let cone = p.friction * contact;
            let lambda = if cone > 0.0 {
                cone / eps.max(tangent.norm())
            } else {
                0.0
            };
            let gradient = lambda * tangent;
            let hessian = lambda * (M3::identity() - normal.outer(normal));
            let (v, m) = (&p.vertices, p.multiplicity);
            for k in 0..p.n {
                force[v[k] as usize] += m * (jacobian[k].transpose() * gradient);
            }
            for a in 0..p.n {
                for b in 0..p.n {
                    let block = m * (jacobian[a].transpose() * hessian * jacobian[b]);
                    if block == M3::ZERO {
                        continue;
                    }
                    if v[a] == v[b] {
                        sys.diag[v[a] as usize] += block;
                    } else {
                        sys.add(v[a] as usize, v[b] as usize, block);
                    }
                }
            }
        }
    }

    /// Commits the step from `x0` to `x`: each recorded pair's slip there, return-mapped to
    /// `eps`, and its tangential motion over the step become the memory (`friction_memory_settle`,
    /// `_head`, `_merge`). Two contacts with one key keep the one pressing harder.
    pub fn commit(&mut self, x0: &[V3], x: &[V3], eps: f32) {
        let mut settled: Vec<(Held, f32)> = self
            .record
            .iter()
            .map(|p| {
                let (moved, _) = p.step(x0, x);
                let slip = tangential(p.carried + moved, p.normal);
                let length = slip.norm();
                let slip = if length > eps {
                    slip * (eps / length)
                } else {
                    slip
                };
                let slide = tangential(moved, p.normal).norm();
                (
                    Held {
                        key: p.key,
                        slip,
                        slide,
                    },
                    p.normal_force,
                )
            })
            .collect();
        settled.sort_by_key(|(h, _)| h.key);
        self.memory.clear();
        for run in settled.chunk_by(|a, b| a.0.key == b.0.key) {
            let mut best = run[0];
            for &(h, f) in &run[1..] {
                let floats = |h: &Held| [h.slip[0], h.slip[1], h.slip[2], h.slide];
                let better = if f == best.1 {
                    let (a, b) = (floats(&h), floats(&best.0));
                    a.iter()
                        .zip(&b)
                        .find(|(a, b)| a != b)
                        .is_some_and(|(a, b)| a < b)
                } else {
                    f > best.1
                };
                if better {
                    best = (h, f);
                }
            }
            self.memory.push(best.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A vertex pressed on a collider and dragged sideways keeps at most `eps` of slip between
    /// steps, and a vertex that stays put keeps what it had.
    #[test]
    fn commit_return_maps_the_slip() {
        let eps = 1e-3;
        let up = V3::new(0.0, 1.0, 0.0);
        let mut f = Friction::default();
        let x0 = [V3::ZERO, V3::ZERO];
        let x = [V3::new(0.01, 0.002, 0.0), V3::new(0.0002, 0.0, 0.0)];
        f.open(true);
        for v in 0..2u32 {
            f.record(Pair::new(
                key(MESH_TO_COLLIDER, v, 0),
                &[v],
                &[1.0],
                up,
                1.0,
                0.5,
                1.0,
            ));
        }
        f.commit(&x0, &x, eps);
        let (slid, slide) = f.lookup(key(MESH_TO_COLLIDER, 0, 0));
        assert!((slid.norm() - eps).abs() < 1e-9 && slid[1] == 0.0);
        assert!((slide - 0.01).abs() < 1e-9);
        assert_eq!(
            f.lookup(key(MESH_TO_COLLIDER, 1, 0)).0,
            V3::new(0.0002, 0.0, 0.0)
        );
        assert_eq!(f.lookup(key(MESH_TO_COLLIDER, 2, 0)).0, V3::ZERO);
    }
}
