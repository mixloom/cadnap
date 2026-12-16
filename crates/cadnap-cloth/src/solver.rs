//! Ported from ppf-contact-solver (ZOZO Research, Apache-2.0),
//! crates/ppf-cts-solver/src/driver/step.rs, crates/ppf-cts-solver/src/backend.rs,
//! crates/ppf-cts-solver/src/kernels/main/momentum.kernel.cpp,
//! crates/ppf-cts-solver/src/kernels/main/target.kernel.cpp,
//! crates/ppf-cts-solver/src/kernels/main/dirichlet.kernel.cpp and
//! crates/ppf-cts-solver/src/kernels/energy/model/{momentum,air_damper}.hpp.
//!
//! One `advance` is one implicit step: Newton iterations, each a PCG solve, a `max_dx` clamp
//! and a CCD line search, until a quarter of the step is safely covered; then the step is cut
//! to what was covered and finished with one more iteration.

use crate::bend;
use crate::build::{v3, Mesh, StaticMesh};
use crate::contact::{self, Analytic, Eval, Trees};
use crate::math::{M3, V3};
use crate::matrix::{BlockCsr, System};
use crate::membrane;
use crate::pcg;
use crate::pressure;
use crate::stitch;
use crate::{Params, Pin, Scene, Stitch};

/// Why a step could not be taken.
#[derive(Debug, Clone, PartialEq)]
pub enum StepError {
    /// The scene cannot be built.
    Scene(String),
    /// The linear solve failed.
    Solve(String),
    /// Contact could not keep elements apart.
    Contact(String),
    /// Newton made no progress within `max_newton_steps`.
    Stalled,
}

impl std::fmt::Display for StepError {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            StepError::Scene(s) => write!(f, "scene: {s}"),
            StepError::Solve(s) => write!(f, "linear solve: {s}"),
            StepError::Contact(s) => write!(f, "contact: {s}"),
            StepError::Stalled => write!(f, "Newton stalled"),
        }
    }
}

impl std::error::Error for StepError {}

pub struct Solver {
    mesh: Mesh,
    stat: StaticMesh,
    analytic: Analytic,
    pins: Vec<Pin>,
    stitches: Vec<Stitch>,
    params: Params,
    trees: Trees,
    sys: System,
    /// Positions now and one step ago.
    x: Vec<V3>,
    prev: Vec<V3>,
    prev_dt: f32,
    time: f64,
    frame: i32,
    frames: Vec<Vec<[f32; 3]>>,
    /// The work done so far.
    pub stats: Stats,
    /// Whether the next solve's direction is expected to be cut, and what it may start from.
    expect: Expectation,
    carried: Option<Vec<V3>>,
}

/// ppf's `cut_solve::Expectation`: a solve may stop early once the last two line searches were
/// cut (for a step's first solve, the first line searches of the last two steps) and the last
/// solve to `cg_tol` was long enough for stopping early to save anything.
#[derive(Default)]
struct Expectation {
    cuts_in_a_row: u32,
    first_cuts_in_a_row: u32,
    first_search_pending: bool,
    last_full_solve: u32,
}

impl Expectation {
    const CUTS: u32 = 2;
    const SHORTEST_FULL_SOLVE: u32 = 128;
    fn begin_step(&mut self) {
        self.cuts_in_a_row = if self.first_cuts_in_a_row >= Self::CUTS {
            Self::CUTS
        } else {
            0
        };
        self.first_search_pending = true;
    }
    fn expects_cut(&self) -> bool {
        self.cuts_in_a_row >= Self::CUTS && self.last_full_solve >= Self::SHORTEST_FULL_SOLVE
    }
    fn record_search(&mut self, cut: bool) {
        self.cuts_in_a_row = if cut { self.cuts_in_a_row + 1 } else { 0 };
        if std::mem::take(&mut self.first_search_pending) {
            self.first_cuts_in_a_row = if cut { self.first_cuts_in_a_row + 1 } else { 0 };
        }
    }
}

/// `Solver::state`'s bytes before its vertices: the vertex count, the frame, the last step's
/// length, the time and the early stop's four numbers.
const STATE_HEAD: usize = 36;

/// The most of an early-stopped direction a step takes.
const HELD_BACK_FRACTION: f32 = 0.8;

/// What the solver has done since it started, summed over every step.
#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    pub steps: u32,
    /// Newton iterations, each one linear solve and one line search.
    pub newton: u32,
    /// PCG iterations over all solves.
    pub pcg: u32,
    /// Line searches a contact cut short.
    pub cuts: u32,
    /// Contact forces assembled over all Newton iterations.
    pub contacts: u32,
}

impl Solver {
    pub fn new(scene: &Scene) -> Result<Solver, StepError> {
        let mesh = Mesh::new(scene).map_err(StepError::Scene)?;
        let stat = StaticMesh::new(&scene.colliders).map_err(StepError::Scene)?;
        let n = mesh.rest.len();
        if scene
            .stitches
            .iter()
            .flat_map(|s| s.vertices)
            .any(|v| v as usize >= n)
        {
            return Err(StepError::Scene(
                "a stitch names a vertex no shell has".into(),
            ));
        }
        let pairs = mesh
            .faces
            .iter()
            .flat_map(|f| [(f[0], f[1]), (f[1], f[2]), (f[0], f[2])])
            .chain(mesh.hinges.iter().flat_map(|h| {
                [
                    (h[0], h[1]),
                    (h[0], h[2]),
                    (h[0], h[3]),
                    (h[1], h[2]),
                    (h[1], h[3]),
                    (h[2], h[3]),
                ]
            }))
            .chain(scene.stitches.iter().flat_map(|s| {
                let [a, b] = s.vertices;
                [(a, a), (a, b), (b, a), (b, b)]
            }));
        let sys = System::new(n, BlockCsr::pattern(n, pairs));
        let trees = Trees::new(&mesh, &stat);
        let x = mesh.rest.clone();
        let mut params = scene.params;
        params.dt = params.dt.min((0.9999 / params.fps) as f32);
        Ok(Solver {
            prev: x.clone(),
            frames: vec![x.iter().map(|p| p.0).collect()],
            x,
            prev_dt: params.dt,
            time: 0.0,
            frame: 0,
            mesh,
            stat,
            analytic: Analytic {
                walls: scene.walls.clone(),
                spheres: scene.spheres.clone(),
            },
            pins: scene.pins.clone(),
            stitches: scene.stitches.clone(),
            params,
            trees,
            sys,
            stats: Stats::default(),
            expect: Expectation::default(),
            carried: None,
        })
    }

    pub fn time(&self) -> f64 {
        self.time
    }

    pub fn positions(&self) -> impl Iterator<Item = [f32; 3]> + '_ {
        self.x.iter().map(|p| p.0)
    }

    /// Frames written so far, frame 0 being the start; each holds every shell vertex. After a
    /// `restore`, those before it are empty.
    pub fn frames(&self) -> &[Vec<[f32; 3]>] {
        &self.frames
    }

    /// What a step carries to the next, as bytes: positions now and one step ago, the last step's
    /// length, the time, the frame last written and its vertices, and the early stop's record.
    /// `restore` on a solver made from the same scene goes on as if it had never stopped: the
    /// frames that follow are the same bytes. `stats` are not kept.
    pub fn state(&self) -> Vec<u8> {
        let e = &self.expect;
        let last = self.frames.last().expect("frame 0 is written at the start");
        let mut out = Vec::with_capacity(STATE_HEAD + 36 * self.x.len());
        out.extend((self.x.len() as u32).to_le_bytes());
        out.extend(self.frame.to_le_bytes());
        out.extend(self.prev_dt.to_le_bytes());
        out.extend(self.time.to_le_bytes());
        for n in [
            e.cuts_in_a_row,
            e.first_cuts_in_a_row,
            u32::from(e.first_search_pending),
            e.last_full_solve,
        ] {
            out.extend(n.to_le_bytes());
        }
        for p in self.x.iter().chain(&self.prev).map(|p| &p.0).chain(last) {
            for c in p {
                out.extend(c.to_le_bytes());
            }
        }
        out
    }

    /// Goes on from `state` (`Solver::state` of a solver made from the same scene). The frames
    /// before the one it was written at are left empty.
    pub fn restore(&mut self, state: &[u8]) -> Result<(), StepError> {
        let n = self.x.len();
        let wrong = || StepError::Scene("the state is not this scene's".into());
        if state.len() != STATE_HEAD + 36 * n {
            return Err(wrong());
        }
        let u32_at = |i: usize| u32::from_le_bytes(state[i..i + 4].try_into().unwrap());
        let f32_at = |i: usize| f32::from_le_bytes(state[i..i + 4].try_into().unwrap());
        if u32_at(0) as usize != n {
            return Err(wrong());
        }
        let frame = u32_at(4) as i32;
        if frame < 0 {
            return Err(wrong());
        }
        let points = |from: usize| -> Vec<V3> {
            (0..n)
                .map(|i| V3(std::array::from_fn(|d| f32_at(from + 12 * i + 4 * d))))
                .collect()
        };
        self.frame = frame;
        self.prev_dt = f32_at(8);
        self.time = f64::from_le_bytes(state[12..20].try_into().unwrap());
        self.expect = Expectation {
            cuts_in_a_row: u32_at(20),
            first_cuts_in_a_row: u32_at(24),
            first_search_pending: u32_at(28) != 0,
            last_full_solve: u32_at(32),
        };
        self.x = points(STATE_HEAD);
        self.prev = points(STATE_HEAD + 12 * n);
        self.frames = vec![Vec::new(); frame as usize];
        self.frames
            .push(points(STATE_HEAD + 24 * n).iter().map(|p| p.0).collect());
        Ok(())
    }

    /// Steps until `frame` (at `params.fps`) has been written.
    pub fn run_to_frame(&mut self, frame: usize) -> Result<(), StepError> {
        while self.frames.len() <= frame {
            self.advance()?;
        }
        Ok(())
    }

    /// Where pin `k` is at time `t`, and how far it moved since `t0`.
    fn pin_at(&self, k: usize, t: f64, t0: f64) -> (V3, V3) {
        let pin = &self.pins[k];
        let start = self.mesh.rest[pin.vertex as usize];
        let Some(m) = pin.motion else {
            return (start, V3::ZERO);
        };
        let at = |t: f64| {
            if t < m.t_start {
                return start;
            }
            let s = if t >= m.t_end {
                1.0
            } else {
                (t - m.t_start) / (m.t_end - m.t_start)
            };
            V3(std::array::from_fn(|d| {
                (f64::from(start[d]) + f64::from(m.delta[d]) * s) as f32
            }))
        };
        let p = at(t);
        (p, p - at(t0))
    }

    fn target(&self, pin_pos: &[V3], dt: f32, out: &mut [V3]) {
        let g = v3(self.params.gravity);
        let ratio = dt / self.prev_dt;
        let dt2 = dt * dt;
        for i in 0..self.x.len() {
            out[i] = match self.mesh.vert_pin[i] {
                Some(k) => pin_pos[k as usize],
                None => {
                    let (c, p) = (self.x[i], self.prev[i]);
                    V3(std::array::from_fn(|d| {
                        c[d] + ((c[d] - p[d]) * ratio + dt2 * g[d])
                    }))
                }
            };
        }
    }

    /// Inertia and air drag on free vertices, into the diagonal blocks.
    fn momentum(&mut self, y: &[V3], target: &[V3], dt: f32, force: &mut [V3]) {
        let (mesh, p) = (&self.mesh, &self.params);
        let dt2 = dt * dt;
        for i in 0..y.len() {
            if mesh.vert_pin[i].is_some() {
                continue;
            }
            let (mass, area, x) = (mesh.vert_mass[i], mesh.vert_area[i], self.x[i]);
            let mut normal = V3::ZERO;
            for &f in mesh.vert_faces.of(i) {
                let z = mesh.faces[f as usize].map(|v| y[v as usize]);
                normal += (z[1] - z[0]).cross(z[2] - z[0]);
            }
            if normal.sq() != 0.0 {
                normal = normal.normalized();
            }
            let mut f = V3::ZERO;
            let mut h = M3::ZERO;
            if !normal.is_zero() && p.air_density != 0.0 {
                let z = y[i] - x;
                let proj = M3::identity() - normal.outer(normal);
                let g = normal * normal.dot(z) * (1.0 / dt2)
                    + p.air_friction * (proj * z) * (1.0 / dt2);
                f += area * p.air_density * g;
                h += area
                    * p.air_density
                    * (normal.outer(normal) * (1.0 / dt2) + p.air_friction * proj * (1.0 / dt2));
            }
            f += mass * ((y[i] - target[i]) * (1.0 / dt2));
            h += mass * M3::diag(1.0 / dt2);
            force[i] += f;
            self.sys.diag[i] += h;
        }
    }

    /// Membrane and bending into the fixed pattern.
    fn elastic(&mut self, y: &[V3], force: &mut [V3]) {
        let mesh = &self.mesh;
        for (i, f) in mesh.faces.iter().enumerate() {
            if mesh.face_fixed[i] {
                continue;
            }
            let x = f.map(|v| y[v as usize]);
            let elastic = (mesh.face_mu[i] > 0.0).then(|| {
                membrane::face_force_hessian(
                    x,
                    mesh.inv_rest[i],
                    mesh.face_mu[i],
                    mesh.face_lambda[i],
                    mesh.face_mass[i],
                )
            });
            let inflate = (mesh.face_pressure[i] > 0.0)
                .then(|| pressure::force_hessian(x, mesh.face_pressure[i]));
            for (g, h) in [elastic, inflate].into_iter().flatten() {
                for a in 0..3 {
                    force[f[a] as usize] += g[a];
                    for b in 0..3 {
                        self.sys.add_fixed(f[a] as usize, f[b] as usize, h[a][b]);
                    }
                }
            }
        }
        for (i, h) in mesh.hinges.iter().enumerate() {
            let order = [h[2], h[1], h[0], h[3]];
            let density = bend::areal_density(
                h.map(|v| mesh.vert_mass[v as usize]),
                h.map(|v| mesh.vert_area[v as usize]),
            );
            let k = if mesh.hinge_fixed[i] {
                0.0
            } else {
                bend::stiffness(
                    mesh.hinge_bend[i],
                    mesh.hinge_length[i],
                    mesh.hinge_area[i],
                    density,
                )
            };
            if k <= 0.0 {
                continue;
            }
            let moved = h.iter().any(|&v| y[v as usize] != mesh.rest[v as usize]);
            let Some((g, hess)) = bend::force_hessian(order.map(|v| y[v as usize]), 0.0, moved)
            else {
                continue;
            };
            for a in 0..4 {
                force[order[a] as usize] += k * g[a];
                for b in 0..4 {
                    let block = M3(std::array::from_fn(|r| {
                        std::array::from_fn(|c| k * hess[3 * a + r][3 * b + c])
                    }));
                    self.sys
                        .add_fixed(order[a] as usize, order[b] as usize, block);
                }
            }
        }
    }

    /// Stitch springs into the fixed pattern, after the elastic terms as ppf assembles them.
    fn stitches(&mut self, y: &[V3], force: &mut [V3]) {
        let (mesh, factor) = (&self.mesh, self.params.stitch_length_factor);
        for s in &self.stitches {
            let v = s.vertices.map(|i| i as usize);
            let (g, h) = stitch::force_hessian(
                v.map(|i| y[i]),
                v.map(|i| mesh.vert_reach[i].ghat),
                v.map(|i| mesh.vert_reach[i].offset),
                factor,
                s.stiffness,
            );
            for a in 0..2 {
                force[v[a]] += g[a];
                for b in 0..2 {
                    self.sys.add_fixed(v[a], v[b], h[a][b]);
                }
            }
        }
    }

    /// One implicit step of `params.dt` (or less, when contact holds it back).
    pub fn advance(&mut self) -> Result<(), StepError> {
        let n = self.x.len();
        let p = self.params;
        let mut dt = p.dt;
        let t_end = self.time + f64::from(dt);
        let pins: Vec<(V3, V3)> = (0..self.pins.len())
            .map(|k| self.pin_at(k, t_end, self.time))
            .collect();
        let mut pin_pos: Vec<V3> = pins.iter().map(|q| q.0).collect();
        let prescribed: Vec<bool> = self.mesh.vert_pin.iter().map(|q| q.is_some()).collect();
        let mut target = vec![V3::ZERO; n];
        self.target(&pin_pos, dt, &mut target);
        let mut y = self.x.clone();
        self.trees.rebuild(&self.mesh, &self.x);
        let mut force = vec![V3::ZERO; n];
        let mut dx = vec![V3::ZERO; n];
        let mut toi_advanced = 0.0f64;
        let mut step = 1u32;
        let mut final_step = false;
        self.expect.begin_step();
        self.carried = None;
        // The early stop's bound, dt^2 / mass a row; none when a free vertex has no mass.
        let bound: Option<Vec<f32>> = (0..n)
            .map(|i| match prescribed[i] {
                true => Some(1.0),
                false => (self.mesh.vert_mass[i] > 0.0).then(|| dt * dt / self.mesh.vert_mass[i]),
            })
            .collect();
        loop {
            if !final_step && p.max_newton_steps > 0 && step >= p.max_newton_steps {
                return Err(StepError::Stalled);
            }
            if final_step {
                if toi_advanced < 1.0 {
                    let back = 1.0 - toi_advanced as f32;
                    for (k, q) in pins.iter().enumerate() {
                        if self.pins[k].motion.is_some() {
                            pin_pos[k] = pin_pos[k] - back * q.1;
                        }
                    }
                }
                dt = (f64::from(dt) * toi_advanced) as f32;
                self.target(&pin_pos, dt, &mut target);
            }
            force.iter_mut().for_each(|f| *f = V3::ZERO);
            for i in 0..n {
                dx[i] = if prescribed[i] {
                    y[i] - target[i]
                } else {
                    V3::ZERO
                };
            }
            self.sys.clear();
            self.momentum(&y, &target, dt, &mut force);
            self.elastic(&y, &mut force);
            self.stitches(&y, &mut force);
            let reference = self.sys.fixed.clone();
            let eval = Eval {
                mesh: &self.mesh,
                stat: &self.stat,
                analytic: &self.analytic,
                x0: &self.x,
                x: &y,
                reference: &reference,
            };
            contact::assemble(&mut self.trees, &eval, &mut self.sys, &mut force)
                .map_err(StepError::Contact)?;
            self.stats.contacts += self.sys.contacts;
            self.sys.finish();
            let increment: Vec<V3> = (0..n).map(|i| y[i] - target[i]).collect();
            self.sys.prescribe(&prescribed, &increment, &mut force);
            // A direction the line search is expected to cut may stop early (`pcg::Early`).
            let armed = !final_step && self.expect.expects_cut();
            if let Some(c) = self.carried.as_mut() {
                for i in (0..n).filter(|&i| prescribed[i]) {
                    c[i] = dx[i];
                }
            }
            let early = (armed && bound.is_some()).then(|| pcg::Early {
                bound: bound.as_deref().unwrap_or_default(),
                start: self.carried.as_deref(),
            });
            let (iterations, stopped_early) =
                pcg::solve(&self.sys, &force, &mut dx, p.cg_tol, p.cg_max_iter, early)
                    .map_err(StepError::Solve)?;
            self.stats.pcg += iterations;
            if !stopped_early {
                self.expect.last_full_solve = iterations;
            }
            let max_dx = dx.iter().fold(0.0f32, |m, d| m.max(d.norm()));
            let toi_recale = if max_dx > 0.0 {
                (p.max_dx / max_dx).min(1.0)
            } else {
                1.0
            };
            let pre = y.clone();
            for i in 0..n {
                y[i] = y[i] - toi_recale * dx[i];
            }
            let mut toi = contact::line_search(
                &mut self.trees,
                &self.mesh,
                &self.stat,
                &self.analytic,
                &pre,
                &y,
                p.line_search_max_t,
                p.ccd_eps,
            )
            .map_err(StepError::Contact)?;
            if toi <= f32::EPSILON {
                return Err(StepError::Contact("the line search cannot move".into()));
            }
            let cut = toi_recale * toi < 1.0;
            self.stats.cuts += u32::from(cut);
            // An early-stopped direction is never taken whole, and the step does not end on it.
            let held_back = stopped_early && !cut;
            if stopped_early {
                toi = toi.min(HELD_BACK_FRACTION);
            }
            if !final_step {
                self.expect.record_search(cut);
                toi_advanced += (1.0 - toi_advanced).max(0.0) * f64::from(toi_recale * toi);
                // What the next solve may start from: the part of this direction left untaken.
                self.carried = (bound.is_some() && self.expect.expects_cut()).then(|| {
                    let rest = 1.0 - toi_recale * toi;
                    dx.iter().map(|&d| rest * d).collect()
                });
            }
            for i in 0..n {
                y[i] = pre[i] + toi * (y[i] - pre[i]);
            }
            if final_step {
                break;
            }
            if toi_advanced >= f64::from(p.target_toi) && step >= p.min_newton_steps && !held_back {
                final_step = true;
            } else {
                step += 1;
                self.target(&pin_pos, dt, &mut target);
            }
        }
        self.stats.steps += 1;
        self.stats.newton += step + 1;
        let t_prev = self.time;
        self.prev_dt = dt;
        self.time += f64::from(dt);
        let old = std::mem::replace(&mut self.x, y);
        self.prev = old;
        self.write_frames(t_prev);
        Ok(())
    }

    /// Every frame crossed by the last step, linearly between its two poses; pinned vertices at
    /// their pin's exact place plus the lerp of their residual.
    fn write_frames(&mut self, t_prev: f64) {
        let new_frame = (self.time * self.params.fps).floor() as i32;
        let span = self.time - t_prev;
        for f in self.frame + 1..=new_frame {
            let t = f64::from(f) / self.params.fps;
            let alpha = if span > 1e-12 {
                ((t - t_prev) / span).clamp(0.0, 1.0) as f32
            } else {
                1.0
            };
            let mut out = Vec::with_capacity(self.x.len());
            for i in 0..self.x.len() {
                let (pv, cv) = (self.prev[i], self.x[i]);
                let o = match self.mesh.vert_pin[i] {
                    Some(k) => {
                        let (at_f, at_p, at_c) = (
                            self.pin_at(k as usize, t, t).0,
                            self.pin_at(k as usize, t_prev, t_prev).0,
                            self.pin_at(k as usize, self.time, self.time).0,
                        );
                        V3(std::array::from_fn(|d| {
                            let rp = pv[d] - at_p[d];
                            let rc = cv[d] - at_c[d];
                            at_f[d] + rp + alpha * (rc - rp)
                        }))
                    }
                    None => V3(std::array::from_fn(|d| pv[d] + alpha * (cv[d] - pv[d]))),
                };
                out.push(o.0);
            }
            self.frames.push(out);
        }
        self.frame = self.frame.max(new_frame);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Collider, Material, Shell};

    /// A sheet 3 cm over a box, falling onto it and folding over its edge.
    fn scene() -> Scene {
        let n = 8;
        let vertices = (0..=n)
            .flat_map(|j| (0..=n).map(move |i| [i as f32 * 0.03, 0.13, j as f32 * 0.03]))
            .collect();
        let faces = (0..n)
            .flat_map(|j| {
                (0..n).flat_map(move |i| {
                    let a = j * (n + 1) + i;
                    [[a, a + 1, a + n + 2], [a, a + n + 2, a + n + 1]]
                })
            })
            .collect();
        let [x0, x1, y1] = [-0.05f32, 0.15, 0.1];
        let corners: Vec<[f32; 3]> = (0..8)
            .map(|k| {
                [
                    if k & 1 == 0 { x0 } else { x1 },
                    if k & 2 == 0 { 0.0 } else { y1 },
                    if k & 4 == 0 { x0 } else { x1 },
                ]
            })
            .collect();
        let faces_box = vec![
            [0, 1, 3],
            [0, 3, 2],
            [4, 6, 7],
            [4, 7, 5],
            [0, 4, 5],
            [0, 5, 1],
            [2, 3, 7],
            [2, 7, 6],
            [0, 2, 6],
            [0, 6, 4],
            [1, 5, 7],
            [1, 7, 3],
        ];
        Scene {
            shells: vec![Shell {
                vertices,
                faces,
                uv: None,
                material: Material {
                    density: 1.0,
                    young: 5500.0,
                    poisson: 0.35,
                    bend: 4.3,
                    bend_warp: 0.0,
                    bend_weft: 0.0,
                    pressure: 0.0,
                    shrink_x: 1.0,
                    shrink_y: 1.0,
                    contact_gap: 1e-3,
                    contact_offset: 0.0,
                },
            }],
            colliders: vec![Collider {
                vertices: corners,
                faces: faces_box,
                contact_gap: 1e-3,
                contact_offset: 0.0,
            }],
            ..Scene::default()
        }
    }

    #[test]
    fn a_sheet_starting_inside_the_contact_offset_names_the_pair() {
        let mut s = scene();
        s.shells[0].vertices.iter_mut().for_each(|v| v[1] = 0.105);
        s.colliders[0].contact_offset = 0.01;
        let Err(err) = Solver::new(&s).and_then(|mut x| x.run_to_frame(1)) else {
            panic!("the sheet starts inside the offset")
        };
        let err = err.to_string();
        assert!(
            err.contains("cloth vertex") && err.contains("collider triangle"),
            "{err}"
        );
    }

    #[test]
    fn a_restored_solver_goes_on_as_if_it_never_stopped() {
        let mut whole = Solver::new(&scene()).unwrap();
        whole.run_to_frame(30).unwrap();
        let mut first = Solver::new(&scene()).unwrap();
        first.run_to_frame(11).unwrap();
        let mut rest = Solver::new(&scene()).unwrap();
        rest.restore(&first.state()).unwrap();
        assert_eq!(rest.frames()[11], first.frames()[11]);
        rest.run_to_frame(30).unwrap();
        assert!(whole.stats.cuts > 0, "the sheet reaches the box");
        assert_eq!(rest.frames()[30], whole.frames()[30]);
        assert_eq!(rest.state(), whole.state());
        assert!(Solver::new(&scene())
            .unwrap()
            .restore(&first.state()[1..])
            .is_err());
    }
}
