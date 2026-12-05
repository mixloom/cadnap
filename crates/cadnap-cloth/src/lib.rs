//! cadnap's cloth core: a deterministic, single-precision port of the shell part of
//! ppf-contact-solver (ZOZO Research, Apache-2.0): implicit Newton steps solved by
//! block-Jacobi PCG, Baraff-Witkin membrane and dihedral bending, cubic-barrier contact
//! (self, between shells, against static meshes, walls and spheres) kept penetration-free by a
//! CCD line search over linear BVHs, with fixed and scripted pins, vertex stitches, UV shrink,
//! warp/weft bending and pressure.
//!
//! One thread, one summation order: the same scene gives the same bytes on every run.

mod accd;
mod barrier;
mod bend;
mod build;
mod contact;
mod distance;
mod lbvh;
mod math;
mod matrix;
mod membrane;
mod pcg;
mod pressure;
mod solver;
mod sphere;
mod stitch;

pub use solver::{Solver, Stats, StepError};

/// A shell's material, in ppf's units: `young` and the bending `bend` are per unit density
/// (the energy is scaled by the face mass), lengths are metres.
#[derive(Clone, Copy, Debug)]
pub struct Material {
    /// Mass per area, kg/m².
    pub density: f32,
    pub young: f32,
    pub poisson: f32,
    pub bend: f32,
    /// Extra bending stiffness along the UV x (warp) and y (weft) directions, added to `bend`
    /// by how a hinge's edge runs in UV; needs `Shell::uv`.
    pub bend_warp: f32,
    pub bend_weft: f32,
    /// Inflating pressure on a closed shell, pushing along the face normals.
    pub pressure: f32,
    /// The rest shape scaled along UV x and y (1 keeps it); needs `Shell::uv`.
    pub shrink_x: f32,
    pub shrink_y: f32,
    /// The distance at which contact starts pushing, m.
    pub contact_gap: f32,
    /// Extra thickness kept on top of the gap, m.
    pub contact_offset: f32,
}

/// A triangle mesh that moves.
#[derive(Clone, Debug)]
pub struct Shell {
    pub vertices: Vec<[f32; 3]>,
    pub faces: Vec<[u32; 3]>,
    /// A texture coordinate per vertex: the material frame for shrink and warp/weft bending.
    pub uv: Option<Vec<[f32; 2]>>,
    pub material: Material,
}

/// Pulls one vertex toward another, in the same shell or across shells (vertices indexed across
/// all shells, in order); it rests at the two vertices' mean contact gap.
#[derive(Clone, Copy, Debug)]
pub struct Stitch {
    pub vertices: [u32; 2],
    pub stiffness: f32,
}

/// A triangle mesh that never moves.
#[derive(Clone, Debug)]
pub struct Collider {
    pub vertices: Vec<[f32; 3]>,
    pub faces: Vec<[u32; 3]>,
    pub contact_gap: f32,
    pub contact_offset: f32,
}

/// A static infinite plane; shells stay on the side `normal` points to.
#[derive(Clone, Copy, Debug)]
pub struct Wall {
    pub point: [f32; 3],
    pub normal: [f32; 3],
    pub contact_gap: f32,
}

/// A static solid sphere; shells stay outside it.
#[derive(Clone, Copy, Debug)]
pub struct Sphere {
    pub center: [f32; 3],
    pub radius: f32,
    pub contact_gap: f32,
}

/// Holds a vertex (indexed across all shells, in order) where it starts, or moves it by `delta`
/// linearly between `t_start` and `t_end` seconds.
#[derive(Clone, Copy, Debug)]
pub struct Pin {
    pub vertex: u32,
    pub motion: Option<Motion>,
}

#[derive(Clone, Copy, Debug)]
pub struct Motion {
    pub delta: [f32; 3],
    pub t_start: f64,
    pub t_end: f64,
}

/// Solver settings. The defaults are ppf's but two, picked for settling a cover: `dt` is a whole
/// frame (clamped to 0.9999 / fps, as ppf does) and `target_toi` is 0.99. With ppf's 0.01 and 0.25,
/// a contact the Newton direction keeps aiming through ends every step at ~40 % of its `dt`: four or
/// five short steps a frame, each with less implicit damping, so a cover creeps on for tens of extra
/// frames. At 0.99 such a step keeps solving until it has covered nearly all of its `dt`; at exactly
/// 1 it would need an uncut search to finish, and a contact that cuts every search would hold it for
/// dozens of Newton iterations.
#[derive(Clone, Copy, Debug)]
pub struct Params {
    pub dt: f32,
    pub fps: f64,
    pub gravity: [f32; 3],
    pub air_density: f32,
    pub air_friction: f32,
    pub cg_tol: f32,
    pub cg_max_iter: u32,
    pub ccd_eps: f32,
    pub line_search_max_t: f32,
    pub max_dx: f32,
    pub target_toi: f32,
    pub min_newton_steps: u32,
    pub max_newton_steps: u32,
    /// A stitch's spring stops stiffening past this many rest lengths.
    pub stitch_length_factor: f32,
}

impl Default for Params {
    fn default() -> Self {
        Params {
            dt: 1.0 / 60.0,
            fps: 60.0,
            gravity: [0.0, -9.8, 0.0],
            air_density: 1e-3,
            air_friction: 0.2,
            cg_tol: 1e-3,
            cg_max_iter: 10000,
            ccd_eps: 1e-7,
            line_search_max_t: 1.25,
            max_dx: 1.0,
            target_toi: 0.99,
            min_newton_steps: 0,
            max_newton_steps: 2048,
            stitch_length_factor: 10.0,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Scene {
    pub shells: Vec<Shell>,
    pub colliders: Vec<Collider>,
    pub walls: Vec<Wall>,
    pub spheres: Vec<Sphere>,
    pub pins: Vec<Pin>,
    pub stitches: Vec<Stitch>,
    pub params: Params,
}
