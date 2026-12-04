//! Ported from ppf-contact-solver (ZOZO Research, Apache-2.0),
//! crates/ppf-cts-solver/src/kernels/energy/model/stitch.kernel.cpp and
//! crates/ppf-cts-solver/src/driver/assemble.rs (`stitch`), for the vertex-to-vertex stitches a
//! sewn cover uses (ppf's weights 1, 0, 0 on both sides).
//!
//! A stitch is a spring between two vertices resting at their mean contact gap; past
//! `length_factor` rest lengths (plus the two offsets) it stiffens no more and pulls in proportion
//! to its length.

use crate::math::{M3, V3};

/// A stitch's gradient per vertex and Hessian blocks per vertex pair, at positions `x`; `gap`
/// and `offset` are the vertices' contact gap and offset.
pub fn force_hessian(
    x: [V3; 2],
    gap: [f32; 2],
    offset: [f32; 2],
    length_factor: f32,
    stiffness: f32,
) -> ([V3; 2], [[M3; 2]; 2]) {
    let l0 = (gap[0] + gap[1]) / 2.0;
    let cap = length_factor * l0 + offset[0] + offset[1];
    let t = x[0] - x[1];
    let l = cap.min(t.norm());
    let n = V3(t.0.map(|c| c / l));
    let g = stiffness * (l / l0 - 1.0) * n;
    let r = (l - l0) / l;
    let c0 = (1.0 - r).max(0.0) / l0;
    let c1 = (r / l0).max(0.0);
    let h = stiffness * (c0 * n.outer(n) + M3::diag(c1));
    ([g, -g], [[h, -h], [-h, h]])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// At rest length a stitch is slack; stretched, its gradient points the two vertices apart
    /// (so the force pulls them together), and past the cap it grows only linearly.
    #[test]
    fn stitch_rests_at_the_mean_gap_and_caps_its_pull() {
        let pull = |d: f32| {
            let (g, h) = force_hessian(
                [V3::new(d, 0.0, 0.0), V3::ZERO],
                [1e-3, 3e-3],
                [0.0; 2],
                10.0,
                10.0,
            );
            assert_eq!(g[0], -g[1]);
            assert!(h[0][0].0[0][0] >= 0.0);
            g[0][0]
        };
        assert!(pull(2e-3).abs() < 1e-6);
        assert!(pull(4e-3) > 0.0);
        assert!((pull(0.04) - 2.0 * pull(0.02)).abs() < 1e-3 * pull(0.02));
    }
}
