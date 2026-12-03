//! Two round holes drilled into a board's face, one after the other, leave a closed solid: the
//! second hole's rim lines up with the first's (both 25-gons with a corner on the same line).
use cadnap_solid::moved;
use forma_core::boolean::{boolean_op, BoolOp};
use forma_core::invariants::MeshInvariants;
use forma_core::math::Vec3;
use forma_core::primitives::{make_box, make_cone};
use forma_core::PolyMesh;

fn board() -> PolyMesh {
    let mut b = make_box(564.0, 560.0, 18.0, 0);
    b.translate(Vec3::new(300.0, 280.0, 109.0));
    b
}

/// A 25-sided rod of radius 4, 9.5 long up from z = 99.5 at (x, y), turned a quarter about z.
fn rod(x: f64, y: f64) -> PolyMesh {
    let mut c = make_cone(4.0, 4.0, 9.5, 25, 0);
    c.translate(Vec3::new(0.0, 0.0, 4.75));
    moved(&c, &[0.0, -1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, x, y, 99.5, 1.0])
}

#[test]
fn two_holes_in_a_line_leave_a_closed_board() {
    let once = boolean_op(&board(), &rod(550.0, 50.0), BoolOp::Difference, None, 0).unwrap();
    assert!(MeshInvariants::compute(&once).is_valid_solid(), "first hole");
    let twice = boolean_op(&once, &rod(550.0, 510.0), BoolOp::Difference, None, 0).unwrap();
    let mut count = std::collections::HashMap::<(usize, usize), i32>::new();
    for f in &twice.faces {
        let n = f.verts.len();
        for k in 0..n {
            let (a, b) = (f.verts[k], f.verts[(k + 1) % n]);
            *count.entry((a.min(b), a.max(b))).or_default() += 1;
        }
    }
    for ((a, b), c) in &count {
        if *c != 2 {
            eprintln!("edge x{c}: {:?} - {:?}", twice.verts[*a], twice.verts[*b]);
        }
    }
    let inv = MeshInvariants::compute(&twice);
    assert!(inv.is_valid_solid(), "second hole: {inv:?}");
}

/// A 25-sided rod of radius 4, 9.5 long along its matrix's z from its matrix's origin.
fn rod_at(m: [f64; 16]) -> PolyMesh {
    let mut c = make_cone(4.0, 4.0, 9.5, 25, 0);
    c.translate(Vec3::new(0.0, 0.0, 4.75));
    moved(&c, &m)
}

/// Drills `holes` 9 mm deep holes, one by one, at seeded positions into the board's `faces` (0
/// bottom, 1 top, 2 front edge, 3 left edge), half of them on a 32 mm grid so rims line up; after
/// each the board must be a closed solid with one more hole's volume gone.
fn drill_seeded(seed: u64, holes: usize, faces: &[usize]) {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    let hole = 0.5 * 25.0 * 16.0 * (2.0 * std::f64::consts::PI / 25.0).sin() * 9.0;
    let mut part = board();
    let expected = MeshInvariants::compute(&part).volume;
    let mut taken: Vec<(usize, f64, f64)> = Vec::new();
    let mut k = 0;
    while k < holes {
        let face = faces[(next() * faces.len() as f64) as usize];
        let grid = next() < 0.5;
        // (u, v): along the face, x then y or z; kept clear of the board's edges.
        let (u_lo, u_hi, v_lo, v_hi) = match face {
            0 | 1 => (50.0, 550.0, 30.0, 530.0),
            2 => (30.0, 570.0, 109.0, 109.0),
            _ => (30.0, 530.0, 109.0, 109.0),
        };
        let pick = |t: f64, lo: f64, hi: f64| if grid { lo + ((t * (hi - lo) / 32.0).floor() * 32.0) } else { lo + t * (hi - lo) };
        let (u, v) = (pick(next(), u_lo, u_hi), pick(next(), v_lo, v_hi));
        // Top and bottom holes meet at mid-thickness, so they keep clear of each other too.
        let near = |f: usize| f == face || f.max(face) == 1;
        if taken.iter().any(|&(f, tu, tv)| near(f) && (tu - u).hypot(tv - v) < 12.0) {
            continue;
        }
        taken.push((face, u, v));
        let m = match face {
            0 => [0.0, -1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, u, v, 99.5, 1.0],
            1 => [1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, u, v, 118.5, 1.0],
            2 => [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, 0.0, u, -0.5, v, 1.0],
            _ => [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 17.5, u, v, 1.0],
        };
        part = boolean_op(&part, &rod_at(m), BoolOp::Difference, None, 0).unwrap();
        k += 1;
        let inv = MeshInvariants::compute(&part);
        let want = expected - k as f64 * hole;
        assert!(inv.is_valid_solid(), "seed {seed}, hole {k} {:?}: {inv:?}", taken.last().unwrap());
        assert!((inv.volume - want).abs() < 1e-6 * want, "seed {seed}, hole {k}: volume {} not {want}", inv.volume);
    }
}

#[test]
fn many_holes_in_one_face_leave_a_closed_board() {
    for seed in 0..8 {
        drill_seeded(seed, 24, &[0]);
    }
}

#[test]
fn many_holes_in_several_faces_leave_a_closed_board() {
    for seed in 100..106 {
        drill_seeded(seed, 24, &[0, 1, 2, 3]);
    }
}
