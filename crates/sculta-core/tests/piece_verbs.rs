//! Smooth loft, varying-section sweep, rounded tube and shell open on any side.

use sculta_core::invariants::MeshInvariants;
use sculta_core::math::Vec3;
use sculta_core::ops::shell_solid_open;
use sculta_core::primitives::{make_loft_ext, make_sweep_sections, make_tube_rounded};
use sculta_core::PolyMesh;
use std::f64::consts::PI;

fn assert_solid(m: &PolyMesh, what: &str) {
    let inv = MeshInvariants::compute(m);
    assert!(inv.is_valid_solid(), "{what}: {}", inv.summary_line(what));
}

fn rect(w: f64, d: f64) -> Vec<(f64, f64)> {
    vec![(-w / 2.0, -d / 2.0), (w / 2.0, -d / 2.0), (w / 2.0, d / 2.0), (-w / 2.0, d / 2.0)]
}

#[test]
fn smooth_loft_runs_a_spline_through_its_sections() {
    let sections = vec![(0.0, rect(400.0, 300.0)), (200.0, rect(500.0, 380.0)), (400.0, rect(300.0, 200.0))];
    let ruled = make_loft_ext(&sections, 0, 0.0, false, false, 1).unwrap();
    let smooth = make_loft_ext(&sections, 0, 0.0, false, true, 1).unwrap();
    assert_solid(&smooth, "smooth loft");
    // 6 pieces a span: 13 rings of 4 points against 3.
    assert_eq!((ruled.verts.len(), smooth.verts.len()), (12, 52));
    // It passes through every section and bulges past the ruled loft between them.
    for (z, ring) in &sections {
        for &(x, y) in ring {
            assert!(smooth.verts.iter().any(|v| (*v - Vec3::new(x, y, *z)).len() < 1e-9));
        }
    }
    assert!(smooth.signed_volume() > ruled.signed_volume());
    // Fabric UVs: every face has them; round the bottom ring u runs on to its perimeter at the seam.
    assert!(smooth.faces.iter().all(|f| f.uvs.len() == f.verts.len()));
    assert!(smooth.faces.iter().any(|f| f.uvs.contains(&[1400.0, 0.0])));
}

#[test]
fn loft_without_align_joins_point_k_to_point_k() {
    // The top ring starts a quarter turn round: aligned, it would be turned back.
    let top = vec![(250.0, -150.0), (250.0, 150.0), (-250.0, 150.0), (-250.0, -150.0)];
    let sections = vec![(0.0, rect(500.0, 300.0)), (300.0, top)];
    let joined = make_loft_ext(&sections, 0, 0.0, false, false, 1).unwrap();
    assert_solid(&joined, "unaligned loft");
    let joins = |m: &PolyMesh, a: Vec3, b: Vec3| {
        let at = |p: Vec3| m.verts.iter().position(|v| (*v - p).len() < 1e-9).unwrap();
        let (a, b) = (at(a), at(b));
        m.faces.iter().any(|f| (0..f.verts.len()).any(|i| [f.verts[i], f.verts[(i + 1) % f.verts.len()]] == [a, b] || [f.verts[i], f.verts[(i + 1) % f.verts.len()]] == [b, a]))
    };
    let (a, b) = (Vec3::new(-250.0, -150.0, 0.0), Vec3::new(250.0, -150.0, 300.0));
    assert!(joins(&joined, a, b));
    let aligned = make_loft_ext(&sections, 0, 0.0, true, false, 1).unwrap();
    assert!(!joins(&aligned, a, b));
}

#[test]
fn sweep_takes_a_section_per_point_and_a_width_direction() {
    let path = [Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 300.0), Vec3::new(0.0, 0.0, 600.0)];
    let sections = vec![rect(100.0, 40.0), rect(160.0, 40.0), rect(100.0, 40.0)];
    let m = make_sweep_sections(&sections, &path, false, Some(Vec3::Y), 1).unwrap();
    assert_solid(&m, "varying sweep");
    // Width 160 along y at the middle point.
    let b = m.aabb();
    assert!((b.max.y - 80.0).abs() < 1e-9 && (b.max.x - 20.0).abs() < 1e-9, "{b:?}");
    assert!(m.faces.iter().all(|f| f.uvs.len() == f.verts.len()));

    let bad = make_sweep_sections(&[rect(100.0, 40.0), rect(60.0, 40.0)[..3].to_vec(), rect(1.0, 1.0)], &path, false, None, 1);
    assert!(bad.unwrap_err().contains("section 1 has 3 points"));
    let along = make_sweep_sections(&sections, &path, false, Some(Vec3::Z), 1);
    assert!(along.unwrap_err().contains("width direction"));
}

#[test]
fn closed_sweep_out_of_plane_unwinds_its_roll() {
    // A loop with no mirror symmetry: parallel transport comes round rolled (about 7 degrees).
    let n = 24;
    let path: Vec<Vec3> = (0..n)
        .map(|i| {
            let a = 2.0 * PI * i as f64 / n as f64;
            Vec3::new(500.0 * a.cos(), 500.0 * a.sin(), 300.0 * a.sin() + 200.0 * (2.0 * a).sin() + 150.0 * (3.0 * a).cos())
        })
        .collect();
    let m = make_sweep_sections(&[rect(60.0, 20.0)], &path, true, None, 1).unwrap();
    assert_solid(&m, "closed sweep");
    // Each band's twist: its rings' first edges (the section's x axis) seen down the band. Unwound,
    // the roll spreads over every band instead of landing all in the seam's.
    for k in 0..n {
        let k1 = (k + 1) % n;
        let d = (path[k1] - path[k]).normalized();
        let across = |e: Vec3| e - d * d.dot(e);
        let (e0, e1) = (across(m.verts[4 * k + 1] - m.verts[4 * k]), across(m.verts[4 * k1 + 1] - m.verts[4 * k1]));
        let twist = d.dot(e0.cross(e1)).atan2(e0.dot(e1));
        assert!(twist.abs() < 0.02, "band {k} twists {twist}");
    }
}

#[test]
fn sweep_folding_back_says_how_far_apart_its_points_need_to_be() {
    let path = [Vec3::new(0.0, 0.0, 0.0), Vec3::new(300.0, 0.0, 0.0), Vec3::new(300.0, 20.0, 0.0), Vec3::new(0.0, 20.0, 0.0)];
    let err = make_sweep_sections(&[rect(60.0, 60.0)], &path, false, None, 1).unwrap_err();
    assert!(err.contains("path points 1 and 2") && err.contains("20.000 apart") && err.contains("need 84.853"), "{err}");
}

#[test]
fn tube_bends_its_corners_on_arcs() {
    let (r, fillet) = (10.0, 50.0);
    let path = [Vec3::new(0.0, 0.0, 0.0), Vec3::new(200.0, 0.0, 0.0), Vec3::new(200.0, 200.0, 0.0)];
    let m = make_tube_rounded(&path, r, &[fillet], 32, false, 1).unwrap();
    assert_solid(&m, "rounded tube");
    // The corner's arc keeps 50 from the corner: nothing nearer than 50 - 50/√2 + r... and none at it.
    let corner = Vec3::new(200.0, 0.0, 0.0);
    let nearest = m.verts.iter().map(|v| (*v - corner).len()).fold(f64::INFINITY, f64::min);
    assert!(nearest > fillet * (2f64.sqrt() - 1.0) - r - 1.0, "{nearest}");
    // Centreline 150 + quarter arc + 150, a 32-gon's area round it.
    let area = 0.5 * 32.0 * r * r * (2.0 * PI / 32.0).sin();
    let length = 300.0 + PI * fillet / 2.0;
    assert!((m.signed_volume() / (area * length) - 1.0).abs() < 0.01, "{}", m.signed_volume());

    let tight = make_tube_rounded(&path, r, &[5.0], 32, false, 1).unwrap_err();
    assert!(tight.contains("tighter than the tube's radius"), "{tight}");
    let long = make_tube_rounded(&path, r, &[300.0], 32, false, 1).unwrap_err();
    assert!(long.contains("make the radii smaller"), "{long}");
}

#[test]
fn shell_opens_any_side() {
    let outer = sculta_core::primitives::make_box(100.0, 60.0, 40.0, 1);
    let front = shell_solid_open(&outer, 5.0, &[-Vec3::Y], 2).unwrap();
    assert_solid(&front, "shell open at the front");
    // Box less a 90 x 50 x 30 hollow and the front wall's 90 x 5 x 30 mouth.
    assert!((front.signed_volume() - (100.0 * 60.0 * 40.0 - 90.0 * 55.0 * 30.0)).abs() < 1e-6, "{}", front.signed_volume());
    let tray = shell_solid_open(&outer, 5.0, &[Vec3::Z, Vec3::X], 2).unwrap();
    assert_solid(&tray, "shell open at the top and right");
    assert!((tray.signed_volume() - (100.0 * 60.0 * 40.0 - 95.0 * 50.0 * 35.0)).abs() < 1e-6, "{}", tray.signed_volume());
    assert!(shell_solid_open(&outer, 5.0, &[Vec3::new(1.0, 1.0, 0.0)], 2).is_err());
}
