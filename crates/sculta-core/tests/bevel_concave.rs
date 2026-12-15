//! Bevels on an extruded concave outline, and a bevel too wide for its solid (mixloom-migration#1631).

use sculta_core::boolean::has_self_intersections;
use sculta_core::invariants::MeshInvariants;
use sculta_core::ops::{bevel_edges, bevel_edges_masked};
use sculta_core::primitives::{make_box, make_extrude_2d};
use sculta_core::EdgeSelector;

#[test]
fn an_extruded_t_bevels_into_a_closed_solid() {
    let t = [(0.0, 0.0), (40.0, 0.0), (40.0, 60.0), (100.0, 60.0), (100.0, 100.0), (-60.0, 100.0), (-60.0, 60.0), (0.0, 60.0)];
    let solid = make_extrude_2d(&t, 0.0, 58.0, 0).unwrap();
    let bevelled = bevel_edges(&solid, &EdgeSelector::All, 3.0, 1, 0).unwrap();
    let inv = MeshInvariants::compute(&bevelled);
    assert!(inv.is_valid_solid(), "{}", inv.summary_line("bevelled T"));
    assert!(!has_self_intersections(&bevelled));
    assert!(inv.volume < MeshInvariants::compute(&solid).volume);
}

#[test]
fn a_bevel_wider_than_the_solid_takes_fails_at_once() {
    let slab = make_box(800.0, 58.0, 400.0, 0);
    let error = bevel_edges(&slab, &EdgeSelector::All, 30.0, 4, 0).unwrap_err();
    assert!(error.contains("too wide"), "{error}");
}

#[test]
fn a_partial_vertical_mask_does_not_round_the_entire_prism() {
    let panel = make_box(360., 22., 720., 0);
    let vertical = EdgeSelector::Vertical;
    let edges = vertical.select(&panel);
    assert_eq!(edges.len(), 4);
    let rounded = bevel_edges_masked(&panel, &vertical, &[1, 0, 0, 0], 2., 3, 1).unwrap();
    for (i, &(a, b)) in edges.iter().enumerate() {
        for v in [a, b] {
            assert_eq!(rounded.verts.iter().any(|p| (*p - panel.verts[v]).len() < 1e-6), i != 0);
        }
    }
    assert!(bevel_edges_masked(&panel, &vertical, &[1], 2., 3, 1).is_err());
}
