//! Ported from ppf-contact-solver (ZOZO Research, Apache-2.0),
//! crates/ppf-cts-solver/src/mesh.rs, crates/ppf-cts-solver/src/builder.rs and
//! crates/ppf-cts-solver/src/scene.rs (the shell parts).
//!
//! Everything fixed for a run: topology (edges, hinges, adjacency), rest shapes, masses and the
//! area-weighted contact parameters of vertices and edges.

use crate::math::{M2, V3};
use crate::{Collider, Scene};
use std::collections::BTreeMap;

/// A ragged adjacency list: `items[start[i]..start[i + 1]]`.
#[derive(Default)]
pub struct Adjacency {
    pub start: Vec<u32>,
    pub items: Vec<u32>,
}

impl Adjacency {
    fn from_lists(lists: Vec<Vec<u32>>) -> Adjacency {
        let mut a = Adjacency {
            start: vec![0],
            items: Vec::new(),
        };
        for l in lists {
            a.items.extend(l);
            a.start.push(a.items.len() as u32);
        }
        a
    }
    pub fn of(&self, i: usize) -> &[u32] {
        &self.items[self.start[i] as usize..self.start[i + 1] as usize]
    }
}

/// Contact reach parameters of one element.
#[derive(Clone, Copy, Default)]
pub struct Reach {
    pub ghat: f32,
    pub offset: f32,
}

/// The moving shells, concatenated.
pub struct Mesh {
    pub rest: Vec<V3>,
    pub faces: Vec<[u32; 3]>,
    pub face_mass: Vec<f32>,
    pub face_mu: Vec<f32>,
    pub face_lambda: Vec<f32>,
    pub inv_rest: Vec<M2>,
    pub face_reach: Vec<Reach>,
    pub face_fixed: Vec<bool>,
    pub edges: Vec<[u32; 2]>,
    pub edge_reach: Vec<Reach>,
    pub edge_fixed: Vec<bool>,
    pub edge_faces: Adjacency,
    /// `[e0, e1, wing0, wing1]`.
    pub hinges: Vec<[u32; 4]>,
    pub hinge_length: Vec<f32>,
    pub hinge_area: Vec<f32>,
    pub hinge_bend: Vec<f32>,
    pub hinge_fixed: Vec<bool>,
    pub vert_mass: Vec<f32>,
    pub vert_area: Vec<f32>,
    pub vert_reach: Vec<Reach>,
    /// The pin holding each vertex, if any.
    pub vert_pin: Vec<Option<u32>>,
    pub face_pressure: Vec<f32>,
    pub vert_faces: Adjacency,
    pub vert_edges: Adjacency,
}

/// The static colliders, concatenated.
#[derive(Default)]
pub struct StaticMesh {
    pub verts: Vec<V3>,
    pub faces: Vec<[u32; 3]>,
    pub face_reach: Vec<Reach>,
    pub edges: Vec<[u32; 2]>,
    pub edge_reach: Vec<Reach>,
    pub vert_reach: Vec<Reach>,
}

pub fn v3(p: [f32; 3]) -> V3 {
    V3(p)
}

fn area(v: &[V3], f: [u32; 3]) -> f32 {
    let (a, b, c) = (v[f[0] as usize], v[f[1] as usize], v[f[2] as usize]);
    0.5 * (b - a).cross(c - a).norm()
}

/// Unique edges in face-walk order with their faces.
fn edges_of(faces: &[[u32; 3]]) -> (Vec<[u32; 2]>, Vec<Vec<u32>>) {
    let mut index = BTreeMap::<(u32, u32), usize>::new();
    let mut edges = Vec::new();
    let mut edge_faces: Vec<Vec<u32>> = Vec::new();
    for (i, f) in faces.iter().enumerate() {
        for j in 0..3 {
            let (a, b) = (f[j], f[(j + 1) % 3]);
            let key = (a.min(b), a.max(b));
            match index.get(&key) {
                Some(&k) => {
                    if edge_faces[k].len() < 2 {
                        edge_faces[k].push(i as u32);
                    }
                }
                None => {
                    index.insert(key, edges.len());
                    edges.push([a, b]);
                    edge_faces.push(vec![i as u32]);
                }
            }
        }
    }
    (edges, edge_faces)
}

/// Hinges in face-walk order; an edge shared by more than two faces gets none.
fn hinges_of(faces: &[[u32; 3]]) -> (Vec<[u32; 4]>, Vec<[u32; 2]>) {
    let mut index = BTreeMap::<(u32, u32), usize>::new();
    let mut entries: Vec<([u32; 3], Option<(u32, u32)>, bool)> = Vec::new();
    for (i, f) in faces.iter().enumerate() {
        for j in 0..3 {
            let e = [f[j], f[(j + 1) % 3], f[(j + 2) % 3]];
            let key = (e[0].min(e[1]), e[0].max(e[1]));
            match index.get(&key) {
                Some(&k) => {
                    let entry = &mut entries[k];
                    if entry.1.is_some() {
                        entry.2 = true;
                    } else {
                        entry.1 = Some((e[2], i as u32));
                    }
                }
                None => {
                    index.insert(key, entries.len());
                    entries.push(([e[0], e[1], i as u32], None, false));
                }
            }
        }
    }
    let mut hinges = Vec::new();
    let mut hinge_faces = Vec::new();
    for (first, second, excluded) in entries {
        if let (Some((wing, face)), false) = (second, excluded) {
            let f0 = faces[first[2] as usize];
            let wing0 = (0..3)
                .map(|k| f0[k])
                .find(|&v| v != first[0] && v != first[1])
                .unwrap_or(0);
            hinges.push([first[0], first[1], wing0, wing]);
            hinge_faces.push([first[2], face]);
        }
    }
    (hinges, hinge_faces)
}

/// The inverse of a face's rest shape in its tangent plane. Where the face has a UV direction
/// (`uv_dir`, the unit direction of its first UV edge) the shape is turned to it and scaled by
/// `shrink` along UV x and y (ppf's `shell_rest_frame`, `shrunk_shell_rest`).
fn rest_inverse(x: [V3; 3], uv_dir: Option<[f32; 2]>, shrink: [f32; 2]) -> Result<M2, String> {
    let c0 = x[1] - x[0];
    let c1 = x[2] - x[0];
    let n = c0.cross(c1);
    let unit = |v: V3| {
        let l = v.norm();
        V3(v.0.map(|c| c / l))
    };
    let e2 = unit(n.cross(c0));
    let e1 = unit(c0);
    let mut d = M2([[e1.dot(c0), e1.dot(c1)], [e2.dot(c0), e2.dot(c1)]]);
    if let Some([c, s]) = uv_dir {
        let r = d.0;
        let turned = [
            [c * r[0][0] - s * r[1][0], c * r[0][1] - s * r[1][1]],
            [s * r[0][0] + c * r[1][0], s * r[0][1] + c * r[1][1]],
        ];
        d = M2([
            [shrink[0] * turned[0][0], shrink[0] * turned[0][1]],
            [shrink[1] * turned[1][0], shrink[1] * turned[1][1]],
        ]);
    }
    let det = d.det();
    if !(det.is_finite() && det != 0.0) {
        return Err("a shell face has zero area".into());
    }
    Ok(d.inverse())
}

/// Area-weighted average of face reach over the listed faces.
fn averaged(faces: &[u32], area: &[f32], reach: &[Reach]) -> Reach {
    let (mut g, mut o, mut w) = (0.0f32, 0.0f32, 0.0f32);
    for &f in faces {
        let a = area[f as usize];
        g += a * reach[f as usize].ghat;
        o += a * reach[f as usize].offset;
        w += a;
    }
    if w > 0.0 {
        Reach {
            ghat: g / w,
            offset: o / w,
        }
    } else {
        Reach::default()
    }
}

fn lists(n: usize, items: impl Iterator<Item = (usize, u32)>) -> Vec<Vec<u32>> {
    let mut l = vec![Vec::new(); n];
    for (i, v) in items {
        l[i].push(v);
    }
    l
}

impl Mesh {
    pub fn new(scene: &Scene) -> Result<Mesh, String> {
        let mut rest = Vec::new();
        let mut faces = Vec::new();
        let (
            mut face_mass,
            mut face_mu,
            mut face_lambda,
            mut face_reach,
            mut face_area,
            mut face_bend,
        ) = (
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        );
        // Per face: its UV corners, and the material's shrink, warp/weft bending and pressure.
        let (mut face_uv, mut face_shrink): (Vec<Option<[[f32; 2]; 3]>>, _) =
            (Vec::new(), Vec::new());
        let (mut face_warp, mut face_pressure) = (Vec::new(), Vec::new());
        for shell in &scene.shells {
            let base = rest.len() as u32;
            let m = shell.material;
            if !(m.density > 0.0 && m.young > 0.0 && m.poisson > 0.0 && m.poisson < 0.5) {
                return Err("a shell needs density > 0, young > 0 and 0 < poisson < 0.5".into());
            }
            if !(m.shrink_x > 0.0 && m.shrink_y > 0.0) {
                return Err("a shell's shrink must be positive".into());
            }
            if shell
                .uv
                .as_ref()
                .is_some_and(|uv| uv.len() != shell.vertices.len())
            {
                return Err("a shell's uv needs one coordinate per vertex".into());
            }
            rest.extend(shell.vertices.iter().map(|&p| v3(p)));
            let mu = m.young / (2.0 * (1.0 + m.poisson));
            let lambda = m.young * m.poisson / ((1.0 + m.poisson) * (1.0 - 2.0 * m.poisson));
            for f in &shell.faces {
                if f.iter().any(|&i| i as usize >= shell.vertices.len()) {
                    return Err("a shell face names a vertex it does not have".into());
                }
                let f = [f[0] + base, f[1] + base, f[2] + base];
                let a = area(&rest, f);
                faces.push(f);
                face_area.push(a);
                face_mass.push(m.density * a);
                face_mu.push(mu);
                face_lambda.push(lambda);
                face_bend.push(m.bend);
                face_uv.push(
                    shell
                        .uv
                        .as_ref()
                        .map(|uv| f.map(|v| uv[(v - base) as usize])),
                );
                face_shrink.push([m.shrink_x, m.shrink_y]);
                face_warp.push([m.bend_warp, m.bend_weft]);
                face_pressure.push(m.pressure);
                face_reach.push(Reach {
                    ghat: m.contact_gap,
                    offset: m.contact_offset,
                });
            }
        }
        let n = rest.len();
        let mut vert_pin = vec![None; n];
        for (k, pin) in scene.pins.iter().enumerate() {
            let slot = vert_pin
                .get_mut(pin.vertex as usize)
                .ok_or("a pin names a vertex no shell has")?;
            *slot = Some(k as u32);
        }
        let pinned = |v: u32| vert_pin[v as usize].is_some();
        let inv_rest = faces
            .iter()
            .enumerate()
            .map(|(i, f)| {
                let uv_dir = face_uv[i].and_then(|uv| {
                    let e = [uv[1][0] - uv[0][0], uv[1][1] - uv[0][1]];
                    let l = (e[0] * e[0] + e[1] * e[1]).sqrt();
                    (l > 0.0).then(|| [e[0] / l, e[1] / l])
                });
                rest_inverse(f.map(|v| rest[v as usize]), uv_dir, face_shrink[i])
            })
            .collect::<Result<Vec<_>, _>>()?;
        let face_fixed: Vec<bool> = faces.iter().map(|f| f.iter().all(|&v| pinned(v))).collect();
        let mut vert_area = vec![0.0f32; n];
        let mut vert_mass = vec![0.0f32; n];
        for (i, f) in faces.iter().enumerate() {
            for &v in f {
                vert_area[v as usize] += face_area[i] / 3.0;
            }
        }
        for (i, f) in faces.iter().enumerate() {
            for &v in f {
                vert_mass[v as usize] += face_mass[i] / 3.0;
            }
        }
        let vert_faces = lists(
            n,
            faces
                .iter()
                .enumerate()
                .flat_map(|(i, f)| f.map(|v| (v as usize, i as u32))),
        );
        let vert_reach = (0..n)
            .map(|v| averaged(&vert_faces[v], &face_area, &face_reach))
            .collect();
        let (edges, edge_faces) = edges_of(&faces);
        let edge_reach = edge_faces
            .iter()
            .map(|fs| averaged(fs, &face_area, &face_reach))
            .collect();
        let edge_fixed = edges.iter().map(|e| e.iter().all(|&v| pinned(v))).collect();
        let vert_edges = lists(
            n,
            edges
                .iter()
                .enumerate()
                .flat_map(|(i, e)| e.map(|v| (v as usize, i as u32))),
        );
        let (hinges, hinge_faces) = hinges_of(&faces);
        let mut hinge_length = Vec::new();
        let mut hinge_area = Vec::new();
        let mut hinge_bend = Vec::new();
        let mut hinge_fixed = Vec::new();
        for (h, hf) in hinges.iter().zip(&hinge_faces) {
            hinge_length.push((rest[h[0] as usize] - rest[h[1] as usize]).norm());
            let (mut bend, mut warp, mut weft, mut a, mut all_fixed) =
                (0.0f32, 0.0f32, 0.0f32, 0.0f32, true);
            // sin짼 of the hinge edge's angle from UV x, area-weighted over both faces.
            let (mut sin2, mut weight) = (0.0f32, 0.0f32);
            for &f in hf {
                let (fa, f) = (face_area[f as usize], f as usize);
                bend += fa * face_bend[f];
                warp += fa * face_warp[f][0];
                weft += fa * face_warp[f][1];
                a += fa;
                all_fixed = all_fixed && face_fixed[f];
                let corner = |v: u32| faces[f].iter().position(|&w| w == v);
                if let (Some(uv), Some(c0), Some(c1)) = (face_uv[f], corner(h[0]), corner(h[1])) {
                    let e = [uv[c1][0] - uv[c0][0], uv[c1][1] - uv[c0][1]];
                    let len2 = e[0] * e[0] + e[1] * e[1];
                    if len2 > 0.0 {
                        sin2 += fa * (e[1] * e[1] / len2);
                        weight += fa;
                    }
                }
            }
            let (warp, weft) = (warp / a, weft / a);
            let bend = if all_fixed { 0.0 } else { bend / a };
            hinge_area.push(a);
            hinge_bend.push(if weight > 0.0 {
                let sin2 = sin2 / weight;
                bend + warp * sin2 + weft * (1.0 - sin2)
            } else if warp != 0.0 || weft != 0.0 {
                return Err("warp/weft bending needs a shell uv".into());
            } else {
                bend
            });
            hinge_fixed.push(all_fixed);
        }
        Ok(Mesh {
            rest,
            faces,
            face_mass,
            face_mu,
            face_lambda,
            inv_rest,
            face_reach,
            face_fixed,
            edges,
            edge_reach,
            edge_fixed,
            edge_faces: Adjacency::from_lists(edge_faces),
            hinges,
            hinge_length,
            hinge_area,
            hinge_bend,
            hinge_fixed,
            vert_mass,
            vert_area,
            vert_reach,
            vert_pin,
            face_pressure,
            vert_faces: Adjacency::from_lists(vert_faces),
            vert_edges: Adjacency::from_lists(vert_edges),
        })
    }
}

impl StaticMesh {
    pub fn new(colliders: &[Collider]) -> Result<StaticMesh, String> {
        let mut s = StaticMesh::default();
        let mut area_of = Vec::new();
        for c in colliders {
            let base = s.verts.len() as u32;
            s.verts.extend(c.vertices.iter().map(|&p| v3(p)));
            for f in &c.faces {
                if f.iter().any(|&i| i as usize >= c.vertices.len()) {
                    return Err("a collider face names a vertex it does not have".into());
                }
                let f = [f[0] + base, f[1] + base, f[2] + base];
                area_of.push(area(&s.verts, f));
                s.faces.push(f);
                s.face_reach.push(Reach {
                    ghat: c.contact_gap,
                    offset: c.contact_offset,
                });
            }
        }
        let n = s.verts.len();
        let vert_faces = lists(
            n,
            s.faces
                .iter()
                .enumerate()
                .flat_map(|(i, f)| f.map(|v| (v as usize, i as u32))),
        );
        s.vert_reach = (0..n)
            .map(|v| averaged(&vert_faces[v], &area_of, &s.face_reach))
            .collect();
        let (edges, edge_faces) = edges_of(&s.faces);
        s.edge_reach = edge_faces
            .iter()
            .map(|fs| averaged(fs, &area_of, &s.face_reach))
            .collect();
        s.edges = edges;
        Ok(s)
    }
}
