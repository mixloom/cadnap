//! Ported from ppf-contact-solver (ZOZO Research, Apache-2.0),
//! crates/ppf-cts-solver/src/kernels/lbvh/lbvh.kernel.cpp and
//! crates/ppf-cts-solver/src/kernels/contact/aabb.kernel.cpp.
//!
//! A linear BVH (30-bit Morton codes, Karras splits) over boxes, built serially.

use crate::math::V3;

#[derive(Clone, Copy, Debug)]
pub struct Aabb {
    pub min: V3,
    pub max: V3,
}

impl Aabb {
    pub const EMPTY: Aabb = Aabb {
        min: V3([f32::MAX; 3]),
        max: V3([-f32::MAX; 3]),
    };
    pub fn join(self, o: Aabb) -> Aabb {
        Aabb {
            min: self.min.min(o.min),
            max: self.max.max(o.max),
        }
    }
    pub fn overlaps(&self, o: &Aabb) -> bool {
        (0..3).all(|d| self.min[d] <= o.max[d] && self.max[d] >= o.min[d])
    }
    /// The box around points moving from `start` to `start + scale * (end - start)`, grown by `margin`.
    pub fn swept(start: &[V3], end: &[V3], scale: f32, margin: f32) -> Aabb {
        let mut b = Aabb::EMPTY;
        for (s, e) in start.iter().zip(end) {
            let z = V3(std::array::from_fn(|d| s[d] + scale * (e[d] - s[d])));
            b = b.join(Aabb {
                min: s.min(z),
                max: s.max(z),
            });
        }
        b.grow(margin)
    }
    pub fn around(points: &[V3], margin: f32) -> Aabb {
        let mut b = Aabb::EMPTY;
        for p in points {
            b = b.join(Aabb { min: *p, max: *p });
        }
        b.grow(margin)
    }
    fn grow(self, m: f32) -> Aabb {
        Aabb {
            min: V3(self.min.0.map(|c| c - m)),
            max: V3(self.max.0.map(|c| c + m)),
        }
    }
}

/// A leaf box's margin: half the contact gap plus the offset.
pub fn leaf_margin(ghat: f32, offset: f32) -> f32 {
    0.5 * ghat + offset
}

fn expand_bits(mut v: u32) -> u32 {
    v = (v | (v << 16)) & 0x0300_00FF;
    v = (v | (v << 8)) & 0x0300_F00F;
    v = (v | (v << 4)) & 0x030C_30C3;
    v = (v | (v << 2)) & 0x0924_9249;
    v
}

fn quantize(value: f32, lo: f32, hi: f32) -> u32 {
    let extent = hi - lo;
    let scale = if extent > 1.0e-10 {
        1023.0 / extent
    } else {
        0.0
    };
    1023.0f32.min(0.0f32.max((value - lo) * scale)) as u32
}

/// Nodes `0..n` are leaves (in Morton order), `n..2n-1` internal; children index nodes.
pub struct Bvh {
    /// Per node: leaf → `(primitive, NONE)`, internal → `(left, right)`.
    node: Vec<(u32, u32)>,
    pub boxes: Vec<Aabb>,
    leaves: usize,
}

const NONE: u32 = u32::MAX;

impl Bvh {
    /// Builds the topology over primitive centroids.
    pub fn build(centroids: &[V3]) -> Bvh {
        let n = centroids.len();
        let mut lo = V3([f32::MAX; 3]);
        let mut hi = V3([-f32::MAX; 3]);
        for c in centroids {
            lo = lo.min(*c);
            hi = hi.max(*c);
        }
        let codes: Vec<u32> = centroids
            .iter()
            .map(|c| {
                expand_bits(quantize(c[0], lo[0], hi[0]))
                    | (expand_bits(quantize(c[1], lo[1], hi[1])) << 1)
                    | (expand_bits(quantize(c[2], lo[2], hi[2])) << 2)
            })
            .collect();
        let mut order: Vec<u32> = (0..n as u32).collect();
        order.sort_by_key(|&i| codes[i as usize]);
        let sorted: Vec<u32> = order.iter().map(|&i| codes[i as usize]).collect();
        let mut node = vec![(NONE, NONE); (2 * n).saturating_sub(1)];
        for i in 0..n {
            node[i] = (order[i], NONE);
        }
        for i in 0..n.saturating_sub(1) {
            let (left, right, split) = find_split(&sorted, i as i32);
            let l = if left == split {
                split as u32
            } else {
                (n as i32 + split) as u32
            };
            let r = if split + 1 == right {
                right as u32
            } else {
                (n as i32 + split + 1) as u32
            };
            node[n + i] = (l, r);
        }
        Bvh {
            node,
            boxes: vec![Aabb::EMPTY; (2 * n).saturating_sub(1)],
            leaves: n,
        }
    }

    fn root(&self) -> usize {
        if self.leaves > 1 {
            self.leaves
        } else {
            0
        }
    }

    /// Sets each primitive's box and refits the internal nodes.
    pub fn refit(&mut self, mut leaf_box: impl FnMut(usize) -> Aabb) {
        let n = self.leaves;
        if n == 0 {
            return;
        }
        for i in 0..n {
            self.boxes[i] = leaf_box(self.node[i].0 as usize);
        }
        if n == 1 {
            return;
        }
        // Post-order from the root, without recursion.
        let mut stack = vec![(self.root(), false)];
        while let Some((k, done)) = stack.pop() {
            if k < n {
                continue;
            }
            let (l, r) = self.node[k];
            if done {
                self.boxes[k] = self.boxes[l as usize].join(self.boxes[r as usize]);
            } else {
                stack.push((k, true));
                stack.push((r as usize, false));
                stack.push((l as usize, false));
            }
        }
    }

    /// Calls `visit(primitive)` for every leaf whose box overlaps `query`.
    pub fn query(&self, query: &Aabb, stack: &mut Vec<u32>, mut visit: impl FnMut(usize)) {
        if self.leaves == 0 {
            return;
        }
        stack.clear();
        stack.push(self.root() as u32);
        while let Some(k) = stack.pop() {
            let k = k as usize;
            if !self.boxes[k].overlaps(query) {
                continue;
            }
            if k < self.leaves {
                visit(self.node[k].0 as usize);
            } else {
                let (l, r) = self.node[k];
                stack.push(r);
                stack.push(l);
            }
        }
    }
}

fn prefix(codes: &[u32], i: i32, j: i32) -> i32 {
    if j < 0 || j >= codes.len() as i32 {
        return -1;
    }
    let (a, b) = (codes[i as usize], codes[j as usize]);
    if a == b {
        return 32
            + if i == j {
                32
            } else {
                ((i ^ j) as u32).leading_zeros() as i32
            };
    }
    (a ^ b).leading_zeros() as i32
}

fn find_split(codes: &[u32], i: i32) -> (i32, i32, i32) {
    let dir = if prefix(codes, i, i + 1) > prefix(codes, i, i - 1) {
        1
    } else {
        -1
    };
    let min_prefix = prefix(codes, i, i - dir);
    let mut max_len = 2;
    while prefix(codes, i, i + max_len * dir) > min_prefix {
        max_len *= 2;
    }
    let mut len = 0;
    let mut step = max_len / 2;
    while step >= 1 {
        if prefix(codes, i, i + (len + step) * dir) > min_prefix {
            len += step;
        }
        step /= 2;
    }
    let j = i + len * dir;
    let (left, right) = (i.min(j), i.max(j));
    let node_prefix = prefix(codes, left, right);
    let mut split = 0;
    let mut step = right - left;
    loop {
        step = (step + 1) / 2;
        if prefix(codes, left, left + split + step) > node_prefix {
            split += step;
        }
        if step <= 1 {
            break;
        }
    }
    (left, right, left + split)
}
