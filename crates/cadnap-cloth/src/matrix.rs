//! The Newton system: per-vertex diagonal blocks plus a symmetric block-sparse matrix whose
//! pattern (faces and hinges) is fixed for the run, plus contact blocks outside that pattern.
//! Both halves of every off-diagonal pair are stored, so a product is one pass per row.

use crate::math::{M3, V3};

#[derive(Clone, Default)]
pub struct BlockCsr {
    start: Vec<u32>,
    col: Vec<u32>,
    pub val: Vec<M3>,
}

impl BlockCsr {
    /// The pattern holding every `(i, j)` and `(j, i)` of `pairs` and the full diagonal.
    pub fn pattern(n: usize, pairs: impl Iterator<Item = (u32, u32)>) -> BlockCsr {
        let mut rows: Vec<Vec<u32>> = (0..n as u32).map(|i| vec![i]).collect();
        for (i, j) in pairs {
            rows[i as usize].push(j);
            rows[j as usize].push(i);
        }
        let mut m = BlockCsr {
            start: vec![0],
            ..Default::default()
        };
        for mut r in rows {
            r.sort_unstable();
            r.dedup();
            m.col.extend(r);
            m.start.push(m.col.len() as u32);
        }
        m.val = vec![M3::ZERO; m.col.len()];
        m
    }

    /// Sums triplets (stable order, duplicates merged) into a matrix of `n` rows.
    pub fn from_triplets(n: usize, mut t: Vec<(u32, u32, M3)>) -> BlockCsr {
        t.sort_by_key(|&(r, c, _)| (r, c));
        let mut m = BlockCsr {
            start: vec![0; n + 1],
            ..Default::default()
        };
        let mut last = None;
        for (r, c, v) in t {
            if last == Some((r, c)) {
                *m.val.last_mut().unwrap() += v;
            } else {
                m.col.push(c);
                m.val.push(v);
                m.start[r as usize + 1] += 1;
                last = Some((r, c));
            }
        }
        for i in 0..n {
            m.start[i + 1] += m.start[i];
        }
        m
    }

    pub fn row(&self, r: usize) -> std::ops::Range<usize> {
        self.start[r] as usize..self.start[r + 1] as usize
    }
    pub fn col(&self, k: usize) -> usize {
        self.col[k] as usize
    }

    pub fn find(&self, r: usize, c: usize) -> Option<usize> {
        let range = self.row(r);
        self.col[range.clone()]
            .binary_search(&(c as u32))
            .ok()
            .map(|k| range.start + k)
    }

    pub fn get(&self, r: usize, c: usize) -> M3 {
        self.find(r, c).map_or(M3::ZERO, |k| self.val[k])
    }

    pub fn rows(&self) -> usize {
        self.start.len().saturating_sub(1)
    }

    pub fn mul_add(&self, x: &[V3], y: &mut [V3]) {
        for r in 0..self.rows() {
            let mut s = y[r];
            for k in self.row(r) {
                s += self.val[k] * x[self.col[k] as usize];
            }
            y[r] = s;
        }
    }
}

/// `A = diag + fixed + extra`.
pub struct System {
    pub diag: Vec<M3>,
    pub fixed: BlockCsr,
    pub extra: BlockCsr,
    pending: Vec<(u32, u32, M3)>,
    /// Contact pairs deposited since the last `clear`.
    pub contacts: u32,
}

impl System {
    pub fn new(n: usize, fixed: BlockCsr) -> System {
        System {
            diag: vec![M3::ZERO; n],
            fixed,
            extra: BlockCsr::default(),
            pending: Vec::new(),
            contacts: 0,
        }
    }

    pub fn clear(&mut self) {
        self.diag.iter_mut().for_each(|d| *d = M3::ZERO);
        self.fixed.val.iter_mut().for_each(|v| *v = M3::ZERO);
        self.pending.clear();
        self.contacts = 0;
    }

    /// Adds a block of a pattern element (faces, hinges).
    pub fn add_fixed(&mut self, r: usize, c: usize, m: M3) {
        let k = self
            .fixed
            .find(r, c)
            .expect("block outside the fixed pattern");
        self.fixed.val[k] += m;
    }

    /// Adds a contact block wherever it falls.
    pub fn add(&mut self, r: usize, c: usize, m: M3) {
        match self.fixed.find(r, c) {
            Some(k) => self.fixed.val[k] += m,
            None => self.pending.push((r as u32, c as u32, m)),
        }
    }

    /// Ends assembly: merges the contact blocks outside the pattern.
    pub fn finish(&mut self) {
        self.extra = BlockCsr::from_triplets(self.diag.len(), std::mem::take(&mut self.pending));
    }

    pub fn apply(&self, x: &[V3], y: &mut [V3]) {
        for i in 0..x.len() {
            y[i] = self.diag[i] * x[i];
        }
        self.fixed.mul_add(x, y);
        self.extra.mul_add(x, y);
    }

    /// The full diagonal block of row `i`.
    pub fn diagonal(&self, i: usize) -> M3 {
        self.diag[i] + self.fixed.get(i, i) + self.extra.get(i, i)
    }

    /// Eliminates prescribed rows: `increment[c]` is known for every `c` with `fixed[c]`.
    pub fn prescribe(&mut self, prescribed: &[bool], increment: &[V3], force: &mut [V3]) {
        for m in [&mut self.fixed, &mut self.extra] {
            for r in 0..m.rows() {
                for k in m.row(r) {
                    let c = m.col(k);
                    if !prescribed[r] && prescribed[c] {
                        force[r] -= m.val[k] * increment[c];
                    }
                    if prescribed[r] || prescribed[c] {
                        m.val[k] = M3::ZERO;
                    }
                }
            }
        }
        for i in 0..prescribed.len() {
            if prescribed[i] {
                self.diag[i] = M3::identity();
                force[i] = increment[i];
            }
        }
    }
}
