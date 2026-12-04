//! Small f32 vectors and matrices the solver needs. Plain multiply and add, never fused, so a
//! native build and a wasm build round the same way.

use std::ops::{Add, AddAssign, Index, IndexMut, Mul, Neg, Sub, SubAssign};

/// The smallest normal f32; `normalize` squares only above it.
const MIN_NORMAL: f32 = 1.175_494_35e-38;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct V3(pub [f32; 3]);

impl V3 {
    pub const ZERO: V3 = V3([0.0; 3]);
    pub fn new(x: f32, y: f32, z: f32) -> V3 {
        V3([x, y, z])
    }
    pub fn dot(self, o: V3) -> f32 {
        self.0[0] * o.0[0] + self.0[1] * o.0[1] + self.0[2] * o.0[2]
    }
    pub fn cross(self, o: V3) -> V3 {
        let (a, b) = (self.0, o.0);
        V3([
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ])
    }
    pub fn sq(self) -> f32 {
        self.dot(self)
    }
    pub fn norm(self) -> f32 {
        self.sq().sqrt()
    }
    /// Unit vector; zero stays zero; a tiny vector is rescaled first so squaring cannot underflow.
    pub fn normalized(self) -> V3 {
        let sq = self.sq();
        if sq >= MIN_NORMAL {
            let n = sq.sqrt();
            return V3(self.0.map(|c| c / n));
        }
        let mx = self
            .0
            .iter()
            .fold(0.0f32, |m, c| if c.abs() > m { c.abs() } else { m });
        if !(mx > 0.0) {
            return self;
        }
        let q = V3(self.0.map(|c| c / mx));
        let n = q.sq().sqrt();
        if n > 0.0 {
            V3(q.0.map(|c| c / n))
        } else {
            self
        }
    }
    pub fn outer(self, o: V3) -> M3 {
        M3(std::array::from_fn(|i| {
            std::array::from_fn(|j| self.0[i] * o.0[j])
        }))
    }
    pub fn is_zero(self) -> bool {
        self.0 == [0.0; 3]
    }
    pub fn min(self, o: V3) -> V3 {
        V3(std::array::from_fn(|i| self.0[i].min(o.0[i])))
    }
    pub fn max(self, o: V3) -> V3 {
        V3(std::array::from_fn(|i| self.0[i].max(o.0[i])))
    }
    pub fn max_abs(self) -> f32 {
        self.0[0].abs().max(self.0[1].abs()).max(self.0[2].abs())
    }
}

impl Index<usize> for V3 {
    type Output = f32;
    fn index(&self, i: usize) -> &f32 {
        &self.0[i]
    }
}
impl IndexMut<usize> for V3 {
    fn index_mut(&mut self, i: usize) -> &mut f32 {
        &mut self.0[i]
    }
}
impl Add for V3 {
    type Output = V3;
    fn add(self, o: V3) -> V3 {
        V3(std::array::from_fn(|i| self.0[i] + o.0[i]))
    }
}
impl Sub for V3 {
    type Output = V3;
    fn sub(self, o: V3) -> V3 {
        V3(std::array::from_fn(|i| self.0[i] - o.0[i]))
    }
}
impl Neg for V3 {
    type Output = V3;
    fn neg(self) -> V3 {
        V3(self.0.map(|c| -c))
    }
}
impl Mul<f32> for V3 {
    type Output = V3;
    fn mul(self, s: f32) -> V3 {
        V3(self.0.map(|c| c * s))
    }
}
impl Mul<V3> for f32 {
    type Output = V3;
    fn mul(self, v: V3) -> V3 {
        V3(v.0.map(|c| self * c))
    }
}
impl AddAssign for V3 {
    fn add_assign(&mut self, o: V3) {
        *self = *self + o;
    }
}
impl SubAssign for V3 {
    fn sub_assign(&mut self, o: V3) {
        *self = *self - o;
    }
}

/// A 3x3 matrix, rows first.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct M3(pub [[f32; 3]; 3]);

impl M3 {
    pub const ZERO: M3 = M3([[0.0; 3]; 3]);
    pub fn identity() -> M3 {
        M3::diag(1.0)
    }
    pub fn diag(s: f32) -> M3 {
        let mut m = M3::ZERO;
        for i in 0..3 {
            m.0[i][i] = s;
        }
        m
    }
    pub fn transpose(self) -> M3 {
        M3(std::array::from_fn(|i| {
            std::array::from_fn(|j| self.0[j][i])
        }))
    }
    pub fn col(self, j: usize) -> V3 {
        V3([self.0[0][j], self.0[1][j], self.0[2][j]])
    }
    pub fn from_cols(a: V3, b: V3, c: V3) -> M3 {
        M3([[a[0], b[0], c[0]], [a[1], b[1], c[1]], [a[2], b[2], c[2]]])
    }
    pub fn max_abs(self) -> f32 {
        self.0.iter().flatten().fold(0.0f32, |m, c| m.max(c.abs()))
    }
    /// The skew matrix of `a`: `M3::cross(a) * b == a.cross(b)`.
    pub fn cross(a: V3) -> M3 {
        M3([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    }
    /// The inverse by cofactors, as Eigen inverts a 3x3.
    pub fn inverse(self) -> M3 {
        let m = self.0;
        let cof = |i: usize, j: usize| {
            let (i1, i2) = ((i + 1) % 3, (i + 2) % 3);
            let (j1, j2) = ((j + 1) % 3, (j + 2) % 3);
            m[i1][j1] * m[i2][j2] - m[i1][j2] * m[i2][j1]
        };
        let det = cof(0, 0) * m[0][0] + cof(1, 0) * m[1][0] + cof(2, 0) * m[2][0];
        M3(std::array::from_fn(|i| {
            std::array::from_fn(|j| cof(j, i) / det)
        }))
    }
}
impl Add for M3 {
    type Output = M3;
    fn add(self, o: M3) -> M3 {
        M3(std::array::from_fn(|i| {
            std::array::from_fn(|j| self.0[i][j] + o.0[i][j])
        }))
    }
}
impl Sub for M3 {
    type Output = M3;
    fn sub(self, o: M3) -> M3 {
        M3(std::array::from_fn(|i| {
            std::array::from_fn(|j| self.0[i][j] - o.0[i][j])
        }))
    }
}
impl Neg for M3 {
    type Output = M3;
    fn neg(self) -> M3 {
        self * -1.0
    }
}
impl Mul<f32> for M3 {
    type Output = M3;
    fn mul(self, s: f32) -> M3 {
        M3(self.0.map(|r| r.map(|c| c * s)))
    }
}
impl Mul<M3> for f32 {
    type Output = M3;
    fn mul(self, m: M3) -> M3 {
        M3(m.0.map(|r| r.map(|c| self * c)))
    }
}
impl Mul<V3> for M3 {
    type Output = V3;
    fn mul(self, v: V3) -> V3 {
        V3(std::array::from_fn(|i| {
            self.0[i][0] * v[0] + self.0[i][1] * v[1] + self.0[i][2] * v[2]
        }))
    }
}
impl Mul for M3 {
    type Output = M3;
    fn mul(self, o: M3) -> M3 {
        M3(std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                self.0[i][0] * o.0[0][j] + self.0[i][1] * o.0[1][j] + self.0[i][2] * o.0[2][j]
            })
        }))
    }
}
impl AddAssign for M3 {
    fn add_assign(&mut self, o: M3) {
        *self = *self + o;
    }
}

/// A 2x2 matrix, rows first.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct M2(pub [[f32; 2]; 2]);

impl M2 {
    pub fn det(self) -> f32 {
        self.0[0][0] * self.0[1][1] - self.0[0][1] * self.0[1][0]
    }
    pub fn inverse(self) -> M2 {
        let d = self.det();
        M2([
            [self.0[1][1] / d, -self.0[0][1] / d],
            [-self.0[1][0] / d, self.0[0][0] / d],
        ])
    }
}
