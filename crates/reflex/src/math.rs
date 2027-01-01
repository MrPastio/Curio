//! Векторы, повороты и случайные числа. Оси как в Curio: x — вправо, y — вперёд, z — вверх. Метры, кг, секунды.

use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};

#[derive(Copy, Clone, Debug, PartialEq, Default)]
pub struct V3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

pub const fn v3(x: f64, y: f64, z: f64) -> V3 {
    V3 { x, y, z }
}
pub const ZERO: V3 = v3(0.0, 0.0, 0.0);
pub const X: V3 = v3(1.0, 0.0, 0.0);
pub const Y: V3 = v3(0.0, 1.0, 0.0);
pub const Z: V3 = v3(0.0, 0.0, 1.0);

impl Add for V3 {
    type Output = V3;
    #[inline]
    fn add(self, o: V3) -> V3 {
        v3(self.x + o.x, self.y + o.y, self.z + o.z)
    }
}
impl Sub for V3 {
    type Output = V3;
    #[inline]
    fn sub(self, o: V3) -> V3 {
        v3(self.x - o.x, self.y - o.y, self.z - o.z)
    }
}
impl Neg for V3 {
    type Output = V3;
    #[inline]
    fn neg(self) -> V3 {
        v3(-self.x, -self.y, -self.z)
    }
}
impl Mul<f64> for V3 {
    type Output = V3;
    #[inline]
    fn mul(self, k: f64) -> V3 {
        v3(self.x * k, self.y * k, self.z * k)
    }
}
impl Div<f64> for V3 {
    type Output = V3;
    #[inline]
    fn div(self, k: f64) -> V3 {
        self * (1.0 / k)
    }
}
impl AddAssign for V3 {
    #[inline]
    fn add_assign(&mut self, o: V3) {
        *self = *self + o
    }
}
impl SubAssign for V3 {
    #[inline]
    fn sub_assign(&mut self, o: V3) {
        *self = *self - o
    }
}
impl V3 {
    #[inline]
    pub fn dot(self, o: V3) -> f64 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }
    #[inline]
    pub fn cross(self, o: V3) -> V3 {
        v3(self.y * o.z - self.z * o.y, self.z * o.x - self.x * o.z, self.x * o.y - self.y * o.x)
    }
    #[inline]
    pub fn len2(self) -> f64 {
        self.dot(self)
    }
    #[inline]
    pub fn len(self) -> f64 {
        self.len2().sqrt()
    }
    pub fn unit(self) -> V3 {
        self.unit_or(Z)
    }
    pub fn unit_or(self, d: V3) -> V3 {
        let l = self.len();
        if l > 1e-9 { self / l } else { d }
    }
    /// Покомпонентное произведение.
    #[inline]
    pub fn mulv(self, o: V3) -> V3 {
        v3(self.x * o.x, self.y * o.y, self.z * o.z)
    }
    /// Проекция на пол.
    #[inline]
    /// Только то, что больше нуля.
    pub fn max0(self) -> V3 {
        v3(self.x.max(0.0), self.y.max(0.0), self.z.max(0.0))
    }
    pub fn flat(self) -> V3 {
        v3(self.x, self.y, 0.0)
    }
    pub fn with_z(self, z: f64) -> V3 {
        v3(self.x, self.y, z)
    }
    /// Не длиннее m.
    pub fn cap(self, m: f64) -> V3 {
        let l = self.len();
        if l > m { self * (m / l) } else { self }
    }
    #[inline]
    pub fn get(self, i: usize) -> f64 {
        [self.x, self.y, self.z][i]
    }
    pub fn axis(i: usize) -> V3 {
        [X, Y, Z][i]
    }
    /// Две оси, перпендикулярные единичному вектору.
    pub fn basis(self) -> (V3, V3) {
        let a = if self.x.abs() > 0.6 { Y } else { X };
        let t = self.cross(a).unit();
        (t, self.cross(t))
    }
    pub fn finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.z.is_finite()
    }
    pub fn lerp(self, o: V3, t: f64) -> V3 {
        self + (o - self) * t
    }
}

pub fn mix(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}
pub fn smooth(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Матрица 3×3 по строкам.
#[derive(Copy, Clone, Debug, PartialEq, Default)]
pub struct M3(pub [V3; 3]);

impl M3 {
    pub const ID: M3 = M3([X, Y, Z]);
    pub fn diag(d: V3) -> M3 {
        M3([X * d.x, Y * d.y, Z * d.z])
    }
    #[inline]
    pub fn mul(&self, v: V3) -> V3 {
        v3(self.0[0].dot(v), self.0[1].dot(v), self.0[2].dot(v))
    }
    pub fn t(&self) -> M3 {
        let [a, b, c] = self.0;
        M3([v3(a.x, b.x, c.x), v3(a.y, b.y, c.y), v3(a.z, b.z, c.z)])
    }
    /// Произведение на транспонированную вектором (столбец).
    #[inline]
    pub fn tmul(&self, v: V3) -> V3 {
        self.0[0] * v.x + self.0[1] * v.y + self.0[2] * v.z
    }
    pub fn mulm(&self, o: &M3) -> M3 {
        let r = |a: V3| o.0[0] * a.x + o.0[1] * a.y + o.0[2] * a.z;
        M3([r(self.0[0]), r(self.0[1]), r(self.0[2])])
    }
    pub fn add(&self, o: &M3) -> M3 {
        M3([self.0[0] + o.0[0], self.0[1] + o.0[1], self.0[2] + o.0[2]])
    }
    pub fn col(&self, i: usize) -> V3 {
        v3(self.0[0].get(i), self.0[1].get(i), self.0[2].get(i))
    }
    pub fn from_cols(a: V3, b: V3, c: V3) -> M3 {
        M3([a, b, c]).t()
    }
    /// m·(|c|²·1 − c·cᵀ): перенос момента инерции.
    pub fn steiner(m: f64, c: V3) -> M3 {
        let l = c.len2();
        M3([v3(l - c.x * c.x, -c.x * c.y, -c.x * c.z) * m, v3(-c.y * c.x, l - c.y * c.y, -c.y * c.z) * m, v3(-c.z * c.x, -c.z * c.y, l - c.z * c.z) * m])
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Q {
    pub w: f64,
    pub v: V3,
}

impl Default for Q {
    fn default() -> Q {
        Q::ID
    }
}

impl Q {
    pub const ID: Q = Q { w: 1.0, v: ZERO };
    pub fn new(w: f64, x: f64, y: f64, z: f64) -> Q {
        Q { w, v: v3(x, y, z) }
    }
    pub fn about(axis: V3, a: f64) -> Q {
        let (s, c) = (a * 0.5).sin_cos();
        Q { w: c, v: axis * s }
    }
    /// Поворот из вектора (ось × угол).
    pub fn exp(r: V3) -> Q {
        let a = r.len();
        if a < 1e-9 { Q { w: 1.0, v: r * 0.5 }.unit() } else { Q::about(r / a, a) }
    }
    /// Вектор поворота (ось × угол) по кратчайшей дуге.
    pub fn log(self) -> V3 {
        let q = if self.w < 0.0 { Q { w: -self.w, v: -self.v } } else { self };
        let s = q.v.len();
        if s < 1e-9 { q.v * 2.0 } else { q.v * (2.0 * s.atan2(q.w) / s) }
    }
    pub fn unit(self) -> Q {
        let l = (self.w * self.w + self.v.len2()).sqrt();
        Q { w: self.w / l, v: self.v / l }
    }
    pub fn conj(self) -> Q {
        Q { w: self.w, v: -self.v }
    }
    #[inline]
    #[allow(clippy::should_implement_trait)]
    pub fn mul(self, o: Q) -> Q {
        Q { w: self.w * o.w - self.v.dot(o.v), v: o.v * self.w + self.v * o.w + self.v.cross(o.v) }
    }
    #[inline]
    pub fn rot(self, p: V3) -> V3 {
        let t = self.v.cross(p) * 2.0;
        p + t * self.w + self.v.cross(t)
    }
    #[inline]
    pub fn inv_rot(self, p: V3) -> V3 {
        self.conj().rot(p)
    }
    pub fn mat(self) -> M3 {
        M3::from_cols(self.rot(X), self.rot(Y), self.rot(Z))
    }
    pub fn from_mat(m: &M3) -> Q {
        let [a, b, c] = m.0;
        let tr = a.x + b.y + c.z;
        if tr > 0.0 {
            let s = (tr + 1.0).sqrt() * 2.0;
            Q::new(s / 4.0, (c.y - b.z) / s, (a.z - c.x) / s, (b.x - a.y) / s)
        } else if a.x > b.y && a.x > c.z {
            let s = (1.0 + a.x - b.y - c.z).sqrt() * 2.0;
            Q::new((c.y - b.z) / s, s / 4.0, (a.y + b.x) / s, (a.z + c.x) / s)
        } else if b.y > c.z {
            let s = (1.0 + b.y - a.x - c.z).sqrt() * 2.0;
            Q::new((a.z - c.x) / s, (a.y + b.x) / s, s / 4.0, (b.z + c.y) / s)
        } else {
            let s = (1.0 + c.z - a.x - b.y).sqrt() * 2.0;
            Q::new((b.x - a.y) / s, (a.z + c.x) / s, (b.z + c.y) / s, s / 4.0)
        }
        .unit()
    }
    /// Кратчайший поворот, который переводит единичный a в b.
    pub fn arc(a: V3, b: V3) -> Q {
        let d = a.dot(b);
        if d < -0.999_999 {
            return Q { w: 0.0, v: a.basis().0 };
        }
        Q { w: 1.0 + d, v: a.cross(b) }.unit()
    }
    pub fn slerp(self, o: Q, t: f64) -> Q {
        self.mul(Q::exp(self.conj().mul(o).log() * t)).unit()
    }
    /// Курс: поворот вокруг вертикали, ближайший к этому.
    pub fn yaw(self) -> f64 {
        wrap(2.0 * self.v.z.atan2(self.w))
    }
    /// Разложение на качание и скручивание вокруг z: self = swing · twist.
    pub fn swing_twist_z(self) -> (Q, f64) {
        let n = (self.w * self.w + self.v.z * self.v.z).sqrt();
        if n < 1e-9 {
            return (self, 0.0);
        }
        let t = Q { w: self.w / n, v: Z * (self.v.z / n) };
        let mut a = 2.0 * t.v.z.atan2(t.w);
        if a > std::f64::consts::PI {
            a -= std::f64::consts::TAU
        } else if a < -std::f64::consts::PI {
            a += std::f64::consts::TAU
        }
        (self.mul(t.conj()), a)
    }
}

pub fn wrap(a: f64) -> f64 {
    let t = std::f64::consts::TAU;
    (a + std::f64::consts::PI).rem_euclid(t) - std::f64::consts::PI
}

/// Случайные числа с зерном: один и тот же прогон повторяется бит в бит.
#[derive(Clone, Debug)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03)
    }
    /// Равномерно от 0 до 1.
    pub fn unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
    pub fn range(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.unit()
    }
    pub fn gauss(&mut self) -> f64 {
        (-2.0 * self.unit().max(1e-12).ln()).sqrt() * (std::f64::consts::TAU * self.unit()).cos()
    }
}
