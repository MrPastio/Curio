//! Пальцы кисти и поиск первого контакта с поверхностью.
use crate::geometry::{Point, cross, norm, sub};
use std::array::from_fn;

pub type Matrix = [Point; 3];
pub type Angles = [f64; 5];
pub type Profile = [f64; 4];

fn scalar(a: Point, b: Point) -> f64 {
    a[2].mul_add(b[2], a[1].mul_add(b[1], a[0] * b[0]))
}

fn unit(p: Point) -> Point {
    let len = norm(p);
    if len < 1e-12 {
        return [0.; 3];
    }
    p.map(|x| x / len)
}

fn rotate(p: Point, axis: Point, degrees: f64) -> Point {
    let axis = unit(axis);
    let (s, c) = degrees.to_radians().sin_cos();
    let v = cross(axis, p);
    let k = scalar(axis, p) * (1. - c);
    from_fn(|i| c * p[i] + s * v[i] + axis[i] * k)
}

pub enum Shape {
    Ellipsoid(Point),
    Cylinder {
        radius: f64,
        height: f64,
    },
    Box {
        half: Point,
        center_z: f64,
        edge: f64,
    },
}

pub struct Solid {
    pub at: Point,
    pub rotation: Matrix,
    pub shape: Shape,
}

impl Solid {
    pub fn distance(&self, point: Point) -> f64 {
        let d = sub(point, self.at);
        let q: Point = from_fn(|j| scalar(d, self.rotation.map(|row| row[j])));
        match self.shape {
            Shape::Ellipsoid(r) => {
                let x = from_fn(|i| q[i] / r[i]);
                (norm(x) - 1.) * r[0].min(r[1]).min(r[2])
            }
            Shape::Cylinder { radius, height } => {
                let dr = (q[0] * q[0] + q[1] * q[1]).sqrt() - radius;
                let dz = (q[2] - height / 2.).abs() - height / 2.;
                (dr.max(0.).powi(2) + dz.max(0.).powi(2)).sqrt() + dr.max(dz).min(0.)
            }
            Shape::Box {
                half,
                center_z,
                edge,
            } => {
                let local = sub(q, [0., 0., center_z]);
                let d: Point = from_fn(|i| local[i].abs() - (half[i] - edge));
                norm(d.map(|x| x.max(0.))) + d[0].max(d[1]).max(d[2]).min(0.) - edge
            }
        }
    }

    /// Поле предмета для ткани: центральная разность с шагом 0,25 см.
    pub fn depth(&self, p: Point) -> (f64, Point) {
        let gradient = from_fn(|i| {
            let mut plus = p;
            let mut minus = p;
            plus[i] += 0.25;
            minus[i] -= 0.25;
            self.distance(plus) - self.distance(minus)
        });
        let len = norm(gradient).max(1e-9);
        (-self.distance(p), gradient.map(|x| x / len))
    }
}

pub struct Digit {
    pub base: Point,
    pub lengths: Point,
    pub widths: [f64; 4],
    pub spread: f64,
    pub converge: f64,
    pub thumb: bool,
}

#[derive(Clone, Copy)]
pub struct Segment {
    pub a: Point,
    pub b: Point,
    pub d: Point,
    pub n: Point,
    pub r0: f64,
    pub r1: f64,
}

impl Digit {
    /// В локальных координатах правой кисти. Зеркало применяется при переходе в мир.
    pub fn segments(&self, a: Angles) -> [Segment; 3] {
        let palm = [-1., 0., 0.];
        let angle = if self.thumb { a[0] } else { a[3] + self.spread };
        let (s, c) = angle.to_radians().sin_cos();
        let mut d = unit([0., s, -c]);
        let (mut n, bend) = if self.thumb {
            d = unit(rotate(d, cross(d, palm), a[1]));
            let perp = |p: Point| {
                let k = scalar(p, d);
                unit(from_fn(|i| p[i] - d[i] * k))
            };
            let n0 = perp(palm);
            let ul = perp([0., -1., 0.]);
            let twist = if scalar(cross(n0, ul), d) >= 0. {
                a[2]
            } else {
                -a[2]
            };
            (rotate(n0, d, twist), [0., a[3], a[4]])
        } else {
            (
                rotate(palm, d, self.converge * (a[0].max(0.) / 90.).min(1.)),
                [a[0], a[1], a[2]],
            )
        };
        let mut p = self.base;
        from_fn(|j| {
            let (s, c) = bend[j].to_radians().sin_cos();
            (d, n) = (
                from_fn(|i| d[i] * c + n[i] * s),
                from_fn(|i| n[i] * c - d[i] * s),
            );
            let b = from_fn(|i| p[i] + d[i] * self.lengths[j]);
            let seg = Segment {
                a: p,
                b,
                d,
                n,
                r0: self.widths[j],
                r1: self.widths[j + 1],
            };
            p = b;
            seg
        })
    }
}

pub struct Palm {
    pub wrist: Point,
    pub rotation: Matrix,
    pub scale: f64,
    pub mirror: f64,
    pub shaft: Vec<Profile>,
    pub tip: Vec<Profile>,
    pub squeeze: f64,
}

impl Palm {
    /// Те же профили подушечек, что и у рисовальщика.
    pub fn samples(&self, segs: &[Segment], out: &mut Vec<(Point, f64)>) {
        out.clear();
        for (i, p) in segs.iter().enumerate() {
            let profile = if i + 1 == segs.len() {
                &self.tip
            } else {
                &self.shaft
            };
            for &[t, _, depth, pad] in profile {
                let r = p.r0 + (p.r1 - p.r0) * t;
                let mut local: Point =
                    from_fn(|j| (p.a[j] + (p.b[j] - p.a[j]) * t + p.n[j] * (pad * r)) * self.scale);
                local[0] *= self.mirror;
                let world = from_fn(|j| self.wrist[j] + scalar(self.rotation[j], local));
                out.push((world, r * self.scale * depth * self.squeeze));
            }
        }
    }
}

pub struct Search {
    pub step: f64,
    pub twist_max: f64,
    pub limits: [(f64, f64); 3],
}

impl Search {
    /// Проход от кончика к основанию освобождает зажатый палец.
    /// Обратный проход сгибает его до касания с уточнением угла до 0,08°.
    pub fn run<E>(
        &self,
        digit: &Digit,
        mut a: Angles,
        opening: bool,
        mut hits: impl FnMut(&[Segment]) -> Result<bool, E>,
    ) -> Result<Angles, E> {
        let joints = if digit.thumb { [1, 3, 4] } else { [0, 1, 2] };
        for k in 0..3 {
            let i = if opening { 2 - k } else { k };
            let j = joints[i];
            let start = if digit.thumb { i.min(1) } else { i };
            let (lo, hi) = self.limits[i];
            if opening {
                while a[j] - self.step >= lo && hits(&digit.segments(a)[start..])? {
                    if a[j] - self.step == a[j] {
                        break;
                    }
                    a[j] -= self.step;
                }
                continue;
            }
            while a[j] < hi {
                let trial = |delta: f64| {
                    let mut b = a;
                    b[j] += delta;
                    if digit.thumb && j == 1 {
                        b[2] = (a[2] + delta * 0.6).min(self.twist_max);
                    }
                    b
                };
                let mut span = self.step.min(hi - a[j]);
                let candidate = trial(span);
                if candidate[j] == a[j] {
                    break;
                }
                if hits(&digit.segments(candidate)[start..])? {
                    let mut left = 0.;
                    while span - left > 0.08 {
                        let mid = (left + span) * 0.5;
                        if hits(&digit.segments(trial(mid))[start..])? {
                            span = mid;
                        } else {
                            left = mid;
                        }
                    }
                    a = trial(left);
                    break;
                }
                a = candidate;
            }
        }
        Ok(a)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const ID: Matrix = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
    #[test]
    fn distances_are_signed() {
        let field = |shape| Solid {
            at: [0., 0., 2.],
            rotation: ID,
            shape,
        };
        let cylinder = field(Shape::Cylinder {
            radius: 2.,
            height: 4.,
        });
        assert_eq!(cylinder.distance([0., 0., 4.]), -2.);
        assert_eq!(cylinder.distance([5., 0., 10.]), 5.);
        let block = field(Shape::Box {
            half: [2., 2., 2.],
            center_z: 1.,
            edge: 0.25,
        });
        assert_eq!(block.depth([1., 0., 3.]), (1., [1., 0., 0.]));
        let ellipsoid = field(Shape::Ellipsoid([3., 2., 1.]));
        assert_eq!(ellipsoid.distance([3., 0., 2.]), 0.);
        assert_eq!(ellipsoid.distance([0., 0., 2.]), -1.);
    }

    #[test]
    fn contact_is_refined_and_reversible() {
        let finger = Digit {
            base: [0.; 3],
            lengths: [1.; 3],
            widths: [0.1; 4],
            spread: 0.,
            converge: 0.,
            thumb: false,
        };
        let search = Search {
            step: 8.,
            twist_max: 110.,
            limits: [(0., 90.), (0., 0.), (0., 0.)],
        };
        let hits = |segs: &[Segment]| Ok::<_, ()>(segs[0].b[0] < -0.5);
        let opened = search
            .run(&finger, [80., 0., 0., 0., 0.], true, hits)
            .unwrap();
        assert_eq!(opened[0], 24.);
        let closed = search.run(&finger, opened, false, hits).unwrap();
        assert!((29.92..=30.0).contains(&closed[0]));
    }
}
