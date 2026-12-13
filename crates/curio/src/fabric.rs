//! Столкновения ткани с полярными сечениями тела и ограничения длины нитей.
use std::array::from_fn;
use std::f64::consts::TAU;

use crate::geometry::{Point, cross, dot, norm, sub};

struct Segment<'a> {
    origin: Point,
    delta: Point,
    axis: Point,
    len: f64,
    l2: f64,
    u: [Point; 2],
    radii: [&'a [f64]; 2],
    caps: [bool; 2],
}

pub struct Tube<'a> {
    segments: Vec<Segment<'a>>,
    lo: Point,
    hi: Point,
}

impl<'a> Tube<'a> {
    /// Радиусы идут по кольцам, внутри кольца — от оси u против часовой стрелки.
    pub fn new(
        centers: &[Point],
        u: &[Point],
        v: &[Point],
        r: &'a [f64],
        caps: [bool; 2],
    ) -> Option<Self> {
        let n = centers.len();
        if n == 0 || u.len() != n || v.len() != n || r.is_empty() || !r.len().is_multiple_of(n) {
            return None;
        }
        let m = r.len() / n;
        let row = |i: usize| &r[i * m..(i + 1) * m];
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        let mut max_r = f64::NEG_INFINITY;
        let mut segments = Vec::with_capacity(n);
        for (i, &origin) in centers.iter().enumerate() {
            let radius = row(i).iter().copied().fold(f64::NEG_INFINITY, f64::max);
            max_r = max_r.max(radius);
            for k in 0..3 {
                lo[k] = lo[k].min(origin[k] - radius);
                hi[k] = hi[k].max(origin[k] + radius);
            }
            if i + 1 == n && n > 1 {
                break;
            }
            let j = (i + 1).min(n - 1);
            let delta = if n == 1 {
                cross(u[0], v[0]).map(|x| x * 1e-3)
            } else {
                sub(centers[j], origin)
            };
            let l2 = dot(delta, delta).max(1e-12);
            let len = l2.sqrt();
            segments.push(Segment {
                origin,
                delta,
                axis: delta.map(|x| x / len),
                len,
                l2,
                u: [u[i], u[j]],
                radii: [row(i), row(j)],
                caps: [i == 0 && caps[0], j == n - 1 && caps[1]],
            });
        }
        Some(Self {
            segments,
            lo: lo.map(|x| x - max_r * 0.2),
            hi: hi.map(|x| x + max_r * 0.2),
        })
    }

    /// Глубина и нормаль. При равной глубине остаётся первое звено.
    pub fn depth(&self, q: Point) -> (f64, Point) {
        let mut best = f64::NEG_INFINITY;
        let mut dir = [0.; 3];
        if (0..3).any(|k| q[k] < self.lo[k] || q[k] > self.hi[k]) {
            return (best, dir);
        }
        for (i, s) in self.segments.iter().enumerate() {
            let rel = sub(q, s.origin);
            let t = dot(rel, s.delta) / s.l2;
            let a = t.clamp(0., 1.);
            let over = (t - a) * s.len;
            let valid = over == 0. || (t < 0. && s.caps[0]) || (t > 1. && s.caps[1]);
            // У открытого конца без подходящих звеньев API возвращает направление первого.
            if !valid && i != 0 {
                continue;
            }
            let mut u = from_fn(|k| s.u[0][k] * (1. - a) + s.u[1][k] * a);
            let proj = dot(u, s.axis);
            u = from_fn(|k| u[k] - s.axis[k] * proj);
            let length = norm(u).max(1e-9);
            u = u.map(|x| x / length);
            let v = cross(s.axis, u);
            let d = from_fn(|k| rel[k] - a * s.delta[k]);
            let (x, y) = (dot(d, u), dot(d, v));
            if valid {
                let m = s.radii[0].len();
                let f = y.atan2(x).rem_euclid(TAU) / TAU * m as f64;
                let j = f.floor() as usize % m;
                let w = f - f.floor();
                let [r0, r1] = s.radii.map(|r| r[j] * (1. - w) + r[(j + 1) % m] * w);
                let rho = x.hypot(y);
                let pen = r0 * (1. - a) + r1 * a - (rho * rho + over * over).sqrt();
                if pen <= best {
                    continue;
                }
                best = pen;
            }
            let normal = from_fn(|k| x * u[k] + y * v[k] + s.axis[k] * over);
            let l = norm(normal);
            dir = if l > 1e-6 { normal.map(|z| z / l) } else { u };
        }
        (best, dir)
    }
}

/// Сначала считаем все поправки ряда, затем применяем одновременно.
pub fn hoop(q: &mut [Point], rest: &[f64], iters: usize, sheet: bool) {
    let n = q.len();
    let mut corr = vec![[0.; 3]; n];
    for _ in 0..iters {
        let mut changed = false;
        for i in 0..n {
            if sheet && i + 1 == n {
                break;
            }
            let d = sub(q[(i + 1) % n], q[i]);
            let l = norm(d);
            let ex = (l - rest[i]).max(0.);
            changed |= ex > 0.;
            corr[i] = d.map(|x| x / l.max(1e-9) * (ex * 0.5));
        }
        if !changed {
            break;
        }
        for i in 0..n {
            q[i] = from_fn(|k| q[i][k] + corr[i][k] - corr[(i + n - 1) % n][k]);
        }
    }
}

/// Два прохода снизу вверх и обратно. Ряд крепления остаётся неподвижен.
pub fn constrain(x: &mut [Point], width: usize, rows: &[f64], rest: Option<&[f64]>, sheet: bool) {
    for _ in 0..2 {
        for i in (2..=rows.len()).rev() {
            for j in i * width..(i + 1) * width {
                let d = sub(x[j], x[j - width]);
                let l = norm(d);
                let ratio = (l - rows[i - 1]).max(0.) / l.max(1e-9);
                for (k, v) in d.into_iter().enumerate() {
                    let shift = 0.5 * (ratio * v);
                    x[j][k] -= shift;
                    x[j - width][k] += shift;
                }
            }
        }
        for (i, &len) in rows.iter().enumerate() {
            let start = (i + 1) * width;
            for j in start..start + width {
                let prev = x[j - width];
                let d = sub(x[j], prev);
                let ratio = (len / norm(d).max(1e-9)).min(1.);
                x[j] = from_fn(|k| prev[k] + d[k] * ratio);
            }
            if let Some(r) = rest {
                hoop(
                    &mut x[start..start + width],
                    &r[start - width..start],
                    1,
                    sheet,
                );
            }
        }
    }
}

/// Контакт прядей с опорой после выталкивания из препятствий.
pub struct Contact {
    pub sheet: bool,
    pub stiffness: f64,
    pub friction: f64,
}

impl Contact {
    /// Соседние пряди передают опору, если это усиливает смещение.
    /// При наличии предыдущей позы гасим только касательное скольжение.
    pub fn apply(
        &self,
        base: &[Point],
        pushed: &mut [Point],
        hit: &[bool],
        width: usize,
        previous: Option<&[Point]>,
    ) {
        if width == 0 || !hit.contains(&true) {
            return;
        }
        let mut delta = vec![[0.; 3]; width];
        for (i, row) in pushed.chunks_exact_mut(width).enumerate() {
            let start = i * width;
            if self.stiffness != 0. {
                for j in 0..width {
                    delta[j] = sub(row[j], base[start + j]);
                }
            }
            for (j, p) in row.iter_mut().enumerate() {
                let idx = start + j;
                let mut supported = hit[idx];
                if self.stiffness != 0. {
                    let mut d = delta[j];
                    if !self.sheet || (j > 0 && j + 1 < width) {
                        let left = delta[(j + width - 1) % width];
                        let right = delta[(j + 1) % width];
                        let avg = from_fn(|k| {
                            d[k] + self.stiffness * (0.5 * (left[k] + right[k]) - d[k])
                        });
                        if norm(avg) > norm(d) {
                            d = avg;
                        }
                    }
                    *p = from_fn(|k| base[idx][k] + d[k]);
                    supported |= norm(d) > 1e-6;
                }
                if let Some(prev) = previous
                    && supported
                {
                    let n = sub(*p, base[idx]);
                    let l = norm(n).max(1e-9);
                    let n = n.map(|x| x / l);
                    let d = sub(*p, prev[idx]);
                    let along = d[0] * n[0] + d[1] * n[1] + d[2] * n[2];
                    *p = from_fn(|k| p[k] - self.friction * (d[k] - along * n[k]));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const X: Point = [1., 0., 0.];
    const Y: Point = [0., 1., 0.];
    const O: Point = [0.; 3];

    #[test]
    fn tapered_tube_caps_and_axis() {
        let t = Tube::new(
            &[O, [0., 0., 4.]],
            &[X; 2],
            &[Y; 2],
            &[1., 3.],
            [false, true],
        )
        .unwrap();
        assert_eq!(t.depth([0., 0., 2.]), (2., X));
        assert_eq!(t.depth([0., 1., 2.]), (1., Y));
        assert_eq!(t.depth([0., 0., -0.1]).0, f64::NEG_INFINITY);
        assert_eq!(t.depth([0., 0., 5.]), (2., [0., 0., 1.]));
        assert_eq!(t.depth([20., 0., 1.]), (f64::NEG_INFINITY, O));
    }

    #[test]
    fn single_ring_interpolates_across_seam() {
        let t = Tube::new(&[O], &[X], &[Y], &[1., 2., 3., 4.], [true; 2]).unwrap();
        let (p, n) = t.depth([1., -1., 0.]);
        assert!((p - (2.5 - 2f64.sqrt())).abs() < 1e-12);
        assert!((norm(n) - 1.).abs() < 1e-12);
    }

    #[test]
    fn open_sheet_and_closed_loop() {
        let mut row = [O, X, [2., 0., 0.]];
        hoop(&mut row, &[1.; 3], 1, true);
        assert_eq!(row[0], O);
        hoop(&mut row, &[1.; 3], 1, false);
        assert_eq!(row, [[0.5, 0., 0.], X, [1.5, 0., 0.]]);
    }

    #[test]
    fn strand_is_anchored() {
        let mut strand = [O, [2., 0., 0.], [8., 0., 0.]];
        constrain(&mut strand, 1, &[1., 2.], None, true);
        assert_eq!(strand, [O, X, [3., 0., 0.]]);
    }
}
