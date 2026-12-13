//! Время, кривые и шум: основа движка.
//!
//! Кривые — ломаные `[[x, y]; n]`, шум — плоскости float32 0..1. Формулы и порядок операций
//! те же, что в Python-версии, поэтому сцены дают те же числа на обоих языках.

use std::f64::consts::PI;

use crate::img;
use crate::np::{self, linspace};
use crate::rng::Rng;

pub type Pt = [f64; 2];

// ---------------------------------------------------------------- время

#[inline]
pub fn clamp01(x: f64) -> f64 {
    x.clamp(0.0, 1.0)
}

/// Плавный шаг 3t² − 2t³.
#[inline]
pub fn smooth(t: f64) -> f64 {
    let t = clamp01(t);
    t * t * (3.0 - 2.0 * t)
}

/// Ещё более плавный шаг 6t⁵ − 15t⁴ + 10t³.
#[inline]
pub fn smoother(t: f64) -> f64 {
    let t = clamp01(t);
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

/// 0 до t0, 1 после t1, между — плавно (`f`, по умолчанию `smooth`).
pub fn ramp_with(t: f64, t0: f64, t1: f64, f: impl Fn(f64) -> f64) -> f64 {
    if t1 <= t0 {
        return if t >= t1 { 1.0 } else { 0.0 };
    }
    f((t - t0) / (t1 - t0))
}

#[inline]
pub fn ramp(t: f64, t0: f64, t1: f64) -> f64 {
    ramp_with(t, t0, t1, smooth)
}

/// Интерполяция по ключам `[(время, значение)]` с плавным шагом между ключами.
pub fn keys(t: f64, pts: &[(f64, f64)]) -> f64 {
    if t <= pts[0].0 {
        return pts[0].1;
    }
    for w in pts.windows(2) {
        let ((t0, v0), (t1, v1)) = (w[0], w[1]);
        if t <= t1 {
            let k = smooth((t - t0) / (t1 - t0).max(1e-9));
            return v0 + (v1 - v0) * k;
        }
    }
    pts[pts.len() - 1].1
}

/// Плавный шум во времени в −1..1: дыхание камеры, покачивание.
pub fn wobble(t: f64, seed: u64, freq: f64, octaves: u32) -> f64 {
    let mut rs = Rng::new(seed);
    let (mut acc, mut amp, mut tot) = (0.0, 1.0, 0.0);
    for o in 0..octaves {
        let f = freq * 2.03f64.powf(o as f64);
        let ph = [rs.uniform(0.0, 2.0 * PI), rs.uniform(0.0, 2.0 * PI)];
        acc += amp * ((2.0 * PI * f * t + ph[0]).sin() * 0.6 + (2.0 * PI * f * 1.37 * t + ph[1]).sin() * 0.4);
        tot += amp;
        amp *= 0.5;
    }
    acc / tot
}

// ---------------------------------------------------------------- кривые

fn add(a: Pt, b: Pt) -> Pt {
    [a[0] + b[0], a[1] + b[1]]
}
fn sub(a: Pt, b: Pt) -> Pt {
    [a[0] - b[0], a[1] - b[1]]
}
fn mul(a: Pt, k: f64) -> Pt {
    [a[0] * k, a[1] * k]
}
fn norm(a: Pt) -> f64 {
    (a[0] * a[0] + a[1] * a[1]).sqrt()
}

/// Сплайн Катмулла — Рома через точки; `per` — отсчётов на 25 единиц длины (от 3 до 4·per).
pub fn catmull(pts: &[Pt], closed: bool, per: usize) -> Vec<Pt> {
    let n = pts.len();
    if n < 3 {
        if n < 2 {
            return pts.to_vec();
        }
        let (a, b) = (pts[0], pts[n - 1]);
        let xs = linspace(a[0], b[0], per, true);
        let ys = linspace(a[1], b[1], per, true);
        return xs.into_iter().zip(ys).map(|(x, y)| [x, y]).collect();
    }
    let mut p = Vec::with_capacity(n + 3);
    if closed {
        p.push(pts[n - 1]);
        p.extend_from_slice(pts);
        p.push(pts[0]);
        p.push(pts[1]);
    } else {
        p.push(sub(mul(pts[0], 2.0), pts[1]));
        p.extend_from_slice(pts);
        p.push(sub(mul(pts[n - 1], 2.0), pts[n - 2]));
    }
    let mut out = Vec::new();
    for i in 1..p.len() - 2 {
        let (p0, p1, p2, p3) = (p[i - 1], p[i], p[i + 1], p[i + 2]);
        let seg = norm(sub(p2, p1));
        let m = 3usize.max((per as f64 * (seg / 25.0).min(4.0).max(0.5)) as usize);
        for t in linspace(0.0, 1.0, m, false) {
            let mut q = [0.0; 2];
            for k in 0..2 {
                let a = 2.0 * p1[k];
                let b = (-p0[k] + p2[k]) * t;
                let c = (2.0 * p0[k] - 5.0 * p1[k] + 4.0 * p2[k] - p3[k]) * t * t;
                let d = (-p0[k] + 3.0 * p1[k] - 3.0 * p2[k] + p3[k]) * t * t * t;
                q[k] = 0.5 * (a + b + c + d);
            }
            out.push(q);
        }
    }
    if !closed {
        out.push(p[p.len() - 2]);
    }
    out
}

/// Равномерные отсчёты вдоль ломаной с шагом `step`.
pub fn resample(p: &[Pt], step: f64) -> Vec<Pt> {
    if p.len() < 2 {
        return p.to_vec();
    }
    let d = np::arclen(p);
    let total = d[d.len() - 1];
    if total < 1e-9 {
        return p[..1].to_vec();
    }
    let n = 2usize.max((total / step) as usize + 1);
    let xs: Vec<f64> = p.iter().map(|q| q[0]).collect();
    let ys: Vec<f64> = p.iter().map(|q| q[1]).collect();
    linspace(0.0, total, n, true)
        .into_iter()
        .map(|s| [np::interp(s, &d, &xs), np::interp(s, &d, &ys)])
        .collect()
}

/// Единичные нормали к ломаной (поворот касательной на 90°).
pub fn normals(p: &[Pt]) -> Vec<Pt> {
    np::gradient(p)
        .into_iter()
        .map(|d| {
            let l = norm(d) + 1e-9;
            let (x, y) = (d[0] / l, d[1] / l);
            [-y, x]
        })
        .collect()
}

/// Эллипс (дуга a0..a1) с поворотом `rot`, `n` точек.
pub fn ellipse(cx: f64, cy: f64, rx: f64, ry: f64, n: usize, rot: f64, a0: f64, a1: f64) -> Vec<Pt> {
    let a = linspace(a0, a1, n, (a1 - a0) < 2.0 * PI - 1e-6);
    let (c, s) = (rot.cos(), rot.sin());
    a.into_iter()
        .map(|t| {
            let (x, y) = (rx * t.cos(), ry * t.sin());
            [cx + c * x - s * y, cy + s * x + c * y]
        })
        .collect()
}

/// Отражённая копия по вертикали x = cx, в обратном порядке (для замыкания контура).
pub fn mirror(p: &[Pt], cx: f64) -> Vec<Pt> {
    p.iter().rev().map(|q| [2.0 * cx - q[0], q[1]]).collect()
}

/// Симметричный замкнутый контур из правой половины.
pub fn sym(half: &[Pt], cx: f64) -> Vec<Pt> {
    let m = mirror(half, cx);
    let mut out = half.to_vec();
    if m.len() > 2 {
        out.extend_from_slice(&m[1..m.len() - 1]);
    }
    out
}

/// Поворот и масштаб вокруг (ox, oy), потом сдвиг.
pub fn xf(p: &[Pt], dx: f64, dy: f64, s: f64, rot: f64, ox: f64, oy: f64) -> Vec<Pt> {
    let (c, si) = (rot.cos(), rot.sin());
    p.iter()
        .map(|q| {
            let (x, y) = (q[0] - ox, q[1] - oy);
            [(c * x - si * y) * s + (ox + dx), (si * x + c * y) * s + (oy + dy)]
        })
        .collect()
}

pub fn lerp_pts(a: &[Pt], b: &[Pt], t: f64) -> Vec<Pt> {
    a.iter().zip(b).map(|(p, q)| add(mul(*p, 1.0 - t), mul(*q, t))).collect()
}

// ---------------------------------------------------------------- шум

/// Фрактальный шум 0..1 размером `h × w`; `scale` — размер крупной детали в пикселях.
/// Тот же, что `curio.core.fbm` (зерно, октавы, бикубическое растяжение, нормировка по 1–99%).
pub fn fbm(h: usize, w: usize, scale: f64, octaves: u32, seed: u64) -> Vec<f32> {
    let mut rs = Rng::new(seed);
    let mut acc = vec![0f32; h * w];
    let (mut tot, mut amp, mut sc) = (0.0f64, 1.0f64, scale);
    for _ in 0..octaves {
        let gh = 2usize.max((h as f64 / sc) as usize + 3);
        let gw = 2usize.max((w as f64 / sc) as usize + 3);
        let g: Vec<f32> = (0..gh * gw).map(|_| rs.random_f32()).collect();
        let (uw, uh) = ((gw as f64 * sc) as usize, (gh as f64 * sc) as usize);
        let up = img::resize_cubic(&g, gw, gh, 1, uw, uh);
        let oy = rs.integers(0, 1i64.max(uh as i64 - h as i64)) as usize;
        let ox = rs.integers(0, 1i64.max(uw as i64 - w as i64)) as usize;
        let a = amp as f32;
        for y in 0..h {
            let src = &up[(oy + y) * uw + ox..(oy + y) * uw + ox + w];
            for (d, s) in acc[y * w..(y + 1) * w].iter_mut().zip(src) {
                *d += a * s;
            }
        }
        tot += amp;
        amp *= 0.55;
        sc = (sc / 2.1).max(1.0);
    }
    let t = tot as f32;
    for v in acc.iter_mut() {
        *v /= t;
    }
    let (lo, hi) = np::percentiles2(&acc, 1.0, 99.0);
    let (lo, hi) = (lo as f32, hi as f32);
    let span = (hi - lo).max(1e-6);
    for v in acc.iter_mut() {
        *v = ((*v - lo) / span).clamp(0.0, 1.0);
    }
    acc
}

/// Кусок `h × w` большой фиксированной текстуры `big × big` с началом (x0, y0): шум приклеен к миру.
pub fn tile_noise(tex: &[f32], big: usize, h: usize, w: usize, x0: i64, y0: i64) -> Vec<f32> {
    let mut out = vec![0f32; h * w];
    let b = big as i64;
    for y in 0..h {
        let sy = (y as i64 + y0).rem_euclid(b) as usize;
        let row = &tex[sy * big..(sy + 1) * big];
        for x in 0..w {
            out[y * w + x] = row[(x as i64 + x0).rem_euclid(b) as usize];
        }
    }
    out
}

// ---------------------------------------------------------------- слои

/// Наложить предумноженный слой `src` (`h × w × 4`) на `dst` (`H × W × 4`) со сдвигом, с обрезкой.
pub fn over(dst: &mut [f32], dw: usize, dh: usize, src: &[f32], sw: usize, sh: usize, x0: i64, y0: i64) {
    let ax = x0.max(0);
    let ay = y0.max(0);
    let bx = (dw as i64).min(x0 + sw as i64);
    let by = (dh as i64).min(y0 + sh as i64);
    if bx <= ax || by <= ay {
        return;
    }
    for y in ay..by {
        for x in ax..bx {
            let s = &src[(((y - y0) as usize) * sw + (x - x0) as usize) * 4..][..4];
            let d = &mut dst[((y as usize) * dw + x as usize) * 4..][..4];
            let k = 1.0 - s[3];
            for c in 0..4 {
                d[c] = d[c] * k + s[c];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ramps() {
        assert_eq!(ramp(0.0, 1.0, 2.0), 0.0);
        assert_eq!(ramp(3.0, 1.0, 2.0), 1.0);
        assert!((ramp(1.5, 1.0, 2.0) - 0.5).abs() < 1e-12);
        assert_eq!(keys(5.0, &[(0.0, 1.0), (10.0, 3.0)]), 2.0);
    }

    #[test]
    fn catmull_passes_through_points() {
        let p = [[0.0, 0.0], [50.0, 10.0], [100.0, 0.0]];
        let q = catmull(&p, false, 10);
        assert_eq!(q[0], [0.0, 0.0]);
        assert_eq!(*q.last().unwrap(), [100.0, 0.0]);
    }

    #[test]
    fn fbm_range() {
        let f = fbm(64, 80, 20.0, 3, 1);
        assert!(f.iter().all(|v| (0.0..=1.0).contains(v)));
    }
}
