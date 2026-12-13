//! Постобработка кадра: цвет, виньетка, свечение, зерно, бумага, перевод в 8 бит.
//!
//! Картинки — float32 `h × w × c` (обычно c = 3, RGB 0..1). Арифметика повторяет NumPy: числа
//! Python приводятся к float32, порядок операций тот же, среднее по каналам — слева направо.

use crate::core;
use crate::img::{self, Border};
use crate::par;
use crate::rng::Rng;

/// `x ** p` для массива float32, как в NumPy: степени 2, 0.5, 1, −1, 0 считаются особо.
fn power(p: f64) -> impl Fn(f32) -> f32 + Sync {
    let pf = p as f32;
    move |x: f32| {
        if p == 2.0 {
            x * x
        } else if p == 0.5 {
            x.sqrt()
        } else if p == 1.0 {
            x
        } else if p == -1.0 {
            1.0 / x
        } else if p == 0.0 {
            1.0
        } else {
            x.powf(pf)
        }
    }
}

/// `np.clip(x, lo, None)` / `np.clip(x, lo, hi)` для float32 (NaN остаётся NaN).
#[inline]
fn clip(x: f32, lo: f32, hi: f32) -> f32 {
    if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    }
}

/// Среднее по каналам пикселя (`x.mean(-1)`): сумма слева направо, потом деление.
#[inline]
fn mean(px: &[f32]) -> f32 {
    let mut s = px[0];
    for v in &px[1..] {
        s += v;
    }
    s / px.len() as f32
}

/// Параметры цветокоррекции `curio.post.grade`.
#[derive(Clone, Debug)]
pub struct Grade {
    pub exposure: f64,
    pub lift: Vec<f32>,
    pub gamma: f64,
    pub gain: Vec<f32>,
    pub sat: f64,
    pub tint: Option<Vec<f32>>,
}

/// Экспозиция, подъём теней, гамма, усиление, насыщенность, оттенок.
pub fn grade(img: &[f32], c: usize, g: &Grade) -> Vec<f32> {
    let exp = g.exposure as f32;
    let pw = power(1.0 / g.gamma);
    let sat = g.sat as f32;
    let mut out = img.to_vec();
    par::chunks_mut(&mut out, c * 4096, img.len() * 8, |_, chunk| {
        for px in chunk.chunks_exact_mut(c) {
            for (k, v) in px.iter_mut().enumerate() {
                let x = *v * exp;
                let x = x * g.gain[k] + g.lift[k] * (1.0 - x);
                let mut x = if x < 0.0 { 0.0 } else { x };
                if g.gamma != 1.0 {
                    x = pw(x);
                }
                *v = x;
            }
            if g.sat != 1.0 {
                let m = mean(px);
                for v in px.iter_mut() {
                    *v = m + (*v - m) * sat;
                }
            }
            if let Some(t) = &g.tint {
                for (v, t) in px.iter_mut().zip(t) {
                    *v *= t;
                }
            }
        }
    });
    out
}

/// Затемнение к краям кадра (`curio.post.vignette`).
#[allow(clippy::too_many_arguments)]
pub fn vignette(img: &[f32], w: usize, h: usize, c: usize, amount: f64, pw: f64, cx: f64, cy: f64) -> Vec<f32> {
    let (wf, hf, cx, cy, am) = (w as f32, h as f32, cx as f32, cy as f32, amount as f32);
    let (k16, k10, k095, k14) = (1.6f32, 1.0f32, 0.95f32, 1.4f32);
    let pf = power(pw);
    let mut out = img.to_vec();
    par::chunks_mut(&mut out, w * c, img.len() * 8, |y, row| {
        let yy = y as f32;
        let dy = (yy / hf - cy) * k10;
        let dy2 = dy * dy;
        for (x, px) in row.chunks_exact_mut(c).enumerate() {
            let dx = (x as f32 / wf - cx) * k16;
            let d = (dx * dx + dy2).sqrt() / k095;
            let v = 1.0 - am * pf(clip(d, 0.0, k14));
            let v = clip(v, 0.0, 1.0);
            for p in px.iter_mut() {
                *p *= v;
            }
        }
    });
    out
}

/// Свечение светлых мест (`curio.post.bloom`).
pub fn bloom(img: &[f32], w: usize, h: usize, c: usize, thresh: f64, sigma: f64, amount: f64) -> Vec<f32> {
    let t = thresh as f32;
    let b: Vec<f32> = img.iter().map(|&v| clip(v - t, 0.0, f32::INFINITY)).collect();
    let k = w as f64 / 1920.0;
    let b1 = img::blur(&b, w, h, c, sigma * k);
    let b2 = img::blur(&b, w, h, c, sigma * k * 3.0);
    let am = amount as f32;
    img.iter().zip(b1.iter().zip(&b2)).map(|(&v, (&p, &q))| v + am * (p * 0.6f32 + q * 0.4f32)).collect()
}

/// Плёночное зерно (`curio.post.grain`): шум NumPy `default_rng(seed).standard_normal`,
/// размытый 3×3 (σ 0,6), сильнее в светлом.
pub fn grain(img: &[f32], w: usize, h: usize, c: usize, amount: f64, seed: u64) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    let n: Vec<f32> = (0..w * h).map(|_| rng.standard_normal() as f32).collect();
    let n = img::gaussian_blur(&n, w, h, 1, 3, 0.6, Border::Reflect101);
    let am = amount as f32;
    let mut out = img.to_vec();
    for (px, &nv) in out.chunks_exact_mut(c).zip(&n) {
        let k = (am * nv) * (0.35f32 + mean(px));
        for p in px.iter_mut() {
            *p += k;
        }
    }
    out
}

/// Бумага под кадр, зерно и обрезка в 0..1 (`curio.post.finish`); `paper` — множитель `h × w`.
#[allow(clippy::too_many_arguments)]
pub fn finish(img: &[f32], w: usize, h: usize, c: usize, paper: Option<&[f32]>, paper_amt: f64, seed: u64, grain_amt: f64) -> Vec<f32> {
    let mut x = img.to_vec();
    if let (Some(p), true) = (paper, paper_amt > 0.0) {
        let a = paper_amt as f32;
        for (px, &pv) in x.chunks_exact_mut(c).zip(p) {
            let f = 1.0 + (pv - 1.0) * a;
            for v in px.iter_mut() {
                *v *= f;
            }
        }
    }
    let mut x = grain(&x, w, h, c, grain_amt, seed);
    for v in x.iter_mut() {
        *v = clip(*v, 0.0, 1.0);
    }
    x
}

/// RGB 0..1 → BGR uint8 с дизерингом (`curio.post.to_bgr8`): шум `default_rng(1).random`.
pub fn to_bgr8(img: &[f32], w: usize, h: usize, c: usize) -> Vec<u8> {
    let mut rng = Rng::new(1);
    let mut out = vec![0u8; img.len()];
    for (src, dst) in img.chunks_exact(c).zip(out.chunks_exact_mut(c)).take(w * h) {
        let r = rng.random();
        for k in 0..c {
            let x = clip(src[c - 1 - k], 0.0, 1.0);
            let v = (x * 255.0f32) as f64 + r - 0.5;
            dst[k] = v.clamp(0.0, 255.0) as u8;
        }
    }
    out
}

/// Точки отрезка, как `cv::line` на не-8-битной картинке: 8-связный Брезенхэм `LineIterator`
/// (слева направо), с отсечением по кадру `w × h`.
pub fn line_points(w: i64, h: i64, p1: (i64, i64), p2: (i64, i64)) -> Vec<(i64, i64)> {
    let (mut x1, mut y1, mut x2, mut y2) = (p1.0, p1.1, p2.0, p2.1);
    let outside = |x: i64, y: i64| x < 0 || y < 0 || x >= w || y >= h;
    if (outside(x1, y1) || outside(x2, y2)) && !clip_line(w, h, &mut x1, &mut y1, &mut x2, &mut y2) {
        return Vec::new();
    }
    let (mut dx, mut dy) = (x2 - x1, y2 - y1);
    let (mut sx, mut sy) = (1i64, 1i64);
    let (mut px, mut py) = (x1, y1);
    if dx < 0 {
        dx = -dx;
        dy = -dy;
        px = x2;
        py = y2;
    }
    if dy < 0 {
        dy = -dy;
        sy = -1;
    }
    let vert = dy > dx;
    if vert {
        std::mem::swap(&mut dx, &mut dy);
        std::mem::swap(&mut sx, &mut sy);
    }
    let mut err = dx - 2 * dy;
    let (plus_delta, minus_delta) = (2 * dx, -2 * dy);
    // основной шаг (minus) и дополнительный (plus) по осям x и y
    let (mut minus_x, mut minus_y, mut plus_x, mut plus_y) = (sx, 0, 0, sy);
    if vert {
        std::mem::swap(&mut plus_y, &mut plus_x);
        std::mem::swap(&mut minus_y, &mut minus_x);
    }
    let mut pts = Vec::with_capacity(dx as usize + 1);
    for _ in 0..=dx {
        pts.push((px, py));
        let more = err < 0;
        err += minus_delta + if more { plus_delta } else { 0 };
        px += minus_x + if more { plus_x } else { 0 };
        py += minus_y + if more { plus_y } else { 0 };
    }
    pts
}

/// `cv::clipLine`: отсечь отрезок по прямоугольнику `[0, w) × [0, h)`; false — целиком снаружи.
fn clip_line(w: i64, h: i64, x1: &mut i64, y1: &mut i64, x2: &mut i64, y2: &mut i64) -> bool {
    let (right, bottom) = (w - 1, h - 1);
    if w <= 0 || h <= 0 {
        return false;
    }
    let code = |x: i64, y: i64| (x < 0) as i32 + (x > right) as i32 * 2 + (y < 0) as i32 * 4 + (y > bottom) as i32 * 8;
    let (mut c1, mut c2) = (code(*x1, *y1), code(*x2, *y2));
    if (c1 & c2) == 0 && (c1 | c2) != 0 {
        if c1 & 12 != 0 {
            let a = if c1 < 8 { 0 } else { bottom };
            *x1 += ((a - *y1) as f64 * (*x2 - *x1) as f64 / (*y2 - *y1) as f64) as i64;
            *y1 = a;
            c1 = (*x1 < 0) as i32 + (*x1 > right) as i32 * 2;
        }
        if c2 & 12 != 0 {
            let a = if c2 < 8 { 0 } else { bottom };
            *x2 += ((a - *y2) as f64 * (*x2 - *x1) as f64 / (*y2 - *y1) as f64) as i64;
            *y2 = a;
            c2 = (*x2 < 0) as i32 + (*x2 > right) as i32 * 2;
        }
        if (c1 & c2) == 0 && (c1 | c2) != 0 {
            if c1 != 0 {
                let a = if c1 == 1 { 0 } else { right };
                *y1 += ((a - *x1) as f64 * (*y2 - *y1) as f64 / (*x2 - *x1) as f64) as i64;
                *x1 = a;
                c1 = 0;
            }
            if c2 != 0 {
                let a = if c2 == 1 { 0 } else { right };
                *y2 += ((a - *x2) as f64 * (*y2 - *y1) as f64 / (*x2 - *x1) as f64) as i64;
                *x2 = a;
                c2 = 0;
            }
        }
    }
    (c1 | c2) == 0
}

/// Множитель бумаги ~1,0 `h × w`: зубчатость, пятна, волокна и водяной знак `wm` (`wm_h × wm_w`,
/// маска 0..1 подписи автора) — как `curio.post.paper`.
pub fn paper(h: usize, w: usize, seed: u64, wm: &[f32], wm_w: usize, wm_h: usize) -> Vec<f32> {
    let k = w as f64 / 1920.0;
    let tooth = core::fbm(h, w, 3.0 * k + 1.0, 2, seed);
    let mottle = core::fbm(h, w, 160.0 * k, 4, seed + 1);
    let mut m: Vec<f32> = tooth.iter().zip(&mottle).map(|(&t, &o)| (1.0 + (t - 0.5) * 0.05f32) + (o - 0.5) * 0.05f32).collect();
    let mut rs = Rng::new(seed + 2);
    let mut fib = vec![0f32; w * h];
    for _ in 0..(w as f64 * h as f64 / 7000.0) as usize {
        let x = rs.uniform(0.0, w as f64);
        let y = rs.uniform(0.0, h as f64);
        let a = rs.uniform(0.0, std::f64::consts::PI);
        let l = rs.uniform(4.0, 18.0) * k;
        let p1 = (x as i64, y as i64);
        let p2 = ((x + l * a.cos()) as i64, (y + l * a.sin()) as i64);
        for (px, py) in line_points(w as i64, h as i64, p1, p2) {
            fib[py as usize * w + px as usize] = 1.0;
        }
    }
    for (v, f) in m.iter_mut().zip(&fib) {
        *v *= 1.0 - 0.03f32 * f;
    }
    // водяной знак: как филигрань в листе, заметен только если всмотреться в светлый кадр
    let wmb = img::blur(wm, wm_w, wm_h, 1, 0.6 * k + 0.3);
    for (fx, fy, amt) in [(0.865, 0.905, 0.045f32), (0.06, 0.07, 0.025f32)] {
        let (x, y) = ((w as f64 * fx) as usize, (h as f64 * fy) as usize);
        if y + wm_h < h && x + wm_w < w {
            for r in 0..wm_h {
                for q in 0..wm_w {
                    m[(y + r) * w + x + q] *= 1.0 - amt * wmb[r * wm_w + q];
                }
            }
        }
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bresenham_matches_opencv_shapes() {
        assert_eq!(line_points(10, 10, (0, 0), (3, 1)), vec![(0, 0), (1, 0), (2, 1), (3, 1)]);
        assert_eq!(line_points(10, 10, (3, 1), (0, 0)), vec![(0, 0), (1, 0), (2, 1), (3, 1)]);
        assert_eq!(line_points(10, 10, (0, 0), (0, 2)), vec![(0, 0), (0, 1), (0, 2)]);
        assert!(line_points(10, 10, (-5, -5), (-1, -9)).is_empty());
    }
}
