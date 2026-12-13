//! Ядра рисовальщика `curio.paint`: маска формы, объёмный свет, наложение краски в слой,
//! двумерный фильтр для фактуры кисти.
//!
//! Слой — float32 `H × W × 4` (RGB и альфа, предумноженные). Арифметика повторяет NumPy, в том
//! числе переход во float64, если цвет пришёл массивом float64.

use std::ops::{Add, Mul, Sub};

use cairo::{Antialias, Context, FillRule, Format, ImageSurface};

use crate::core::Pt;
use crate::img::{self, Border};
use crate::par;

/// Маска формы: доли покрытия 0..1 (`h × w`) и левый верхний угол в кадре.
pub struct Mask {
    pub a: Vec<f32>,
    pub w: usize,
    pub h: usize,
    pub x0: i64,
    pub y0: i64,
}

/// `Painter._mask`: многоугольники (пиксели кадра `fw × fh`) — в маску A8 через cairo,
/// с полем `pad` вокруг; многоугольники короче трёх точек только раздвигают рамку.
pub fn mask(polys: &[Vec<Pt>], pad: f64, even_odd: bool, fw: usize, fh: usize) -> Result<Option<Mask>, cairo::Error> {
    let mut pts = polys.iter().flatten().peekable();
    if pts.peek().is_none() {
        return Ok(None);
    }
    let (mut minx, mut miny, mut maxx, mut maxy) = (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for p in pts {
        minx = minx.min(p[0]);
        miny = miny.min(p[1]);
        maxx = maxx.max(p[0]);
        maxy = maxy.max(p[1]);
    }
    let m = pad as i64 + 2;
    let x0 = (minx.floor() as i64 - m).max(-m);
    let y0 = (miny.floor() as i64 - m).max(-m);
    let x1 = (maxx.ceil() as i64 + m).min(fw as i64 + m);
    let y1 = (maxy.ceil() as i64 + m).min(fh as i64 + m);
    let (w, h) = (x1 - x0, y1 - y0);
    if w <= 1 || h <= 1 {
        return Ok(None);
    }
    let (w, h) = (w as usize, h as usize);
    let mut surf = ImageSurface::create(Format::A8, w as i32, h as i32)?;
    {
        let cr = Context::new(&surf)?;
        cr.set_antialias(Antialias::Good);
        cr.set_fill_rule(if even_odd { FillRule::EvenOdd } else { FillRule::Winding });
        let (ox, oy) = (x0 as f64, y0 as f64);
        for p in polys.iter().filter(|p| p.len() >= 3) {
            cr.move_to(p[0][0] - ox, p[0][1] - oy);
            for q in &p[1..] {
                cr.line_to(q[0] - ox, q[1] - oy);
            }
            cr.close_path();
        }
        cr.fill()?;
    }
    surf.flush();
    let stride = surf.stride() as usize;
    let data = surf.data().map_err(|_| cairo::Error::SurfaceFinished)?;
    let mut a = vec![0f32; w * h];
    for (r, row) in a.chunks_exact_mut(w).enumerate() {
        for (v, &b) in row.iter_mut().zip(&data[r * stride..r * stride + w]) {
            *v = b as f32 / 255.0;
        }
    }
    Ok(Some(Mask { a, w, h, x0, y0 }))
}

/// Радиус ядра `blur` в пикселях (0 — размытия нет).
fn blur_radius(sigma: f64) -> i64 {
    if sigma <= 0.3 { 0 } else { (sigma * 3.0) as i64 + 1 }
}

/// `curio.engrave.raster`: многоугольники (мир) → маска 0..1 всего кадра `fw × fh` (масштаб `res`,
/// растушёвка `soft` в мировых единицах). Рисуется и размывается только рамка вокруг фигуры с
/// запасом на ядро размытия — вне неё маска нулевая.
pub fn raster(polys: &[Vec<Pt>], res: f64, fw: usize, fh: usize, soft: f64, even_odd: bool) -> Result<Vec<f32>, cairo::Error> {
    let mut out = vec![0f32; fw * fh];
    let ps: Vec<&Vec<Pt>> = polys.iter().filter(|p| p.len() >= 3).collect();
    if ps.is_empty() {
        return Ok(out);
    }
    let (mut minx, mut miny, mut maxx, mut maxy) = (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for p in ps.iter().flat_map(|p| p.iter()) {
        let (x, y) = (p[0] * res, p[1] * res);
        minx = minx.min(x);
        miny = miny.min(y);
        maxx = maxx.max(x);
        maxy = maxy.max(y);
    }
    let sig = if soft > 0.0 { soft * res } else { 0.0 };
    let pad = 2 + 2 * blur_radius(sig);
    let x0 = (minx.floor() as i64 - pad).max(0);
    let y0 = (miny.floor() as i64 - pad).max(0);
    let x1 = (maxx.ceil() as i64 + pad + 1).min(fw as i64);
    let y1 = (maxy.ceil() as i64 + pad + 1).min(fh as i64);
    if x1 <= x0 || y1 <= y0 {
        return Ok(out);
    }
    let (w, h) = ((x1 - x0) as usize, (y1 - y0) as usize);
    let mut surf = ImageSurface::create(Format::A8, w as i32, h as i32)?;
    {
        let cr = Context::new(&surf)?;
        cr.set_antialias(Antialias::Good);
        cr.set_fill_rule(if even_odd { FillRule::EvenOdd } else { FillRule::Winding });
        cr.translate(-(x0 as f64), -(y0 as f64));
        cr.scale(res, res);
        for p in &ps {
            cr.move_to(p[0][0], p[0][1]);
            for q in &p[1..] {
                cr.line_to(q[0], q[1]);
            }
            cr.close_path();
        }
        cr.fill()?;
    }
    surf.flush();
    let stride = surf.stride() as usize;
    let data = surf.data().map_err(|_| cairo::Error::SurfaceFinished)?;
    let mut a = vec![0f32; w * h];
    for (r, row) in a.chunks_exact_mut(w).enumerate() {
        for (v, &b) in row.iter_mut().zip(&data[r * stride..r * stride + w]) {
            *v = b as f32 / 255.0;
        }
    }
    drop(data);
    if sig > 0.0 {
        a = img::blur(&a, w, h, 1, sig);
    }
    for r in 0..h {
        let o = (y0 as usize + r) * fw + x0 as usize;
        out[o..o + w].copy_from_slice(&a[r * w..(r + 1) * w]);
    }
    Ok(out)
}

/// Свет сцены: направление (единичное), ключевой и окружающий цвет — float32, как `paint.Light`.
#[derive(Clone, Copy, Debug)]
pub struct Light {
    pub d: [f32; 3],
    pub key: [f32; 3],
    pub amb: [f32; 3],
}

impl Light {
    /// Плоский свет: `amb + key · max(0, d_z)`.
    pub fn flat(&self) -> [f32; 3] {
        let k = (self.d[2] as f64).max(0.0) as f32;
        [self.amb[0] + self.key[0] * k, self.amb[1] + self.key[1] * k, self.amb[2] + self.key[2] * k]
    }
}

/// `Painter._lightmap`: цвет света `h × w × 3` для маски `m` — форма «надувается» по краю
/// (нормали из размытой маски), освещается направленным светом; `lit` — доля объёма.
pub fn lightmap(m: &[f32], w: usize, h: usize, puff_px: f64, lit: f64, l: &Light) -> Vec<f32> {
    let flat = l.flat();
    if lit <= 0.0 || puff_px <= 0.5 {
        return flat.iter().copied().cycle().take(w * h * 3).collect();
    }
    let b = img::blur(m, w, h, 1, puff_px);
    let (gx, gy) = img::sobel(&b, w, h, Border::Reflect101);
    let s = (puff_px * 2.4) as f32;
    let (lit32, unlit) = (lit as f32, (1.0 - lit) as f32);
    let mut out = vec![0f32; w * h * 3];
    par::chunks_mut(&mut out, w * 3, w * h * 24, |y, row| {
        for (x, f) in row.chunks_exact_mut(3).enumerate() {
            let i = y * w + x;
            let nx = -(gx[i] / 8.0) * s;
            let ny = -(gy[i] / 8.0) * s;
            let inv = 1.0 / ((nx * nx + ny * ny) + 1.0f32).sqrt();
            let lam = ((nx * l.d[0] + ny * l.d[1]) + l.d[2]) * inv;
            let lam = if lam < 0.0 { 0.0 } else if lam > 1.0 { 1.0 } else { lam };
            for k in 0..3 {
                let v = l.amb[k] + l.key[k] * lam;
                f[k] = if lit < 1.0 { flat[k] * unlit + v * lit32 } else { v };
            }
        }
    });
    out
}

/// Число, в котором NumPy считает наложение: float32 или float64.
pub trait Real: Copy + PartialOrd + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Send + Sync {
    const ZERO: Self;
    const ONE: Self;
    fn of(x: f32) -> Self;
    fn to32(self) -> f32;
}

impl Real for f32 {
    const ZERO: f32 = 0.0;
    const ONE: f32 = 1.0;
    fn of(x: f32) -> f32 {
        x
    }
    fn to32(self) -> f32 {
        self
    }
}

impl Real for f64 {
    const ZERO: f64 = 0.0;
    const ONE: f64 = 1.0;
    fn of(x: f32) -> f64 {
        x as f64
    }
    fn to32(self) -> f32 {
        self as f32
    }
}

/// Цвет краски: один на всю область или свой у каждого пикселя (`rh × rw × 3`).
pub enum Col<'a, T> {
    Const([T; 3]),
    Per(&'a [T]),
}

/// Как класть краску.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Mode {
    /// Поверх: `dst·(1 − a) + c·a`.
    Over,
    /// Умножение: `dst·(1 − a + a·c)`, альфа не меняется.
    Multiply,
    /// Сложение света; альфа — максимум из прежней и `a·max(c)` (с обрезкой в 0..1, если `clip`).
    Add { clip: bool },
    /// Экран: `1 − (1 − dst)·(1 − c·a)`; альфа — максимум из прежней и `a`.
    Screen,
}

/// Положить краску `col` с покрытием `a` (`rh × rw`) в слой `buf` (`… × bw × 4`) начиная с
/// (fx0, fy0) — как присваивания NumPy в `Painter.shape`, `_fill_px` и `stamp`.
#[allow(clippy::too_many_arguments)]
pub fn composite<T: Real>(buf: &mut [f32], bw: usize, fx0: usize, fy0: usize, rw: usize, rh: usize, a: &[f32], col: Col<T>, mode: Mode) {
    let row_len = bw * 4;
    let rows = &mut buf[fy0 * row_len..(fy0 + rh) * row_len];
    par::chunks_mut(rows, row_len, rw * rh * 16, |r, row| {
        let dst = &mut row[fx0 * 4..(fx0 + rw) * 4];
        for (x, d) in dst.chunks_exact_mut(4).enumerate() {
            let aa = a[r * rw + x];
            let c: [T; 3] = match &col {
                Col::Const(c) => *c,
                Col::Per(p) => {
                    let i = (r * rw + x) * 3;
                    [p[i], p[i + 1], p[i + 2]]
                }
            };
            let ta = T::of(aa);
            match mode {
                Mode::Over => {
                    let keep = 1.0 - aa;
                    for k in 0..3 {
                        d[k] = (T::of(d[k] * keep) + c[k] * ta).to32();
                    }
                    d[3] = d[3] * keep + aa;
                }
                Mode::Multiply => {
                    let keep = T::of(1.0 - aa);
                    for k in 0..3 {
                        d[k] = (T::of(d[k]) * (keep + ta * c[k])).to32();
                    }
                }
                Mode::Add { clip } => {
                    for k in 0..3 {
                        d[k] = (T::of(d[k]) + c[k] * ta).to32();
                    }
                    let mut mc = c[0];
                    for &v in &c[1..] {
                        if v > mc {
                            mc = v;
                        }
                    }
                    let mut v = ta * mc;
                    if clip {
                        v = if v < T::ZERO { T::ZERO } else if v > T::ONE { T::ONE } else { v };
                    }
                    let prev = T::of(d[3]);
                    d[3] = if prev >= v { prev } else { v }.to32();
                }
                Mode::Screen => {
                    for k in 0..3 {
                        d[k] = (T::ONE - T::of(1.0 - d[k]) * (T::ONE - c[k] * ta)).to32();
                    }
                    d[3] = if d[3] >= aa { d[3] } else { aa };
                }
            }
        }
    });
}

/// `cv2.filter2D(img, -1, k)`: корреляция с ядром `kh × kw` (якорь в центре), нулевые отсчёты
/// ядра пропускаются — у ядра-отрезка их большинство.
pub fn filter2d(img: &[f32], w: usize, h: usize, k: &[f32], kw: usize, kh: usize, border: Border) -> Vec<f32> {
    let (ax, ay) = ((kw / 2) as isize, (kh / 2) as isize);
    let taps: Vec<(isize, isize, f32)> = (0..kh)
        .flat_map(|i| (0..kw).map(move |j| (i, j)))
        .filter_map(|(i, j)| {
            let v = k[i * kw + j];
            (v != 0.0).then_some((i as isize - ay, j as isize - ax, v))
        })
        .collect();
    let mut out = vec![0f32; w * h];
    par::chunks_mut(&mut out, w, w * h * taps.len().max(1), |y, row| {
        for (x, o) in row.iter_mut().enumerate() {
            let mut acc = 0f32;
            for &(dy, dx, v) in &taps {
                let sy = border.index(y as isize + dy, h);
                let sx = border.index(x as isize + dx, w);
                acc += v * img[sy * w + sx];
            }
            *o = acc;
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn square_mask_is_solid_inside() {
        let sq = vec![vec![[10.0, 10.0], [30.0, 10.0], [30.0, 30.0], [10.0, 30.0]]];
        let m = mask(&sq, 2.0, false, 100, 100).unwrap().unwrap();
        assert_eq!((m.x0, m.y0), (6, 6));
        let c = (20 - m.y0 as usize) * m.w + (20 - m.x0 as usize);
        assert_eq!(m.a[c], 1.0);
        assert_eq!(m.a[0], 0.0);
    }

    #[test]
    fn over_full_alpha_replaces() {
        let mut buf = vec![0.5f32; 2 * 2 * 4];
        composite::<f32>(&mut buf, 2, 1, 1, 1, 1, &[1.0], Col::Const([0.1, 0.2, 0.3]), Mode::Over);
        assert_eq!(&buf[12..16], &[0.1, 0.2, 0.3, 1.0]);
    }
}
