//! Аффинное преобразование (камера), перенос по картам (`remap`) и наложение листов.
//!
//! Билинейная выборка повторяет эталонный алгоритм OpenCV 5 (`warpAffine`/`remap` с
//! `INTER_LINEAR`, без ускорителя IPP) до бита: обратная матрица в double, координаты во float32
//! с FMA, веса — дробная часть координаты, `v = p00 + a·(p01 − p00)` тоже через FMA, для uint8 —
//! округление к чётному с насыщением. Векторный путь OpenCV на AVX2 считает по 16 пикселей, а
//! хвост строки — скалярно, с другим порядком операций; здесь повторены оба.

use crate::img::Border;

/// Матрица 2×3 `[[a, b, c], [d, e, f]]`.
pub type Affine = [f64; 6];

/// Ширина векторного блока OpenCV (AVX2: 8 float × 2).
const UF: usize = 16;

/// `cv2.getRotationMatrix2D(center, angle_deg, scale)`.
pub fn rotation_matrix(cx: f64, cy: f64, angle_deg: f64, scale: f64) -> Affine {
    // Центр у OpenCV — Point2f: округляется до f32.
    let (cx, cy) = (cx as f32 as f64, cy as f32 as f64);
    let a = angle_deg * (std::f64::consts::PI / 180.0);
    let alpha = a.cos() * scale;
    let beta = a.sin() * scale;
    [alpha, beta, (1.0 - alpha) * cx - beta * cy, -beta, alpha, beta * cx + (1.0 - alpha) * cy]
}

/// Обратная матрица, как в `cv::warpAffine` (в double, тем же порядком операций).
fn invert(m: &Affine) -> Affine {
    let mut m = *m;
    let d = m[0] * m[4] - m[1] * m[3];
    let d = if d != 0.0 { 1.0 / d } else { 0.0 };
    let a11 = m[4] * d;
    let a22 = m[0] * d;
    m[0] = a11;
    m[1] *= -d;
    m[3] *= -d;
    m[4] = a22;
    let b1 = -m[0] * m[2] - m[1] * m[5];
    let b2 = -m[3] * m[2] - m[4] * m[5];
    m[2] = b1;
    m[5] = b2;
    m
}

/// Камера над листом: центр (x, y), масштаб z, поворот angle (градусы), кадр dw × dh.
pub fn pan_matrix(x: f64, y: f64, z: f64, angle: f64, dw: usize, dh: usize) -> Affine {
    let mut m = rotation_matrix(x, y, angle, z);
    m[2] += dw as f64 / 2.0 - x;
    m[5] += dh as f64 / 2.0 - y;
    m
}

/// Что брать за краем картинки.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Edge {
    /// Ноль (прозрачно / чёрно).
    Zero,
    /// Отражение, повтор или заворот.
    Border(Border),
}

/// Тип пикселя: uint8 (с округлением и насыщением) или float32.
pub trait Pix: Copy + Default + Send + Sync {
    fn f(self) -> f32;
    fn from_f(v: f32) -> Self;
}

impl Pix for u8 {
    #[inline(always)]
    fn f(self) -> f32 {
        self as f32
    }
    #[inline(always)]
    fn from_f(v: f32) -> u8 {
        // cvRound + saturate_cast: к чётному, NaN → 0.
        v.round_ties_even().clamp(0.0, 255.0) as u8
    }
}

impl Pix for f32 {
    #[inline(always)]
    fn f(self) -> f32 {
        self
    }
    #[inline(always)]
    fn from_f(v: f32) -> f32 {
        v
    }
}

/// Откуда брать координаты источника.
#[derive(Clone, Copy)]
enum Map<'a> {
    /// Обратная матрица во float32.
    Affine([f32; 6]),
    /// Карты x и y (dw × dh).
    Remap(&'a [f32], &'a [f32]),
}

struct Src<'a, T> {
    img: &'a [T],
    w: usize,
    h: usize,
    edge: Edge,
}

/// Значение пикселя (x, y) канала k с учётом края.
#[inline(always)]
fn tap<T: Pix, const C: usize>(s: &Src<T>, x: i32, y: i32, k: usize) -> f32 {
    if (x as u32) < s.w as u32 && (y as u32) < s.h as u32 {
        return s.img[(y as usize * s.w + x as usize) * C + k].f();
    }
    match s.edge {
        Edge::Zero => 0.0,
        Edge::Border(b) => {
            // У однопиксельной стороны OpenCV повторяет край, что бы ни просили.
            let bx = if s.w <= 1 { Border::Replicate } else { b };
            let by = if s.h <= 1 { Border::Replicate } else { b };
            let xx = bx.index(x as isize, s.w);
            let yy = by.index(y as isize, s.h);
            s.img[(yy * s.w + xx) * C + k].f()
        }
    }
}

/// Билинейная выборка в точке (sx, sy) источника.
#[inline(always)]
fn sample<T: Pix, const C: usize>(s: &Src<T>, sx: f32, sy: f32, out: &mut [T]) {
    let (fx, fy) = (sx.floor(), sy.floor());
    let (ax, ay) = (sx - fx, sy - fy);
    let (ix, iy) = (fx as i32, fy as i32);
    let inner = (ix as u32) < (s.w as u32).wrapping_sub(1) && (iy as u32) < (s.h as u32).wrapping_sub(1);
    if !inner
        && s.edge == Edge::Zero
        && ((ix.wrapping_add(1) as u32) >= s.w as u32 + 1 || (iy.wrapping_add(1) as u32) >= s.h as u32 + 1)
    {
        out.fill(T::default());
        return;
    }
    for k in 0..C {
        let (p00, p01, p10, p11) = if inner {
            let i = (iy as usize * s.w + ix as usize) * C + k;
            let j = i + s.w * C;
            (s.img[i].f(), s.img[i + C].f(), s.img[j].f(), s.img[j + C].f())
        } else {
            (tap::<T, C>(s, ix, iy, k), tap::<T, C>(s, ix + 1, iy, k), tap::<T, C>(s, ix, iy + 1, k), tap::<T, C>(s, ix + 1, iy + 1, k))
        };
        let v0 = ax.mul_add(p01 - p00, p00);
        let v1 = ax.mul_add(p11 - p10, p10);
        out[k] = T::from_f(ay.mul_add(v1 - v0, v0));
    }
}

/// Одна строка результата.
#[inline(always)]
fn row<T: Pix, const C: usize>(s: &Src<T>, map: Map, y: usize, out: &mut [T]) {
    let dw = out.len() / C;
    match map {
        Map::Affine(m) => {
            let yf = y as f32;
            let (mx, my) = (yf * m[1] + m[2], yf * m[4] + m[5]);
            let nv = dw - dw % UF;
            for x in 0..dw {
                let xf = x as f32;
                let (sx, sy) = if x < nv {
                    (m[0].mul_add(xf, mx), m[3].mul_add(xf, my))
                } else {
                    (xf.mul_add(m[0], yf * m[1]) + m[2], xf.mul_add(m[3], yf * m[4]) + m[5])
                };
                sample::<T, C>(s, sx, sy, &mut out[x * C..(x + 1) * C]);
            }
        }
        Map::Remap(mx, my) => {
            let (mx, my) = (&mx[y * dw..(y + 1) * dw], &my[y * dw..(y + 1) * dw]);
            for x in 0..dw {
                sample::<T, C>(s, mx[x], my[x], &mut out[x * C..(x + 1) * C]);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "fma,sse4.1")]
unsafe fn row_fma<T: Pix, const C: usize>(s: &Src<T>, map: Map, y: usize, out: &mut [T]) {
    row::<T, C>(s, map, y, out)
}

/// Строка с аппаратным FMA, если он есть (результат тот же, только быстрее).
fn row_any<T: Pix, const C: usize>(s: &Src<T>, map: Map, y: usize, out: &mut [T]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("fma") && std::arch::is_x86_feature_detected!("sse4.1") {
        // SAFETY: FMA и SSE4.1 есть у процессора — проверено выше.
        return unsafe { row_fma::<T, C>(s, map, y, out) };
    }
    row::<T, C>(s, map, y, out)
}

fn run<T: Pix>(s: &Src<T>, c: usize, map: Map, dw: usize, dh: usize) -> Vec<T> {
    let mut out = vec![T::default(); dw * dh * c];
    if dw == 0 || dh == 0 {
        return out;
    }
    let work = dw * dh * c * 8;
    crate::par::chunks_mut(&mut out, dw * c, work, |y, r| match c {
        1 => row_any::<T, 1>(s, map, y, r),
        2 => row_any::<T, 2>(s, map, y, r),
        3 => row_any::<T, 3>(s, map, y, r),
        4 => row_any::<T, 4>(s, map, y, r),
        _ => unreachable!("каналов 1–4, проверено в warp_affine/remap"),
    });
    out
}

/// Ошибка размеров.
#[derive(Debug, thiserror::Error)]
pub enum WarpError {
    #[error("каналов должно быть от 1 до 4, а не {0}")]
    Channels(usize),
    #[error("картинка {w}×{h}×{c} не совпадает с буфером длины {len}")]
    Size { w: usize, h: usize, c: usize, len: usize },
    #[error("карты должны быть {0}×{1}")]
    Maps(usize, usize),
}

fn check<T>(img: &[T], w: usize, h: usize, c: usize) -> Result<(), WarpError> {
    if !(1..=4).contains(&c) {
        return Err(WarpError::Channels(c));
    }
    if img.len() != w * h * c || w == 0 || h == 0 {
        return Err(WarpError::Size { w, h, c, len: img.len() });
    }
    Ok(())
}

/// `cv2.warpAffine(img, m, (dw, dh), flags=INTER_LINEAR)`: картинка `h × w × c`, за краем — 0.
pub fn warp_affine<T: Pix>(img: &[T], w: usize, h: usize, c: usize, m: &Affine, dw: usize, dh: usize) -> Result<Vec<T>, WarpError> {
    check(img, w, h, c)?;
    let inv = invert(m);
    let m32 = inv.map(|v| v as f32);
    let s = Src { img, w, h, edge: Edge::Zero };
    Ok(run(&s, c, Map::Affine(m32), dw, dh))
}

/// `cv2.remap(img, mapx, mapy, INTER_LINEAR, borderMode=…)`: карты `dh × dw` во float32.
#[allow(clippy::too_many_arguments)]
pub fn remap<T: Pix>(img: &[T], w: usize, h: usize, c: usize, mapx: &[f32], mapy: &[f32], dw: usize, dh: usize, edge: Edge) -> Result<Vec<T>, WarpError> {
    check(img, w, h, c)?;
    if mapx.len() != dw * dh || mapy.len() != dw * dh {
        return Err(WarpError::Maps(dw, dh));
    }
    let s = Src { img, w, h, edge };
    Ok(run(&s, c, Map::Remap(mapx, mapy), dw, dh))
}

/// Фон и передний план BGRA (предумноженная альфа): `back · (255 − a)/255 + front` с насыщением,
/// как `cv2.add(cv2.multiply(back, 255 − a, scale=1/255), front)`.
pub fn over_u8(back: &[u8], front: &[u8]) -> Vec<u8> {
    let scale = (1.0f64 / 255.0) as f32;
    let mut out = vec![0u8; back.len().min(front.len())];
    crate::par::chunks_mut(&mut out, 4 * 4096, back.len(), |i, o| {
        let off = i * 4 * 4096;
        let (b, f) = (&back[off..off + o.len()], &front[off..off + o.len()]);
        for ((o, b), f) in o.chunks_exact_mut(4).zip(b.chunks_exact(4)).zip(f.chunks_exact(4)) {
            let m = (255 - f[3]) as f32;
            for k in 0..4 {
                let v = (scale * b[k] as f32 * m).round_ties_even().clamp(0.0, 255.0) as u16;
                o[k] = (v + f[k] as u16).min(255) as u8;
            }
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_keeps_image() {
        let img: Vec<u8> = (0..5 * 7 * 3).map(|i| (i * 7 % 256) as u8).collect();
        let out = warp_affine(&img, 7, 5, 3, &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0], 7, 5).unwrap();
        assert_eq!(out, img);
    }

    #[test]
    fn half_pixel_shift_averages() {
        let img = [0.0f32, 2.0, 4.0, 6.0];
        let out = warp_affine(&img, 4, 1, 1, &[1.0, 0.0, -0.5, 0.0, 1.0, 0.0], 4, 1).unwrap();
        // Сдвиг на −0.5: x смотрит в x + 0.5; последний пиксель — наполовину за краем (там 0).
        assert_eq!(out, vec![1.0, 3.0, 5.0, 3.0]);
    }

    #[test]
    fn remap_reflects() {
        let img = [10u8, 20, 30];
        let mx = [-1.0f32, 3.0];
        let my = [0.0f32, 0.0];
        let out = remap(&img, 3, 1, 1, &mx, &my, 2, 1, Edge::Border(Border::Reflect101)).unwrap();
        assert_eq!(out, vec![20, 20]);
    }

    #[test]
    fn over_opaque_front_wins() {
        let back = [10u8, 20, 30, 255];
        let front = [1u8, 2, 3, 255];
        assert_eq!(over_u8(&back, &front), front.to_vec());
    }
}
