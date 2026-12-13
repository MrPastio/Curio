//! Растровые операции над картинками float32: размытие по Гауссу, свёртки, края.
//!
//! Картинка — плоский срез `h × w × c` (каналы подряд, строки подряд), как массив NumPy.
//! Ядра и границы — как в OpenCV (`GaussianBlur`, `BORDER_*`), чтобы перенос сцен не менял картинку.

use crate::par;

/// Как продолжать картинку за краем.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Border {
    /// `aaa|abcd|ddd`
    Replicate,
    /// `dcb|abcd|cba` (по умолчанию в OpenCV)
    Reflect101,
    /// `cba|abcd|dcb`
    Reflect,
    /// `bcd|abcd|abc`
    Wrap,
}

impl Border {
    /// Индекс внутри `0..len` для координаты `p` (любой, в том числе далеко за краем).
    #[inline]
    pub fn index(self, mut p: isize, len: usize) -> usize {
        let n = len as isize;
        if (0..n).contains(&p) {
            return p as usize;
        }
        match self {
            Border::Replicate => p.clamp(0, n - 1) as usize,
            Border::Wrap => p.rem_euclid(n) as usize,
            Border::Reflect101 => {
                if n == 1 {
                    return 0;
                }
                loop {
                    if p < 0 {
                        p = -p;
                    } else if p >= n {
                        p = 2 * n - 2 - p;
                    } else {
                        return p as usize;
                    }
                }
            }
            Border::Reflect => loop {
                if p < 0 {
                    p = -p - 1;
                } else if p >= n {
                    p = 2 * n - 1 - p;
                } else {
                    return p as usize;
                }
            },
        }
    }
}

/// Размер ядра, который OpenCV выбирает сам при `ksize = (0, 0)` для float-картинки.
pub fn auto_ksize(sigma: f64) -> usize {
    (((sigma * 8.0 + 1.0).round() as i64) | 1).max(1) as usize
}

/// Ядро Гаусса как `cv2.getGaussianKernel(n, sigma, CV_32F)`.
pub fn gaussian_kernel(n: usize, sigma: f64) -> Vec<f32> {
    const SMALL: [&[f32]; 4] = [
        &[1.0],
        &[0.25, 0.5, 0.25],
        &[0.0625, 0.25, 0.375, 0.25, 0.0625],
        &[0.03125, 0.109375, 0.21875, 0.28125, 0.21875, 0.109375, 0.03125],
    ];
    let fixed = if n % 2 == 1 && n <= 7 && sigma <= 0.0 { Some(SMALL[n >> 1]) } else { None };
    let sx = if sigma > 0.0 { sigma } else { ((n as f64 - 1.0) * 0.5 - 1.0) * 0.3 + 0.8 };
    let scale2 = -0.5 / (sx * sx);
    let mut k = vec![0f32; n];
    let mut sum = 0f64;
    for (i, v) in k.iter_mut().enumerate() {
        let x = i as f64 - (n as f64 - 1.0) * 0.5;
        let t = match fixed {
            Some(f) => f[i] as f64,
            None => (scale2 * x * x).exp(),
        };
        *v = t as f32;
        sum += *v as f64;
    }
    let inv = 1.0 / sum;
    for v in k.iter_mut() {
        *v = (*v as f64 * inv) as f32;
    }
    k
}

/// Свёртка симметричным ядром по строкам, потом по столбцам (как `sepFilter2D`).
/// `img` — `h × w × c`; возвращает новую картинку того же размера.
pub fn sep_filter(img: &[f32], w: usize, h: usize, c: usize, kx: &[f32], ky: &[f32], border: Border) -> Vec<f32> {
    assert_eq!(img.len(), w * h * c, "размер картинки не совпадает с w × h × c");
    let rx = kx.len() / 2;
    let ry = ky.len() / 2;
    let row = w * c;
    // по строкам: канал за каналом, внутренний цикл по x — векторизуется
    let mut tmp = vec![0f32; img.len()];
    par::chunks_mut(&mut tmp, row.max(1), img.len() * (rx + 1), |y, out| {
        let src = &img[y * row..(y + 1) * row];
        let pw = w + 2 * rx;
        let mut pad = vec![0f32; pw];
        let mut acc = vec![0f32; w];
        for ch in 0..c {
            for (px, p) in pad.iter_mut().enumerate() {
                *p = src[border.index(px as isize - rx as isize, w) * c + ch];
            }
            let k0 = kx[rx];
            for (a, p) in acc.iter_mut().zip(&pad[rx..rx + w]) {
                *a = k0 * p;
            }
            for i in 1..=rx {
                let k = kx[rx + i];
                let lo = &pad[rx - i..rx - i + w];
                let hi = &pad[rx + i..rx + i + w];
                for ((a, p), q) in acc.iter_mut().zip(lo).zip(hi) {
                    *a += k * (p + q);
                }
            }
            for (x, a) in acc.iter().enumerate() {
                out[x * c + ch] = *a;
            }
        }
    });
    // по столбцам: каждая выходная строка — сумма строк с весами, векторизуется по x
    let mut out = vec![0f32; img.len()];
    par::chunks_mut(&mut out, row.max(1), img.len() * (ry + 1), |y, dst| {
        let line = |dy: isize| -> &[f32] {
            let sy = border.index(y as isize + dy, h);
            &tmp[sy * row..(sy + 1) * row]
        };
        let k0 = ky[ry];
        for (d, s) in dst.iter_mut().zip(line(0)) {
            *d = k0 * s;
        }
        for i in 1..=ry {
            let a = line(-(i as isize));
            let b = line(i as isize);
            let k = ky[ry + i];
            for ((d, p), q) in dst.iter_mut().zip(a).zip(b) {
                *d += k * (p + q);
            }
        }
    });
    out
}

/// `cv2.GaussianBlur(img, (k, k), sigma, borderType=border)`; `k = 0` — размер ядра по sigma.
pub fn gaussian_blur(img: &[f32], w: usize, h: usize, c: usize, ksize: usize, sigma: f64, border: Border) -> Vec<f32> {
    let n = if ksize == 0 { auto_ksize(sigma) } else { ksize };
    if n <= 1 {
        return img.to_vec();
    }
    let k = gaussian_kernel(n, sigma);
    sep_filter(img, w, h, c, &k, &k, border)
}

/// `curio.core.blur`: ядро `int(3σ)·2+1`, край продолжается последним пикселем; σ ≤ 0,3 — без размытия.
pub fn blur(img: &[f32], w: usize, h: usize, c: usize, sigma: f64) -> Vec<f32> {
    if sigma <= 0.3 {
        return img.to_vec();
    }
    let k = (sigma * 3.0) as usize * 2 + 1;
    gaussian_blur(img, w, h, c, k, sigma, Border::Replicate)
}

/// Производные Собеля 3×3 (`cv2.Sobel(…, CV_32F, 1, 0)` и `(0, 1)`), край — Reflect101.
pub fn sobel(img: &[f32], w: usize, h: usize, border: Border) -> (Vec<f32>, Vec<f32>) {
    let d = [-1f32, 0.0, 1.0];
    let s = [1f32, 2.0, 1.0];
    (filter_xy(img, w, h, &d, &s, border), filter_xy(img, w, h, &s, &d, border))
}

/// Разделимый фильтр с произвольными (не обязательно симметричными) ядрами для одного канала.
pub fn filter_xy(img: &[f32], w: usize, h: usize, kx: &[f32], ky: &[f32], border: Border) -> Vec<f32> {
    let rx = (kx.len() / 2) as isize;
    let ry = (ky.len() / 2) as isize;
    let mut tmp = vec![0f32; w * h];
    par::chunks_mut(&mut tmp, w.max(1), w * h * kx.len(), |y, out| {
        let src = &img[y * w..(y + 1) * w];
        for (x, o) in out.iter_mut().enumerate() {
            let mut acc = 0f32;
            for (i, k) in kx.iter().enumerate() {
                acc += k * src[border.index(x as isize + i as isize - rx, w)];
            }
            *o = acc;
        }
    });
    let mut out = vec![0f32; w * h];
    par::chunks_mut(&mut out, w.max(1), w * h * ky.len(), |y, dst| {
        for (i, k) in ky.iter().enumerate() {
            let sy = border.index(y as isize + i as isize - ry, h);
            let line = &tmp[sy * w..(sy + 1) * w];
            if i == 0 {
                for (d, s) in dst.iter_mut().zip(line) {
                    *d = k * s;
                }
            } else {
                for (d, s) in dst.iter_mut().zip(line) {
                    *d += k * s;
                }
            }
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kernel_sums_to_one_and_matches_opencv() {
        let k = gaussian_kernel(7, 1.5);
        let s: f32 = k.iter().sum();
        assert!((s - 1.0).abs() < 1e-6);
        // cv2.getGaussianKernel(7, 1.5, cv2.CV_32F).ravel()
        let want = [0.036632847f32, 0.11128076, 0.21674532, 0.27068216, 0.21674532, 0.11128076, 0.036632847];
        for (a, b) in k.iter().zip(want) {
            assert!((a - b).abs() < 1e-7, "{a} {b}");
        }
    }

    #[test]
    fn borders() {
        assert_eq!(Border::Reflect101.index(-2, 5), 2);
        assert_eq!(Border::Reflect101.index(6, 5), 2);
        assert_eq!(Border::Reflect.index(-1, 5), 0);
        assert_eq!(Border::Replicate.index(-7, 5), 0);
        assert_eq!(Border::Wrap.index(-1, 5), 4);
        assert_eq!(Border::Reflect101.index(-13, 5), 3);
    }

    #[test]
    fn blur_keeps_constant() {
        let img = vec![0.5f32; 20 * 10 * 3];
        let out = gaussian_blur(&img, 20, 10, 3, 0, 4.0, Border::Reflect101);
        assert!(out.iter().all(|v| (v - 0.5).abs() < 1e-5));
    }
}
