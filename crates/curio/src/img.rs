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

/// `acc += k · (lo + hi)` поэлементно (симметричная пара отсчётов ядра).
#[inline(always)]
fn axpy2_plain(acc: &mut [f32], k: f32, lo: &[f32], hi: &[f32]) {
    for ((a, p), q) in acc.iter_mut().zip(lo).zip(hi) {
        *a += k * (p + q);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn axpy2_avx2(acc: &mut [f32], k: f32, lo: &[f32], hi: &[f32]) {
    axpy2_plain(acc, k, lo, hi)
}

/// То же с AVX2, если он есть: те же операции в том же порядке, только шире векторы.
#[inline]
fn axpy2(acc: &mut [f32], k: f32, lo: &[f32], hi: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 есть у процессора — проверено выше.
        return unsafe { axpy2_avx2(acc, k, lo, hi) };
    }
    axpy2_plain(acc, k, lo, hi)
}

/// Свёртка симметричным ядром по строкам, потом по столбцам (как `sepFilter2D`).
/// `img` — `h × w × c`; возвращает новую картинку того же размера.
pub fn sep_filter(img: &[f32], w: usize, h: usize, c: usize, kx: &[f32], ky: &[f32], border: Border) -> Vec<f32> {
    assert_eq!(img.len(), w * h * c, "размер картинки не совпадает с w × h × c");
    let rx = kx.len() / 2;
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
                axpy2(&mut acc, kx[rx + i], &pad[rx - i..rx - i + w], &pad[rx + i..rx + i + w]);
            }
            for (x, a) in acc.iter().enumerate() {
                out[x * c + ch] = *a;
            }
        }
    });
    column_pass(&tmp, row, h, ky, border)
}

/// Проход по столбцам. Картинка режется на вертикальные полосы по `TILE` чисел: окно строк
/// одной полосы помещается в кэш процессора, поэтому длинное ядро не гоняет всю картинку
/// через память на каждую выходную строку. Арифметика та же, что у построчной свёртки.
fn column_pass(tmp: &[f32], row: usize, h: usize, ky: &[f32], border: Border) -> Vec<f32> {
    const TILE: usize = 256;
    let ry = ky.len() / 2;
    let tiles = row.div_ceil(TILE).max(1);
    let parts = par::map(tiles, tmp.len() * (ry + 1), |t| {
        let x0 = t * TILE;
        let tw = TILE.min(row - x0);
        let mut dst = vec![0f32; tw * h];
        for y in 0..h {
            let line = |dy: isize| -> &[f32] {
                let sy = border.index(y as isize + dy, h);
                &tmp[sy * row + x0..sy * row + x0 + tw]
            };
            let d = &mut dst[y * tw..(y + 1) * tw];
            let k0 = ky[ry];
            for (d, s) in d.iter_mut().zip(line(0)) {
                *d = k0 * s;
            }
            for i in 1..=ry {
                axpy2(d, ky[ry + i], line(-(i as isize)), line(i as isize));
            }
        }
        dst
    });
    let mut out = vec![0f32; tmp.len()];
    for (t, part) in parts.iter().enumerate() {
        let x0 = t * TILE;
        let tw = TILE.min(row - x0);
        for y in 0..h {
            out[y * row + x0..y * row + x0 + tw].copy_from_slice(&part[y * tw..(y + 1) * tw]);
        }
    }
    out
}

/// `cv2.GaussianBlur(img, (k, k), sigma, borderType=border)`; `k = 0` — размер ядра по sigma.
pub fn gaussian_blur(img: &[f32], w: usize, h: usize, c: usize, ksize: usize, sigma: f64, border: Border) -> Vec<f32> {
    let n = if ksize == 0 { auto_ksize(sigma) } else { ksize };
    if n <= 1 {
        return img.to_vec();
    }
    let k = gaussian_kernel(n, sigma);
    if n >= FFT_MIN_KSIZE && w > 1 && h > 1 {
        return fft_blur(img, w, h, c, &k, border);
    }
    sep_filter(img, w, h, c, &k, &k, border)
}

/// Ядро не короче этого сворачивается через БПФ: прямая свёртка стоит O(ядро) на пиксель.
const FFT_MIN_KSIZE: usize = 129;

/// Ближайший размер БПФ не меньше `m` из множителей 2, 3, 5.
fn fft_size(m: usize) -> usize {
    (m.max(1)..)
        .find(|&n| {
            let mut t = n;
            for p in [2, 3, 5] {
                while t % p == 0 {
                    t /= p;
                }
            }
            t == 1
        })
        .expect("размер БПФ")
}

/// Свёртка `n` строк длины `len` симметричным ядром `k` с краем `border` — через БПФ в double.
/// Две строки идут одним комплексным сигналом (действительная и мнимая части): ядро
/// действительное, поэтому они не смешиваются. Математика та же, что у прямой свёртки.
fn fft_lines(src: &[f32], n: usize, len: usize, k: &[f32], border: Border) -> Vec<f32> {
    use rustfft::FftPlanner;
    use rustfft::num_complex::Complex;
    let r = k.len() / 2;
    let padded = len + 2 * r;
    // Кольцевая свёртка длины ≥ padded не заворачивает нужные отсчёты x + 2r, x < len.
    let size = fft_size(padded);
    let mut planner = FftPlanner::<f64>::new();
    let fwd = planner.plan_fft_forward(size);
    let inv = planner.plan_fft_inverse(size);
    let mut kf = vec![Complex::new(0.0f64, 0.0); size];
    for (d, &v) in kf.iter_mut().zip(k) {
        d.re = v as f64;
    }
    fwd.process(&mut kf);
    let scale = 1.0 / size as f64;
    kf.iter_mut().for_each(|v| *v *= scale);
    let idx: Vec<usize> = (0..padded).map(|p| border.index(p as isize - r as isize, len)).collect();
    let scratch_len = fwd.get_inplace_scratch_len().max(inv.get_inplace_scratch_len());
    let mut out = vec![0f32; n * len];
    let work = n * size * 64;
    par::chunks_mut(&mut out, 2 * len, work, |pair, dst| {
        let a = &src[2 * pair * len..(2 * pair + 1) * len];
        let b = (dst.len() == 2 * len).then(|| &src[(2 * pair + 1) * len..(2 * pair + 2) * len]);
        let mut buf = vec![Complex::new(0.0f64, 0.0); size];
        let mut scratch = vec![Complex::new(0.0f64, 0.0); scratch_len];
        for (d, &i) in buf.iter_mut().zip(&idx) {
            *d = Complex::new(a[i] as f64, b.map_or(0.0, |b| b[i] as f64));
        }
        fwd.process_with_scratch(&mut buf, &mut scratch);
        for (v, k) in buf.iter_mut().zip(&kf) {
            *v *= k;
        }
        inv.process_with_scratch(&mut buf, &mut scratch);
        let (da, db) = dst.split_at_mut(len);
        for x in 0..len {
            let v = buf[x + 2 * r];
            da[x] = v.re as f32;
            if let Some(d) = db.get_mut(x) {
                *d = v.im as f32;
            }
        }
    });
    out
}

/// Транспонировать матрицы `h × w`, лежащие подряд, в матрицы `w × h`.
fn transpose(src: &[f32], h: usize, w: usize) -> Vec<f32> {
    const B: usize = 32;
    let mut out = vec![0f32; src.len()];
    par::chunks_mut(&mut out, w * h, src.len(), |m, dst| {
        let s = &src[m * w * h..(m + 1) * w * h];
        for y0 in (0..h).step_by(B) {
            for x0 in (0..w).step_by(B) {
                for y in y0..(y0 + B).min(h) {
                    for x in x0..(x0 + B).min(w) {
                        dst[x * h + y] = s[y * w + x];
                    }
                }
            }
        }
    });
    out
}

/// Гаусс с длинным ядром через БПФ: строки, потом столбцы (через транспонирование).
fn fft_blur(img: &[f32], w: usize, h: usize, c: usize, k: &[f32], border: Border) -> Vec<f32> {
    // каналы — в отдельные плоскости: c·h строк длины w
    let mut planes = vec![0f32; img.len()];
    for (i, px) in img.chunks_exact(c).enumerate() {
        for (ch, &v) in px.iter().enumerate() {
            planes[ch * w * h + i] = v;
        }
    }
    let rows = fft_lines(&planes, c * h, w, k, border);
    let cols = fft_lines(&transpose(&rows, h, w), c * w, h, k, border);
    let back = transpose(&cols, w, h);
    let mut out = vec![0f32; img.len()];
    for (i, px) in out.chunks_exact_mut(c).enumerate() {
        for (ch, v) in px.iter_mut().enumerate() {
            *v = back[ch * w * h + i];
        }
    }
    out
}

/// `curio.core.blur`: ядро `int(3σ)·2+1`, край продолжается последним пикселем; σ ≤ 0,3 — без размытия.
pub fn blur(img: &[f32], w: usize, h: usize, c: usize, sigma: f64) -> Vec<f32> {
    if sigma <= 0.3 {
        return img.to_vec();
    }
    let k = (sigma * 3.0) as usize * 2 + 1;
    gaussian_blur(img, w, h, c, k, sigma, Border::Replicate)
}

/// Бикубические веса OpenCV (`interpolateCubic`, A = −0.75) в float.
#[inline]
fn cubic_coeffs(x: f32) -> [f32; 4] {
    const A: f32 = -0.75;
    let c0 = ((A * (x + 1.0) - 5.0 * A) * (x + 1.0) + 8.0 * A) * (x + 1.0) - 4.0 * A;
    let c1 = ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
    let c2 = ((A + 2.0) * (1.0 - x) - (A + 3.0)) * (1.0 - x) * (1.0 - x) + 1.0;
    [c0, c1, c2, 1.0 - c0 - c1 - c2]
}

/// Таблица отсчётов для одной оси: (первый индекс, веса) — как в `cv::resize` для INTER_CUBIC.
fn cubic_tab(src: usize, dst: usize) -> Vec<(isize, [f32; 4])> {
    let inv = dst as f64 / src as f64;
    let scale = 1.0 / inv;
    (0..dst)
        .map(|d| {
            let f = ((d as f64 + 0.5) * scale - 0.5) as f32;
            let s = f.floor();
            (s as isize - 1, cubic_coeffs(f - s))
        })
        .collect()
}

/// `cv2.resize(img, (dw, dh), interpolation=INTER_CUBIC)` для float-картинки `h × w × c`.
pub fn resize_cubic(img: &[f32], w: usize, h: usize, c: usize, dw: usize, dh: usize) -> Vec<f32> {
    let xt = cubic_tab(w, dw);
    let yt = cubic_tab(h, dh);
    // по горизонтали — каждую строку источника
    let mut hor = vec![0f32; h * dw * c];
    par::chunks_mut(&mut hor, (dw * c).max(1), h * dw * c * 4, |y, out| {
        let s = &img[y * w * c..(y + 1) * w * c];
        for (dx, (x0, a)) in xt.iter().enumerate() {
            for ch in 0..c {
                let at = |k: isize| s[(x0 + k).clamp(0, w as isize - 1) as usize * c + ch];
                out[dx * c + ch] = at(0) * a[0] + at(1) * a[1] + at(2) * a[2] + at(3) * a[3];
            }
        }
    });
    let row = dw * c;
    let mut out = vec![0f32; dh * row];
    par::chunks_mut(&mut out, row.max(1), dh * row * 4, |dy, d| {
        let (y0, b) = yt[dy];
        let r = |k: isize| {
            let sy = (y0 + k).clamp(0, h as isize - 1) as usize;
            &hor[sy * row..(sy + 1) * row]
        };
        let (s0, s1, s2, s3) = (r(0), r(1), r(2), r(3));
        for x in 0..row {
            d[x] = b[0] * s0[x] + b[1] * s1[x] + b[2] * s2[x] + b[3] * s3[x];
        }
    });
    out
}

/// Таблица `computeResizeAreaTab`: (куда, откуда, вес).
fn area_tab(src: usize, dst: usize) -> Vec<(usize, usize, f32)> {
    let scale = src as f64 / dst as f64;
    let mut tab = Vec::new();
    for d in 0..dst {
        let f1 = d as f64 * scale;
        let f2 = f1 + scale;
        let cell = scale.min(src as f64 - f1);
        let mut s2 = (f2.floor() as isize).min(src as isize - 1);
        let s1 = (f1.ceil() as isize).min(s2);
        if s1 as f64 - f1 > 1e-3 {
            tab.push((d, (s1 - 1) as usize, ((s1 as f64 - f1) / cell) as f32));
        }
        for s in s1..s2 {
            tab.push((d, s as usize, (1.0 / cell) as f32));
        }
        if f2 - s2 as f64 > 1e-3 {
            tab.push((d, s2 as usize, ((f2 - s2 as f64).min(1.0).min(cell) / cell) as f32));
        }
        s2 = s2.max(0);
        let _ = s2;
    }
    tab
}

/// `cv2.resize(img, (dw, dh), interpolation=INTER_AREA)` при уменьшении (среднее по площади).
pub fn resize_area(img: &[f32], w: usize, h: usize, c: usize, dw: usize, dh: usize) -> Vec<f32> {
    if dw >= w && dh >= h {
        return resize_linear(img, w, h, c, dw, dh);
    }
    let xt = area_tab(w, dw);
    let yt = area_tab(h, dh);
    let row = dw * c;
    // строки назначения независимы: каждой — свои строки источника
    let mut by_dst: Vec<Vec<(usize, f32)>> = vec![Vec::new(); dh];
    for &(d, s, a) in &yt {
        by_dst[d].push((s, a));
    }
    let mut out = vec![0f32; dh * row];
    par::chunks_mut(&mut out, row.max(1), w * h * c, |dy, d| {
        let mut buf = vec![0f32; row];
        for (j, &(sy, beta)) in by_dst[dy].iter().enumerate() {
            buf.iter_mut().for_each(|v| *v = 0.0);
            let s = &img[sy * w * c..(sy + 1) * w * c];
            for &(dx, sx, a) in &xt {
                for ch in 0..c {
                    buf[dx * c + ch] += s[sx * c + ch] * a;
                }
            }
            if j == 0 {
                for (o, b) in d.iter_mut().zip(&buf) {
                    *o = beta * b;
                }
            } else {
                for (o, b) in d.iter_mut().zip(&buf) {
                    *o += beta * b;
                }
            }
        }
    });
    out
}

/// `cv2.resize(…, INTER_LINEAR)` для float-картинки.
pub fn resize_linear(img: &[f32], w: usize, h: usize, c: usize, dw: usize, dh: usize) -> Vec<f32> {
    let tab = |src: usize, dst: usize| -> Vec<(usize, usize, f32)> {
        let scale = 1.0 / (dst as f64 / src as f64);
        (0..dst)
            .map(|d| {
                let f = ((d as f64 + 0.5) * scale - 0.5) as f32;
                let mut s = f.floor() as isize;
                let mut a = f - s as f32;
                if s < 0 {
                    s = 0;
                    a = 0.0;
                }
                if s >= src as isize - 1 {
                    s = src as isize - 1;
                    a = 0.0;
                }
                let s1 = ((s + 1) as usize).min(src - 1);
                (s as usize, s1, a)
            })
            .collect()
    };
    let xt = tab(w, dw);
    let yt = tab(h, dh);
    let row = dw * c;
    let mut out = vec![0f32; dh * row];
    par::chunks_mut(&mut out, row.max(1), dh * row * 4, |dy, d| {
        let (y0, y1, b) = yt[dy];
        let r0 = &img[y0 * w * c..(y0 + 1) * w * c];
        let r1 = &img[y1 * w * c..(y1 + 1) * w * c];
        for (dx, &(x0, x1, a)) in xt.iter().enumerate() {
            for ch in 0..c {
                let top = r0[x0 * c + ch] * (1.0 - a) + r0[x1 * c + ch] * a;
                let bot = r1[x0 * c + ch] * (1.0 - a) + r1[x1 * c + ch] * a;
                d[dx * c + ch] = top * (1.0 - b) + bot * b;
            }
        }
    });
    out
}

/// Билинейная выборка картинки `h × w` в точке (x, y) с краем `border` (`cv2.remap`, INTER_LINEAR).
#[inline]
pub fn sample_linear(img: &[f32], w: usize, h: usize, x: f32, y: f32, border: Border) -> f32 {
    let x0 = x.floor();
    let y0 = y.floor();
    let ax = x - x0;
    let ay = y - y0;
    let (xi, yi) = (x0 as isize, y0 as isize);
    let px = |xx: isize, yy: isize| img[border.index(yy, h) * w + border.index(xx, w)];
    let top = px(xi, yi) * (1.0 - ax) + px(xi + 1, yi) * ax;
    let bot = px(xi, yi + 1) * (1.0 - ax) + px(xi + 1, yi + 1) * ax;
    top * (1.0 - ay) + bot * ay
}

/// Производные Собеля 3×3 (`cv2.Sobel(…, CV_32F, 1, 0)` и `(0, 1)`), край — Reflect101.
pub fn sobel(img: &[f32], w: usize, h: usize, border: Border) -> (Vec<f32>, Vec<f32>) {
    // Порядок сложений — как у OpenCV (SymmRowSmall/SymmColumnSmall для float): разность
    // соседей и `(край + край) + 2·середина`, тогда результат совпадает до бита.
    let xi: Vec<(usize, usize)> = (0..w).map(|x| (border.index(x as isize - 1, w), border.index(x as isize + 1, w))).collect();
    // по строкам: d — разность [-1 0 1], s — сглаживание [1 2 1]
    let mut d = vec![0f32; w * h];
    let mut sm = vec![0f32; w * h];
    par::chunks2_mut(&mut d, w.max(1), &mut sm, w.max(1), w * h * 4, |y, dr: &mut [f32], sr: &mut [f32]| {
        let row = &img[y * w..(y + 1) * w];
        for (x, &(l, r)) in xi.iter().enumerate() {
            dr[x] = row[r] - row[l];
            sr[x] = (row[l] + row[r]) + row[x] * 2.0;
        }
    });
    let mut gx = vec![0f32; w * h];
    let mut gy = vec![0f32; w * h];
    par::chunks2_mut(&mut gx, w.max(1), &mut gy, w.max(1), w * h * 4, |y, ox: &mut [f32], oy: &mut [f32]| {
        let (u, b) = (border.index(y as isize - 1, h), border.index(y as isize + 1, h));
        let (du, dc, db) = (&d[u * w..(u + 1) * w], &d[y * w..(y + 1) * w], &d[b * w..(b + 1) * w]);
        let (su, sb) = (&sm[u * w..(u + 1) * w], &sm[b * w..(b + 1) * w]);
        for x in 0..w {
            ox[x] = (du[x] + db[x]) + dc[x] * 2.0;
            oy[x] = sb[x] - su[x];
        }
    });
    (gx, gy)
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
