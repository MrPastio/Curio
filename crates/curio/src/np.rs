//! Помощники с семантикой NumPy: `linspace`, `interp`, `gradient`, `percentile`, округление.
//!
//! Нужны, чтобы перенос формул из Python давал те же числа: тот же порядок операций,
//! то же правило округления (к чётному), те же края.

/// `np.linspace(a, b, n, endpoint)`.
pub fn linspace(a: f64, b: f64, n: usize, endpoint: bool) -> Vec<f64> {
    if n == 0 {
        return vec![];
    }
    let div = if endpoint { n.saturating_sub(1) } else { n };
    let delta = b - a;
    let mut y: Vec<f64> = if div == 0 {
        (0..n).map(|i| i as f64 * delta + a).collect()
    } else {
        let step = delta / div as f64;
        if step == 0.0 {
            (0..n).map(|i| i as f64 / div as f64 * delta + a).collect()
        } else {
            (0..n).map(|i| i as f64 * step + a).collect()
        }
    };
    if endpoint && n > 1 {
        y[n - 1] = b;
    }
    y
}

/// `np.interp(x, xp, fp)` для возрастающего `xp`.
pub fn interp(x: f64, xp: &[f64], fp: &[f64]) -> f64 {
    let n = xp.len();
    if n == 1 {
        return fp[0];
    }
    if x.is_nan() {
        return x;
    }
    if x < xp[0] {
        return fp[0];
    }
    if x > xp[n - 1] {
        return fp[n - 1];
    }
    if x == xp[n - 1] {
        return fp[n - 1];
    }
    // последний j с xp[j] <= x
    let j = xp.partition_point(|&v| v <= x) - 1;
    let j = j.min(n - 2);
    let slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
    let mut r = slope * (x - xp[j]) + fp[j];
    if r.is_nan() {
        r = slope * (x - xp[j + 1]) + fp[j + 1];
        if r.is_nan() && fp[j] == fp[j + 1] {
            r = fp[j];
        }
    }
    r
}

/// Накопленная длина ломаной `[0, |p1-p0|, …]` (`np.r_[0, np.cumsum(np.linalg.norm(np.diff(p)))]`).
pub fn arclen(p: &[[f64; 2]]) -> Vec<f64> {
    let mut d = Vec::with_capacity(p.len());
    let mut acc = 0.0;
    d.push(0.0);
    for w in p.windows(2) {
        let dx = w[1][0] - w[0][0];
        let dy = w[1][1] - w[0][1];
        acc += (dx * dx + dy * dy).sqrt();
        d.push(acc);
    }
    d
}

/// `np.gradient(p, axis=0)` для точек: в середине (p[i+1] − p[i−1]) / 2, на краях — разность.
pub fn gradient(p: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let n = p.len();
    let mut g = vec![[0.0; 2]; n];
    if n < 2 {
        return g;
    }
    for i in 1..n - 1 {
        g[i] = [(p[i + 1][0] - p[i - 1][0]) / 2.0, (p[i + 1][1] - p[i - 1][1]) / 2.0];
    }
    g[0] = [p[1][0] - p[0][0], p[1][1] - p[0][1]];
    g[n - 1] = [p[n - 1][0] - p[n - 2][0], p[n - 1][1] - p[n - 2][1]];
    g
}

/// `np.percentile(a, q)` (линейная интерполяция, как по умолчанию в NumPy).
pub fn percentile(a: &[f32], q: f64) -> f64 {
    let n = a.len();
    if n == 0 {
        return f64::NAN;
    }
    let pos = q / 100.0 * (n - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(n - 1);
    let t = pos - lo as f64;
    let mut v: Vec<f32> = a.to_vec();
    let (_, &mut x_lo, rest) = v.select_nth_unstable_by(lo, |x, y| x.total_cmp(y));
    let a_lo = x_lo as f64;
    let a_hi = if hi == lo { a_lo } else { rest.iter().copied().fold(f32::INFINITY, f32::min) as f64 };
    lerp_np(a_lo, a_hi, t)
}

/// Две процентили за один проход сортировки.
pub fn percentiles2(a: &[f32], q0: f64, q1: f64) -> (f64, f64) {
    let mut v = a.to_vec();
    v.sort_unstable_by(|x, y| x.total_cmp(y));
    let at = |q: f64| {
        let n = v.len();
        let pos = q / 100.0 * (n - 1) as f64;
        let lo = pos.floor() as usize;
        let hi = (lo + 1).min(n - 1);
        lerp_np(v[lo] as f64, v[hi] as f64, pos - lo as f64)
    };
    (at(q0), at(q1))
}

/// Интерполяция NumPy (`_lerp`): от ближнего конца, чтобы не терять точность.
#[inline]
pub fn lerp_np(a: f64, b: f64, t: f64) -> f64 {
    let d = b - a;
    if t >= 0.5 { b - d * (1.0 - t) } else { a + d * t }
}

/// Округление как `round()` в Python и `np.rint`: половина — к чётному.
#[inline]
pub fn round(x: f64) -> f64 {
    x.round_ties_even()
}

/// `math.hypot(x, y)` из CPython: своя точная схема (двойная длина, поправка Ньютона),
/// а не `hypot` из libm — у них последний бит иногда разный.
pub fn py_hypot(x: f64, y: f64) -> f64 {
    let (ax, ay) = (x.abs(), y.abs());
    if ax.is_infinite() || ay.is_infinite() {
        return f64::INFINITY;
    }
    if ax.is_nan() || ay.is_nan() {
        return f64::NAN;
    }
    let max = ax.max(ay);
    if max == 0.0 {
        return 0.0;
    }
    let max_e = frexp_exp(max);
    if max_e < -1023 {
        let m = f64::MIN_POSITIVE;
        return m * py_hypot(ax / m, ay / m);
    }
    let scale = (2.0f64).powi(-max_e);
    let (mut csum, mut frac1, mut frac2) = (1.0f64, 0.0f64, 0.0f64);
    for v in [ax, ay] {
        let x = v * scale;
        let (hi, lo) = dl_mul(x, x);
        let (sh, sl) = dl_fast_sum(csum, hi);
        csum = sh;
        frac1 += lo;
        frac2 += sl;
    }
    let mut h = (csum - 1.0 + (frac1 + frac2)).sqrt();
    let (hi, lo) = dl_mul(-h, h);
    let (sh, sl) = dl_fast_sum(csum, hi);
    csum = sh;
    frac1 += lo;
    frac2 += sl;
    let x = csum - 1.0 + (frac1 + frac2);
    h += x / (2.0 * h);
    h / scale
}

#[inline]
fn dl_mul(x: f64, y: f64) -> (f64, f64) {
    let z = x * y;
    (z, x.mul_add(y, -z))
}

#[inline]
fn dl_fast_sum(a: f64, b: f64) -> (f64, f64) {
    let x = a + b;
    let z = x - a;
    (x, b - z)
}

/// Показатель `e` из `frexp(x) = m·2^e`, 0.5 ≤ m < 1.
fn frexp_exp(x: f64) -> i32 {
    let bits = x.to_bits();
    let e = ((bits >> 52) & 0x7ff) as i32;
    if e == 0 {
        // денормализованное: нормализуем
        let (m, k) = (x * (2.0f64).powi(54), 54);
        return frexp_exp(m) - k;
    }
    e - 1022
}

/// `max(lo, min(hi, x))`.
#[inline]
pub fn clip(x: f64, lo: f64, hi: f64) -> f64 {
    if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linspace_like_numpy() {
        assert_eq!(linspace(0.0, 1.0, 5, true), vec![0.0, 0.25, 0.5, 0.75, 1.0]);
        assert_eq!(linspace(0.0, 1.0, 4, false), vec![0.0, 0.25, 0.5, 0.75]);
    }

    #[test]
    fn interp_edges() {
        let xp = [0.0, 1.0, 3.0];
        let fp = [0.0, 10.0, 30.0];
        assert_eq!(interp(-1.0, &xp, &fp), 0.0);
        assert_eq!(interp(2.0, &xp, &fp), 20.0);
        assert_eq!(interp(3.0, &xp, &fp), 30.0);
        assert_eq!(interp(9.0, &xp, &fp), 30.0);
    }

    #[test]
    fn percentile_basic() {
        let a: Vec<f32> = (0..101).map(|i| i as f32).collect();
        assert!((percentile(&a, 1.0) - 1.0).abs() < 1e-12);
        let (p, q) = percentiles2(&a, 1.0, 99.0);
        assert!((p - 1.0).abs() < 1e-12 && (q - 99.0).abs() < 1e-12);
    }

    #[test]
    fn hypot_like_cpython() {
        // math.hypot(3, 4), math.hypot(-0.9094050950763766, 0.5392073019651185)
        assert_eq!(py_hypot(3.0, 4.0), 5.0);
        assert_eq!(py_hypot(-0.9094050950763766, 0.5392073019651185), 1.057242706971004);
    }

    #[test]
    fn rounds_half_to_even() {
        assert_eq!(round(2.5), 2.0);
        assert_eq!(round(3.5), 4.0);
        assert_eq!(round(-2.5), -2.0);
    }
}
