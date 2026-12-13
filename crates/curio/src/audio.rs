//! Звуковая дорожка с чередующимися каналами. Обработка без устройства вывода.
use rustfft::{FftPlanner, num_complex::Complex64};
use std::collections::VecDeque;
use std::f64::consts::TAU;

pub type Biquad = ([f64; 3], [f64; 3]);

/// Две секции K-фильтра в прямой транспонированной форме II.
/// Храним состояние каналов и суммы на границах окон, без спектра всей записи.
pub fn blocks(
    x: &[f64],
    channels: usize,
    filters: [Biquad; 2],
    window: usize,
    hop: usize,
) -> Vec<f64> {
    let mut state = vec![[[0.; 2]; 2]; channels];
    let mut starts = VecDeque::new();
    let mut total = 0.;
    let mut result = Vec::new();
    for (i, frame) in x.chunks_exact(channels).enumerate() {
        if i % hop == 0 {
            starts.push_back(total);
        }
        let mut energy = 0.;
        for (&sample, st) in frame.iter().zip(&mut state) {
            let mut v = sample;
            for ((b, a), delay) in filters.iter().zip(st) {
                let y = b[0] * v + delay[0];
                delay[0] = b[1] * v - a[1] * y + delay[1];
                delay[1] = b[2] * v - a[2] * y;
                v = y;
            }
            energy += v * v;
        }
        total += energy;
        if i + 1 >= window && (i + 1 - window).is_multiple_of(hop) {
            result.push((total - starts.pop_front().unwrap()) / window as f64);
        }
    }
    if result.is_empty() {
        result.push(total / (x.len() / channels).max(1) as f64);
    }
    result
}

/// Минимум усиления за окно и сглаживание с повтором крайних значений.
/// Очередь кандидатов на минимум упорядочена по возрастанию.
pub fn limit(x: &[f64], channels: usize, ceiling: f64, radius: usize) -> Vec<f64> {
    let n = x.len() / channels;
    if n == 0 {
        return vec![];
    }
    let mut minima = VecDeque::<(usize, f64)>::new();
    let mut reductions = Vec::with_capacity(n);
    let mut end = 0;
    for i in 0..n {
        while end < n.min(i.saturating_add(radius).saturating_add(1)) {
            let peak = x[end * channels..(end + 1) * channels]
                .iter()
                .fold(1e-12f64, |m, v| m.max(v.abs()));
            let gain = (ceiling / peak).min(1.);
            while minima.back().is_some_and(|&(_, g)| g >= gain) {
                minima.pop_back();
            }
            minima.push_back((end, gain));
            end += 1;
        }
        if minima.front().unwrap().0 < i.saturating_sub(radius) {
            minima.pop_front();
        }
        reductions.push(1. - minima.front().unwrap().1);
    }
    let width = 2. * radius as f64 + 1.;
    let mut sum = radius as f64 * reductions[0]
        + reductions[..=radius.min(n - 1)].iter().sum::<f64>()
        + radius.saturating_sub(n - 1) as f64 * reductions[n - 1];
    let mut out = Vec::with_capacity(x.len());
    for (i, frame) in x.chunks_exact(channels).enumerate() {
        let g = (1. - sum / width).clamp(0., 1.);
        for &v in frame {
            out.push((v * g).clamp(-ceiling, ceiling));
        }
        sum += reductions[i.saturating_add(radius).saturating_add(1).min(n - 1)]
            - reductions[i.saturating_sub(radius)];
    }
    out
}

/// Положительное приращение логарифма спектра. Достаточно двух соседних окон.
pub fn flux(x: &[f64], hop: usize) -> Vec<f64> {
    const N: usize = 1024;
    let fft = FftPlanner::new().plan_fft_forward(N);
    let mut scratch = vec![Complex64::default(); fft.get_inplace_scratch_len()];
    let mut buf = vec![Complex64::default(); N];
    let mut previous = [0.; N / 2 + 1];
    let hann: [f64; N] =
        std::array::from_fn(|i| 0.5 - 0.5 * (TAU * i as f64 / (N - 1) as f64).cos());
    let mut out = Vec::new();
    for start in (0..=x.len() + N / 2).step_by(hop) {
        for (i, z) in buf.iter_mut().enumerate() {
            let v = x
                .get((start + i).wrapping_sub(N / 2))
                .copied()
                .unwrap_or(0.);
            *z = Complex64::new(v * hann[i], 0.);
        }
        fft.process_with_scratch(&mut buf, &mut scratch);
        let mut change = 0.;
        for (z, p) in buf.iter().zip(&mut previous) {
            let log = (z.norm() * 100.).ln_1p();
            change += (log - *p).max(0.);
            *p = log;
        }
        out.push(if start == 0 { 0. } else { change });
    }
    out
}

/// Линейная свёртка по каналам. Моно совместимо с любым числом каналов.
pub fn convolve(x: &[f64], cx: usize, ir: &[f64], ci: usize) -> Option<Vec<f64>> {
    if x.is_empty() || ir.is_empty() || cx == 0 || ci == 0 || (cx != ci && cx != 1 && ci != 1) {
        return None;
    }
    let n = x.len() / cx + ir.len() / ci - 1;
    let m = n.checked_next_power_of_two()?;
    let channels = cx.max(ci);
    let mut planner = FftPlanner::<f64>::new();
    let forward = planner.plan_fft_forward(m);
    let inverse = planner.plan_fft_inverse(m);
    let mut scratch = vec![
        Complex64::default();
        forward
            .get_inplace_scratch_len()
            .max(inverse.get_inplace_scratch_len())
    ];
    let mut a = vec![Complex64::default(); m];
    let mut b = a.clone();
    let mut out = vec![0.; n.checked_mul(channels)?];
    for ch in 0..channels {
        for (dst, src, stride) in [(&mut a, x, cx), (&mut b, ir, ci)] {
            if ch > 0 && stride == 1 {
                continue;
            }
            dst.fill(Complex64::default());
            for (p, frame) in dst.iter_mut().zip(src.chunks_exact(stride)) {
                p.re = frame[ch];
            }
            forward.process_with_scratch(dst, &mut scratch);
        }
        // Сохраняем общий моно-спектр для следующего канала.
        let (dst, other) = if cx == 1 { (&mut b, &a) } else { (&mut a, &b) };
        for (p, q) in dst.iter_mut().zip(other) {
            *p *= q;
        }
        inverse.process_with_scratch(dst, &mut scratch);
        for (row, p) in out.chunks_exact_mut(channels).zip(dst) {
            row[ch] = p.re / m as f64;
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn energy_includes_all_channels_and_partial_recordings() {
        let filters = [([1., 0., 0.], [1., 0., 0.]); 2];
        let x = [1., 2., 3., 4., 5., 6.];
        assert_eq!(blocks(&x, 2, filters, 2, 1), [15., 43.]);
        assert_eq!(blocks(&x, 2, filters, 4, 1), [91. / 3.]);
        assert_eq!(blocks(&[], 2, filters, 4, 1), [0.]);
    }

    #[test]
    fn limit_covers_both_ends() {
        let x = [2., 1., 0., 0., 1., 4.];
        for radius in [1, 3, 200] {
            let y = limit(&x, 2, 1., radius);
            assert!(y.iter().all(|v| v.abs() <= 1.));
            assert_eq!(y[0], y[1] * 2.);
            assert_eq!(y[5], y[4] * 4.);
        }
        assert_eq!(limit(&[4., 2.], 2, 1., 200), [1., 0.5]);
        assert!(limit(&[], 1, 1., 1).is_empty());
    }

    #[test]
    fn mono_ir_is_reused_per_channel() {
        let x = [1., 2., 3., 4.];
        for y in [
            convolve(&x, 2, &[1., -1.], 1),
            convolve(&[1., -1.], 1, &x, 2),
        ] {
            assert_eq!(y.unwrap(), [1., 2., 2., 2., -3., -4.]);
        }
        assert!(convolve(&x, 2, &[1.; 3], 3).is_none());
    }
}
