//! Параллельность без постоянного пула потоков.
//!
//! Рендер из Python раздаёт кадры процессам через `fork`. Постоянный пул потоков (как у rayon)
//! после `fork` в дочернем процессе остаётся без потоков, и первый же параллельный вызов зависает.
//! Здесь потоки живут только внутри вызова (`std::thread::scope`), поэтому `fork` безопасен.
//! Мелкая работа считается в вызывающем потоке.

use std::sync::atomic::{AtomicUsize, Ordering};

static THREADS: AtomicUsize = AtomicUsize::new(0);

/// Сколько потоков брать на тяжёлый вызов: 0 — по числу ядер (или `CURIO_THREADS`).
pub fn set_threads(n: usize) {
    THREADS.store(n, Ordering::Relaxed);
}

pub fn threads() -> usize {
    let n = THREADS.load(Ordering::Relaxed);
    if n > 0 {
        return n;
    }
    if let Some(n) = std::env::var("CURIO_THREADS").ok().and_then(|v| v.parse::<usize>().ok()) {
        if n > 0 {
            return n;
        }
    }
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
}

/// Порог: работа меньше этого числа «элементарных операций» считается в одном потоке.
const MIN_WORK: usize = 1 << 17;

fn split(n_chunks: usize, work: usize) -> usize {
    let t = threads().min(n_chunks).max(1);
    if work < MIN_WORK { 1 } else { t.min(work / (MIN_WORK / 4)).max(1) }
}

/// `f(номер_куска, кусок)` для кусков `data` по `chunk` элементов; `work` — оценка объёма работы.
pub fn chunks_mut<T: Send>(data: &mut [T], chunk: usize, work: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    let chunk = chunk.max(1);
    let n_chunks = data.len().div_ceil(chunk);
    let t = split(n_chunks, work);
    if t <= 1 {
        for (i, c) in data.chunks_mut(chunk).enumerate() {
            f(i, c);
        }
        return;
    }
    let per = n_chunks.div_ceil(t);
    std::thread::scope(|s| {
        for (g, group) in data.chunks_mut(chunk * per).enumerate() {
            let f = &f;
            s.spawn(move || {
                for (i, c) in group.chunks_mut(chunk).enumerate() {
                    f(g * per + i, c);
                }
            });
        }
    });
}

/// Как `chunks_mut`, но по двум буферам сразу: куски `a` по `ca`, `b` по `cb` (их число одинаково).
pub fn chunks2_mut<A: Send, B: Send>(
    a: &mut [A],
    ca: usize,
    b: &mut [B],
    cb: usize,
    work: usize,
    f: impl Fn(usize, &mut [A], &mut [B]) + Sync,
) {
    let n_chunks = a.len().div_ceil(ca.max(1));
    let t = split(n_chunks, work);
    if t <= 1 {
        for (i, (x, y)) in a.chunks_mut(ca).zip(b.chunks_mut(cb)).enumerate() {
            f(i, x, y);
        }
        return;
    }
    let per = n_chunks.div_ceil(t);
    std::thread::scope(|s| {
        for (g, (ga, gb)) in a.chunks_mut(ca * per).zip(b.chunks_mut(cb * per)).enumerate() {
            let f = &f;
            s.spawn(move || {
                for (i, (x, y)) in ga.chunks_mut(ca).zip(gb.chunks_mut(cb)).enumerate() {
                    f(g * per + i, x, y);
                }
            });
        }
    });
}

/// Параллельный map по индексам `0..n` с сохранением порядка.
pub fn map<R: Send>(n: usize, work: usize, f: impl Fn(usize) -> R + Sync) -> Vec<R> {
    let t = split(n, work);
    if t <= 1 {
        return (0..n).map(f).collect();
    }
    let per = n.div_ceil(t);
    let mut parts: Vec<Vec<R>> = Vec::new();
    std::thread::scope(|s| {
        let hs: Vec<_> = (0..t)
            .map(|g| {
                let f = &f;
                s.spawn(move || ((g * per).min(n)..((g + 1) * per).min(n)).map(f).collect::<Vec<R>>())
            })
            .collect();
        parts = hs.into_iter().map(|h| h.join().expect("поток упал")).collect();
    });
    parts.into_iter().flatten().collect()
}
