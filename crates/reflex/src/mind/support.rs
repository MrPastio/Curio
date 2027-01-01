//! Опора: выпуклый контур стоп и раздача сил по ним.

use crate::math::*;

/// Выпуклая оболочка на плоскости пола, против часовой стрелки.
pub fn hull(pts: &[V3]) -> Vec<V3> {
    let mut p: Vec<V3> = pts.iter().map(|p| p.flat()).collect();
    p.sort_by(|a, b| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)));
    p.dedup_by(|a, b| (*a - *b).len() < 1e-6);
    if p.len() < 3 {
        return p;
    }
    let turn = |a: V3, b: V3, c: V3| (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
    let half = |it: &mut dyn Iterator<Item = V3>| {
        let mut h: Vec<V3> = vec![];
        for q in it {
            while h.len() > 1 && turn(h[h.len() - 2], h[h.len() - 1], q) <= 0.0 {
                h.pop();
            }
            h.push(q);
        }
        h.pop();
        h
    };
    let mut a = half(&mut p.iter().copied());
    a.extend(half(&mut p.iter().rev().copied()));
    a
}

/// Запас до края контура (больше нуля — внутри) и ближайшая точка контура.
pub fn margin(h: &[V3], x: V3) -> (f64, V3) {
    let x = x.flat();
    if h.is_empty() {
        return (-1.0, x);
    }
    let (mut best, mut at, mut inside) = (f64::INFINITY, h[0], h.len() > 2);
    for i in 0..h.len() {
        let (a, b) = (h[i], h[(i + 1) % h.len()]);
        let d = b - a;
        let t = if d.len2() > 1e-12 { ((x - a).dot(d) / d.len2()).clamp(0.0, 1.0) } else { 0.0 };
        let q = a + d * t;
        let l = (x - q).len();
        if l < best {
            best = l;
            at = q;
        }
        if d.x * (x.y - a.y) - d.y * (x.x - a.x) < 0.0 {
            inside = false;
        }
    }
    (if inside { best } else { -best }, at)
}

/// Точка контура, ближайшая к x (сама x, если она внутри).
pub fn closest(h: &[V3], x: V3) -> V3 {
    let (m, q) = margin(h, x);
    if m >= 0.0 { x.flat() } else { q }
}

/// Точка опоры: место, нормаль, наибольшая сила.
#[derive(Copy, Clone, Debug)]
pub struct Foothold {
    pub at: V3,
    pub n: V3,
    pub cap: f64,
}

/// Силы опоры, которые вместе дают телу силу f и момент t вокруг центра масс c.
///
/// Пол умеет только толкать, и толкает в пределах конуса трения. Поэтому точного ответа часто нет, и
/// тело само выбирает, чем жертвовать: наклоном (момент) или сносом (сила). `cost` — цена момента.
pub fn share(p: &[Foothold], c: V3, f: V3, t: V3, mu: f64, cost: f64, warm: &mut [V3]) -> Vec<V3> {
    let wa = cost / 0.25;
    let wa = wa * wa / 16.0;
    let eps = 0.02;
    let mut x: Vec<V3> = p.iter().zip(warm.iter()).map(|(p, w)| if p.cap > 0.0 { *w } else { ZERO }).collect();
    let arm: Vec<V3> = p.iter().map(|p| p.at - c).collect();
    let (mut ef, mut et) = (-f, -t);
    for (x, a) in x.iter().zip(&arm) {
        ef += *x;
        et += a.cross(*x);
    }
    for _ in 0..40 {
        for i in 0..p.len() {
            if p[i].cap <= 0.0 {
                continue;
            }
            let a = arm[i];
            let old = x[i];
            let mut y = old;
            for k in 0..3 {
                let e = V3::axis(k);
                let m = a.cross(e);
                let g = ef.dot(e) + wa * et.dot(m) + eps * y.get(k);
                let d = -g / (1.0 + wa * m.len2() + eps);
                y += e * d;
                ef += e * d;
                et += m * d;
            }
            // Вернуть в конус трения.
            let n = y.dot(p[i].n).clamp(0.0, p[i].cap);
            let s = (y - p[i].n * y.dot(p[i].n)).cap(mu * n);
            let z = p[i].n * n + s;
            let d = z - y;
            ef += d;
            et += a.cross(d);
            x[i] = z;
        }
    }
    for (w, x) in warm.iter_mut().zip(&x) {
        *w = *x;
    }
    x
}
