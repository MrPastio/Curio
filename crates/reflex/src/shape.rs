//! Формы и касания: капсулы тела (с разными радиусами на концах) и коробки среды.

use crate::math::*;

#[derive(Copy, Clone, Debug)]
pub enum Shape {
    /// Выпуклая оболочка двух шаров; a = b — шар.
    Capsule { a: V3, b: V3, ra: f64, rb: f64 },
    Block { at: V3, rot: Q, half: V3 },
}

/// Форма, поставленная в мир.
#[derive(Copy, Clone, Debug)]
pub enum Placed {
    Capsule { a: V3, b: V3, ra: f64, rb: f64 },
    Block { at: V3, rot: Q, half: V3 },
}

/// Касание: точка, нормаль от B к A, зазор (меньше нуля — формы вошли друг в друга).
#[derive(Copy, Clone, Debug)]
pub struct Touch {
    pub at: V3,
    pub n: V3,
    pub gap: f64,
    pub id: u32,
}

impl Shape {
    pub fn place(&self, p: V3, r: Q) -> Placed {
        match *self {
            Shape::Capsule { a, b, ra, rb } => Placed::Capsule { a: p + r.rot(a), b: p + r.rot(b), ra, rb },
            Shape::Block { at, rot, half } => Placed::Block { at: p + r.rot(at), rot: r.mul(rot), half },
        }
    }
}

impl Placed {
    /// Описанный шар.
    pub fn ball(&self) -> (V3, f64) {
        match *self {
            Placed::Capsule { a, b, ra, rb } => ((a + b) * 0.5, (b - a).len() * 0.5 + ra.max(rb)),
            Placed::Block { at, half, .. } => (at, half.len()),
        }
    }
}

/// Расстояние со знаком до коробки и нормаль наружу.
pub fn block_dist(p: V3, at: V3, rot: Q, half: V3) -> (f64, V3) {
    let l = rot.inv_rot(p - at);
    let d = v3(l.x.abs() - half.x, l.y.abs() - half.y, l.z.abs() - half.z);
    let s = v3(l.x.signum(), l.y.signum(), l.z.signum());
    let m = d.x.max(d.y).max(d.z);
    if m <= 0.0 {
        let n = if m == d.z { Z } else if m == d.x { X } else { Y };
        return (m, rot.rot(n.mulv(s)));
    }
    let o = v3(d.x.max(0.0), d.y.max(0.0), d.z.max(0.0));
    let g = o.len();
    (g, rot.rot((o / g).mulv(s)))
}

#[allow(clippy::too_many_arguments)]
fn seg_block(a: V3, b: V3, ra: f64, rb: f64, at: V3, rot: Q, half: V3, margin: f64, out: &mut Vec<Touch>) {
    let f = |t: f64| block_dist(a.lerp(b, t), at, rot, half).0 - mix(ra, rb, t);
    let mut put = |t: f64, id: u32| {
        let p = a.lerp(b, t);
        let (d, n) = block_dist(p, at, rot, half);
        let gap = d - mix(ra, rb, t);
        if gap < margin {
            out.push(Touch { at: p - n * (mix(ra, rb, t) + gap * 0.5), n, gap, id });
        }
    };
    if (b - a).len2() < 1e-10 {
        put(0.0, 0);
        return;
    }
    // Расстояние до выпуклого тела вдоль отрезка выпукло: достаточно троичного поиска.
    let (mut lo, mut hi) = (0.0, 1.0);
    for _ in 0..14 {
        let (m1, m2) = (lo + (hi - lo) * 0.382, lo + (hi - lo) * 0.618);
        if f(m1) < f(m2) { hi = m2 } else { lo = m1 }
    }
    let t = (lo + hi) * 0.5;
    put(0.0, 0);
    put(1.0, 1);
    // У короткой капсулы концы уже всё говорят.
    if t > 0.08 && t < 0.92 && (b - a).len2() > 0.0225 {
        put(t, 2);
    }
}

/// Ближайшие точки двух отрезков.
pub fn seg_seg(p: V3, q: V3, r: V3, s: V3) -> (f64, f64) {
    let (d1, d2, w) = (q - p, s - r, p - r);
    let (a, e, f) = (d1.len2(), d2.len2(), d2.dot(w));
    if a < 1e-12 && e < 1e-12 {
        return (0.0, 0.0);
    }
    if a < 1e-12 {
        return (0.0, (f / e).clamp(0.0, 1.0));
    }
    let c = d1.dot(w);
    if e < 1e-12 {
        return ((-c / a).clamp(0.0, 1.0), 0.0);
    }
    let b = d1.dot(d2);
    let den = a * e - b * b;
    let mut u = if den > 1e-12 { ((b * f - c * e) / den).clamp(0.0, 1.0) } else { 0.5 };
    let mut t = (b * u + f) / e;
    if t < 0.0 {
        t = 0.0;
        u = (-c / a).clamp(0.0, 1.0);
    } else if t > 1.0 {
        t = 1.0;
        u = ((b - c) / a).clamp(0.0, 1.0);
    }
    (u, t)
}

/// Все касания A и B ближе margin.
pub fn collide(a: &Placed, b: &Placed, margin: f64, out: &mut Vec<Touch>) {
    let ((ca, ra), (cb, rb)) = (a.ball(), b.ball());
    if (ca - cb).len2() > (ra + rb + margin).powi(2) {
        return;
    }
    match (*a, *b) {
        (Placed::Capsule { a: p, b: q, ra, rb }, Placed::Block { at, rot, half }) => seg_block(p, q, ra, rb, at, rot, half, margin, out),
        (Placed::Block { .. }, Placed::Capsule { .. }) => {
            let k = out.len();
            collide(b, a, margin, out);
            for t in &mut out[k..] {
                t.n = -t.n;
            }
        }
        (Placed::Capsule { a: p, b: q, ra, rb }, Placed::Capsule { a: r, b: s, ra: rc, rb: rd }) => {
            let (u, t) = seg_seg(p, q, r, s);
            let (x, y) = (p.lerp(q, u), r.lerp(s, t));
            let d = x - y;
            let l = d.len();
            let gap = l - mix(ra, rb, u) - mix(rc, rd, t);
            if gap < margin {
                let n = if l > 1e-6 { d / l } else { Z };
                out.push(Touch { at: y + n * (mix(rc, rd, t) + gap * 0.5), n, gap, id: 0 });
            }
        }
        (Placed::Block { at: p, rot: q, half: h }, Placed::Block { at, rot, half }) => {
            // Углы каждой коробки против другой: хватает для ящиков на полу и друг на друге.
            for i in 0..8u32 {
                let s = v3((i & 1) as f64 * 2.0 - 1.0, (i >> 1 & 1) as f64 * 2.0 - 1.0, (i >> 2) as f64 * 2.0 - 1.0);
                let c = p + q.rot(h.mulv(s));
                let (d, n) = block_dist(c, at, rot, half);
                if d < margin {
                    out.push(Touch { at: c - n * (d * 0.5), n, gap: d, id: i });
                }
                let c = at + rot.rot(half.mulv(s));
                let (d, n) = block_dist(c, p, q, h);
                if d < margin {
                    out.push(Touch { at: c - n * (d * 0.5), n: -n, gap: d, id: 8 + i });
                }
            }
        }
    }
}

/// Луч в форму: расстояние и нормаль.
pub fn ray(o: V3, d: V3, s: &Placed) -> Option<(f64, V3)> {
    match *s {
        Placed::Block { at, rot, half } => {
            let (p, v) = (rot.inv_rot(o - at), rot.inv_rot(d));
            let (mut t0, mut t1, mut n) = (f64::NEG_INFINITY, f64::INFINITY, ZERO);
            for i in 0..3 {
                let (a, b, h) = (p.get(i), v.get(i), half.get(i));
                if b.abs() < 1e-12 {
                    if a.abs() > h {
                        return None;
                    }
                    continue;
                }
                let (mut x, mut y) = ((-h - a) / b, (h - a) / b);
                if x > y {
                    std::mem::swap(&mut x, &mut y);
                }
                if x > t0 {
                    t0 = x;
                    n = V3::axis(i) * -b.signum();
                }
                t1 = t1.min(y);
            }
            (t0 <= t1 && t0 >= 0.0).then(|| (t0, rot.rot(n)))
        }
        Placed::Capsule { a, b, ra, rb } => {
            // Шаг по расстоянию: формы простые, десятка шагов хватает.
            let mut t = 0.0;
            for _ in 0..40 {
                let p = o + d * t;
                let ab = b - a;
                let u = if ab.len2() > 1e-12 { ((p - a).dot(ab) / ab.len2()).clamp(0.0, 1.0) } else { 0.0 };
                let c = a + ab * u;
                let g = (p - c).len() - mix(ra, rb, u);
                if g < 1e-3 {
                    return Some((t, (p - c).unit()));
                }
                t += g;
                if t > 60.0 {
                    return None;
                }
            }
            None
        }
    }
}
