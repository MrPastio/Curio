//! Рисованная графика: кривые Безье, SVG-пути, линия с нажимом, «кипение» линии.
//!
//! Линия — заливка контура переменной ширины: тонкий вход, полный нажим, сход на нет.
//! Кипение — лёгкое дрожание рисунка от листа к листу, как в ручной анимации.

use std::f64::consts::PI;

use crate::core::{Pt, normals, resample, smooth};
use crate::np::{self, linspace};
use crate::rng::Rng;

fn dist(a: Pt, b: Pt) -> f64 {
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    (dx * dx + dy * dy).sqrt()
}

/// Составная кубическая Безье `[p0, c1, c2, p1, c1, c2, p2, …]` (3n+1 точек) → ломаная.
/// `closed`: контур замкнут (последняя точка — первая, её можно не повторять).
/// Верхняя граница случайной фазы дрожи нажима: ровно 6.28, а не 2π — от неё зависят
/// случайные фазы, а значит и готовые мазки.
#[allow(clippy::approx_constant)]
const PHASE_MAX: f64 = 6.28;

pub fn bez(cp: &[Pt], step: f64, closed: bool) -> Vec<Pt> {
    let mut p = cp.to_vec();
    if closed && p.len() > 0 && (p.len() - 1) % 3 != 0 {
        p.push(p[0]);
    }
    if p.is_empty() {
        return p;
    }
    let n = (p.len() - 1) / 3;
    let mut out = Vec::new();
    for i in 0..n {
        let (p0, p1, p2, p3) = (p[3 * i], p[3 * i + 1], p[3 * i + 2], p[3 * i + 3]);
        let l = dist(p0, p1) + dist(p1, p2) + dist(p2, p3);
        let m = 3usize.max((l / step) as usize);
        for t in linspace(0.0, 1.0, m, false) {
            let u = 1.0 - t;
            let mut q = [0.0; 2];
            for k in 0..2 {
                q[k] = u * u * u * p0[k] + 3.0 * u * u * t * p1[k] + 3.0 * u * t * t * p2[k] + t * t * t * p3[k];
            }
            out.push(q);
        }
    }
    out.push(p[p.len() - 1]);
    if closed {
        out.pop();
    }
    out
}

/// Гладкая Безье через опорные точки (рычаги по соседям).
pub fn smooth_bez(pts: &[Pt], tension: f64, closed: bool) -> Vec<Pt> {
    let n = pts.len();
    if n < 2 {
        return pts.to_vec();
    }
    let mut cp = vec![pts[0]];
    let count = if closed { n } else { n - 1 };
    for i in 0..count {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        let pa = if closed || i > 0 { pts[(i + n - 1) % n] } else { [2.0 * a[0] - b[0], 2.0 * a[1] - b[1]] };
        let nb = if closed || i + 2 < n { pts[(i + 2) % n] } else { [2.0 * b[0] - a[0], 2.0 * b[1] - a[1]] };
        let c1 = [a[0] + (b[0] - pa[0]) * tension / 2.0, a[1] + (b[1] - pa[1]) * tension / 2.0];
        let c2 = [b[0] - (nb[0] - a[0]) * tension / 2.0, b[1] - (nb[1] - a[1]) * tension / 2.0];
        cp.push(c1);
        cp.push(c2);
        cp.push(b);
    }
    cp
}

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Cmd(char),
    Num(f64),
}

/// Лексемы пути как у регулярки `[MmCcSsQqLlHhVvZz]|-?\d*\.?\d+(?:e-?\d+)?` (findall).
fn tokens(d: &str) -> Vec<Tok> {
    let s: Vec<char> = d.chars().collect();
    let dig = |i: usize| i < s.len() && s[i].is_ascii_digit();
    let mut out = Vec::new();
    let mut i = 0;
    while i < s.len() {
        let c = s[i];
        if "MmCcSsQqLlHhVvZz".contains(c) {
            out.push(Tok::Cmd(c));
            i += 1;
            continue;
        }
        let mut j = i;
        if s[j] == '-' {
            j += 1;
        }
        let d0 = j;
        while dig(j) {
            j += 1;
        }
        let end = if j < s.len() && s[j] == '.' && dig(j + 1) {
            let mut k = j + 1;
            while dig(k) {
                k += 1;
            }
            Some(k)
        } else if j > d0 {
            Some(j)
        } else {
            None
        };
        match end {
            None => i += 1,
            Some(mut e) => {
                if e < s.len() && s[e] == 'e' {
                    let mut k = e + 1;
                    if k < s.len() && s[k] == '-' {
                        k += 1;
                    }
                    if dig(k) {
                        while dig(k) {
                            k += 1;
                        }
                        e = k;
                    }
                }
                let txt: String = s[i..e].iter().collect();
                out.push(Tok::Num(txt.parse().unwrap_or(f64::NAN)));
                i = e;
            }
        }
    }
    out
}

/// Ошибка разбора SVG-пути.
#[derive(Debug, thiserror::Error)]
pub enum SvgError {
    #[error("svg: команда {0} не поддерживается")]
    Unsupported(char),
    #[error("svg: не хватает чисел после команды")]
    Short,
}

/// Строка SVG-пути → ломаные (по одной на подпуть). Команды M C S Q L H V Z (и строчные).
pub fn svg(d: &str, step: f64) -> Result<Vec<Vec<Pt>>, SvgError> {
    let tok = tokens(d);
    let mut i = 0;
    let (mut cur, mut start): (Pt, Pt) = ([0.0; 2], [0.0; 2]);
    let mut prev_c: Option<Pt> = None;
    let mut paths = Vec::new();
    let mut cp: Vec<Pt> = Vec::new();
    let mut cmd: Option<char> = None;
    let flush = |cp: &mut Vec<Pt>, paths: &mut Vec<Vec<Pt>>| {
        if cp.len() >= 4 {
            paths.push(bez(cp, step, false));
        }
        cp.clear();
    };
    let lerp3 = |a: Pt, b: Pt, k: f64| [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k];
    let third = |a: Pt, b: Pt| [a[0] + (b[0] - a[0]) / 3.0, a[1] + (b[1] - a[1]) / 3.0];
    let two_thirds = |a: Pt, b: Pt| [a[0] + (b[0] - a[0]) * 2.0 / 3.0, a[1] + (b[1] - a[1]) * 2.0 / 3.0];
    let _ = lerp3;
    while i < tok.len() {
        if let Tok::Cmd(c) = tok[i] {
            cmd = Some(c);
            i += 1;
            if c == 'Z' || c == 'z' {
                if !cp.is_empty() {
                    let last = cp[cp.len() - 1];
                    if dist(last, start) > 1e-6 {
                        cp.push(third(last, start));
                        cp.push(two_thirds(last, start));
                        cp.push(start);
                    }
                    flush(&mut cp, &mut paths);
                }
                cur = start;
                prev_c = None;
                continue;
            }
        }
        let c = cmd.ok_or(SvgError::Short)?;
        let mut num = || -> Result<f64, SvgError> {
            match tok.get(i) {
                Some(Tok::Num(v)) => {
                    i += 1;
                    Ok(*v)
                }
                _ => Err(SvgError::Short),
            }
        };
        let rel = c.is_ascii_lowercase();
        let base = if rel { cur } else { [0.0; 2] };
        let pt = |x: f64, y: f64| [base[0] + x, base[1] + y];
        match c.to_ascii_uppercase() {
            'M' => {
                flush(&mut cp, &mut paths);
                let (x, y) = (num()?, num()?);
                cur = pt(x, y);
                start = cur;
                cp = vec![cur];
                cmd = Some(if rel { 'l' } else { 'L' });
                prev_c = None;
            }
            'L' => {
                let (x, y) = (num()?, num()?);
                let p = pt(x, y);
                cp.push(third(cur, p));
                cp.push(two_thirds(cur, p));
                cp.push(p);
                cur = p;
                prev_c = None;
            }
            'H' => {
                let x = num()? + if rel { cur[0] } else { 0.0 };
                let p = [x, cur[1]];
                cp.push(third(cur, p));
                cp.push(two_thirds(cur, p));
                cp.push(p);
                cur = p;
                prev_c = None;
            }
            'V' => {
                let y = num()? + if rel { cur[1] } else { 0.0 };
                let p = [cur[0], y];
                cp.push(third(cur, p));
                cp.push(two_thirds(cur, p));
                cp.push(p);
                cur = p;
                prev_c = None;
            }
            'C' => {
                let c1 = { let (x, y) = (num()?, num()?); pt(x, y) };
                let c2 = { let (x, y) = (num()?, num()?); pt(x, y) };
                let p = { let (x, y) = (num()?, num()?); pt(x, y) };
                cp.extend([c1, c2, p]);
                cur = p;
                prev_c = Some(c2);
            }
            'S' => {
                let c1 = match prev_c {
                    Some(pc) => [2.0 * cur[0] - pc[0], 2.0 * cur[1] - pc[1]],
                    None => cur,
                };
                let c2 = { let (x, y) = (num()?, num()?); pt(x, y) };
                let p = { let (x, y) = (num()?, num()?); pt(x, y) };
                cp.extend([c1, c2, p]);
                cur = p;
                prev_c = Some(c2);
            }
            'Q' => {
                let q = { let (x, y) = (num()?, num()?); pt(x, y) };
                let p = { let (x, y) = (num()?, num()?); pt(x, y) };
                let k = 2.0 / 3.0;
                cp.push([cur[0] + k * (q[0] - cur[0]), cur[1] + k * (q[1] - cur[1])]);
                cp.push([p[0] + k * (q[0] - p[0]), p[1] + k * (q[1] - p[1])]);
                cp.push(p);
                cur = p;
                prev_c = None;
            }
            other => return Err(SvgError::Unsupported(other)),
        }
    }
    flush(&mut cp, &mut paths);
    Ok(paths)
}

/// Дрожание ломаной: плавная волна вдоль длины, своя на каждый лист (`seed`).
pub fn boil(q: &[Pt], amp: f64, seed: u64, wl: f64, closed: bool) -> Vec<Pt> {
    if amp <= 0.0 || q.len() < 3 {
        return q.to_vec();
    }
    let d = np::arclen(q);
    let total = d[d.len() - 1];
    let mut rs = Rng::new(seed);
    let mut off = vec![[0.0f64; 2]; q.len()];
    for (k, f) in [1.0f64, 2.3, 4.1].into_iter().enumerate() {
        let ph = [rs.uniform(0.0, 2.0 * PI), rs.uniform(0.0, 2.0 * PI)];
        let a = amp / 1.6f64.powf(k as f64);
        let mut w = 2.0 * PI / (wl / f);
        if closed && total > 0.0 {
            w = 2.0 * PI * np::round(total / (wl / f)).max(1.0) / total;
        }
        for (o, &di) in off.iter_mut().zip(&d) {
            o[0] += a * (di * w + ph[0]).sin();
            o[1] += a * (di * w * 1.13 + ph[1]).sin();
        }
    }
    q.iter().zip(off).map(|(p, o)| [p[0] + o[0], p[1] + o[1]]).collect()
}

/// Настройки мазка для [`stroke_poly`].
#[derive(Clone)]
pub struct Stroke<'a> {
    /// Доля длины на нажим.
    pub tin: f64,
    /// Доля длины на сход.
    pub tout: f64,
    /// Ширина кончика от полной.
    pub wmin: f64,
    /// Свой рисунок нажима: t (0..1 по длине) → множитель ширины.
    pub prof: Option<&'a dyn Fn(f64) -> f64>,
    /// Направление НА свет (x, y): сторона линии в тени толще в 1+lk раз.
    pub light: Option<(f64, f64)>,
    pub lk: f64,
    /// Дрожание руки по ширине.
    pub wn: f64,
    pub seed: u64,
    /// Скруглить толстые концы.
    pub cap: bool,
    pub closed: bool,
}

impl Default for Stroke<'_> {
    fn default() -> Self {
        Stroke { tin: 0.18, tout: 0.3, wmin: 0.08, prof: None, light: None, lk: 0.0, wn: 0.0, seed: 0, cap: true, closed: false }
    }
}

/// Контур мазка переменной ширины `w` вокруг ломаной (пиксели). `None` — слишком короткий мазок.
pub fn stroke_poly(q: &[Pt], w: f64, o: &Stroke) -> Option<Vec<Vec<Pt>>> {
    let mut q = q.to_vec();
    if o.closed && !q.is_empty() {
        q.push(q[0]);
    }
    let q = resample(&q, (w * 0.3).max(0.6));
    if q.len() < 2 {
        return None;
    }
    let n = normals(&q);
    let d = np::arclen(&q);
    let total = d[d.len() - 1];
    if total < 1e-6 {
        return None;
    }
    let t: Vec<f64> = d.iter().map(|v| v / total).collect();
    let mut ww: Vec<f64> = if o.closed {
        vec![w; t.len()]
    } else {
        t.iter()
            .map(|&x| {
                let ei = if o.tin > 0.0 { smooth(x / o.tin) } else { 1.0 };
                let eo = if o.tout > 0.0 { smooth((1.0 - x) / o.tout) } else { 1.0 };
                w * (o.wmin + (1.0 - o.wmin) * ei * eo)
            })
            .collect()
    };
    if let Some(prof) = o.prof {
        for (v, &x) in ww.iter_mut().zip(&t) {
            *v *= prof(x);
        }
    }
    if o.wn > 0.0 {
        let mut rs = Rng::new(o.seed);
        let ph = [rs.uniform(0.0, PHASE_MAX), rs.uniform(0.0, PHASE_MAX), rs.uniform(0.0, PHASE_MAX)];
        let (s0, s1, s2) = ((w * 6.0).max(4.0), (w * 2.3).max(2.0), (w * 0.9).max(1.0));
        for (v, &di) in ww.iter_mut().zip(&d) {
            *v *= 1.0
                + o.wn * (0.5 * (di / s0 + ph[0]).sin() + 0.3 * (di / s1 + ph[1]).sin() + 0.2 * (di / s2 + ph[2]).sin());
        }
    }
    let (wl, wr): (Vec<f64>, Vec<f64>) = match o.light {
        Some((lx, ly)) if o.lk > 0.0 => {
            let ll = np::py_hypot(lx, ly) + 1e-9;
            ww.iter()
                .zip(&n)
                .map(|(&v, nn)| {
                    let away = np::clip(-(nn[0] * lx + nn[1] * ly) / ll, -1.0, 1.0);
                    (v * (1.0 + o.lk * np::clip(-away, 0.0, 1.0)), v * (1.0 + o.lk * np::clip(away, 0.0, 1.0)))
                })
                .unzip()
        }
        _ => (ww.clone(), ww),
    };
    let left: Vec<Pt> = q.iter().zip(&n).zip(&wl).map(|((p, nn), v)| [p[0] + nn[0] * (v / 2.0), p[1] + nn[1] * (v / 2.0)]).collect();
    let right: Vec<Pt> = q.iter().zip(&n).zip(&wr).map(|((p, nn), v)| [p[0] - nn[0] * (v / 2.0), p[1] - nn[1] * (v / 2.0)]).collect();
    if o.closed {
        return Some(vec![left, right.into_iter().rev().collect()]);
    }
    let last = q.len() - 1;
    let cap_arc = |c: Pt, r: f64, a0: f64| -> Vec<Pt> {
        let a = linspace(a0, a0 - PI, 7, true);
        a[1..6].iter().map(|&t| [c[0] + r * t.cos(), c[1] + r * t.sin()]).collect()
    };
    let mut poly = left;
    if o.cap && wr[last] > 1.2 {
        let r = (wl[last] + wr[last]) / 4.0;
        poly.extend(cap_arc(q[last], r, n[last][1].atan2(n[last][0])));
    }
    poly.extend(right.into_iter().rev());
    if o.cap && wr[0] > 1.2 {
        let r = (wl[0] + wr[0]) / 4.0;
        poly.extend(cap_arc(q[0], r, (-n[0][1]).atan2(-n[0][0])));
    }
    Some(vec![poly])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn svg_tokens_like_regex() {
        assert_eq!(
            tokens("M10-5.5L.5,1e-3 12."),
            vec![Tok::Cmd('M'), Tok::Num(10.0), Tok::Num(-5.5), Tok::Cmd('L'), Tok::Num(0.5), Tok::Num(1e-3), Tok::Num(12.0)]
        );
    }

    #[test]
    fn svg_square() {
        let p = svg("M0 0 H10 V10 H0Z", 2.5).unwrap();
        assert_eq!(p.len(), 1);
        assert_eq!(p[0][0], [0.0, 0.0]);
        assert_eq!(*p[0].last().unwrap(), [0.0, 0.0]);
    }

    #[test]
    fn stroke_has_area() {
        let q: Vec<Pt> = (0..20).map(|i| [i as f64 * 5.0, (i as f64 * 0.3).sin() * 10.0]).collect();
        let p = stroke_poly(&q, 6.0, &Stroke::default()).unwrap();
        assert!(p[0].len() > 40);
    }
}
