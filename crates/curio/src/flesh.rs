//! Плоть: мышцы, кости и жир как одно поле расстояния, из него — сетка кожи и линии контура.
//!
//! Объём (`Tube`) — веретено вдоль ломаной: в каждом узле центр, ось ширины и две полуоси.
//! Мышца идёт от начала к прикреплению, поэтому при сгибе сустава её узлы сами сходятся,
//! а толщину под новую длину даёт вызывающий код (объём сохраняется).
//!
//! Соседние объёмы одной зоны (торс, рука, нога) сливаются плавным минимумом с радиусом `k`.
//! Зоны сливаются только возле общего сустава (`Link`): у плеча кожа руки переходит в грудь,
//! а висящая кисть к бедру не прирастает. Обе зоны считают в стыке одно и то же поле,
//! поэтому их куски сетки совпадают и шва нет.
//!
//! Сетка — surface nets с доводкой вершин до нуля поля по градиенту.

use std::collections::HashMap;

use crate::geometry::Point;
use crate::par;

fn sub(a: Point, b: Point) -> Point {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn add(a: Point, b: Point, k: f64) -> Point {
    [a[0] + b[0] * k, a[1] + b[1] * k, a[2] + b[2] * k]
}
fn dot(a: Point, b: Point) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn len(a: Point) -> f64 {
    dot(a, a).sqrt()
}
fn smoothstep(x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// Плавный минимум: радиус слияния `k`, вне него — обычный минимум. Кубический: вторая производная
/// непрерывна, поэтому на коже нет границы, где слияние началось.
pub fn smin(a: f64, b: f64, k: f64) -> f64 {
    let h = (k - (a - b).abs()).max(0.0) / k;
    if h == 0.0 { a.min(b) } else { a.min(b) - h * h * h * k / 6.0 }
}

/// Узел веретена: центр, единичная ось ширины, полуширина и полутолщина.
#[derive(Clone, Copy, Debug)]
pub struct Node {
    pub c: Point,
    pub u: Point,
    pub ru: f64,
    pub rv: f64,
}

/// Объём вдоль ломаной. `carve` — вычесть (ямка, борозда), иначе — добавить.
#[derive(Clone, Debug)]
pub struct Tube {
    nodes: Vec<Node>,
    k: f64,
    carve: bool,
    lo: Point,
    hi: Point,
}

impl Tube {
    pub fn new(nodes: Vec<Node>, k: f64, carve: bool) -> Option<Tube> {
        let ok = !nodes.is_empty()
            && nodes.len() <= MAX_SPANS
            && k.is_finite()
            && k >= 0.0
            && nodes.iter().all(|n| {
                n.ru > 0.0 && n.rv > 0.0 && (n.ru + n.rv).is_finite() && n.c.iter().chain(&n.u).all(|x| x.is_finite())
            });
        if !ok {
            return None;
        }
        let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for n in &nodes {
            let r = n.ru.max(n.rv);
            for i in 0..3 {
                lo[i] = lo[i].min(n.c[i] - r);
                hi[i] = hi[i].max(n.c[i] + r);
            }
        }
        Some(Tube { nodes, k, carve, lo, hi })
    }

    /// Расстояние до рамки (0 внутри).
    fn gap(&self, p: Point) -> f64 {
        let mut s = 0.0;
        for i in 0..3 {
            let d = (self.lo[i] - p[i]).max(p[i] - self.hi[i]).max(0.0);
            s += d * d;
        }
        s.sqrt()
    }

    /// Расстояние до поверхности веретена (внутри отрицательное).
    ///
    /// Сечение берётся в ближайшей точке оси. На сгибе толстой мышцы ближайшая точка прыгает между
    /// звеньями — там соседние звенья усредняются с весом по близости, и поверхность остаётся
    /// гладкой: ни рёбер на узлах, ни вздутий от сложения.
    pub fn dist(&self, p: Point) -> f64 {
        if self.nodes.len() == 1 {
            let n = self.nodes[0];
            return ellipse(sub(p, n.c), [0.0; 3], n.u, n.ru, n.rv);
        }
        let last = self.nodes.len() - 2;
        let foot = |i: usize| {
            let (a, b) = (&self.nodes[i], &self.nodes[i + 1]);
            let ab = sub(b.c, a.c);
            let l2 = dot(ab, ab).max(1e-12);
            let t = (dot(sub(p, a.c), ab) / l2).clamp(0.0, 1.0);
            (t, sub(p, add(a.c, ab, t)))
        };
        let mut away = [0.0; MAX_SPANS];
        let (mut best, mut near) = (0, f64::INFINITY);
        for (i, d) in away.iter_mut().enumerate().take(last + 1) {
            *d = len(foot(i).1);
            if *d < near {
                (best, near) = (i, *d);
            }
        }
        let (t0, _) = foot(best);
        let at = |i: usize, t: f64, get: fn(&Node) -> f64| get(&self.nodes[i]) * (1.0 - t) + get(&self.nodes[i + 1]) * t;
        let reach = 0.5 * at(best, t0, |n| n.ru.min(n.rv));
        let (mut sum, mut q, mut axis, mut u, mut ru, mut rv) = (0.0, [0.0; 3], [0.0; 3], [0.0; 3], 0.0, 0.0);
        for (i, &d) in away.iter().enumerate().take(last + 1) {
            let w = (1.0 - (d - near) / reach).max(0.0).powi(2);
            if w == 0.0 {
                continue;
            }
            let (t, qi) = foot(i);
            let (a, b) = (&self.nodes[i], &self.nodes[i + 1]);
            let ab = sub(b.c, a.c);
            sum += w;
            q = add(q, qi, w);
            axis = add(axis, ab, w / len(ab).max(1e-9));
            u = add(add(u, a.u, w * (1.0 - t)), b.u, w * t);
            ru += w * at(i, t, |n| n.ru);
            rv += w * at(i, t, |n| n.rv);
        }
        let l = len(axis).max(1e-9);
        let axis = [axis[0] / l, axis[1] / l, axis[2] / l];
        let mut q = [q[0] / sum, q[1] / sum, q[2] / sum];
        // Торец круглый только на концах мышцы; внутри сечение поворачивается веером вслед за осью.
        let tip = (best == 0 && t0 == 0.0) || (best == last && t0 == 1.0);
        if !tip {
            let flat = add(q, axis, -dot(q, axis));
            let (lq, lf) = (len(q), len(flat));
            if lf > 1e-9 {
                q = [flat[0] * lq / lf, flat[1] * lq / lf, flat[2] * lq / lf];
            }
        }
        ellipse(q, axis, u, ru / sum, rv / sum)
    }
}

/// Больше звеньев в одном объёме не бывает (проверяется в `Tube::new`).
const MAX_SPANS: usize = 32;

/// Расстояние до эллипса сечения с полуосями `ru` (вдоль `u`) и `rv`; вдоль оси — круглый торец.
fn ellipse(q: Point, axis: Point, u: Point, ru: f64, rv: f64) -> f64 {
    let al = dot(q, axis);
    let w = add(q, axis, -al);
    let u = add(u, axis, -dot(u, axis));
    let ul = len(u).max(1e-9);
    let pu = dot(w, u) / ul;
    let pv2 = (dot(w, w) - pu * pu).max(0.0);
    let rc = ru.min(rv);
    let (x, y2, z) = (pu / ru, pv2 / (rv * rv), al / rc);
    let k0 = (x * x + y2 + z * z).sqrt();
    let k1 = ((x / ru).powi(2) + y2 / (rv * rv) + (z / rc).powi(2)).sqrt();
    if k1 < 1e-9 { -rc } else { k0 * (k0 - 1.0) / k1 }
}

/// Общий сустав двух зон: внутри `r1` от центра слияние полное (`k`), за `r2` его нет.
#[derive(Clone, Copy, Debug)]
pub struct Link {
    pub zone: usize,
    pub center: Point,
    pub r1: f64,
    pub r2: f64,
    pub k: f64,
}

/// Насколько (см) чужая зона «отступает» за пределами сустава.
const RECEDE: f64 = 14.0;
const FAR: f64 = 1e3;

#[derive(Clone, Debug, Default)]
pub struct Zone {
    pub tubes: Vec<Tube>,
    pub links: Vec<Link>,
    /// Зоны, с которыми поверхность только режется (бедро о бедро), без слияния.
    pub cuts: Vec<usize>,
}

/// Всё тело в позе.
#[derive(Clone, Debug, Default)]
pub struct Flesh {
    pub zones: Vec<Zone>,
}

/// Какие объёмы нужны возле блока сетки: свои и по каждой связи.
struct Near {
    own: Vec<u32>,
    links: Vec<Vec<u32>>,
}

fn blend(tubes: &[Tube], pick: &[u32], p: Point) -> f64 {
    let mut f = FAR;
    for &i in pick {
        let t = &tubes[i as usize];
        let gap = t.gap(p);
        if if t.carve { gap > t.k - f } else { gap > f + t.k } {
            continue; // дальше радиуса слияния — на поле не влияет
        }
        let d = t.dist(p);
        f = if t.carve { -smin(-f, d, t.k.max(1e-6)) } else { smin(f, d, t.k.max(1e-6)) };
    }
    f
}

fn near_tubes(tubes: &[Tube], c: Point, r: f64) -> Vec<u32> {
    (0..tubes.len() as u32).filter(|&i| tubes[i as usize].gap(c) <= r + tubes[i as usize].k + 1.0).collect()
}

/// Сетка кожи одной зоны.
#[derive(Clone, Debug, Default)]
pub struct Skin {
    pub v: Vec<Point>,
    pub n: Vec<Point>,
    /// Вогнутость в вершине, 1/см: больше нуля — ямка или борозда, меньше — выпуклость.
    pub hollow: Vec<f64>,
    pub tri: Vec<[u32; 3]>,
}

impl Flesh {
    fn near(&self, zone: usize, c: Point, r: f64) -> Near {
        let z = &self.zones[zone];
        Near {
            own: near_tubes(&z.tubes, c, r),
            links: z
                .links
                .iter()
                .map(|l| if len(sub(c, l.center)) > l.r2 + r { vec![] } else { near_tubes(&self.zones[l.zone].tubes, c, r) })
                .collect(),
        }
    }

    fn eval(&self, zone: usize, near: &Near, p: Point) -> f64 {
        let z = &self.zones[zone];
        let mut f = blend(&z.tubes, &near.own, p);
        for (l, pick) in z.links.iter().zip(&near.links) {
            if pick.is_empty() {
                continue;
            }
            let w = 1.0 - smoothstep((len(sub(p, l.center)) - l.r1) / (l.r2 - l.r1).max(1e-6));
            if w > 0.0 {
                let g = blend(&self.zones[l.zone].tubes, pick, p) + (1.0 - w) * RECEDE;
                f = smin(f, g, (l.k * w).max(1e-6));
            }
        }
        f
    }

    /// Поле зоны в точке, со стыками.
    pub fn field(&self, zone: usize, p: Point) -> f64 {
        self.eval(zone, &self.near(zone, p, 6.0), p)
    }

    /// Поле самой зоны без соседей.
    pub fn alone(&self, zone: usize, p: Point) -> f64 {
        let t = &self.zones[zone].tubes;
        blend(t, &near_tubes(t, p, 8.0), p)
    }

    /// Первый выход луча из тела: расстояние от `o` вдоль единичного `d` (или `None`).
    /// `stitched` — вместе со стыками соседних зон.
    pub fn exit(&self, zone: usize, o: Point, d: Point, tmax: f64, stitched: bool) -> Option<f64> {
        let step = 0.35;
        let mut t = 0.0;
        let field = |p: Point| if stitched { self.field(zone, p) } else { self.alone(zone, p) };
        if field(o) > 0.0 {
            return None;
        }
        while t < tmax {
            if field(add(o, d, t + step)) > 0.0 {
                let (mut a, mut b) = (t, t + step);
                for _ in 0..18 {
                    let m = (a + b) / 2.0;
                    if field(add(o, d, m)) > 0.0 { b = m } else { a = m }
                }
                return Some((a + b) / 2.0);
            }
            t += step;
        }
        None
    }

    /// Сетка зоны с шагом `h` см. `overlap` — на сколько кусок заходит за границу с соседом.
    pub fn skin(&self, zone: usize, h: f64, overlap: f64) -> Skin {
        const B: usize = 4;
        let z = &self.zones[zone];
        let solid = || z.tubes.iter().filter(|t| !t.carve);
        if solid().next().is_none() || h <= 0.0 {
            return Skin::default();
        }
        let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for t in solid() {
            for i in 0..3 {
                lo[i] = lo[i].min(t.lo[i]);
                hi[i] = hi[i].max(t.hi[i]);
            }
        }
        // Узлы привязаны к общей решётке: у неподвижного тела сетка не «плывёт» от позы соседей.
        // Слияние многих объёмов вспухает, но не дальше чем на k — столько и нужно запаса.
        let pad = 2.0 * h + 0.5 + solid().map(|t| t.k).fold(1.0, f64::max);
        let o = [0, 1, 2].map(|i| ((lo[i] - pad) / h).floor() * h);
        let dim = [0, 1, 2].map(|i| (((hi[i] + pad - o[i]) / h).ceil() as usize + 2).div_ceil(B) * B);
        let nb = dim.map(|d| d / B);
        let at = |i: usize, j: usize, k: usize| [o[0] + i as f64 * h, o[1] + j as f64 * h, o[2] + k as f64 * h];
        let r = h * B as f64 * 0.5 * 3f64.sqrt() + h;
        let blocks = nb[0] * nb[1] * nb[2];
        let done = par::map(blocks, blocks * 4_000, |b| {
            let (bi, bj, bk) = (b % nb[0], b / nb[0] % nb[1], b / (nb[0] * nb[1]));
            let c = add(at(bi * B, bj * B, bk * B), [1.0; 3], h * (B as f64 - 1.0) / 2.0);
            let near = self.near(zone, c, r);
            if near.own.is_empty() && near.links.iter().all(|l| l.is_empty()) {
                return (vec![], FAR as f32, near);
            }
            let mid = self.eval(zone, &near, c);
            // Поле — не точное расстояние: запас на его ошибку и на слияние.
            if mid.abs() > 1.4 * r + 1.0 {
                return (vec![], mid as f32, near);
            }
            let mut f = Vec::with_capacity(B * B * B);
            for k in 0..B {
                for j in 0..B {
                    for i in 0..B {
                        f.push(self.eval(zone, &near, at(bi * B + i, bj * B + j, bk * B + k)) as f32);
                    }
                }
            }
            (f, mid as f32, near)
        });
        let block = |i: usize, j: usize, k: usize| i / B + nb[0] * (j / B + nb[1] * (k / B));
        let val = |i: usize, j: usize, k: usize| {
            let (f, mid, _) = &done[block(i, j, k)];
            if f.is_empty() { *mid } else { f[i % B + B * (j % B + B * (k % B))] }
        };
        // Вершина — среднее точек перехода через ноль по рёбрам ячейки.
        let mut index: HashMap<(usize, usize, usize), u32> = HashMap::new();
        // К вершине — уклон поля по узлам ячейки: первый шаг к поверхности делается по нему.
        let mut raw: Vec<(Point, usize, Point)> = Vec::new();
        for (b, (f, _, _)) in done.iter().enumerate() {
            let (bi, bj, bk) = (b % nb[0], b / nb[0] % nb[1], b / (nb[0] * nb[1]));
            if f.is_empty() {
                continue;
            }
            for (k, j, i) in cells(B) {
                let (i, j, k) = (bi * B + i, bj * B + j, bk * B + k);
                if i + 1 >= dim[0] || j + 1 >= dim[1] || k + 1 >= dim[2] {
                    continue;
                }
                let g: [f64; 8] = std::array::from_fn(|c| val(i + (c & 1), j + (c >> 1 & 1), k + (c >> 2)) as f64);
                let inside = g.iter().filter(|&&x| x < 0.0).count();
                if inside == 0 || inside == 8 {
                    continue;
                }
                let (mut s, mut n) = ([0.0; 3], 0.0);
                for a in 0..8usize {
                    for bit in [1, 2, 4] {
                        let e = a | bit;
                        if e == a || (g[a] < 0.0) == (g[e] < 0.0) {
                            continue;
                        }
                        let t = g[a] / (g[a] - g[e]);
                        let corner = [(a & 1) as f64, (a >> 1 & 1) as f64, (a >> 2) as f64];
                        let dir = [(bit == 1) as u8 as f64, (bit == 2) as u8 as f64, (bit == 4) as u8 as f64];
                        s = add(add(s, corner, 1.0), dir, t);
                        n += 1.0;
                    }
                }
                index.insert((i, j, k), raw.len() as u32);
                let slope = [1, 2, 4].map(|bit| {
                    (0..8).filter(|a| a & bit != 0).map(|a| g[a] - g[a ^ bit]).sum::<f64>() / (4.0 * h)
                });
                raw.push((add(at(i, j, k), [s[0] / n, s[1] / n, s[2] / n], h), b, slope));
            }
        }
        // Доводка до поверхности, нормаль и вогнутость.
        let e = (0.75 * h).clamp(0.1, 1.0); // нормаль и вогнутость — по форме крупнее ячейки: тон не рябит
        let rivals: Vec<usize> = z.links.iter().map(|l| l.zone).chain(z.cuts.iter().copied()).collect();
        let fine = par::map(raw.len(), raw.len() * 20_000, |q| {
            let (mut p, b, slope) = raw[q];
            let near = &done[b].2;
            let grad = |p: Point| -> (Point, f64) {
                let mut g = [0.0; 3];
                let mut s = 0.0;
                for i in 0..3 {
                    let (mut a, mut c) = (p, p);
                    a[i] += e;
                    c[i] -= e;
                    let (fa, fc) = (self.eval(zone, near, a), self.eval(zone, near, c));
                    g[i] = (fa - fc) / (2.0 * e);
                    s += fa + fc;
                }
                (g, s)
            };
            let toward = |p: Point, f: f64, g: Point| add(p, g, -(f / dot(g, g).max(0.05)).clamp(-0.6 * h, 0.6 * h));
            p = toward(p, self.eval(zone, near, p), slope);
            let (g, s) = grad(p);
            let f = self.eval(zone, near, p);
            p = toward(p, f, g);
            let m = len(g).max(1e-9);
            let hollow = -(s - 6.0 * f) / (e * e * m);
            // Своя сторона границы: чужая зона здесь не глубже моей.
            let mut own = None;
            let mine = rivals.iter().all(|&r| {
                let t = &self.zones[r].tubes;
                let pick = near_tubes(t, p, 4.0);
                // Чужая зона далеко — спорить не с кем.
                pick.is_empty() || *own.get_or_insert_with(|| self.alone(zone, p)) <= blend(t, &pick, p) + overlap
            });
            (p, [g[0] / m, g[1] / m, g[2] / m], hollow, mine)
        });
        let mut tri: Vec<[u32; 3]> = Vec::new();
        for (i, j, k) in index.keys().copied().collect::<std::collections::BTreeSet<_>>() {
            // Ребро из узла (i, j, k) вдоль каждой оси окружают четыре ячейки.
            let a = val(i, j, k) < 0.0;
            for ax in 0..3 {
                let s = |di: usize, dj: usize| match ax {
                    0 => (i as i64, j as i64 - di as i64, k as i64 - dj as i64),
                    1 => (i as i64 - dj as i64, j as i64, k as i64 - di as i64),
                    _ => (i as i64 - di as i64, j as i64 - dj as i64, k as i64),
                };
                let b = match ax {
                    0 => val(i + 1, j, k),
                    1 => val(i, j + 1, k),
                    _ => val(i, j, k + 1),
                } < 0.0;
                if a == b {
                    continue;
                }
                let cell = |c: (i64, i64, i64)| {
                    if c.0 < 0 || c.1 < 0 || c.2 < 0 { None } else { index.get(&(c.0 as usize, c.1 as usize, c.2 as usize)).copied() }
                };
                let (Some(p), Some(q), Some(r), Some(t)) = (cell(s(0, 0)), cell(s(1, 0)), cell(s(1, 1)), cell(s(0, 1))) else {
                    continue;
                };
                if a {
                    tri.extend([[p, q, r], [p, r, t]]);
                } else {
                    tri.extend([[p, r, q], [p, t, r]]);
                }
            }
        }
        let mut fine = fine;
        relax(&mut fine, &tri);
        let mut keep = vec![u32::MAX; fine.len()];
        let mut out = Skin::default();
        for t in tri {
            if !t.iter().any(|&i| fine[i as usize].3) {
                continue;
            }
            out.tri.push(t.map(|i| {
                if keep[i as usize] == u32::MAX {
                    keep[i as usize] = out.v.len() as u32;
                    let (p, n, c, _) = fine[i as usize];
                    out.v.push(p);
                    out.n.push(n);
                    out.hollow.push(c);
                }
                keep[i as usize]
            }));
        }
        out
    }
}

/// Вершина до отбора: место, нормаль, вогнутость, своя ли сторона границы.
type Raw = (Point, Point, f64, bool);

/// Нормаль и вогнутость усредняются с соседями по сетке. Считается до разреза по границе зон,
/// поэтому у стыка обе зоны получают одно и то же.
fn relax(fine: &mut [Raw], tri: &[[u32; 3]]) {
    for round in 0..5 {
        let mut sum = vec![([0.0; 3], 0.0, 0.0); fine.len()];
        for t in tri {
            for (i, j) in [(0, 1), (1, 2), (2, 0), (1, 0), (2, 1), (0, 2)] {
                let (_, n, c, _) = fine[t[j] as usize];
                let s = &mut sum[t[i] as usize];
                *s = (add(s.0, n, 1.0), s.1 + c.clamp(-0.8, 0.8), s.2 + 1.0);
            }
        }
        for (v, (n, c, w)) in fine.iter_mut().zip(sum) {
            if w > 0.0 {
                v.2 = 0.4 * v.2.clamp(-0.8, 0.8) + 0.6 * c / w;
                if round < 2 {
                    let m = add([v.1[0] * 0.5, v.1[1] * 0.5, v.1[2] * 0.5], n, 0.5 / w);
                    let l = len(m).max(1e-9);
                    v.1 = [m[0] / l, m[1] / l, m[2] / l];
                }
            }
        }
    }
}

fn cells(b: usize) -> impl Iterator<Item = (usize, usize, usize)> {
    (0..b).flat_map(move |k| (0..b).flat_map(move |j| (0..b).map(move |i| (k, j, i))))
}

/// Точка линии контура: место и нормаль.
pub type Mark = (Point, Point);

/// Линии, где поверхность уходит от взгляда (`n·взгляд = 0`): настоящий контур формы, а не
/// границы деталей. `eye` — камера; `None` — ортография вдоль `forward`.
pub fn contours(v: &[Point], n: &[Point], tri: &[[u32; 3]], eye: Option<Point>, forward: Point) -> Vec<Vec<Mark>> {
    let side: Vec<f64> = v
        .iter()
        .zip(n)
        .map(|(p, n)| {
            let d = eye.map_or(forward, |e| sub(*p, e));
            let s = dot(*n, d) / len(d).max(1e-9);
            if s == 0.0 { 1e-12 } else { s }
        })
        .collect();
    let mut id: HashMap<(u32, u32), usize> = HashMap::new();
    let mut marks: Vec<Mark> = Vec::new();
    let mut next: Vec<[usize; 2]> = Vec::new();
    const NONE: usize = usize::MAX;
    for t in tri {
        let mut ends = [NONE; 2];
        let mut m = 0;
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            let (a, b) = (a.min(b), a.max(b));
            let (sa, sb) = (side[a as usize], side[b as usize]);
            if (sa < 0.0) == (sb < 0.0) {
                continue;
            }
            let k = *id.entry((a, b)).or_insert_with(|| {
                let w = sa / (sa - sb);
                let (pa, pb, na, nb) = (v[a as usize], v[b as usize], n[a as usize], n[b as usize]);
                marks.push((add(pa, sub(pb, pa), w), add(na, sub(nb, na), w)));
                next.push([NONE; 2]);
                marks.len() - 1
            });
            if m < 2 {
                ends[m] = k;
            }
            m += 1;
        }
        if m == 2 {
            for (x, y) in [(ends[0], ends[1]), (ends[1], ends[0])] {
                if let Some(slot) = next[x].iter_mut().find(|s| **s == NONE) {
                    *slot = y;
                }
            }
        }
    }
    let mut used = vec![false; marks.len()];
    let mut out = Vec::new();
    // Сначала незамкнутые линии с их концов, затем кольца.
    for ring in [false, true] {
        for s in 0..marks.len() {
            if used[s] || (!ring && next[s][1] != NONE) {
                continue;
            }
            let mut line = vec![marks[s]];
            used[s] = true;
            let mut cur = s;
            while let Some(&to) = next[cur].iter().find(|&&x| x != NONE && !used[x]) {
                used[to] = true;
                line.push(marks[to]);
                cur = to;
            }
            if ring && line.len() > 2 {
                line.push(marks[s]);
            }
            if line.len() > 1 {
                out.push(line);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ball(c: Point, r: f64, k: f64) -> Tube {
        Tube::new(vec![Node { c, u: [1.0, 0.0, 0.0], ru: r, rv: r }], k, false).unwrap()
    }

    fn body(zones: Vec<Zone>) -> Flesh {
        Flesh { zones }
    }

    #[test]
    fn ball_mesh_lies_on_sphere() {
        let f = body(vec![Zone { tubes: vec![ball([1.0, 2.0, 3.0], 5.0, 0.0)], ..Zone::default() }]);
        let s = f.skin(0, 0.8, 0.5);
        assert!(s.v.len() > 300);
        for (p, n) in s.v.iter().zip(&s.n) {
            let d = sub(*p, [1.0, 2.0, 3.0]);
            assert!((len(d) - 5.0).abs() < 0.01, "{}", len(d));
            assert!(dot(d, *n) / 5.0 > 0.995, "{}", dot(d, *n) / 5.0);
        }
        // Замкнутая поверхность: каждое ребро — ровно у двух треугольников, обход наружу.
        let mut edges: HashMap<(u32, u32), i32> = HashMap::new();
        for t in &s.tri {
            let [a, b, c] = t.map(|i| s.v[i as usize]);
            let (x, y) = (sub(b, a), sub(c, a));
            let n = [x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]];
            assert!(dot(n, sub(a, [1.0, 2.0, 3.0])) > 0.0);
            for (i, j) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                *edges.entry((i.min(j), i.max(j))).or_default() += 1;
            }
        }
        assert!(edges.values().all(|&n| n == 2));
    }

    #[test]
    fn spindle_keeps_its_radii() {
        let node = |z: f64, ru: f64, rv: f64| Node { c: [0.0, 0.0, z], u: [1.0, 0.0, 0.0], ru, rv };
        let t = Tube::new(vec![node(0.0, 3.0, 2.0), node(20.0, 5.0, 2.0)], 0.0, false).unwrap();
        assert!(t.dist([3.0, 0.0, 0.0]).abs() < 1e-9);
        assert!(t.dist([0.0, 2.0, 10.0]).abs() < 1e-9);
        assert!(t.dist([4.0, 0.0, 10.0]).abs() < 1e-9);
        assert!(t.dist([0.0, 0.0, 10.0]) < -1.0);
    }

    #[test]
    fn linked_zones_share_the_seam_and_far_parts_stay_apart() {
        let node = |x: f64, z: f64| Node { c: [x, 0.0, z], u: [1.0, 0.0, 0.0], ru: 3.0, rv: 3.0 };
        let torso = Tube::new(vec![node(0.0, 0.0), node(0.0, 40.0)], 2.0, false).unwrap();
        let arm = Tube::new(vec![node(5.0, 40.0), node(6.2, 0.0)], 2.0, false).unwrap();
        let link = |zone| Link { zone, center: [3.0, 0.0, 40.0], r1: 6.0, r2: 12.0, k: 3.0 };
        let f = body(vec![
            Zone { tubes: vec![torso], links: vec![link(1)], cuts: vec![] },
            Zone { tubes: vec![arm], links: vec![link(0)], cuts: vec![] },
        ]);
        for y in [-3.0, 0.0, 2.0, 4.0] {
            let p = [2.5, y, 41.0]; // равное удаление от осей: поля стыка совпадают
            assert!((f.field(0, p) - f.field(1, p)).abs() < 0.35, "{y}");
        }
        // Внизу между торсом и рукой щель, зоны друг друга не видят.
        assert!((f.field(0, [6.2, 0.0, 2.0]) - f.alone(0, [6.2, 0.0, 2.0])).abs() < 1e-9);
        assert!(f.field(0, [3.1, 0.0, 2.0]) > 0.0);
    }

    #[test]
    fn carving_removes_volume() {
        let dent = Tube::new(vec![Node { c: [5.0, 0.0, 0.0], u: [1.0, 0.0, 0.0], ru: 1.5, rv: 1.5 }], 0.5, true).unwrap();
        let f = body(vec![Zone { tubes: vec![ball([0.0; 3], 5.0, 0.0), dent], ..Zone::default() }]);
        assert!(f.field(0, [4.6, 0.0, 0.0]) > 0.0);
        assert!(f.field(0, [-4.6, 0.0, 0.0]) < 0.0);
        let hit = f.exit(0, [0.0; 3], [1.0, 0.0, 0.0], 20.0, true).unwrap();
        assert!((hit - 3.5).abs() < 0.2, "{hit}");
    }

    #[test]
    fn ball_contour_is_one_closed_ring() {
        let f = body(vec![Zone { tubes: vec![ball([0.0; 3], 5.0, 0.0)], ..Zone::default() }]);
        let s = f.skin(0, 0.8, 0.5);
        let lines = contours(&s.v, &s.n, &s.tri, None, [0.0, 1.0, 0.0]);
        assert_eq!(lines.len(), 1);
        assert_eq!(lines[0].first(), lines[0].last());
        for (p, _) in &lines[0] {
            assert!(p[1].abs() < 0.3 && (len(*p) - 5.0).abs() < 0.08, "{p:?}");
        }
    }

    #[test]
    fn bad_tubes_are_rejected() {
        let n = Node { c: [0.0; 3], u: [1.0, 0.0, 0.0], ru: 1.0, rv: 0.0 };
        assert!(Tube::new(vec![n], 1.0, false).is_none());
        assert!(Tube::new(vec![], 1.0, false).is_none());
    }

    /// Много прядей в одном месте вспухают сильнее одной — решётка не должна срезать верх.
    #[test]
    fn a_bundle_is_not_clipped_by_the_grid() {
        let rod = || {
            let n = |x: f64| Node { c: [x, 0.0, 0.0], u: [0.0, 1.0, 0.0], ru: 2.0, rv: 2.0 };
            Tube::new(vec![n(-6.0), n(0.0), n(6.0)], 5.0, false).unwrap()
        };
        let zone = Zone { tubes: (0..40).map(|_| rod()).collect(), links: vec![], cuts: vec![] };
        let s = Flesh { zones: vec![zone] }.skin(0, 0.8, 0.0);
        let mut edges = std::collections::HashMap::new();
        for t in &s.tri {
            for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                *edges.entry((a.min(b), a.max(b))).or_insert(0) += 1;
            }
        }
        assert!(!edges.is_empty() && edges.values().all(|&n| n == 2), "сетка незамкнута");
    }
}
