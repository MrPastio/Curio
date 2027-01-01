//! Динамика тела: звенья с массами и моментами инерции, мышечный привод суставов, волокна через
//! несколько суставов, планировщик центра масс, пружины мягких тканей.
//!
//! Единицы — сантиметр, килограмм, секунда: сила 1 Н = 100 кг·см/с².
//!
//! Скорость сустава — угловая скорость звена относительно родителя, но в мировых осях: тогда
//! ускорения звеньев складываются вдоль цепочки без кориолисовых поправок, а матрица масс — сумма по
//! звеньям. Привод берётся неявно (stable PD), поэтому жёсткие мышцы не разгоняют счёт.

use crate::geometry::{Matrix, Point};
use std::array::from_fn;

const ID: Matrix = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
const G: f64 = 981.0;

fn dot(a: Point, b: Point) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn add(a: Point, b: Point) -> Point {
    from_fn(|i| a[i] + b[i])
}
fn sub(a: Point, b: Point) -> Point {
    from_fn(|i| a[i] - b[i])
}
fn mul(a: Point, s: f64) -> Point {
    a.map(|x| x * s)
}
fn cross(a: Point, b: Point) -> Point {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn len(a: Point) -> f64 {
    dot(a, a).sqrt()
}
fn mv(m: &Matrix, v: Point) -> Point {
    m.map(|r| dot(r, v))
}
fn tmv(m: &Matrix, v: Point) -> Point {
    from_fn(|j| m[0][j] * v[0] + m[1][j] * v[1] + m[2][j] * v[2])
}
fn mm(a: &Matrix, b: &Matrix) -> Matrix {
    from_fn(|i| from_fn(|j| a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j]))
}
fn tmm(a: &Matrix, b: &Matrix) -> Matrix {
    from_fn(|i| from_fn(|j| a[0][i] * b[0][j] + a[1][i] * b[1][j] + a[2][i] * b[2][j]))
}
fn lerp(a: Point, b: Point, w: f64) -> Point {
    from_fn(|i| a[i] + (b[i] - a[i]) * w)
}

/// Вектор поворота (ось × угол) → матрица.
pub fn exp(w: Point) -> Matrix {
    let a = len(w);
    if a < 1e-12 {
        return ID;
    }
    let u = mul(w, 1. / a);
    let (s, c) = a.sin_cos();
    let k = [[0., -u[2], u[1]], [u[2], 0., -u[0]], [-u[1], u[0], 0.]];
    from_fn(|i| from_fn(|j| f64::from(i == j) * c + s * k[i][j] + (1. - c) * u[i] * u[j]))
}

/// Матрица → вектор поворота, угол до π.
pub fn log(m: &Matrix) -> Point {
    let w = [m[2][1] - m[1][2], m[0][2] - m[2][0], m[1][0] - m[0][1]];
    let s = 0.5 * len(w);
    let c = 0.5 * (m[0][0] + m[1][1] + m[2][2] - 1.);
    if s < 1e-9 {
        if c > 0. {
            return mul(w, 0.5);
        }
        // Ровно пол-оборота: ось — из диагонали.
        let i = (0..3).max_by(|&a, &b| m[a][a].total_cmp(&m[b][b])).unwrap();
        let mut u = [0.; 3];
        u[i] = ((m[i][i] + 1.) * 0.5).max(0.).sqrt();
        for j in 0..3 {
            if j != i {
                u[j] = m[i][j] / (2. * u[i].max(1e-9));
            }
        }
        return mul(u, std::f64::consts::PI);
    }
    mul(w, s.atan2(c) / (2. * s))
}

fn renorm(m: Matrix) -> Matrix {
    // Столбцы: Грам — Шмидт, ошибка счёта за шаг ничтожна.
    let col = |j: usize| [m[0][j], m[1][j], m[2][j]];
    let x = col(0);
    let x = mul(x, 1. / len(x));
    let y = col(1);
    let y = sub(y, mul(x, dot(x, y)));
    let y = mul(y, 1. / len(y));
    let z = cross(x, y);
    from_fn(|i| [x[i], y[i], z[i]])
}

#[derive(Clone, Debug)]
pub struct Segment {
    pub mass: f64,
    /// Центр масс и тензор инерции относительно него — в осях сустава звена.
    pub com: Point,
    pub inertia: Matrix,
}

/// Привод сустава: частота (Гц) — жёсткость мышц против инерции цепочки, damp — доля критического
/// затухания, ahead — какую часть разгона мышцы дают заранее (1 — движение без запаздывания),
/// limit — наибольший момент, Н·м. Частота 0 — сустав ведёт исходная поза.
///
/// own — какую долю натяжения волокон сустав пересиливает сам: рука идёт туда, куда её послали.
/// give — насколько поза уступает натяжению, градусов на Н·м: рёбра и таз идут за рукой.
/// aim — доля направления, которую сустав держит в мире, а не относительно родителя: корпус качнулся,
/// а рука и взгляд остались там, куда их навели.
#[derive(Clone, Copy, Debug)]
pub struct Drive {
    pub freq: f64,
    pub damp: f64,
    pub ahead: f64,
    pub limit: f64,
    pub own: f64,
    pub give: f64,
    pub aim: f64,
}

/// За сколько секунд поза поддаётся натяжению и дальше какого угла не уступает.
const GIVE_TIME: f64 = 0.16;
const PLAN: f64 = 0.7; // какую долю силы сустава может занять движение, поданное заранее
const PASSIVE: f64 = 0.25; // доля затухания, которая не требует мышечной силы
const GIVE_MOST: f64 = 0.26;

/// Волокно: точки на звеньях, длина покоя, сила при растяжении на 10 % (Н), крутизна, вязкость (Н·с/см).
#[derive(Clone, Debug)]
pub struct Fiber {
    pub points: Vec<(usize, Point)>,
    pub rest: f64,
    pub force: f64,
    pub toe: f64,
    pub damp: f64,
}

/// Груз на звене: масса появляется и исчезает плавно за ramp секунд. aware — доля веса, которую
/// мышцы ждут и держат сразу; остальное тело находит само, просев.
#[derive(Clone, Debug)]
pub struct Load {
    pub joint: usize,
    pub at: Point,
    pub mass: f64,
    pub t0: f64,
    pub t1: f64,
    pub ramp: f64,
    pub aware: f64,
}

/// Толчок извне: сила (Н) в мировых осях, приложенная к точке звена.
#[derive(Clone, Debug)]
pub struct Push {
    pub joint: usize,
    pub at: Point,
    pub force: Point,
    pub t0: f64,
    pub t1: f64,
}

#[derive(Clone, Debug)]
pub struct Model {
    pub parents: Vec<Option<usize>>,
    pub offsets: Vec<Point>,
    pub segments: Vec<Segment>,
    pub drives: Vec<Drive>,
    pub fibers: Vec<Fiber>,
}

/// Исходное движение: положение корня и повороты всех суставов по кадрам.
pub struct Track {
    pub fps: f64,
    pub root: Vec<Point>,
    pub local: Vec<Vec<Matrix>>,
}

#[derive(Default)]
pub struct Sim {
    pub local: Vec<Vec<Matrix>>,
    /// Моменты мышц в суставах, Н·м, мировые оси.
    pub torque: Vec<Vec<Point>>,
    /// Натяжение волокон, Н.
    pub tension: Vec<Vec<f64>>,
}

fn smooth(x: f64) -> f64 {
    let x = x.clamp(0., 1.);
    x * x * (3. - 2. * x)
}

/// Разложение Холецкого на месте и решение A·x = b. A — нижний треугольник, n×n.
fn solve(a: &mut [f64], b: &mut [f64], n: usize) {
    for i in 0..n {
        for j in 0..=i {
            let mut s = a[i * n + j];
            for k in 0..j {
                s -= a[i * n + k] * a[j * n + k];
            }
            a[i * n + j] = if i == j { s.max(1e-9).sqrt() } else { s / a[j * n + j] };
        }
        let mut s = b[i];
        for k in 0..i {
            s -= a[i * n + k] * b[k];
        }
        b[i] = s / a[i * n + i];
    }
    for i in (0..n).rev() {
        let mut s = b[i];
        for k in i + 1..n {
            s -= a[k * n + i] * b[k];
        }
        b[i] = s / a[i * n + i];
    }
}

fn frames(track: &Track, parents: &[Option<usize>], offsets: &[Point], f: usize) -> (Vec<Point>, Vec<Matrix>) {
    chain(track.root[f], &track.local[f], parents, offsets)
}

fn chain(root: Point, local: &[Matrix], parents: &[Option<usize>], offsets: &[Point]) -> (Vec<Point>, Vec<Matrix>) {
    let n = parents.len();
    let (mut p, mut r): (Vec<Point>, Vec<Matrix>) = (Vec::with_capacity(n), Vec::with_capacity(n));
    for j in 0..n {
        match parents[j] {
            None => {
                p.push(root);
                r.push(local[j]);
            }
            Some(q) => {
                p.push(add(p[q], mv(&r[q], offsets[j])));
                r.push(mm(&r[q], &local[j]));
            }
        }
    }
    (p, r)
}

/// Прогнать движение через тело: мышцы ведут суставы к исходной позе, а массы, волокна, грузы и толчки
/// решают, что из этого выйдет. Суставы без привода (ноги) стоят в мире там же, где в исходной позе.
/// start — повороты, с которых тело начинает (иначе — исходная поза).
pub fn simulate(model: &Model, track: &Track, loads: &[Load], pushes: &[Push], substeps: usize, start: Option<&[Matrix]>) -> Option<Sim> {
    let (n, t_n) = (model.parents.len(), track.root.len());
    if t_n < 3 || n == 0 || model.offsets.len() != n || model.segments.len() != n || model.drives.len() != n {
        return None;
    }
    if track.local.len() != t_n || track.local.iter().any(|l| l.len() != n) || substeps == 0 {
        return None;
    }
    if model.parents.iter().enumerate().any(|(i, q)| q.is_some_and(|q| q >= i)) {
        return None;
    }
    let dynamic: Vec<usize> = (0..n).filter(|&j| model.drives[j].freq > 0.).collect();
    // Динамическое звено висит только на динамическом (или это корень).
    let mut slot = vec![usize::MAX; n];
    for (k, &j) in dynamic.iter().enumerate() {
        if model.parents[j].is_some_and(|q| slot[q] == usize::MAX) {
            return None;
        }
        slot[j] = k;
    }
    let d = dynamic.len();
    let path: Vec<Vec<usize>> = dynamic
        .iter()
        .map(|&j| {
            let (mut out, mut q) = (vec![], Some(j));
            while let Some(i) = q {
                out.push(slot[i]);
                q = model.parents[i];
            }
            out
        })
        .collect();
    let fps = track.fps;
    let dt = 1. / (fps * substeps as f64);

    // Скорости и ускорения исходного движения по кадрам: в осях родителя.
    let at = |f: isize| f.clamp(0, t_n as isize - 1) as usize;
    let vel: Vec<Vec<Point>> = (0..t_n as isize)
        .map(|f| {
            dynamic
                .iter()
                .map(|&j| {
                    let (a, b) = (at(f - 1), at(f + 1));
                    let step = mm(&track.local[b][j], &transpose(&track.local[a][j]));
                    mul(log(&step), fps / (b - a).max(1) as f64)
                })
                .collect()
        })
        .collect();
    let acc: Vec<Vec<Point>> = (0..t_n as isize)
        .map(|f| (0..d).map(|k| mul(sub(vel[at(f + 1)][k], vel[at(f - 1)][k]), 0.5 * fps)).collect())
        .collect();
    let lift: Vec<Point> = (0..t_n as isize)
        .map(|f| {
            let (a, b, c) = (track.root[at(f - 1)], track.root[at(f)], track.root[at(f + 1)]);
            from_fn(|i| (a[i] - 2. * b[i] + c[i]) * fps * fps)
        })
        .collect();

    // Жёсткость привода — от инерции цепочки за суставом в первой позе.
    let (p0, r0) = frames(track, &model.parents, &model.offsets, 0);
    let mut inertia = vec![0.; d];
    for (i, &b) in dynamic.iter().enumerate() {
        let s = &model.segments[b];
        let c = add(p0[b], mv(&r0[b], s.com));
        let own = (s.inertia[0][0] + s.inertia[1][1] + s.inertia[2][2]) / 3.;
        for &k in &path[i] {
            let r = sub(c, p0[dynamic[k]]);
            inertia[k] += s.mass * dot(r, r) * (2. / 3.) + own;
        }
    }
    let gain: Vec<(f64, f64)> = dynamic
        .iter()
        .zip(&inertia)
        .map(|(&j, &i)| {
            let w = std::f64::consts::TAU * model.drives[j].freq;
            (i * w * w, 2. * model.drives[j].damp * i * w)
        })
        .collect();

    let first = start.filter(|s| s.len() == n).unwrap_or(&track.local[0]);
    let mut local: Vec<Matrix> = dynamic.iter().map(|&j| first[j]).collect();
    let mut omega: Vec<Point> = (0..d)
        .map(|k| match model.parents[dynamic[k]] {
            Some(q) => mv(&r0[q], vel[0][k]),
            None => vel[0][k],
        })
        .collect();
    let mut stretch: Vec<f64> = vec![f64::NAN; model.fibers.len()];
    let mut give = vec![[0.; 3]; d]; // уступка волокнам, в осях родителя
    let mut out = Sim::default();
    let nd = 3 * d;
    let (mut a, mut b) = (vec![0.; nd * nd], vec![0.; nd]);
    let mut torque = vec![[0.; 3]; d];
    let mut tension = vec![0.; model.fibers.len()];

    for f in 0..t_n {
        // Кадр наружу: динамические суставы — из счёта, остальные — чтобы ноги не сдвинулись в мире.
        let (_, tw) = frames(track, &model.parents, &model.offsets, f);
        let mut l = track.local[f].clone();
        for (k, &j) in dynamic.iter().enumerate() {
            l[j] = local[k];
        }
        let (_, w) = chain(track.root[f], &l, &model.parents, &model.offsets);
        for j in 0..n {
            if slot[j] == usize::MAX
                && let Some(q) = model.parents[j]
                && slot[q] != usize::MAX
            {
                l[j] = tmm(&w[q], &tw[j]);
            }
        }
        out.local.push(l);
        let mut tq = vec![[0.; 3]; n];
        for (k, &j) in dynamic.iter().enumerate() {
            tq[j] = mul(torque[k], 1e-4);
        }
        out.torque.push(tq);
        out.tension.push(tension.iter().map(|x| x * 0.01).collect());
        if f + 1 == t_n {
            break;
        }
        torque.iter_mut().for_each(|x| *x = [0.; 3]);
        tension.iter_mut().for_each(|x| *x = 0.);

        let step: Vec<Point> = dynamic
            .iter()
            .map(|&j| log(&mm(&track.local[f + 1][j], &transpose(&track.local[f][j]))))
            .collect();
        let whole = !model.fibers.is_empty() || model.drives.iter().any(|x| x.aim > 0.);
        let turn: Vec<Point> = if whole { (0..n).map(|j| log(&tmm(&track.local[f][j], &track.local[f + 1][j]))).collect() } else { vec![] };
        for s in 0..substeps {
            let u = s as f64 / substeps as f64;
            let t = (f as f64 + u) / fps;
            let root = lerp(track.root[f], track.root[f + 1], u);
            let root_acc = lerp(lift[f], lift[f + 1], u);
            // Кинематика текущей позы.
            let mut p = vec![[0.; 3]; d];
            let mut r = vec![ID; d];
            let (mut big, mut pa) = (vec![[0.; 3]; d], vec![[0.; 3]; d]);
            for (k, &j) in dynamic.iter().enumerate() {
                match model.parents[j] {
                    None => {
                        p[k] = root;
                        r[k] = local[k];
                        big[k] = omega[k];
                        pa[k] = root_acc;
                    }
                    Some(q) => {
                        let q = slot[q];
                        let o = mv(&r[q], model.offsets[j]);
                        p[k] = add(p[q], o);
                        r[k] = mm(&r[q], &local[k]);
                        big[k] = add(big[q], omega[k]);
                        pa[k] = add(pa[q], cross(big[q], cross(big[q], o)));
                    }
                }
            }
            a.iter_mut().for_each(|x| *x = 0.);
            b.iter_mut().for_each(|x| *x = 0.);
            let mut hold = vec![[0.; 3]; d]; // вес, который мышцы держат заранее
            let mut bias = vec![[0.; 3]; d];
            let mut body = |i: usize, mass: f64, c: Point, own: Option<&Matrix>, aware: f64, a: &mut [f64], bias: &mut [Point]| {
                let rc = sub(c, p[i]);
                let ac = add(pa[i], cross(big[i], cross(big[i], rc)));
                let (weight, push) = ([0., 0., -G * mass], mul(ac, -mass));
                let spin = own.map(|m| (m, mul(cross(big[i], mv(m, big[i])), -1.)));
                for &j in &path[i] {
                    let rj = sub(c, p[j]);
                    let w = cross(rj, weight);
                    hold[j] = add(hold[j], mul(w, aware));
                    bias[j] = add(bias[j], cross(rj, push));
                    if let Some((_, g)) = spin {
                        bias[j] = add(bias[j], g);
                    }
                    for q in 0..3 {
                        b[3 * j + q] += w[q];
                    }
                    for &k in &path[i] {
                        if k > j {
                            continue;
                        }
                        let rk = sub(c, p[k]);
                        let dd = dot(rj, rk) * mass;
                        for x in 0..3 {
                            for y in 0..3 {
                                let mut v = f64::from(x == y) * dd - mass * rk[x] * rj[y];
                                if let Some((m, _)) = spin {
                                    v += m[x][y];
                                }
                                a[(3 * j + x) * nd + 3 * k + y] += v;
                            }
                        }
                    }
                }
            };
            for (i, &j) in dynamic.iter().enumerate() {
                let sg = &model.segments[j];
                if sg.mass > 0. {
                    let m = mm(&mm(&r[i], &sg.inertia), &transpose(&r[i]));
                    body(i, sg.mass, add(p[i], mv(&r[i], sg.com)), Some(&m), 1., &mut a, &mut bias);
                }
            }
            // Усилие на разгон самого тела мышцы подают заранее. Груза в этом расчёте нет: тяжёлое тянут
            // ощупью, и если рука с ним отстала, корпус не должен дёргаться за тем, чего не случилось.
            let mut want = vec![0.; nd];
            for (k, &j) in dynamic.iter().enumerate() {
                let rp = model.parents[j].map_or(ID, |q| r[slot[q]]);
                let v = mv(&rp, lerp(acc[f][k], acc[f + 1][k], u));
                want[3 * k..3 * k + 3].copy_from_slice(&v);
            }
            let ahead: Vec<Point> = (0..d)
                .map(|j| {
                    from_fn(|x| {
                        (0..nd)
                            .map(|c| {
                                let i = 3 * j + x;
                                let m = if c / 3 <= j { a[i * nd + c] } else { a[c * nd + i] };
                                m * want[c]
                            })
                            .sum()
                    })
                })
                .collect();
            let own_bias = bias.clone();
            for q in loads {
                let i = slot[q.joint];
                if i != usize::MAX {
                    let w = smooth((t - q.t0) / q.ramp.max(1e-3)) * smooth((q.t1 - t) / q.ramp.max(1e-3));
                    if w > 0. {
                        body(i, q.mass * w, add(p[i], mv(&r[i], q.at)), None, q.aware, &mut a, &mut bias);
                    }
                }
            }
            for q in pushes {
                let i = slot[q.joint];
                if i != usize::MAX && t >= q.t0 && t < q.t1 {
                    let w = (std::f64::consts::PI * (t - q.t0) / (q.t1 - q.t0)).sin();
                    let c = add(p[i], mv(&r[i], q.at));
                    for &j in &path[i] {
                        let m = cross(sub(c, p[j]), mul(q.force, 100. * w));
                        for x in 0..3 {
                            b[3 * j + x] += m[x];
                        }
                    }
                }
            }
            // Волокна: натяжение вдоль пути, у каждой точки — сила, у каждого сустава на пути — момент.
            let mut drawn = vec![[0.; 3]; d];
            let mut meant: Vec<Matrix> = vec![];
            if whole {
                let (fp, fr) = {
                    let l: Vec<Matrix> = (0..n).map(|j| mm(&track.local[f][j], &exp(mul(turn[j], u)))).collect();
                    chain(root, &l, &model.parents, &model.offsets)
                };
                meant.clone_from(&fr);
                for (q, fb) in model.fibers.iter().enumerate() {
                    let pts: Vec<Point> = fb
                        .points
                        .iter()
                        .map(|&(j, o)| match slot[j] {
                            usize::MAX => add(fp[j], mv(&fr[j], o)),
                            k => add(p[k], mv(&r[k], o)),
                        })
                        .collect();
                    let l: f64 = pts.windows(2).map(|w| len(sub(w[1], w[0]))).sum();
                    let rate = if stretch[q].is_nan() { 0. } else { (l - stretch[q]) / dt };
                    stretch[q] = l;
                    let e = (l / fb.rest - 1.).clamp(0., 0.45);
                    let pull = 100. * fb.force * ((fb.toe * e).exp() - 1.) / ((fb.toe * 0.1).exp() - 1.);
                    let pull = if e > 0. { (pull + 100. * fb.damp * rate).max(0.) } else { 0. };
                    tension[q] += pull / substeps as f64;
                    if pull <= 0. {
                        continue;
                    }
                    for i in 0..pts.len() {
                        let k = slot[fb.points[i].0];
                        if k == usize::MAX {
                            continue;
                        }
                        let mut force = [0.; 3];
                        for w in [i.checked_sub(1), Some(i + 1).filter(|&x| x < pts.len())].into_iter().flatten() {
                            let v = sub(pts[w], pts[i]);
                            force = add(force, mul(v, pull / len(v).max(1e-6)));
                        }
                        for &j in &path[k] {
                            drawn[j] = add(drawn[j], cross(sub(pts[i], p[j]), force));
                        }
                    }
                }
            }
            for (k, &j) in dynamic.iter().enumerate() {
                let dr = model.drives[j];
                let rp = model.parents[j].map_or(ID, |q| r[slot[q]]);
                let aim = mul(tmv(&rp, drawn[k]), dr.give.to_radians() * 1e-4);
                let size = len(aim);
                let aim = if size > 1e-9 { mul(aim, GIVE_MOST * (size / GIVE_MOST).tanh() / size) } else { aim };
                give[k] = lerp(give[k], aim, dt / GIVE_TIME);
                for x in 0..3 {
                    b[3 * k + x] += drawn[k][x] * (1. - dr.own);
                }
            }
            // Привод: пружина к исходной позе и заранее поданное усилие.
            for (k, &j) in dynamic.iter().enumerate() {
                let dr = model.drives[j];
                let (kp, kd) = gain[k];
                let rp = model.parents[j].map_or(ID, |q| r[slot[q]]);
                let mut goal = mm(&exp(give[k]), &mm(&exp(mul(step[k], u)), &track.local[f][j]));
                if dr.aim > 0.
                    && let Some(q) = model.parents[j]
                {
                    // Насколько родитель повёрнут не так, как задумано, настолько сустав и доворачивает обратно.
                    let off = log(&tmm(&rp, &meant[q]));
                    goal = mm(&exp(mul(off, dr.aim)), &goal);
                }
                let e = mv(&rp, log(&mm(&goal, &transpose(&local[k]))));
                let dv = sub(mv(&rp, lerp(vel[f][k], vel[f + 1][k], u)), omega[k]);
                let top = dr.limit * 1e4;
                // Заранее поданное усилие верно, только пока движение идёт по плану: сбился — ведёт
                // обратная связь. Иначе план съедает весь запас силы, и гасить ошибку уже нечем.
                let plan: Point = from_fn(|x| dr.ahead * (ahead[k][x] - own_bias[k][x]));
                let plan = mul(plan, (-len(dv).powi(2) / 64.).exp());
                let size = len(plan);
                let plan = if size > PLAN * top { mul(plan, PLAN * top / size) } else { plan };
                let mut tau: Point = from_fn(|x| kp * (e[x] + dt * dv[x]) + (1. - PASSIVE) * kd * dv[x] + plan[x] - hold[k][x]);
                let size = len(tau);
                if size > top {
                    tau = mul(tau, top / size);
                }
                // Сухожилия и ткани вокруг сустава гасят движение сами, без мышечной силы.
                let tau: Point = from_fn(|x| tau[x] + PASSIVE * kd * dv[x]);
                torque[k] = add(torque[k], mul(tau, 1. / substeps as f64));
                for x in 0..3 {
                    b[3 * k + x] += tau[x] + bias[k][x];
                    a[(3 * k + x) * nd + 3 * k + x] += dt * kd + dt * dt * kp;
                }
            }
            solve(&mut a, &mut b, nd);
            for (k, &j) in dynamic.iter().enumerate() {
                let rp = model.parents[j].map_or(ID, |q| r[slot[q]]);
                omega[k] = from_fn(|x| omega[k][x] + dt * b[3 * k + x]);
                let s = len(omega[k]);
                if !s.is_finite() {
                    return None;
                }
                if s > 60. {
                    omega[k] = mul(omega[k], 60. / s);
                }
                local[k] = renorm(mm(&exp(mul(tmv(&rp, omega[k]), dt)), &local[k]));
            }
        }
    }
    Some(out)
}

fn transpose(m: &Matrix) -> Matrix {
    from_fn(|i| from_fn(|j| m[j][i]))
}

// ------------------------------------------------------------------ центр масс

/// Ближайшая к q точка выпуклого контура (обход против часовой) или сама q, если она внутри.
fn nearest(q: [f64; 2], poly: &[[f64; 2]]) -> [f64; 2] {
    let n = poly.len();
    let (mut best, mut at, mut inside) = (f64::INFINITY, q, n > 2);
    for i in 0..n {
        let (a, b) = (poly[i], poly[(i + 1) % n]);
        let e = [b[0] - a[0], b[1] - a[1]];
        let w = [q[0] - a[0], q[1] - a[1]];
        if e[0] * w[1] - e[1] * w[0] < 0. {
            inside = false;
        }
        let k = ((e[0] * w[0] + e[1] * w[1]) / (e[0] * e[0] + e[1] * e[1]).max(1e-12)).clamp(0., 1.);
        let c = [a[0] + e[0] * k, a[1] + e[1] * k];
        let r = (c[0] - q[0]).powi(2) + (c[1] - q[1]).powi(2);
        if r < best {
            (best, at) = (r, c);
        }
    }
    if inside { q } else { at }
}

/// Пятидиагональная симметричная система: LDLᵀ один раз, решений сколько угодно.
struct Band {
    d: Vec<f64>,
    l1: Vec<f64>,
    l2: Vec<f64>,
}

impl Band {
    fn new(a0: &[f64], a1: &[f64], a2: &[f64]) -> Self {
        let n = a0.len();
        let (mut d, mut l1, mut l2) = (vec![0.; n], vec![0.; n], vec![0.; n]);
        for i in 0..n {
            if i > 1 {
                l2[i] = a2[i - 2] / d[i - 2];
            }
            if i > 0 {
                l1[i] = (a1[i - 1] - if i > 1 { l2[i] * d[i - 2] * l1[i - 1] } else { 0. }) / d[i - 1];
            }
            d[i] = a0[i]
                - if i > 0 { l1[i] * l1[i] * d[i - 1] } else { 0. }
                - if i > 1 { l2[i] * l2[i] * d[i - 2] } else { 0. };
        }
        Band { d, l1, l2 }
    }
    fn solve(&self, b: &mut [f64]) {
        let n = b.len();
        for i in 0..n {
            if i > 0 {
                b[i] -= self.l1[i] * b[i - 1];
            }
            if i > 1 {
                b[i] -= self.l2[i] * b[i - 2];
            }
        }
        for i in 0..n {
            b[i] /= self.d[i];
        }
        for i in (0..n).rev() {
            if i + 1 < n {
                b[i] -= self.l1[i + 1] * b[i + 1];
            }
            if i + 2 < n {
                b[i] -= self.l2[i + 2] * b[i + 2];
            }
        }
    }
}

/// Поправка пути центра масс (на полу), при которой точка давления не выходит из-под стоп, а в полёте
/// тело никто не толкает. press — точка давления исходного движения, arm — высота центра масс / g
/// (с²; для полёта не важна), support — контур опоры по кадрам (пустой — полёт).
///
/// stay — цена сдвига, ease — цена ускорения поправки (секунды в четвёртой степени): чем больше, тем
/// раньше тело начинает переносить вес.
pub fn plan(fps: f64, press: &[[f64; 2]], acc: &[[f64; 2]], arm: &[f64], support: &[Vec<[f64; 2]>], stay: f64, ease: f64, rounds: usize) -> Option<Vec<[f64; 2]>> {
    let n = press.len();
    if n < 4 || acc.len() != n || arm.len() != n || support.len() != n {
        return None;
    }
    let ff = fps * fps;
    // Строка: r_t·x = b_t·x_t − h_t·fps²·(x_{t−1} − 2x_t + x_{t+1}); в полёте b = 0, h — вес ускорения.
    let (mut own, mut h) = (vec![1.; n], vec![0.; n]);
    for t in 0..n {
        if support[t].is_empty() {
            (own[t], h[t]) = (0., 0.1);
        } else {
            h[t] = arm[t];
        }
    }
    let rho = 1.0;
    let (mut a0, mut a1, mut a2) = (vec![stay; n], vec![0.; n], vec![0.; n]);
    let mut stamp = |t: usize, c: [f64; 3], w: f64| {
        let i = t - 1;
        a0[i] += w * c[0] * c[0];
        a0[t] += w * c[1] * c[1];
        a0[t + 1] += w * c[2] * c[2];
        a1[i] += w * c[0] * c[1];
        a1[t] += w * c[1] * c[2];
        a2[i] += w * c[0] * c[2];
    };
    let row = |t: usize| -> [f64; 3] { [-h[t] * ff, own[t] + 2. * h[t] * ff, -h[t] * ff] };
    for t in 1..n - 1 {
        stamp(t, [ff, -2. * ff, ff], ease);
        stamp(t, row(t), rho);
    }
    let band = Band::new(&a0, &a1, &a2);
    let base = |t: usize| -> [f64; 2] { if own[t] == 0. { [-0.1 * acc[t][0], -0.1 * acc[t][1]] } else { press[t] } };
    let mut x = vec![[0.; 2]; n];
    let mut dual = vec![[0.; 2]; n];
    let mut goal: Vec<[f64; 2]> = (0..n)
        .map(|t| if own[t] == 0. { [0.; 2] } else { nearest(press[t], &support[t]) })
        .collect();
    for _ in 0..rounds {
        let mut rhs = [vec![0.; n], vec![0.; n]];
        for t in 1..n - 1 {
            let (c, z) = (row(t), base(t));
            for q in 0..2 {
                let v = rho * (goal[t][q] - dual[t][q] - z[q]);
                rhs[q][t - 1] += c[0] * v;
                rhs[q][t] += c[1] * v;
                rhs[q][t + 1] += c[2] * v;
            }
        }
        for q in 0..2 {
            band.solve(&mut rhs[q]);
            for t in 0..n {
                x[t][q] = rhs[q][t];
            }
        }
        for t in 1..n - 1 {
            let (c, z) = (row(t), base(t));
            let y: [f64; 2] = from_fn(|q| z[q] + c[0] * x[t - 1][q] + c[1] * x[t][q] + c[2] * x[t + 1][q]);
            let v: [f64; 2] = from_fn(|q| y[q] + dual[t][q]);
            goal[t] = if own[t] == 0. { [0.; 2] } else { nearest(v, &support[t]) };
            dual[t] = from_fn(|q| dual[t][q] + y[q] - goal[t][q]);
        }
    }
    x.iter().all(|v| v[0].is_finite() && v[1].is_finite()).then_some(x)
}

// ------------------------------------------------------------------ мягкие ткани

/// Отклонение грузиков на пружинах от точек, на которых они сидят: at[t][i] — путь точки в мире,
/// freq — частота (Гц), damp — затухание, limit — дальше ткань не пускает (см). Точное решение
/// линейного осциллятора на шаге, поэтому устойчиво при любой частоте кадров.
pub fn wobble(fps: f64, at: &[Vec<Point>], freq: &[f64], damp: &[f64], limit: &[f64]) -> Option<Vec<Vec<Point>>> {
    let m = freq.len();
    if damp.len() != m || limit.len() != m || at.iter().any(|r| r.len() != m) {
        return None;
    }
    let n = at.len();
    let sub_n = 8;
    let dt = 1. / (fps * sub_n as f64);
    let mut out = vec![vec![[0.; 3]; m]; n];
    for i in 0..m {
        let w = std::f64::consts::TAU * freq[i];
        let (mut x, mut v) = ([0.; 3], [0.; 3]);
        let acc = |t: usize| -> Point {
            if t == 0 || t + 1 >= n {
                return [0.; 3];
            }
            from_fn(|q| (at[t - 1][i][q] - 2. * at[t][i][q] + at[t + 1][i][q]) * fps * fps)
        };
        for t in 0..n {
            out[t][i] = x;
            if t + 1 == n {
                break;
            }
            let (a, b) = (acc(t), acc(t + 1));
            for s in 0..sub_n {
                let e = lerp(a, b, (s as f64 + 0.5) / sub_n as f64);
                // Полунеявно: скорость по новой силе, затухание неявное.
                let k = 1. / (1. + 2. * damp[i] * w * dt + w * w * dt * dt);
                v = from_fn(|q| (v[q] - dt * (e[q] + w * w * x[q])) * k);
                x = from_fn(|q| x[q] + dt * v[q]);
            }
            let r = len(x);
            if r > limit[i] {
                // Кожа натянулась: дальше ткань идёт вместе с телом.
                let u = mul(x, 1. / r);
                x = mul(u, limit[i]);
                let away = dot(v, u).max(0.);
                v = sub(v, mul(u, away));
            }
        }
    }
    Some(out)
}

/// Мягкое, которое висит: масса на податливой ткани под своим весом (грудь). Пока ткань не натянута,
/// она почти не держит; натянулась — держит крепко, поэтому вверх тело всплывает легко, а вниз
/// останавливается коротко и тяжело. Одежда — вторая опора: подпирает, прижимает и гасит.
#[derive(Clone, Copy, Debug)]
pub struct Hang {
    /// кг
    pub mass: f64,
    /// Жёсткость ткани до натяжения и после, кг/с² (то же, что Н/м).
    pub loose: f64,
    pub tight: f64,
    /// На сколько ткань тянется до натяжения, см.
    pub slack: f64,
    /// Вязкость ткани, кг/с.
    pub drag: f64,
    /// Во сколько раз жёстче к рёбрам, чем от них.
    pub wall: f64,
    /// Одежда: жёсткость, вязкость и место, куда она укладывает (оси грудной клетки, см).
    pub hold: f64,
    pub rub: f64,
    pub seat: Point,
}

/// Во сколько раз туже ткань отходит от рёбер вперёд, чем тянется вниз. Замера по этой оси нет: взято так,
/// чтобы доли хода вперёд, вбок и вверх на ходу сошлись с измеренными у людей.
const FORWARD: f64 = 1.8;

/// Путь висящего мягкого в осях кости, от места без веса: at — точка на кости (мир), turn — поворот
/// кости по кадрам. Первые секунды до начала тело уже стоит, поэтому в нулевом кадре всё спокойно.
pub fn hang(fps: f64, at: &[Point], turn: &[Matrix], h: &Hang, gravity: f64) -> Option<Vec<Point>> {
    let n = at.len();
    if n == 0 || turn.len() != n || !(h.mass > 0. && h.slack > 0. && fps > 0.) {
        return None;
    }
    let sub_n = (fps.recip() / 0.0005).ceil() as usize;
    let dt = 1. / (fps * sub_n as f64);
    // Сила ткани и одежды в осях кости при отклонении x.
    let pull = |x: Point| -> Point {
        let r = len(x).max(1e-9);
        let bend = 0.12 * h.slack; // ткань натягивается не щелчком
        let over = bend * (1. + ((r - h.slack) / bend).min(60.).exp()).ln();
        let k = (h.loose * r + (h.tight - h.loose) * over) / r;
        let mut f = mul(x, -k);
        // Основание широкое и приросло: вперёд отходит туже, чем свисает, к рёбрам — почти некуда.
        f[1] *= if x[1] < 0. { h.wall } else { FORWARD };
        from_fn(|q| f[q] - h.hold * (x[q] - h.seat[q]))
    };
    let local = |r: &Matrix, v: Point| -> Point { from_fn(|q| r[0][q] * v[0] + r[1][q] * v[1] + r[2][q] * v[2]) };
    let world = |r: &Matrix, v: Point| -> Point { from_fn(|q| r[q][0] * v[0] + r[q][1] * v[1] + r[q][2] * v[2]) };
    let c = h.drag + h.rub;
    // Начало: устойчивое место под весом (спуск с сильным затуханием).
    let down = local(&turn[0], [0., 0., -gravity * h.mass]);
    let mut x = mul(down, h.slack / len(down).max(1e-9));
    let stiff = (h.tight * h.wall.max(1.) + h.hold) * 1.05;
    for _ in 0..4000 {
        let f = pull(x);
        x = from_fn(|q| x[q] + (f[q] + down[q]) / stiff);
    }
    let mut p: Point = add(at[0], world(&turn[0], x));
    let mut v: Point = [0.; 3];
    let mut out = Vec::with_capacity(n);
    for t in 0..n {
        out.push(x);
        if t + 1 == n {
            break;
        }
        for s in 0..sub_n {
            let (w0, w1) = (s as f64 / sub_n as f64, (s + 1) as f64 / sub_n as f64);
            let (a0, a1) = (lerp(at[t], at[t + 1], w0), lerp(at[t], at[t + 1], w1));
            let mix = |w: f64| -> Matrix { from_fn(|i| from_fn(|j| turn[t][i][j] * (1. - w) + turn[t + 1][i][j] * w)) };
            let (r0, r1) = (mix(w0), mix(w1));
            // Скорость той точки кости, где сейчас ткань: трение — только об относительное движение.
            let rides = mul(sub(add(a1, world(&r1, x)), add(a0, world(&r0, x))), 1. / dt);
            let f = world(&r0, pull(x));
            let k = 1. / (1. + c * dt / h.mass);
            v = from_fn(|q| (v[q] + dt * (f[q] / h.mass + c / h.mass * rides[q] - if q == 2 { gravity } else { 0. })) * k);
            p = from_fn(|q| p[q] + dt * v[q]);
            x = local(&r1, sub(p, a1));
        }
    }
    out.iter().all(|v| v.iter().all(|q| q.is_finite())).then_some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn breast(hold: f64) -> Hang {
        Hang { mass: 0.35, loose: 73.5, tight: 658., slack: 4.67, drag: 1.9, wall: 3., hold, rub: 0.02 * hold, seat: [0., 0., -4.] }
    }

    #[test]
    fn weight_floats_up_and_stops_hard() {
        // Толчок вверх и такой же вниз: вверх уходит далеко, вниз — почти нет.
        let turn = vec![[[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]; 240];
        let path = |sign: f64| -> Vec<Point> {
            (0..240)
                .map(|t| {
                    let s = ((t as f64 / 60. - 1.) / 0.15).clamp(0., 1.);
                    [0., 0., sign * 6. * s * s * (3. - 2. * s)]
                })
                .collect()
        };
        let run = |h: &Hang, sign: f64| hang(60., &path(sign), &turn, h, 981.).unwrap();
        let h = breast(0.);
        let (up, down) = (run(&h, -1.), run(&h, 1.));
        let rest = up[30][2];
        let top = up.iter().map(|v| v[2] - rest).fold(0., f64::max);
        let low = down.iter().map(|v| rest - v[2]).fold(0., f64::max);
        assert!((up[0][2] - rest).abs() < 0.02, "в покое не движется");
        assert!(top > 1.35 * low && low > 0.1, "вверх {top:.2}, вниз {low:.2}");
        assert!((up[239][2] - rest).abs() < 0.4, "успокаивается");
        // Одежда держит: размах меньше.
        let worn = run(&breast(200.), -1.);
        let swing = |x: &[Point]| x.iter().map(|v| v[2]).fold(f64::MIN, f64::max) - x.iter().map(|v| v[2]).fold(f64::MAX, f64::min);
        assert!(swing(&worn) < 0.65 * swing(&up), "{:.2} против {:.2}", swing(&worn), swing(&up));
    }

    fn rod(mass: f64, l: f64) -> Segment {
        let i = mass * l * l / 12.;
        Segment { mass, com: [0., 0., -l / 2.], inertia: [[i, 0., 0.], [0., i, 0.], [0., 0., 1e-3]] }
    }

    fn arm(freq: f64, ahead: f64) -> Model {
        Model {
            parents: vec![None, Some(0)],
            offsets: vec![[0.; 3], [0., 0., -30.]],
            segments: vec![rod(2., 30.), rod(1.4, 26.)],
            drives: vec![Drive { freq, damp: 0.6, ahead, limit: 300., own: 0., give: 0., aim: 0. }; 2],
            fibers: vec![],
        }
    }

    fn turn_x(a: f64) -> Matrix {
        exp([a, 0., 0.])
    }

    fn track(t: usize, f: impl Fn(f64) -> (f64, f64)) -> Track {
        Track {
            fps: 60.,
            root: vec![[0.; 3]; t],
            local: (0..t).map(|i| { let (a, b) = f(i as f64 / 60.); vec![turn_x(a), turn_x(b)] }).collect(),
        }
    }

    #[test]
    fn log_inverts_exp() {
        for w in [[0.3, -0.2, 0.9], [1e-7, 0., 0.], [0., 3.0, 0.4]] {
            let back = log(&exp(w));
            assert!(len(sub(back, w)) < 1e-6, "{back:?}");
        }
    }

    /// Без привода рука — физический двойной маятник: энергия не растёт и почти не теряется.
    #[test]
    fn a_free_arm_keeps_its_energy() {
        let mut m = arm(1e-4, 0.);
        m.drives.iter_mut().for_each(|d| d.damp = 0.);
        // Мышцы держат вес заранее, поэтому «свободу» даёт нулевой предел момента.
        m.drives.iter_mut().for_each(|d| d.limit = 0.);
        let sim = simulate(&m, &track(180, |_| (0.9, 0.3)), &[], &[], 64, None).unwrap();
        let energy = |f: usize| {
            let v = |j: usize, o: Point| {
                let at = |g: usize| { let (p, r) = chain([0.; 3], &sim.local[g], &m.parents, &m.offsets); add(p[j], mv(&r[j], o)) };
                (mul(sub(at(f + 1), at(f - 1)), 30.), at(f)[2])
            };
            let mut e = 0.;
            for (j, s) in m.segments.iter().enumerate() {
                // Стержень — две точки по трети массы и одна в середине: момент инерции тот же.
                let l = -2. * s.com[2];
                for (k, z) in [(1. / 6., 0.), (2. / 3., 0.5), (1. / 6., 1.)] {
                    let (u, h) = v(j, [0., 0., -l * z]);
                    e += s.mass * k * (0.5 * dot(u, u) + G * h);
                }
            }
            e
        };
        let (a, b) = (energy(3), energy(170));
        let scale = 3.4 * G * 30.;
        assert!((a - b).abs() < 0.05 * scale, "{a} {b}");
    }

    /// Мышцы, которые знают движение заранее, повторяют его; ленивые — отстают и докачиваются.
    #[test]
    fn effort_ahead_means_no_lag() {
        let go = |t: f64| (1.2 * smooth((t - 0.5) / 0.35), 0.1);
        let err = |ahead: f64| {
            let tr = track(120, go);
            let s = simulate(&arm(3., ahead), &tr, &[], &[], 8, None).unwrap();
            (0..120).map(|f| len(log(&mm(&s.local[f][0], &transpose(&tr.local[f][0]))))).fold(0., f64::max)
        };
        assert!(err(1.) < 0.04, "{}", err(1.));
        assert!(err(0.) > 0.12, "{}", err(0.));
    }

    /// Груз в руке, которого не ждали, просаживает её, и тем сильнее, чем он тяжелее.
    #[test]
    fn a_load_sags_the_arm() {
        let drop = |mass: f64| {
            let tr = track(150, |_| (1.5, 0.0));
            let l = Load { joint: 1, at: [0., 0., -26.], mass, t0: 0.2, t1: 9., ramp: 0.2, aware: 0. };
            let s = simulate(&arm(4., 1.), &tr, &[l], &[], 8, None).unwrap();
            1.5 - log(&s.local[149][0])[0]
        };
        assert!(drop(0.).abs() < 1e-3);
        assert!(drop(1.) > 0.02 && drop(3.) > 2. * drop(1.), "{} {}", drop(1.), drop(3.));
    }

    /// Волокно от корпуса через плечо и локоть: согнули локоть — натянулось и потащило плечо.
    #[test]
    fn a_fiber_pulls_the_next_joint() {
        let mut m = arm(2., 1.);
        m.parents = vec![None, Some(0), Some(1)];
        m.offsets.insert(1, [0.; 3]);
        m.segments.insert(0, rod(30., 50.));
        m.drives.insert(0, Drive { freq: 8., damp: 1., ahead: 1., limit: 900., own: 0., give: 0., aim: 0. });
        let points = vec![(0, [0., -5., 6.]), (1, [0., -4., -28.]), (2, [0., -4., -4.]), (2, [0., -3., -20.])];
        let tr = track(120, |_| (0., 0.));
        let tr = Track { local: (0..120).map(|f| vec![ID, turn_x(0.4), turn_x(1.4 * smooth(f as f64 / 36.))]).collect(), ..tr };
        let run = |m: &Model| simulate(m, &tr, &[], &[], 8, None).unwrap();
        let free = run(&m);
        m.fibers.push(Fiber { points, rest: 56., force: 60., toe: 8., damp: 0.05 });
        let tied = run(&m);
        assert!(tied.tension[119][0] > 2. * tied.tension[1][0].max(5.));
        // Плечо пошло назад — туда, куда тянет трицепсовая сторона.
        let d = log(&mm(&tied.local[119][1], &transpose(&free.local[119][1])));
        assert!(d[0] < -0.03, "{d:?}");
        // Сустав, который держит своё, остаётся на месте, а уступчивый — идёт за волокном.
        m.drives[1] = Drive { own: 1., ..m.drives[1] };
        m.drives[2] = Drive { own: 1., ..m.drives[2] };
        let shift = |s: &Sim| len(log(&mm(&s.local[119][1], &transpose(&free.local[119][1]))));
        let firm = shift(&run(&m));
        m.drives[1].give = 4.0;
        let soft = shift(&run(&m));
        assert!(firm < 0.02 && soft > 2. * firm && soft > 0.02, "{firm} {soft}");
    }

    /// Человек переносит вес до того, как поднимет ногу.
    #[test]
    fn the_weight_moves_before_the_foot_lifts() {
        let n = 240;
        let foot = |x: f64| vec![[x - 4., -8.], [x + 4., -8.], [x + 4., 14.], [x - 4., 14.]];
        let both = vec![[-14., -8.], [14., -8.], [14., 14.], [-14., 14.]];
        let support: Vec<_> = (0..n).map(|t| if (120..180).contains(&t) { foot(10.) } else { both.clone() }).collect();
        let x = plan(60., &vec![[0.; 2]; n], &vec![[0.; 2]; n], &vec![95. / G; n], &support, 0.002, 1e-4, 200).unwrap();
        assert!(x[20][0].abs() < 1.5, "{:?}", x[20]);
        assert!(x[118][0] > 3.0, "{:?}", x[118]);
        assert!(x[150][0] > 5.0 && x[150][0] < 14.);
        // Точка давления: x − h·x''.
        for t in 121..179 {
            let a = (x[t - 1][0] - 2. * x[t][0] + x[t + 1][0]) * 3600.;
            let p = x[t][0] - 95. / G * a;
            assert!(p > 5.0, "{t}: {p}");
        }
    }

    #[test]
    fn flesh_wobbles_and_settles() {
        let n = 90;
        let at: Vec<Vec<Point>> = (0..n).map(|t| vec![[0., 0., -30. * smooth(t as f64 / 6.)]]).collect();
        let x = wobble(60., &at, &[6.], &[0.25], &[3.]).unwrap();
        let top = x.iter().map(|r| len(r[0])).fold(0., f64::max);
        assert!(top > 0.5 && top <= 3.0 + 1e-9, "{top}");
        assert!(len(x[n - 1][0]) < 0.1);
    }
}
