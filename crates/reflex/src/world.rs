//! Мир: тела, среда и контакты.
//!
//! Шаг: кинематика → рефлексы решают, чего хотят мышцы → скорости без контактов → контакты, пределы
//! суставов и хваты одним решателем импульсов → координаты.

use crate::body::*;
use crate::math::*;
use crate::mind::Mind;
use crate::shape::*;
use std::collections::HashMap;

/// Часть формы тела.
#[derive(Copy, Clone, Debug)]
pub struct Geom {
    pub link: usize,
    pub shape: Shape,
    pub mu: f64,
    /// С какими группами своего тела сталкивается (биты) и своя группа.
    pub group: u16,
    pub hits: u16,
}

/// Неподвижная или ведомая часть среды.
#[derive(Clone, Debug)]
pub struct Solid {
    pub shape: Shape,
    pub pos: V3,
    pub rot: Q,
    pub vel: V3,
    pub spin: V3,
    pub mu: f64,
    /// За края можно ухватиться.
    pub grip: bool,
    pub tint: u8,
}

impl Solid {
    pub fn block(at: V3, half: V3) -> Solid {
        Solid { shape: Shape::Block { at: ZERO, rot: Q::ID, half }, pos: at, rot: Q::ID, vel: ZERO, spin: ZERO, mu: 0.85, grip: false, tint: 0 }
    }
    pub fn rail(a: V3, b: V3, r: f64) -> Solid {
        let m = (a + b) * 0.5;
        Solid { shape: Shape::Capsule { a: a - m, b: b - m, ra: r, rb: r }, grip: true, ..Solid::block(m, ZERO) }
    }
    pub fn turned(mut self, rot: Q) -> Solid {
        self.rot = rot;
        self
    }
    pub fn gripped(mut self) -> Solid {
        self.grip = true;
        self
    }
    pub fn tinted(mut self, t: u8) -> Solid {
        self.tint = t;
        self
    }
    pub fn placed(&self) -> Placed {
        self.shape.place(self.pos, self.rot)
    }
    pub fn vel_at(&self, x: V3) -> V3 {
        self.vel + self.spin.cross(x - self.pos)
    }
}

pub struct Actor {
    pub body: Body,
    pub geoms: Vec<Geom>,
    pub mind: Option<Box<Mind>>,
    pub tint: u8,
    /// Сила, с которой среда давит на звено, и точка приложения — за прошлый шаг.
    pub load: Vec<(V3, V3)>,
    /// Опора под звеном: скорость поверхности.
    pub ride: Vec<V3>,
}

impl Actor {
    pub fn thing(body: Body, geoms: Vec<Geom>) -> Actor {
        let k = body.links.len();
        Actor { body, geoms, mind: None, tint: 0, load: vec![(ZERO, ZERO); k], ride: vec![ZERO; k] }
    }
}

/// На чём держится другой конец связи.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum Hold {
    World,
    Solid(usize),
    Actor(usize, usize),
}

/// Связь точки тела с точкой среды: хват рукой или палец игрока.
#[derive(Clone, Debug)]
pub struct Pin {
    pub actor: usize,
    pub link: usize,
    pub local: V3,
    pub to: Hold,
    /// Точка в осях опоры.
    pub at: V3,
    /// Наибольшая сила, Н.
    pub force: f64,
    /// Частота мягкой связи, Гц.
    pub hz: f64,
    /// Сила на прошлом шаге.
    pub pull: V3,
    pub tag: u32,
}

#[derive(Clone, Debug)]
pub struct Contact {
    pub a: (usize, usize),
    pub b: Hold,
    pub at: V3,
    pub n: V3,
    pub gap: f64,
    pub force: V3,
}

pub struct World {
    pub solids: Vec<Solid>,
    pub actors: Vec<Actor>,
    pub pins: Vec<Pin>,
    pub contacts: Vec<Contact>,
    pub time: f64,
    pub wind: V3,
    warm: HashMap<u64, [f64; 3]>,
    solver: Solver,
}

/// Одна строка решателя: одна или две стороны, у каждой разреженный якобиан и отклик скоростей.
#[derive(Clone, Default)]
struct Row {
    j: [(u32, u32); 2],
    r: [u32; 2],
    who: [u32; 2],
    mass: f64,
    acc: f64,
    /// Скорость, которой должна добиться строка (движение опоры, подскок).
    target: f64,
    bias: f64,
    soft: (f64, f64),
}

#[derive(Default)]
struct Solver {
    rows: Vec<Row>,
    jac: Vec<(u16, f64)>,
    rsp: Vec<f64>,
}

const NONE: u32 = u32::MAX;

impl Solver {
    fn clear(&mut self) {
        self.rows.clear();
        self.jac.clear();
        self.rsp.clear();
    }

    fn side(&mut self, row: &mut Row, k: usize, who: usize, body: &Body, j0: usize) -> f64 {
        let j1 = self.jac.len();
        row.j[k] = (j0 as u32, j1 as u32);
        row.who[k] = who as u32;
        row.r[k] = self.rsp.len() as u32;
        let mut x = [0.0; 64];
        for &(d, v) in &self.jac[j0..j1] {
            x[d as usize] += v;
        }
        body.solve(&mut x);
        self.rsp.extend_from_slice(&x[..body.n]);
        self.jac[j0..j1].iter().map(|&(d, v)| v * x[d as usize]).sum()
    }

    /// Строка вдоль n в точке x между звеном a и стороной b.
    fn push(&mut self, actors: &[Actor], a: (usize, usize), b: Hold, x: V3, n: V3) -> usize {
        let mut row = Row { who: [NONE; 2], ..Row::default() };
        let j0 = self.jac.len();
        actors[a.0].body.row(a.1, x, n, &mut self.jac);
        let mut w = self.side(&mut row, 0, a.0, &actors[a.0].body, j0);
        if let Hold::Actor(i, l) = b {
            let j0 = self.jac.len();
            actors[i].body.row(l, x, -n, &mut self.jac);
            w += self.side(&mut row, 1, i, &actors[i].body, j0);
        }
        row.mass = 1.0 / w.max(1e-9);
        row.soft = (1.0, 0.0);
        self.rows.push(row);
        self.rows.len() - 1
    }

    fn speed(&self, i: usize, actors: &[Actor]) -> f64 {
        let r = &self.rows[i];
        let mut s = -r.target;
        for k in 0..2 {
            if r.who[k] != NONE {
                let v = &actors[r.who[k] as usize].body.v;
                for &(d, j) in &self.jac[r.j[k].0 as usize..r.j[k].1 as usize] {
                    s += j * v[d as usize];
                }
            }
        }
        s
    }

    fn kick(&self, i: usize, d: f64, actors: &mut [Actor]) {
        if d == 0.0 {
            return;
        }
        let r = &self.rows[i];
        for k in 0..2 {
            if r.who[k] != NONE {
                let v = &mut actors[r.who[k] as usize].body.v;
                let n = v.len();
                let s = &self.rsp[r.r[k] as usize..r.r[k] as usize + n];
                for (v, s) in v.iter_mut().zip(s) {
                    *v += s * d;
                }
            }
        }
    }

    /// Приращение импульса строки; clamp получает новый накопленный импульс.
    fn relax(&mut self, i: usize, bias: bool, actors: &mut [Actor], clamp: impl Fn(f64) -> f64) {
        let s = self.speed(i, actors);
        let r = &mut self.rows[i];
        let (b, soft) = if bias || r.bias > 0.0 && r.soft.0 == 1.0 { (r.bias, r.soft) } else { (0.0, (1.0, 0.0)) };
        let d = -r.mass * soft.0 * (s + b) - soft.1 * r.acc;
        let new = clamp(r.acc + d);
        let d = new - r.acc;
        r.acc = new;
        self.kick(i, d, actors);
    }
}

/// Мягкая связь: (скорость исправления, доля массы, утечка импульса).
fn soft(hz: f64, zeta: f64, h: f64) -> (f64, f64, f64) {
    let w = std::f64::consts::TAU * hz;
    let a1 = 2.0 * zeta + h * w;
    let a2 = h * w * a1;
    let a3 = 1.0 / (1.0 + a2);
    (w / a1, a2 * a3, a3)
}

impl Default for World {
    fn default() -> World {
        World::new()
    }
}

impl World {
    pub fn new() -> World {
        World { solids: vec![], actors: vec![], pins: vec![], contacts: vec![], time: 0.0, wind: ZERO, warm: HashMap::new(), solver: Solver::default() }
    }

    /// Ровный пол.
    pub fn floor(mut self) -> World {
        self.solids.push(Solid::block(v3(0.0, 0.0, -1.0), v3(60.0, 60.0, 1.0)));
        self
    }

    /// Высота опоры под точкой (не выше top): высота, нормаль, номер опоры.
    pub fn ground(&self, x: V3, top: f64) -> Option<(f64, V3, usize)> {
        let mut best: Option<(f64, V3, usize)> = None;
        for (i, s) in self.solids.iter().enumerate() {
            let (c, r) = s.placed().ball();
            if (c - x).flat().len() > r {
                continue;
            }
            if let Some((t, n)) = ray(v3(x.x, x.y, top), -Z, &s.placed()) {
                let z = top - t;
                if n.z > 0.3 && best.is_none_or(|b| z > b.0) {
                    best = Some((z, n, i));
                }
            }
        }
        best
    }

    /// Ближайшее пересечение луча: расстояние, кто, нормаль. skip — чьё тело не считать.
    pub fn cast(&self, o: V3, d: V3, skip: Option<usize>) -> Option<(f64, Hold, V3)> {
        let mut best: Option<(f64, Hold, V3)> = None;
        let mut put = |t: f64, h: Hold, n: V3| {
            if best.as_ref().is_none_or(|b| t < b.0) {
                best = Some((t, h, n));
            }
        };
        for (i, s) in self.solids.iter().enumerate() {
            if let Some((t, n)) = ray(o, d, &s.placed()) {
                put(t, Hold::Solid(i), n);
            }
        }
        for (i, a) in self.actors.iter().enumerate() {
            if Some(i) == skip {
                continue;
            }
            for g in &a.geoms {
                if let Some((t, n)) = ray(o, d, &g.shape.place(a.body.p[g.link], a.body.r[g.link])) {
                    put(t, Hold::Actor(i, g.link), n);
                }
            }
        }
        best
    }

    /// Точка опоры связи в мире и её скорость.
    pub fn hold_at(&self, to: Hold, at: V3) -> (V3, V3) {
        match to {
            Hold::World => (at, ZERO),
            Hold::Solid(i) => {
                let s = &self.solids[i];
                let x = s.pos + s.rot.rot(at);
                (x, s.vel_at(x))
            }
            Hold::Actor(i, l) => {
                let b = &self.actors[i].body;
                let x = b.at(l, at);
                (x, b.vel_at(l, x))
            }
        }
    }

    fn find(&mut self) -> Vec<(Contact, u64, f64)> {
        let mut out = vec![];
        let mut touch = vec![];
        let placed: Vec<Vec<Placed>> = self.actors.iter().map(|a| a.geoms.iter().map(|g| g.shape.place(a.body.p[g.link], a.body.r[g.link])).collect()).collect();
        let balls: Vec<(V3, f64)> = placed
            .iter()
            .map(|p| {
                let c = p.iter().fold(ZERO, |s, x| s + x.ball().0) / p.len() as f64;
                (c, p.iter().map(|x| (x.ball().0 - c).len() + x.ball().1).fold(0.0, f64::max))
            })
            .collect();
        let env: Vec<Placed> = self.solids.iter().map(|s| s.placed()).collect();
        for (i, a) in self.actors.iter().enumerate() {
            for (gi, g) in a.geoms.iter().enumerate() {
                for (si, s) in env.iter().enumerate() {
                    touch.clear();
                    collide(&placed[i][gi], s, 0.02, &mut touch);
                    for t in &touch {
                        let key = (i as u64) << 48 | (gi as u64) << 32 | (si as u64) << 16 | 0x8000 | t.id as u64;
                        out.push((Contact { a: (i, g.link), b: Hold::Solid(si), at: t.at, n: t.n, gap: t.gap, force: ZERO }, key, (g.mu * self.solids[si].mu).sqrt()));
                    }
                }
                for (gk, k) in a.geoms.iter().enumerate().skip(gi + 1) {
                    if g.link == k.link || g.hits & k.group == 0 || k.hits & g.group == 0 {
                        continue;
                    }
                    touch.clear();
                    collide(&placed[i][gi], &placed[i][gk], 0.005, &mut touch);
                    for t in &touch {
                        let key = (i as u64) << 48 | (gi as u64) << 32 | (gk as u64) << 16 | 0x4000;
                        out.push((Contact { a: (i, g.link), b: Hold::Actor(i, k.link), at: t.at, n: t.n, gap: t.gap, force: ZERO }, key, 0.3));
                    }
                }
            }
            for j in i + 1..self.actors.len() {
                if (balls[i].0 - balls[j].0).len() > balls[i].1 + balls[j].1 + 0.02 {
                    continue;
                }
                for (gi, g) in a.geoms.iter().enumerate() {
                    for (gk, k) in self.actors[j].geoms.iter().enumerate() {
                        touch.clear();
                        collide(&placed[i][gi], &placed[j][gk], 0.01, &mut touch);
                        for t in &touch {
                            let key = (i as u64) << 56 | (j as u64) << 48 | (gi as u64) << 32 | (gk as u64) << 16 | t.id as u64;
                            out.push((Contact { a: (i, g.link), b: Hold::Actor(j, k.link), at: t.at, n: t.n, gap: t.gap, force: ZERO }, key, (g.mu * k.mu).sqrt()));
                        }
                    }
                }
            }
        }
        out
    }

    pub fn step(&mut self, h: f64) {
        for a in &mut self.actors {
            a.body.update();
        }
        for i in 0..self.actors.len() {
            if let Some(mut m) = self.actors[i].mind.take() {
                m.think(self, i, h);
                self.actors[i].mind = Some(m);
            }
        }
        for a in &mut self.actors {
            a.body.advance(h);
            a.body.push.clear();
            a.body.twist.clear();
        }
        let found = self.find();
        let mut sv = std::mem::take(&mut self.solver);
        sv.clear();

        // Пределы суставов.
        let mut limits = vec![];
        for (i, a) in self.actors.iter().enumerate() {
            for (l, link) in a.body.links.iter().enumerate() {
                limit_rows(&a.body, i, l, link, h, &mut sv, &mut limits);
            }
        }
        // Хваты.
        let pin0 = sv.rows.len();
        for p in &self.pins {
            let x = self.actors[p.actor].body.at(p.link, p.local);
            let (to, vel) = self.hold_at(p.to, p.at);
            let e = x - to;
            let (rate, ms, leak) = soft(p.hz, 1.2, h);
            for k in 0..3 {
                let n = V3::axis(k);
                let r = sv.push(&self.actors, (p.actor, p.link), p.to, x, n);
                let row = &mut sv.rows[r];
                row.bias = (e.get(k) * rate).clamp(-4.0, 4.0);
                row.soft = (ms, leak);
                row.target = if matches!(p.to, Hold::Actor(..)) { 0.0 } else { vel.get(k) };
            }
        }
        // Контакты: нормаль и две касательные.
        let con0 = sv.rows.len();
        let (rate, ms, leak) = soft(30.0f64.min(0.25 / h), 6.0, h);
        for (c, key, _) in &found {
            let (t1, t2) = c.n.basis();
            let vel = if let Hold::Solid(s) = c.b { self.solids[s].vel_at(c.at) } else { ZERO };
            let warm = self.warm.get(key).copied().unwrap_or([0.0; 3]);
            for (k, n) in [c.n, t1, t2].into_iter().enumerate() {
                let r = sv.push(&self.actors, c.a, c.b, c.at, n);
                let row = &mut sv.rows[r];
                row.target = vel.dot(n);
                if k == 0 {
                    if c.gap > 0.0 {
                        row.bias = c.gap / h;
                    } else {
                        row.bias = ((c.gap + 0.002).min(0.0) * rate).max(-2.5);
                        row.soft = (ms, leak);
                    }
                }
                row.acc = warm[k] * 0.9;
                let acc = row.acc;
                sv.kick(r, acc, &mut self.actors);
            }
        }
        for pass in 0..14 {
            let bias = pass < 10;
            if pass == 10 {
                for a in &mut self.actors {
                    a.body.integrate(h);
                }
            }
            for &(r, cap) in &limits {
                sv.relax(r, bias, &mut self.actors, |x| x.clamp(0.0, cap));
            }
            for (i, p) in self.pins.iter().enumerate() {
                let r = pin0 + i * 3;
                for k in 0..3 {
                    sv.relax(r + k, bias, &mut self.actors, |x| x);
                }
                let f = v3(sv.rows[r].acc, sv.rows[r + 1].acc, sv.rows[r + 2].acc);
                let g = f.cap(p.force * h);
                for k in 0..3 {
                    let d = g.get(k) - f.get(k);
                    sv.rows[r + k].acc += d;
                    sv.kick(r + k, d, &mut self.actors);
                }
            }
            for (i, (_, _, mu)) in found.iter().enumerate() {
                let r = con0 + i * 3;
                sv.relax(r + 1, bias, &mut self.actors, |x| x);
                sv.relax(r + 2, bias, &mut self.actors, |x| x);
                let (a, b) = (sv.rows[r + 1].acc, sv.rows[r + 2].acc);
                let (l, m) = (a.hypot(b), mu * sv.rows[r].acc);
                if l > m {
                    let k = m / l;
                    for (q, x) in [(r + 1, a), (r + 2, b)] {
                        sv.rows[q].acc = x * k;
                        sv.kick(q, x * k - x, &mut self.actors);
                    }
                }
                sv.relax(r, bias, &mut self.actors, |x| x.max(0.0));
            }
        }

        // Что почувствовали тела.
        let mut weight: Vec<Vec<f64>> = self.actors.iter().map(|a| vec![0.0; a.load.len()]).collect();
        for a in &mut self.actors {
            a.load.fill((ZERO, ZERO));
            a.ride.fill(ZERO);
        }
        for (i, p) in self.pins.iter_mut().enumerate() {
            let r = pin0 + i * 3;
            p.pull = v3(sv.rows[r].acc, sv.rows[r + 1].acc, sv.rows[r + 2].acc) / h;
        }
        self.warm.clear();
        self.contacts.clear();
        for (i, (mut c, key, _)) in found.into_iter().enumerate() {
            let r = con0 + i * 3;
            let acc = [sv.rows[r].acc, sv.rows[r + 1].acc, sv.rows[r + 2].acc];
            if acc[0] <= 0.0 {
                continue;
            }
            self.warm.insert(key, acc);
            let (t1, t2) = c.n.basis();
            c.force = (c.n * acc[0] + t1 * acc[1] + t2 * acc[2]) / h;
            let f = c.force.len();
            let mut feel = |who: (usize, usize), f3: V3, ride: V3| {
                let a = &mut self.actors[who.0];
                a.load[who.1].0 += f3;
                a.load[who.1].1 += c.at * f;
                a.ride[who.1] += ride * f;
                weight[who.0][who.1] += f;
            };
            match c.b {
                Hold::Actor(j, _) if j == c.a.0 => {}
                Hold::Actor(j, l) => {
                    feel(c.a, c.force, ZERO);
                    feel((j, l), -c.force, ZERO);
                }
                Hold::Solid(s) => feel(c.a, c.force, self.solids[s].vel_at(c.at)),
                Hold::World => {}
            }
            self.contacts.push(c);
        }
        for (a, w) in self.actors.iter_mut().zip(&weight) {
            for ((l, r), w) in a.load.iter_mut().zip(&mut a.ride).zip(w) {
                if *w > 1e-6 {
                    l.1 = l.1 / *w;
                    *r = *r / *w;
                }
            }
        }
        for s in &mut self.solids {
            s.pos += s.vel * h;
            s.rot = Q::exp(s.spin * h).mul(s.rot).unit();
        }
        self.solver = sv;
        self.time += h;
    }

    /// Удар в точку тела: импульс в Н·с.
    pub fn hit(&mut self, actor: usize, link: usize, at: V3, j: V3) {
        let a = &mut self.actors[actor];
        a.body.impulse(link, at, j);
        if let Some(m) = &mut a.mind {
            m.strike(&a.body, link, at, j);
        }
    }
}

fn limit_rows(b: &Body, who: usize, l: usize, link: &Link, h: f64, sv: &mut Solver, out: &mut Vec<(usize, f64)>) {
    let mut put = |axis: V3, over: f64, dof: usize, n: usize| {
        // over > 0 — зашли за предел; строка толкает вдоль axis обратно.
        if over < -0.05 {
            return;
        }
        let j0 = sv.jac.len();
        for k in 0..n {
            sv.jac.push(((dof + k) as u16, if n == 1 { axis.x } else { axis.get(k) }));
        }
        let mut row = Row { who: [NONE; 2], ..Row::default() };
        let w = sv.side(&mut row, 0, who, b, j0);
        row.mass = 1.0 / w.max(1e-9);
        if over < 0.0 {
            row.bias = -over / h;
            row.soft = (1.0, 0.0);
        } else {
            let (rate, ms, leak) = soft(12.0, 1.5, h);
            row.bias = -(over * rate).min(6.0);
            row.soft = (ms, leak);
        }
        sv.rows.push(row);
        out.push((sv.rows.len() - 1, 900.0 * h));
    };
    match link.range {
        Range::None => {}
        Range::Turn([lo, hi]) => {
            let a = b.angle[l];
            put(X, lo - a, link.dof, 1);
            put(-X, a - hi, link.dof, 1);
        }
        Range::Cone { center, swing, twist } => {
            let (sw, tw) = center.conj().mul(b.q[l]).swing_twist_z();
            put(Z, twist[0] - tw, link.dof, 3);
            put(-Z, tw - twist[1], link.dof, 3);
            let s = sw.log();
            let e = ((s.x / swing[0]).powi(2) + (s.y / swing[1]).powi(2)).sqrt();
            if e > 0.9 {
                // Ось, вдоль которой качание быстрее всего уходит за эллипс, в осях ребёнка.
                let g = v3(s.x / (swing[0] * swing[0]), s.y / (swing[1] * swing[1]), 0.0);
                let n = g.unit_or(X);
                let over = s.dot(n) * (1.0 - 1.0 / e);
                put(Q::about(Z, tw).inv_rot(-n), over, link.dof, 3);
            }
        }
    }
}
