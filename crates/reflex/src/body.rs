//! Сочленённое тело в обобщённых координатах.
//!
//! Положение тела — это таз и углы суставов, а не двадцать отдельных кусков, стянутых пружинами. Кости
//! поэтому не растягиваются и суставы не расходятся ни от какого удара, а толчок в плечо доходит до таза
//! через матрицу масс, как в настоящем теле.
//!
//! Мышца сустава — привод к целевому углу с жёсткостью, вязкостью и пределом момента. Он считается неявно:
//! жёсткость входит в матрицу масс, и лёгкая кисть на сильной мышце не взрывается.
//!
//! У живого тела (`tissue`) жёсткость делится надвое. Упругость напряжённой мышцы (`tone`) отвечает сразу:
//! нервы ей не нужны. Всё, что сверх неё, и прямые команды идут через задержку и возбуждение: сила
//! появляется не в тот миг, когда мозг её захотел.

use crate::math::*;
use crate::nerve::Tissue;

#[derive(Copy, Clone, Debug, PartialEq)]
pub enum Joint {
    /// Корень: три поступательных координаты и три угловых.
    Free,
    /// Шаровой сустав: угловая скорость в осях ребёнка.
    Ball,
    /// Петля вокруг оси.
    Hinge(V3),
}

/// Пределы шарового сустава: центр, полуоси качания вокруг x и y, скручивание вокруг z. Петли: от и до.
#[derive(Copy, Clone, Debug)]
pub enum Range {
    None,
    Cone { center: Q, swing: [f64; 2], twist: [f64; 2] },
    Turn([f64; 2]),
}

#[derive(Clone, Debug)]
pub struct Link {
    pub name: &'static str,
    pub parent: Option<usize>,
    pub joint: Joint,
    /// Сустав в осях родителя.
    pub anchor: V3,
    pub com: V3,
    pub mass: f64,
    /// Главные моменты инерции вокруг центра масс, оси звена.
    pub inertia: V3,
    pub range: Range,
    /// Наибольший момент мышц в сторону плюса и в сторону минуса, Н·м (оси ребёнка). Сгибатели и
    /// разгибатели не равны: стопу вниз жмут вчетверо сильнее, чем тянут вверх.
    pub power: V3,
    pub back: V3,
    /// Упругость сустава без участия нервов, Н·м/рад, у слегка напряжённой мышцы.
    pub tone: f64,
    /// Собственная вязкость сустава, Н·м·с.
    pub drag: f64,
    pub dof: usize,
    pub n: usize,
}

/// Чего мышцы сустава добиваются сейчас.
#[derive(Copy, Clone, Debug)]
pub struct Drive {
    pub q: Q,
    pub angle: f64,
    /// Желаемая относительная угловая скорость (оси ребёнка).
    pub w: V3,
    pub k: f64,
    pub d: f64,
    /// Прямая команда: момент, который нужен независимо от ошибки позы.
    pub ff: V3,
    /// Доля силы: 1 — здоров, 0 — висит.
    pub force: f64,
    /// Через сколько секунд мышца узнаёт, что сустав сдвинули. Ноль — движение своё, мозг его предвидит.
    pub wait: f64,
}

impl Default for Drive {
    fn default() -> Drive {
        Drive { q: Q::ID, angle: 0.0, w: ZERO, k: 0.0, d: 0.0, ff: ZERO, force: 1.0, wait: 0.0 }
    }
}

/// На сколько растёт упругость с каждым Н·м напряжения: мышца под нагрузкой жёстче.
const STIFFEN: f64 = 4.0;
const PAST: usize = 32;

/// Мышцы сустава: команды в пути и пара антагонистов, каждый со своим возбуждением.
#[derive(Clone)]
struct Fiber {
    line: [(Drive, V3); PAST],
    was: [(Q, f64, V3); PAST],
    at: usize,
    set: Drive,
    up: V3,
    down: V3,
    fresh: bool,
}

impl Default for Fiber {
    fn default() -> Fiber {
        Fiber { line: [(Drive::default(), ZERO); PAST], was: [(Q::ID, 0.0, ZERO); PAST], at: 0, set: Drive::default(), up: ZERO, down: ZERO, fresh: true }
    }
}

impl Fiber {
    /// Принять команду, вернуть то, что мышца делает сейчас: упругую часть (`set` с жёсткостью не выше
    /// собственной) и активный момент. err — ошибка позы между целью и положением.
    #[allow(clippy::too_many_arguments)]
    fn run(&mut self, cmd: Drive, now: (Q, f64, V3), t: &Tissue, tone: f64, cap: (V3, V3), h: f64, err: impl Fn(&Drive, &(Q, f64, V3)) -> V3) -> (Drive, V3, V3) {
        if self.fresh {
            self.was = [now; PAST];
        }
        self.at = (self.at + 1) % PAST;
        self.was[self.at] = now;
        let own = tone + STIFFEN * (self.up.len() + self.down.len());
        let over = (1.0 - own / cmd.k.max(1e-9)).max(0.0);
        let past = &self.was[(self.at + PAST - ((cmd.wait / h).round() as usize).min(PAST - 1)) % PAST];
        let want = (err(&cmd, past) * cmd.k + (cmd.w - past.2) * cmd.d) * over + cmd.ff;
        let clip = |x: f64, a: f64, b: f64| x.clamp(-b.max(0.0), a.max(0.0));
        let clip = |w: V3| v3(clip(w.x, cap.0.x, cap.1.x), clip(w.y, cap.0.y, cap.1.y), clip(w.z, cap.0.z, cap.1.z));
        let want = clip(want);
        let wish = clip(err(&cmd, &now) * cmd.k + (cmd.w - now.2) * cmd.d + cmd.ff);
        if self.fresh {
            self.line = [(cmd, want); PAST];
            self.set = cmd;
            (self.up, self.down) = (want.max0(), (-want).max0());
            self.fresh = false;
        }
        self.line[self.at] = (cmd, want);
        let (c, u) = self.line[(self.at + PAST - ((t.emd / h).round() as usize).min(PAST - 1)) % PAST];
        let (rise, fall) = (1.0 - (-h / t.rise).exp(), 1.0 - (-h / t.fall).exp());
        let go = |a: f64, u: f64| a + (u - a) * if u > a { rise } else { fall };
        let (p, m) = (u.max0(), (-u).max0());
        self.up = v3(go(self.up.x, p.x), go(self.up.y, p.y), go(self.up.z, p.z));
        self.down = v3(go(self.down.x, m.x), go(self.down.y, m.y), go(self.down.z, m.z));
        let s = &mut self.set;
        s.q = s.q.slerp(c.q, rise).unit();
        s.angle += (c.angle - s.angle) * rise;
        s.w = s.w.lerp(c.w, rise);
        s.k = go(s.k, c.k);
        s.d = go(s.d, c.d);
        let soft = (own / s.k.max(1e-9)).min(1.0);
        // Чем быстрее мышца укорачивается, тем слабее тянет, а на пределе скорости не тянет вовсе. Без этого
        // опоздавшая сила раскручивала бы сорвавшуюся руку, вместо того чтобы её тормозить.
        let act = self.up - self.down;
        let slow = |x: f64, w: f64, a: f64, b: f64| {
            let fade = if x * w > 0.0 { (1.0 - w.abs() / t.quick).max(0.0) } else { 1.0 };
            x.clamp(-b.max(0.0) * fade, a.max(0.0) * fade)
        };
        let act = v3(slow(act.x, now.2.x, cap.0.x, cap.1.x), slow(act.y, now.2.y, cap.0.y, cap.1.y), slow(act.z, now.2.z, cap.0.z, cap.1.z));
        (Drive { k: s.k * soft, d: s.d * soft, ..*s }, act, wish)
    }
}

#[derive(Copy, Clone, Debug, Default)]
struct Spatial {
    m: f64,
    h: V3,
    i: M3,
}

pub struct Body {
    pub links: Vec<Link>,
    pub n: usize,
    /// Предыдущая координата в цепочке к корню.
    up: Vec<i32>,
    /// Последняя координата звена (своя или ближайшего предка).
    tip: Vec<i32>,

    // Состояние.
    pub pos: V3,
    pub rot: Q,
    pub q: Vec<Q>,
    pub angle: Vec<f64>,
    pub v: Vec<f64>,

    pub drive: Vec<Drive>,
    /// Внешние силы: звено, точка в мире, сила.
    pub push: Vec<(usize, V3, V3)>,
    /// Внешние моменты: звено, момент.
    pub twist: Vec<(usize, V3)>,
    pub gravity: V3,

    // Следствия состояния, см. `update`.
    pub p: Vec<V3>,
    pub r: Vec<Q>,
    pub c: Vec<V3>,
    pub vo: Vec<V3>,
    pub wo: Vec<V3>,
    pub sw: Vec<V3>,
    pub sv: Vec<V3>,
    pub mass: f64,
    m: Vec<f64>,
    pub bias: Vec<f64>,
    l: Vec<f64>,
    inv: Vec<f64>,
    /// Какую часть `bias` создали чужие силы. Мышцы о них ещё не знают.
    pub alien: Vec<f64>,
    /// Момент мышц на прошлом шаге — для замеров усталости и тестов, и его активная часть.
    pub torque: Vec<f64>,
    pub active: Vec<f64>,
    /// Момент, который мышце только что велели дать: силой он станет позже.
    pub wish: Vec<f64>,
    /// Живая ткань. None — мышцы отвечают мгновенно: вещи, кукла, опыты с физикой.
    pub tissue: Option<Tissue>,
    fiber: Vec<Fiber>,
}

impl Body {
    pub fn new(mut links: Vec<Link>) -> Body {
        let mut n = 0;
        let mut up = vec![];
        let mut tip: Vec<i32> = vec![];
        for l in links.iter_mut() {
            l.n = match l.joint {
                Joint::Free => 6,
                Joint::Ball => 3,
                Joint::Hinge(_) => 1,
            };
            l.dof = n;
            let mut prev = l.parent.map_or(-1, |p| tip[p]);
            for k in 0..l.n {
                up.push(prev);
                prev = (n + k) as i32;
            }
            tip.push(prev);
            n += l.n;
        }
        let k = links.len();
        let mass = links.iter().map(|l| l.mass).sum();
        Body {
            links,
            n,
            up,
            tip,
            pos: ZERO,
            rot: Q::ID,
            q: vec![Q::ID; k],
            angle: vec![0.0; k],
            v: vec![0.0; n],
            drive: vec![Drive::default(); k],
            push: vec![],
            twist: vec![],
            gravity: v3(0.0, 0.0, -9.81),
            p: vec![ZERO; k],
            r: vec![Q::ID; k],
            c: vec![ZERO; k],
            vo: vec![ZERO; k],
            wo: vec![ZERO; k],
            sw: vec![ZERO; n],
            sv: vec![ZERO; n],
            mass,
            m: vec![0.0; n * n],
            bias: vec![0.0; n],
            l: vec![0.0; n * n],
            inv: vec![0.0; n],
            alien: vec![0.0; n],
            torque: vec![0.0; n],
            active: vec![0.0; n],
            wish: vec![0.0; n],
            tissue: None,
            fiber: vec![Fiber::default(); k],
        }
    }

    /// Одиночное твёрдое тело: ящик, мяч.
    pub fn rigid(mass: f64, inertia: V3, at: V3, rot: Q) -> Body {
        let mut b = Body::new(vec![Link {
            name: "solid",
            parent: None,
            joint: Joint::Free,
            anchor: ZERO,
            com: ZERO,
            mass,
            inertia,
            range: Range::None,
            power: ZERO,
            back: ZERO,
            tone: 0.0,
            drag: 0.0,
            dof: 0,
            n: 6,
        }]);
        b.pos = at;
        b.rot = rot;
        b
    }

    pub fn find(&self, name: &str) -> usize {
        self.links.iter().position(|l| l.name == name).unwrap_or_else(|| panic!("нет звена {name}"))
    }

    /// Локальный поворот звена относительно родителя.
    pub fn local(&self, i: usize) -> Q {
        match self.links[i].joint {
            Joint::Free => self.rot,
            Joint::Ball => self.q[i],
            Joint::Hinge(a) => Q::about(a, self.angle[i]),
        }
    }

    /// Положения и скорости звеньев по координатам.
    pub fn place(&mut self) {
        let o = self.pos;
        for i in 0..self.links.len() {
            let l = &self.links[i];
            let d = l.dof;
            match l.parent {
                None => {
                    self.p[i] = self.pos;
                    self.r[i] = self.rot;
                }
                Some(p) => {
                    self.p[i] = self.p[p] + self.r[p].rot(l.anchor);
                    self.r[i] = self.r[p].mul(self.local(i));
                }
            }
            let (pi, ri) = (self.p[i], self.r[i]);
            self.c[i] = pi + ri.rot(l.com);
            let (mut w, mut v) = l.parent.map_or((ZERO, ZERO), |p| (self.wo[p], self.vo[p]));
            match l.joint {
                Joint::Free => {
                    for k in 0..3 {
                        self.sw[d + k] = ZERO;
                        self.sv[d + k] = V3::axis(k);
                        self.sw[d + 3 + k] = V3::axis(k);
                        self.sv[d + 3 + k] = ZERO;
                    }
                }
                Joint::Ball => {
                    for k in 0..3 {
                        let a = ri.rot(V3::axis(k));
                        self.sw[d + k] = a;
                        self.sv[d + k] = a.cross(o - pi);
                    }
                }
                Joint::Hinge(a) => {
                    let a = ri.rot(a);
                    self.sw[d] = a;
                    self.sv[d] = a.cross(o - pi);
                }
            }
            for k in d..d + l.n {
                w += self.sw[k] * self.v[k];
                v += self.sv[k] * self.v[k];
            }
            self.wo[i] = w;
            self.vo[i] = v;
        }
    }

    /// Кинематика, матрица масс и силы от веса и вращения.
    pub fn update(&mut self) {
        self.place();
        let k = self.links.len();
        let o = self.pos;
        // Прямой ход: ускорения без учёта мышц; обратный: силы, которые для них нужны.
        let mut acc = [(ZERO, ZERO); 32];
        let mut frc = [(ZERO, ZERO); 32];
        let mut com = [Spatial::default(); 32];
        for i in 0..k {
            let l = &self.links[i];
            let (w, v) = (self.wo[i], self.vo[i]);
            let (mut aw, mut av) = match l.parent {
                None => (ZERO, self.pos_vel().cross(w) - self.gravity),
                Some(p) => acc[p],
            };
            if let Some(p) = l.parent {
                let (wp, vp) = (self.wo[p], self.vo[p]);
                let (jw, jv) = (w - wp, v - vp);
                aw += wp.cross(jw);
                av += wp.cross(jv) + vp.cross(jw);
            }
            acc[i] = (aw, av);
            let c = self.c[i] - o;
            let r = self.r[i].mat();
            let ic = {
                let d = l.inertia;
                let rd = M3([r.0[0].mulv(d), r.0[1].mulv(d), r.0[2].mulv(d)]);
                rd.mulm(&r.t())
            };
            let sp = Spatial { m: l.mass, h: c * l.mass, i: ic.add(&M3::steiner(l.mass, c)) };
            com[i] = sp;
            let mom = |w: V3, v: V3| (sp.i.mul(w) + sp.h.cross(v), v * sp.m - sp.h.cross(w));
            let (ln, lf) = mom(w, v);
            let (fn_, ff) = mom(aw, av);
            frc[i] = (fn_ + w.cross(ln) + v.cross(lf), ff + w.cross(lf));
        }
        self.alien.fill(0.0);
        let mut alien = std::mem::take(&mut self.alien);
        for &(i, at, f) in &self.push {
            self.transpose(i, at, f, ZERO, &mut alien);
        }
        for &(i, t) in &self.twist {
            self.transpose(i, o, ZERO, t, &mut alien);
        }
        for x in &mut alien {
            *x = -*x;
        }
        self.alien = alien;
        for &(i, at, f) in &self.push {
            frc[i].0 -= (at - o).cross(f);
            frc[i].1 -= f;
        }
        for &(i, t) in &self.twist {
            frc[i].0 -= t;
        }
        for i in (0..k).rev() {
            let l = &self.links[i];
            for d in l.dof..l.dof + l.n {
                self.bias[d] = self.sw[d].dot(frc[i].0) + self.sv[d].dot(frc[i].1);
                let s = &com[i];
                let (w, v) = (self.sw[d], self.sv[d]);
                let (n, f) = (s.i.mul(w) + s.h.cross(v), v * s.m - s.h.cross(w));
                let mut e = d as i32;
                while e >= 0 {
                    let u = e as usize;
                    self.m[d * self.n + u] = self.sw[u].dot(n) + self.sv[u].dot(f);
                    e = self.up[u];
                }
            }
            if let Some(p) = l.parent {
                let s = com[i];
                com[p].m += s.m;
                com[p].h += s.h;
                com[p].i = com[p].i.add(&s.i);
                let f = frc[i];
                frc[p].0 += f.0;
                frc[p].1 += f.1;
            }
        }
    }

    /// Инерция по координатам a и b одной цепочки: сколько момента нужно, чтобы разогнать всё, что ниже по ней.
    pub fn inertia(&self, a: usize, b: usize) -> f64 {
        self.m[a.max(b) * self.n + a.min(b)]
    }

    fn pos_vel(&self) -> V3 {
        v3(self.v[0], self.v[1], self.v[2])
    }

    /// Скорости после шага h без учёта контактов. Готовит разложение матрицы для контактов.
    pub fn advance(&mut self, h: f64) {
        let n = self.n;
        // Импульс до шага: M·v (M симметрична, хранится нижняя часть по цепочкам).
        let mut rhs = [0.0; 64];
        for d in 0..n {
            rhs[d] += self.m[d * n + d] * self.v[d];
            let mut e = self.up[d];
            while e >= 0 {
                let u = e as usize;
                let m = self.m[d * n + u];
                rhs[d] += m * self.v[u];
                rhs[u] += m * self.v[d];
                e = self.up[u];
            }
        }
        for d in 0..n {
            rhs[d] -= h * self.bias[d];
        }
        self.l.copy_from_slice(&self.m);
        let mut fiber = std::mem::take(&mut self.fiber);
        for i in 0..self.links.len() {
            let l = &self.links[i];
            let (d, dr) = (l.dof, self.drive[i]);
            let (cap, back) = (l.power * dr.force, l.back * dr.force);
            match l.joint {
                Joint::Free => {}
                Joint::Ball => {
                    let w = v3(self.v[d], self.v[d + 1], self.v[d + 2]);
                    let now = (self.q[i], 0.0, w);
                    let err = |c: &Drive, x: &(Q, f64, V3)| x.0.conj().mul(c.q).log();
                    // Без живой ткани команда и есть сила.
                    let (dr, act, wish) = self.tissue.map_or((dr, dr.ff, ZERO), |t| fiber[i].run(dr, now, &t, l.tone, (cap, back), h, err));
                    let e = err(&dr, &now);
                    // Момент, который мышца хотела бы дать в конце шага; выше предела она слабеет целиком.
                    let want = (e - w * h) * dr.k + (dr.w - w) * dr.d + act;
                    let over = (0..3).map(|a| (want.get(a) / if want.get(a) > 0.0 { cap.get(a) } else { back.get(a) }.max(1e-6)).abs()).fold(0.0, f64::max);
                    let s = if over > 1.0 { 1.0 / over } else { 1.0 };
                    let (k, dd) = (dr.k * s, dr.d * s);
                    let t = e * k + dr.w * dd + act * s;
                    for a in 0..3 {
                        rhs[d + a] += h * t.get(a);
                        self.l[(d + a) * n + d + a] += h * (dd + l.drag) + h * h * k;
                        self.torque[d + a] = want.get(a) * s;
                        self.active[d + a] = act.get(a) * s;
                        self.wish[d + a] = wish.get(a);
                    }
                }
                Joint::Hinge(_) => {
                    let w = self.v[d];
                    let now = (Q::ID, self.angle[i], X * w);
                    let err = |c: &Drive, x: &(Q, f64, V3)| X * (c.angle - x.1);
                    let (dr, act, wish) = self.tissue.map_or((dr, dr.ff, ZERO), |t| fiber[i].run(dr, now, &t, l.tone, (X * cap.x, X * back.x), h, err));
                    let e = dr.angle - self.angle[i];
                    let want = (e - w * h) * dr.k + (dr.w.x - w) * dr.d + act.x;
                    let lim = if want > 0.0 { cap.x } else { back.x };
                    let s = (lim / want.abs().max(1e-9)).min(1.0);
                    rhs[d] += h * s * (e * dr.k + dr.w.x * dr.d + act.x);
                    self.l[d * n + d] += h * (dr.d * s + l.drag) + h * h * dr.k * s;
                    self.torque[d] = want * s;
                    self.active[d] = act.x * s;
                    self.wish[d] = wish.x;
                }
            }
        }
        self.fiber = fiber;
        self.factor();
        self.solve(&mut rhs);
        self.v.copy_from_slice(&rhs[..n]);
    }

    /// M = LᵀDL по дереву: нули вне цепочек не трогаются.
    fn factor(&mut self) {
        let n = self.n;
        for k in (0..n).rev() {
            let inv = 1.0 / self.l[k * n + k];
            self.inv[k] = inv;
            let mut i = self.up[k];
            while i >= 0 {
                let iu = i as usize;
                let a = self.l[k * n + iu] * inv;
                let mut j = i;
                while j >= 0 {
                    let ju = j as usize;
                    self.l[iu * n + ju] -= a * self.l[k * n + ju];
                    j = self.up[ju];
                }
                self.l[k * n + iu] = a;
                i = self.up[iu];
            }
        }
    }

    pub fn solve(&self, x: &mut [f64; 64]) {
        let n = self.n;
        for i in (0..n).rev() {
            let xi = x[i];
            if xi != 0.0 {
                let mut j = self.up[i];
                while j >= 0 {
                    x[j as usize] -= self.l[i * n + j as usize] * xi;
                    j = self.up[j as usize];
                }
            }
        }
        for i in 0..n {
            x[i] *= self.inv[i];
        }
        for i in 0..n {
            let mut j = self.up[i];
            let mut s = x[i];
            while j >= 0 {
                s -= self.l[i * n + j as usize] * x[j as usize];
                j = self.up[j as usize];
            }
            x[i] = s;
        }
    }

    /// Координаты после шага с текущими скоростями.
    pub fn integrate(&mut self, h: f64) {
        for x in self.v.iter_mut() {
            *x = x.clamp(-80.0, 80.0);
        }
        self.pos += self.pos_vel() * h;
        let w = v3(self.v[3], self.v[4], self.v[5]);
        self.rot = Q::exp(w * h).mul(self.rot).unit();
        for i in 1..self.links.len() {
            let d = self.links[i].dof;
            match self.links[i].joint {
                Joint::Ball => {
                    let w = v3(self.v[d], self.v[d + 1], self.v[d + 2]);
                    self.q[i] = self.q[i].mul(Q::exp(w * h)).unit();
                }
                Joint::Hinge(_) => self.angle[i] += self.v[d] * h,
                Joint::Free => {}
            }
        }
    }

    /// Строка якобиана: скорость точки x звена i вдоль n. Возвращает координаты по цепочке.
    pub fn row(&self, i: usize, x: V3, n: V3, out: &mut Vec<(u16, f64)>) {
        let m = (x - self.pos).cross(n);
        let mut d = self.tip[i];
        while d >= 0 {
            let u = d as usize;
            out.push((u as u16, self.sw[u].dot(m) + self.sv[u].dot(n)));
            d = self.up[u];
        }
    }

    /// Моменты в суставах, которые создают на звене i силу f в точке x и чистый момент t.
    pub fn transpose(&self, i: usize, x: V3, f: V3, t: V3, out: &mut [f64]) {
        let m = (x - self.pos).cross(f) + t;
        let mut d = self.tip[i];
        while d >= 0 {
            let u = d as usize;
            out[u] += self.sw[u].dot(m) + self.sv[u].dot(f);
            d = self.up[u];
        }
    }

    pub fn vel_at(&self, i: usize, x: V3) -> V3 {
        self.vo[i] + self.wo[i].cross(x - self.pos)
    }

    /// Точка звена в мире.
    pub fn at(&self, i: usize, local: V3) -> V3 {
        self.p[i] + self.r[i].rot(local)
    }

    pub fn com(&self) -> V3 {
        let s = self.links.iter().zip(&self.c).fold(ZERO, |s, (l, c)| s + *c * l.mass);
        s / self.mass
    }

    pub fn com_vel(&self) -> V3 {
        let s = (0..self.links.len()).fold(ZERO, |s, i| s + self.vel_at(i, self.c[i]) * self.links[i].mass);
        s / self.mass
    }

    /// Момент импульса вокруг центра масс и момент инерции тела в этой позе.
    pub fn spin(&self) -> (V3, M3) {
        let (c, v) = (self.com(), self.com_vel());
        let (mut h, mut t) = (ZERO, M3::default());
        for (i, l) in self.links.iter().enumerate() {
            let r = self.r[i].mat();
            let ic = M3([r.0[0].mulv(l.inertia), r.0[1].mulv(l.inertia), r.0[2].mulv(l.inertia)]).mulm(&r.t());
            h += ic.mul(self.wo[i]) + (self.c[i] - c).cross((self.vel_at(i, self.c[i]) - v) * l.mass);
            t = t.add(&ic).add(&M3::steiner(l.mass, self.c[i] - c));
        }
        (h, t)
    }

    pub fn energy(&self) -> f64 {
        let n = self.n;
        let mut e = 0.0;
        for d in 0..n {
            e += 0.5 * self.m[d * n + d] * self.v[d] * self.v[d];
            let mut u = self.up[d];
            while u >= 0 {
                e += self.m[d * n + u as usize] * self.v[d] * self.v[u as usize];
                u = self.up[u as usize];
            }
        }
        e - self.links.iter().zip(&self.c).map(|(l, c)| l.mass * self.gravity.dot(*c)).sum::<f64>()
    }

    /// Мгновенный удар: импульс j в точке x звена i. Разложение матрицы должно быть свежим.
    pub fn impulse(&mut self, i: usize, x: V3, j: V3) {
        let mut t = [0.0; 64];
        self.transpose(i, x, j, ZERO, &mut t[..self.n]);
        self.solve(&mut t);
        for d in 0..self.n {
            self.v[d] += t[d];
        }
    }

    /// Добавить силу уже после `update`: она войдёт в тот же шаг.
    pub fn shove(&mut self, i: usize, x: V3, f: V3, t: V3) {
        let mut g = [0.0; 64];
        self.transpose(i, x, f, t, &mut g[..self.n]);
        for d in 0..self.n {
            self.bias[d] -= g[d];
        }
    }

    pub fn joint_w(&self, i: usize) -> V3 {
        let d = self.links[i].dof;
        match self.links[i].joint {
            Joint::Hinge(_) => v3(self.v[d], 0.0, 0.0),
            _ => v3(self.v[d], self.v[d + 1], self.v[d + 2]),
        }
    }
    pub fn sane(&self) -> bool {
        self.pos.finite() && self.v.iter().all(|x| x.is_finite())
    }
}
