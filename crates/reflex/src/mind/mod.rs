//! Рефлексы. Каждый шаг тело само чувствует, что с ним происходит, и само решает, чего хотят мышцы.
//! Ни одной записанной анимации: движение — это следствие.
//!
//! Порядок тот же, что у живого: `feel` (где центр масс, на чём стою, куда лечу) → `decide` (стою, шагаю,
//! падаю, лежу, встаю) → мышцы ног, спины, рук, головы. Поведения не переключают анимации, а меняют цели
//! мышц, поэтому накладываются друг на друга: можно шагать, держась за перила и зажимая рану.

mod fall;
mod genes;
mod grab;
mod hurt;
mod rise;
mod step;
pub mod support;
mod upper;

use crate::body::*;
use crate::human::*;
use crate::math::*;
use crate::world::*;
pub use genes::Genes;
pub use grab::Grasp;
pub use hurt::Wound;
use rise::Rise;
use support::*;

pub(crate) const G: f64 = 9.81;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Act {
    Stand,
    Step,
    Fall,
    Air,
    Down,
    Rise,
}

/// Стопа: стоит или переносится.
#[derive(Copy, Clone, Debug, Default)]
pub struct Foot {
    pub stance: bool,
    /// Доля веса, которую ноге сейчас можно доверить.
    pub trust: f64,
    pub from: V3,
    pub from_rot: Q,
    pub to: V3,
    pub to_n: V3,
    pub yaw: f64,
    pub t: f64,
    pub dur: f64,
    pub lift: f64,
    /// Обход опорной ноги при шаге накрест.
    round: V3,
    /// Сила опоры, Н, и время с последнего касания.
    pub load: f64,
    pub air: f64,
    solid: usize,
    prev: V3,
    /// Цели бедра и колена на прошлом шаге: мышце нужна и скорость, а не только угол.
    was: Option<(Q, f64)>,
    w: (V3, f64),
}

/// Что тело знает о себе в этот миг.
#[derive(Clone, Debug, Default)]
pub struct Sense {
    pub com: V3,
    pub vel: V3,
    /// Точка захвата: куда надо наступить, чтобы остановиться.
    pub xi: V3,
    pub omega: f64,
    /// Контур стоп на полу.
    pub hull: Vec<V3>,
    /// Запас до края опоры (с руками на перилах — и до них).
    pub margin: f64,
    pub floor: f64,
    pub ride: V3,
    /// Наклон груди от вертикали и его доля вперёд (меньше нуля — назад).
    pub tilt: f64,
    pub lean: f64,
    pub yaw: f64,
    /// Промах точки захвата после двух лучших шагов, м: больше нуля — уже не поймать.
    pub lost: f64,
    /// Доля веса, которую держит среда.
    pub grounded: f64,
    /// Высота таза относительно стоящего тела.
    pub high: f64,
    /// Пол под тазом.
    pub below: f64,
}

pub struct Mind {
    pub man: Human,
    pub genes: Genes,
    pub act: Act,
    pub sense: Sense,
    pub foot: [Foot; 2],
    pub swing: Option<usize>,
    /// Куда смотрит тело и с какой скоростью хочет идти.
    pub heading: f64,
    pub walk: V3,
    pub look: Option<V3>,
    /// Здоровье 0…1: чем меньше, тем слабее мышцы.
    pub health: f64,
    /// Сознание 0…1: удар в голову его гасит, само возвращается.
    pub wake: f64,
    /// Опьянение 0…1: опаздывают чувства, плывёт равновесие.
    pub drunk: f64,
    /// Слабость звеньев от ран, 0…1.
    pub hurt: [f64; LINKS],
    pub wounds: Vec<Wound>,
    pub grasp: [Grasp; 2],
    /// Сила мышц относительно обычной для этого тела.
    pub strength: f64,
    /// Можно ли вставать самому.
    pub stubborn: bool,
    pub panic: f64,
    pub steps: u32,
    pub time: f64,
    need: f64,
    rest: f64,
    since: f64,
    warm: [V3; 8],
    vf: V3,
    pub(crate) rng: Rng,
    flail: f64,
    phase: f64,
    lean: V3,
    sway: [f64; 4],
    hopeless: f64,
    calm: f64,
    brace: f64,
    flinch: V3,
    threat: (f64, V3),
    rise: Option<Rise>,
    tries: u32,
    /// Невидимая помощь при подъёме: сила и момент на тазу.
    pub help: (V3, V3),
    dizzy: V3,
}

pub(crate) struct Limb {
    drive: [Drive; LINKS],
}

impl Mind {
    pub fn new(man: Human, seed: u64) -> Mind {
        let mut rng = Rng::new(seed);
        let sway = std::array::from_fn(|_| rng.range(0.0, std::f64::consts::TAU));
        Mind {
            man,
            genes: Genes::default(),
            act: Act::Stand,
            sense: Sense { high: 1.0, omega: 3.2, ..Sense::default() },
            foot: [Foot { stance: true, trust: 1.0, to_n: Z, ..Foot::default() }; 2],
            swing: None,
            heading: 0.0,
            walk: ZERO,
            look: None,
            health: 1.0,
            wake: 1.0,
            drunk: 0.0,
            hurt: [0.0; LINKS],
            wounds: vec![],
            grasp: [Grasp::default(); 2],
            strength: 1.0,
            stubborn: true,
            panic: 0.0,
            steps: 0,
            time: 0.0,
            need: 0.0,
            rest: 0.0,
            since: 0.0,
            warm: [ZERO; 8],
            vf: ZERO,
            rng,
            flail: 0.0,
            phase: 0.0,
            lean: ZERO,
            sway,
            hopeless: 0.0,
            calm: 0.0,
            brace: 0.0,
            flinch: ZERO,
            threat: (0.0, ZERO),
            rise: None,
            tries: 0,
            help: (ZERO, ZERO),
            dizzy: ZERO,
        }
    }

    /// Сила мышц сейчас.
    pub fn vigor(&self) -> f64 {
        smooth(0.0, 0.5, self.health) * (0.02 + 0.98 * self.wake)
    }

    pub fn think(&mut self, w: &mut World, me: usize, h: f64) {
        self.time += h;
        self.since += h;
        self.feel(w, me, h);
        self.ache(w, me, h);
        self.decide(w, me, h);
        self.hands(w, me, h);
        self.help = (ZERO, ZERO);
        let mut limb = Limb { drive: [Drive::default(); LINKS] };
        {
            let b = &w.actors[me].body;
            match self.act {
                Act::Stand | Act::Step => self.legs(w, b, h, &mut limb),
                Act::Fall if self.staggering() => self.legs(w, b, h, &mut limb),
                Act::Fall => self.tumble(b, &mut limb),
                Act::Air => self.fly(b, &mut limb),
                Act::Down => self.lie(b, &mut limb),
                Act::Rise => self.rising(w, b, h, &mut limb),
            }
            self.trunk(b, h, &mut limb);
            self.arms(w, b, h, &mut limb);
        }
        let weak = self.vigor();
        for (i, d) in limb.drive.iter_mut().enumerate() {
            d.force = (weak * (1.0 - self.hurt[i])).clamp(0.0, 1.0) * self.strength;
            // Без сознания мышцы не только слабы, но и мягки.
            d.k *= mix(0.1, 1.0, weak);
            d.ff = d.ff * weak;
            // Раненое звено не просто слабее — оно подкашивается.
            d.k *= 1.0 - 0.75 * self.hurt[i];
            d.ff = d.ff * (1.0 - self.hurt[i]);
        }
        #[cfg(debug_assertions)]
        for (i, d) in limb.drive.iter().enumerate() {
            let sum = d.q.w + d.q.v.len() + d.angle + d.w.len() + d.k + d.d + d.ff.len() + d.force;
            assert!(sum.is_finite(), "{} в {:?}: {d:?}\n{:?}\n{:?}", NAMES[i], self.act, self.sense, self.rise);
        }
        let b = &mut w.actors[me].body;
        b.drive.copy_from_slice(&limb.drive);
        let (f, t) = self.help;
        if f != ZERO || t != ZERO {
            b.shove(PELVIS, b.p[PELVIS], f, t);
        }
    }

    /// Насколько руки сейчас закрывают от летящего, 0…1.
    pub fn shielding(&self) -> f64 {
        self.threat.0
    }

    fn go(&mut self, act: Act) {
        if self.act != act {
            self.act = act;
            self.since = 0.0;
        }
    }

    // ------------------------------------------------------------------ чувства
    fn feel(&mut self, w: &World, me: usize, h: f64) {
        let a = &w.actors[me];
        let b = &a.body;
        let s = &mut self.sense;
        s.com = b.com();
        let (mut load, mut ride) = (0.0, ZERO);
        for i in 0..2 {
            let f = a.load[ANKLE[i]].0 + a.load[TOE[i]].0;
            self.foot[i].load = mix(self.foot[i].load, f.z.max(0.0), 0.35);
            self.foot[i].air = if f.z > 15.0 { 0.0 } else { self.foot[i].air + h };
            for l in [ANKLE[i], TOE[i]] {
                let k = a.load[l].0.len();
                load += k;
                ride += a.ride[l] * k;
            }
        }
        if load > 20.0 {
            s.ride = s.ride.lerp(ride / load, 0.3);
        }
        s.grounded = mix(s.grounded, a.load.iter().map(|l| l.0.z.max(0.0)).sum::<f64>() / (b.mass * G), 0.3);
        s.vel = b.com_vel() - s.ride;
        // Вестибулярный аппарат и мышцы узнают о скорости с небольшим опозданием, пьяные — с большим.
        self.vf = self.vf.lerp(s.vel, 1.0 - (-h / mix(0.012, 0.11, self.drunk)).exp());
        s.tilt = b.r[CHEST].rot(Z).z.clamp(-1.0, 1.0).acos();
        s.lean = -b.r[CHEST].rot(Y).z;
        s.yaw = b.r[PELVIS].yaw();
        s.below = w.ground(b.p[PELVIS], b.p[PELVIS].z + 0.1).map_or(-50.0, |g| g.0);

        let (mut pts, mut floor, mut n) = (vec![], 0.0, 0.0);
        for i in 0..2 {
            if self.foot[i].stance {
                for q in self.man.sole_points(i) {
                    let p = b.at(ANKLE[i], q);
                    // Под этим краем стопы есть на что опереться?
                    if w.ground(p, p.z + 0.06).is_some_and(|g| p.z - g.0 < 0.07) {
                        floor += p.z;
                        n += 1.0;
                        pts.push(p);
                    }
                }
            }
        }
        s.floor = if n > 0.0 { floor / n } else { s.below };
        s.high = (b.p[PELVIS].z - s.floor.min(s.below.max(s.floor - 0.5))) / (self.man.leg() + self.man.sole);
        s.omega = (G / (s.com.z - s.floor).clamp(0.45, 1.3)).sqrt();
        s.xi = (s.com + self.vf / s.omega).flat() + self.dizzy;
        s.hull = hull(&pts);
        // Рука на перилах — тоже опора.
        for (i, g) in self.grasp.iter().enumerate() {
            if g.pin.is_some() {
                let q = b.p[WRIST[i]];
                if q.z > s.floor + 0.5 {
                    pts.push(q);
                }
            }
        }
        s.margin = if pts.is_empty() { -0.3 } else { margin(&hull(&pts), s.xi).0 };
        if self.drunk > 0.0 {
            let d = v3(self.rng.gauss(), self.rng.gauss(), 0.0) * (0.55 * self.drunk * h.sqrt());
            self.dizzy = (self.dizzy + d) * (1.0 - h / 0.8);
        } else {
            self.dizzy = ZERO;
        }
    }

    pub(crate) fn forward(&self) -> (V3, V3) {
        let (s, c) = self.sense.yaw.sin_cos();
        (v3(-s, c, 0.0), v3(c, s, 0.0))
    }

    pub(crate) fn sole(&self, b: &Body, i: usize) -> [V3; 4] {
        self.man.sole_points(i).map(|q| b.at(ANKLE[i], q))
    }

    /// Падает, но ноги ещё под телом и пробуют его догнать.
    pub fn staggering(&self) -> bool {
        // Назад ноги не догоняют: шаг на спину лишь задирает их выше головы.
        let back = self.sense.lean < -0.1;
        self.sense.tilt < if back { 0.62 } else { 1.05 } && self.sense.high > 0.66 && self.foot.iter().any(|f| f.air < 0.35)
    }

    // ------------------------------------------------------------------ решения
    fn decide(&mut self, w: &World, me: usize, h: f64) {
        let b = &w.actors[me].body;
        let s = self.sense.clone();
        let speed = self.vf.len();
        // На ходу центр масс и должен быть впереди стоп: пугает не это, а лишняя скорость и наклон.
        let going = self.walk.len() > 0.05 && s.lost < 0.12;
        let edge = if going { 0.0 } else { smooth(0.03, -0.12, s.margin) };
        let rush = if going {
            let d = self.walk.unit();
            let v = self.vf.flat();
            (v - d * v.dot(d)).len() + (v.dot(d) - self.walk.len()).max(0.0)
        } else {
            self.vf.flat().len()
        };
        let unsure = edge.max(if going { smooth(0.55, 1.2, rush) } else { smooth(0.3, 0.9, rush) }).max(smooth(0.2, 0.6, s.tilt));
        self.panic += (unsure - self.panic) * (1.0 - (-h / if unsure > self.panic { 0.05 } else { 0.45 }).exp());
        let airborne = self.foot.iter().all(|f| f.air > 0.14) && s.grounded < 0.05;
        let drop = b.p[PELVIS].z - s.below - self.man.leg();
        let gone = self.wake < 0.25 || self.health < 0.12;
        match self.act {
            Act::Stand | Act::Step => {
                if self.since > 1.2 && s.high > 0.9 {
                    self.tries = 0;
                }
                let bad = s.tilt > 1.0 || s.high < 0.62 || s.lost > 0.30 && self.swing.is_some() || gone;
                self.hopeless = if bad { self.hopeless + h } else { (self.hopeless - h * 2.0).max(self.hopeless.min(0.0)) };
                if airborne && (drop > 0.25 || self.foot.iter().all(|f| f.air > 0.3)) {
                    self.go(Act::Air);
                } else if self.hopeless > 0.06 || s.lost > 0.75 && self.swing.is_some() || s.tilt > 1.25 || gone {
                    self.go(Act::Fall);
                } else {
                    self.footwork(w, b, h);
                }
            }
            Act::Fall => {
                if self.staggering() && !gone {
                    self.footwork(w, b, h);
                    self.act = Act::Fall;
                    if s.margin > -0.10 && s.tilt < 0.6 && s.lost < 0.15 {
                        self.hopeless -= h;
                        if self.hopeless < -0.12 {
                            self.hopeless = 0.0;
                            self.go(Act::Stand);
                        }
                    } else {
                        self.hopeless = self.hopeless.max(0.0);
                    }
                } else {
                    self.swing = None;
                    for f in &mut self.foot {
                        f.stance = false;
                        f.trust = 0.0;
                    }
                    if airborne && drop > 0.3 {
                        self.go(Act::Air);
                    }
                    let low = b.p[CHEST].z - s.below < 0.75;
                    self.calm = if low && speed < 0.45 && s.grounded > 0.5 { self.calm + h } else { 0.0 };
                    if self.calm > 0.25 {
                        self.calm = 0.0;
                        self.go(Act::Down);
                    }
                }
            }
            Act::Air => {
                self.swing = None;
                for f in &mut self.foot {
                    f.stance = false;
                    f.trust = 0.0;
                }
                let feet = self.foot.iter().any(|f| f.load > 60.0);
                if feet && s.tilt < 0.75 {
                    // Приземлился на ноги: встать на них там, где они есть.
                    for f in &mut self.foot {
                        *f = Foot { stance: true, trust: 0.6, to_n: Z, yaw: s.yaw, load: f.load, ..Foot::default() };
                    }
                    self.heading = s.yaw;
                    self.hopeless = 0.0;
                    self.go(Act::Stand);
                } else if s.grounded > 0.25 && self.grasp.iter().all(|g| g.pin.is_none()) {
                    self.go(Act::Fall);
                }
            }
            Act::Down => {
                self.hopeless = 0.0;
                let pause = 0.5 + 1.2 * (1.0 - self.health) + 1.0 * self.drunk;
                let fit = self.health > 0.3 && self.wake > 0.75 && self.stubborn;
                if airborne && drop > 0.3 {
                    self.go(Act::Air);
                } else if self.since > pause && fit && speed < 0.5 && s.grounded > 0.5 {
                    self.tries += 1;
                    self.rise = Some(self.gather(b));
                    self.go(Act::Rise);
                }
            }
            Act::Rise => {
                if gone || airborne && drop > 0.3 {
                    self.rise = None;
                    self.go(if gone { Act::Fall } else { Act::Air });
                } else if self.rise.as_ref().is_some_and(|r| r.done) {
                    self.rise = None;
                    self.go(Act::Stand);
                } else if self.rise.as_ref().is_some_and(|r| r.failed) {
                    self.rise = None;
                    self.go(Act::Fall);
                }
            }
        }
    }
}
