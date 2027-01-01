//! Площадки: среда, в которой тело проверяют. Ими пользуются и прогоны без картинки, и страница в браузере.

use crate::body::Body;
use crate::human::*;
use crate::math::*;
use crate::mind::*;
use crate::shape::Shape;
use crate::world::*;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Kind {
    Floor,
    Deck,
    Stairs,
    Roof,
    Rails,
    Crowd,
    Rubble,
}

pub const KINDS: [Kind; 7] = [Kind::Floor, Kind::Deck, Kind::Stairs, Kind::Roof, Kind::Rails, Kind::Crowd, Kind::Rubble];

pub struct Stage {
    pub world: World,
    pub kind: Kind,
    /// Наклон палубы, который задаёт зритель, рад: вправо и вперёд.
    pub tilt: [f64; 2],
    /// Своя качка палубы 0…1.
    pub swell: f64,
    deck: Option<usize>,
    balls: Vec<usize>,
    next: usize,
}

pub fn person(w: &mut World, build: Build, at: V3, yaw: f64, seed: u64) -> usize {
    let (mut b, geoms, h) = human(build);
    b.pos = at + Z * (b.pos.z + 0.004);
    b.rot = Q::about(Z, yaw);
    // Колени не заперты, руки чуть от тела.
    for i in 0..2 {
        b.q[HIP[i]] = Q::about(X, 0.09);
        b.angle[KNEE[i]] = 0.18;
        b.q[ANKLE[i]] = Q::about(X, 0.09);
        b.q[SHOULDER[i]] = Q::about(X, 0.08).mul(Q::about(Y, -SIDE[i] * 0.13));
        b.angle[ELBOW[i]] = 0.28;
    }
    b.pos.z -= 0.006;
    let mut m = Mind::new(h, seed);
    m.heading = yaw;
    for f in &mut m.foot {
        f.yaw = yaw;
    }
    b.tissue = Some(m.nerve.tissue);
    let mut a = Actor::thing(b, geoms);
    a.mind = Some(Box::new(m));
    w.actors.push(a);
    w.actors.len() - 1
}

pub fn ball(at: V3, r: f64, mass: f64) -> Actor {
    let i = 0.4 * mass * r * r;
    let mut a = Actor::thing(
        Body::rigid(mass, v3(i, i, i), at, Q::ID),
        vec![Geom { link: 0, shape: Shape::Capsule { a: ZERO, b: ZERO, ra: r, rb: r }, mu: 0.6, group: 0, hits: 0 }],
    );
    a.body.links[0].drag = 0.0;
    a
}

pub fn crate_(at: V3, half: V3, mass: f64) -> Actor {
    let d = half * 2.0;
    let i = v3(d.y * d.y + d.z * d.z, d.x * d.x + d.z * d.z, d.x * d.x + d.y * d.y) * (mass / 12.0);
    Actor::thing(Body::rigid(mass, i, at, Q::ID), vec![Geom { link: 0, shape: Shape::Block { at: ZERO, rot: Q::ID, half }, mu: 0.6, group: 0, hits: 0 }])
}

impl Stage {
    pub fn new(kind: Kind, seed: u64) -> Stage {
        let mut w = World::new();
        let mut r = Rng::new(seed);
        let mut deck = None;
        let floor = |w: &mut World, z: f64| w.solids.push(Solid::block(v3(0.0, 0.0, z - 1.0), v3(40.0, 40.0, 1.0)));
        match kind {
            Kind::Floor => {
                floor(&mut w, 0.0);
                person(&mut w, MAN, ZERO, 0.0, seed);
            }
            Kind::Deck => {
                floor(&mut w, -1.4);
                deck = Some(w.solids.len());
                w.solids.push(Solid::block(v3(0.0, 0.0, -0.1), v3(2.2, 2.2, 0.1)).tinted(1).gripped());
                person(&mut w, MAN, ZERO, 0.0, seed);
            }
            Kind::Stairs => {
                let (n, rise, run) = (11, 0.17, 0.30);
                let top = n as f64 * rise;
                floor(&mut w, -top);
                w.solids.push(Solid::block(v3(0.0, -1.6, -top * 0.5), v3(1.6, 1.9, top * 0.5)).tinted(1));
                for i in 1..n {
                    let h = top - i as f64 * rise;
                    w.solids.push(Solid::block(v3(0.0, 0.3 + (i as f64 - 0.5) * run, -top + h * 0.5), v3(1.6, run * 0.5, h * 0.5)).tinted(1));
                }
                let (a, b) = (v3(0.0, 0.3, 0.92), v3(0.0, 0.3 + (n - 1) as f64 * run, 0.92 - (n - 1) as f64 * rise));
                for s in [-1.0, 1.0] {
                    let x = X * (s * 1.5);
                    w.solids.push(Solid::rail(a + x, b + x, 0.022).tinted(2));
                    for (p, h) in [(a, 0.92), (a.lerp(b, 0.5), 0.92), (b, 0.92)] {
                        w.solids.push(Solid { grip: false, ..Solid::rail(p + x, p + x - Z * h, 0.018) }.tinted(2));
                    }
                }
                person(&mut w, MAN, v3(0.0, -0.05, 0.0), 0.0, seed);
            }
            Kind::Roof => {
                floor(&mut w, -3.2);
                w.solids.push(Solid::block(v3(0.0, -1.9, -1.6), v3(2.4, 2.2, 1.6)).tinted(1).gripped());
                // Перила только с одной стороны.
                w.solids.push(Solid::rail(v3(-2.3, 0.2, 1.0), v3(-2.3, -3.9, 1.0), 0.024).tinted(2));
                for y in [0.2, -1.8, -3.9] {
                    w.solids.push(Solid { grip: false, ..Solid::rail(v3(-2.3, y, 0.0), v3(-2.3, y, 1.0), 0.02) }.tinted(2));
                }
                person(&mut w, MAN, v3(0.0, -0.25, 0.0), std::f64::consts::PI, seed);
            }
            Kind::Rails => {
                floor(&mut w, 0.0);
                for s in [-1.0, 1.0] {
                    w.solids.push(Solid::rail(v3(s * 0.62, -1.8, 0.96), v3(s * 0.62, 1.8, 0.96), 0.022).tinted(2));
                    for y in [-1.8, 0.0, 1.8] {
                        w.solids.push(Solid { grip: false, ..Solid::rail(v3(s * 0.62, y, 0.0), v3(s * 0.62, y, 0.96), 0.02) }.tinted(2));
                    }
                }
                person(&mut w, MAN, ZERO, 0.0, seed);
            }
            Kind::Crowd => {
                floor(&mut w, 0.0);
                person(&mut w, MAN, v3(0.0, -0.65, 0.0), 0.0, seed);
                person(&mut w, Build { height: 1.66, mass: 63.0, ..MAN }, v3(0.10, 0.10, 0.0), 0.0, seed + 1);
                person(&mut w, Build { height: 1.84, mass: 86.0, ..MAN }, v3(-0.08, 0.85, 0.0), 0.0, seed + 2);
            }
            Kind::Rubble => {
                floor(&mut w, 0.0);
                for i in 0..34 {
                    let a = i as f64 * 2.399;
                    let d = 0.75 + 0.52 * (i as f64).sqrt();
                    let half = v3(r.range(0.07, 0.24), r.range(0.06, 0.2), r.range(0.03, 0.085));
                    w.solids.push(Solid::block(v3(a.cos() * d, a.sin() * d, half.z), half).turned(Q::about(Z, r.range(0.0, 3.1))).tinted(1));
                }
                person(&mut w, MAN, ZERO, 0.0, seed);
            }
        }
        Stage { world: w, kind, tilt: [0.0; 2], swell: 1.0, deck, balls: vec![], next: 0 }
    }

    /// Бросить мяч. Старые мячи возвращаются в дело, чтобы их не копилось.
    pub fn throw(&mut self, from: V3, vel: V3, r: f64, mass: f64) -> usize {
        let mut a = ball(from, r, mass);
        a.tint = 3;
        a.body.v[0] = vel.x;
        a.body.v[1] = vel.y;
        a.body.v[2] = vel.z;
        if self.balls.len() < 5 {
            self.world.actors.push(a);
            self.balls.push(self.world.actors.len() - 1);
            self.world.actors.len() - 1
        } else {
            let i = self.balls[self.next % self.balls.len()];
            self.next += 1;
            self.world.actors[i] = a;
            i
        }
    }

    pub fn step(&mut self, h: f64) {
        if let Some(d) = self.deck {
            let t = self.world.time;
            let ease = smooth(0.8, 4.0, t) * self.swell;
            let want_x = self.tilt[1] + ease * (0.105 * (t * 1.15).sin() + 0.05 * (t * 1.9 + 1.0).sin());
            let want_y = self.tilt[0] + ease * (0.095 * (t * 0.93 + 0.6).sin() + 0.045 * (t * 2.1).sin());
            let goal = Q::about(Y, want_y).mul(Q::about(X, -want_x));
            let s = &mut self.world.solids[d];
            s.spin = (goal.mul(s.rot.conj()).log() * 6.0).cap(1.6);
            let z = -0.1 + ease * 0.05 * (t * 1.4).sin();
            s.vel = ((v3(0.0, 0.0, z) - s.pos) * 6.0).cap(0.8);
        }
        self.world.step(h);
    }
}
