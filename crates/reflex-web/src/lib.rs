//! Площадка Reflex для браузера. Обмен — через один плоский буфер f32: страница читает его после каждого
//! кадра. Раскладка описана у `write`.

use reflex::human::*;
use reflex::math::*;
use reflex::mind::Act;
use reflex::shape::{Placed, Shape};
use reflex::stage::*;
use reflex::world::*;
use std::cell::RefCell;

const H: f64 = 1.0 / 240.0;
const FINGER: u32 = 1;

struct App {
    stage: Stage,
    out: Vec<f32>,
    left: f64,
    /// Куда идти по просьбе зрителя.
    goal: Option<V3>,
    power: f64,
    drunk: f64,
    stubborn: bool,
    finger: Option<(usize, f64)>,
    /// Удары, ещё не показанные страницей: точка и сила.
    marks: Vec<(V3, f32)>,
}

thread_local! {
    static APP: RefCell<Option<App>> = const { RefCell::new(None) };
}

fn with<T>(f: impl FnOnce(&mut App) -> T) -> T {
    APP.with(|a| f(a.borrow_mut().get_or_insert_with(|| App::new(0, 1))))
}

impl App {
    fn new(kind: usize, seed: u64) -> App {
        App {
            stage: Stage::new(KINDS[kind.min(KINDS.len() - 1)], seed),
            out: vec![],
            left: 0.0,
            goal: None,
            power: 1.0,
            drunk: 0.0,
            stubborn: true,
            finger: None,
            marks: vec![],
        }
    }

    fn apply(&mut self) {
        for a in &mut self.stage.world.actors {
            if let Some(m) = &mut a.mind {
                m.drunk = self.drunk;
                m.stubborn = self.stubborn;
                m.strength = self.power;
            }
        }
    }

    fn tick(&mut self, dt: f64) {
        self.left = (self.left + dt).min(0.05);
        while self.left >= H {
            self.left -= H;
            if let Some(g) = self.goal {
                let a = &mut self.stage.world.actors[0];
                let p = a.body.pos;
                let m = a.mind.as_mut().unwrap();
                let d = (g - p).flat();
                let busy = !matches!(m.act, Act::Stand | Act::Step);
                if d.len() < 0.22 {
                    self.goal = None;
                    m.walk = ZERO;
                } else if busy {
                    m.walk = ZERO;
                } else {
                    let want = (-d.x).atan2(d.y);
                    m.heading = want;
                    let face = smooth(1.6, 0.5, wrap(want - m.sense.yaw).abs());
                    m.walk = d.unit() * (1.25 * face * smooth(0.0, 0.7, d.len()) + 0.12);
                }
            } else if let Some(m) = &mut self.stage.world.actors[0].mind {
                m.walk = ZERO;
            }
            self.stage.step(H);
            if self.stage.world.actors.iter().any(|a| !a.body.sane()) {
                let k = KINDS.iter().position(|k| *k == self.stage.kind).unwrap();
                self.stage = Stage::new(KINDS[k], 1);
                self.goal = None;
                self.finger = None;
                self.apply();
            }
        }
        self.write();
    }

    /// Буфер: [людей, вещей, опор, меток], затем
    /// человек — 19 звеньев × (место 3, кватернион xyzw 4), затем 40 чисел о самочувствии;
    /// вещь — вид, радиус или полуразмеры 3, место 3, кватернион 4;
    /// опора — вид, размеры 4, место 3, кватернион 4, краска; метка удара — точка 3, сила.
    fn write(&mut self) {
        let w = &self.stage.world;
        let o = &mut self.out;
        o.clear();
        let people = w.actors.iter().filter(|a| a.mind.is_some()).count();
        o.extend([people as f32, (w.actors.len() - people) as f32, w.solids.len() as f32, self.marks.len() as f32]);
        let v = |o: &mut Vec<f32>, p: V3| o.extend([p.x as f32, p.y as f32, p.z as f32]);
        let q = |o: &mut Vec<f32>, r: Q| o.extend([r.v.x as f32, r.v.y as f32, r.v.z as f32, r.w as f32]);
        for a in &w.actors {
            let Some(m) = &a.mind else { continue };
            for i in 0..LINKS {
                v(o, a.body.p[i]);
                q(o, a.body.r[i]);
            }
            let s = &m.sense;
            let act = match m.act {
                Act::Stand => 0,
                Act::Step => 1,
                Act::Fall if m.staggering() => 1,
                Act::Fall => 2,
                Act::Air => 3,
                Act::Down => 4,
                Act::Rise => 5,
            };
            let k = o.len();
            o.extend([act as f32, m.panic as f32, m.health as f32, m.wake as f32, s.margin as f32, s.floor as f32]);
            v(o, s.com);
            v(o, s.xi);
            o.push(s.hull.len().min(8) as f32);
            for i in 0..8 {
                let p = s.hull.get(i).copied().unwrap_or(ZERO);
                o.extend([p.x as f32, p.y as f32]);
            }
            o.push(m.swing.map_or(-1.0, |i| i as f32));
            v(o, m.swing.map_or(ZERO, |i| m.foot[i].to));
            o.push(m.grasp.iter().enumerate().map(|(i, g)| if g.pin.is_some() { 1 << i } else { 0 }).sum::<i32>() as f32);
            o.push((m.help.0.len() / (a.body.mass * 9.81)) as f32);
            o.push(m.wounds.iter().any(|w| w.t > 0.15 && w.t < 4.0) as u8 as f32);
            o.push(m.shielding() as f32);
            o.push((m.walk.len() > 0.05) as u8 as f32);
            o.push((m.man.build.height / MAN.height) as f32);
            debug_assert!(o.len() - k == 39);
            o.resize(k + 40, 0.0);
        }
        for a in w.actors.iter().filter(|a| a.mind.is_none()) {
            match a.geoms[0].shape {
                Shape::Capsule { ra, .. } => o.extend([0.0, ra as f32, 0.0, 0.0]),
                Shape::Block { half, .. } => o.extend([1.0, half.x as f32, half.y as f32, half.z as f32]),
            }
            v(o, a.body.p[0]);
            q(o, a.body.r[0]);
        }
        for s in &w.solids {
            match s.placed() {
                Placed::Block { at, rot, half } => {
                    o.extend([0.0, half.x as f32, half.y as f32, half.z as f32, 0.0]);
                    v(o, at);
                    q(o, rot);
                }
                Placed::Capsule { a, b, ra, .. } => {
                    o.extend([1.0, ra as f32, (b - a).len() as f32, 0.0, 0.0]);
                    v(o, (a + b) * 0.5);
                    q(o, Q::arc(Z, (b - a).unit()));
                }
            }
            o.push(s.tint as f32);
        }
        for (p, f) in self.marks.drain(..) {
            v(o, p);
            o.push(f);
        }
    }

    /// Ближайший человек на луче: кто, звено, точка, расстояние.
    fn pick(&self, o: V3, d: V3) -> Option<(usize, usize, V3, f64)> {
        let w = &self.stage.world;
        let wall = w.solids.iter().filter_map(|s| reflex::shape::ray(o, d, &s.placed())).map(|x| x.0).fold(1e9, f64::min);
        let mut best: Option<(usize, usize, V3, f64)> = None;
        for (i, a) in w.actors.iter().enumerate() {
            if a.mind.is_none() {
                continue;
            }
            for g in &a.geoms {
                // Палец толще луча.
                let Placed::Capsule { a: p, b: q, ra, rb } = g.shape.place(a.body.p[g.link], a.body.r[g.link]) else { continue };
                let fat = Placed::Capsule { a: p, b: q, ra: ra + 0.03, rb: rb + 0.03 };
                if let Some((t, _)) = reflex::shape::ray(o, d, &fat)
                    && t < wall + 0.1
                    && best.is_none_or(|b| t < b.3)
                {
                    best = Some((i, g.link, o + d * t, t));
                }
            }
        }
        best
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn init(kind: u32, seed: u32) {
    with(|a| {
        let (power, drunk, stubborn) = (a.power, a.drunk, a.stubborn);
        *a = App { power, drunk, stubborn, ..App::new(kind as usize, seed as u64) };
        a.apply();
        a.write();
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn tick(dt: f64) -> *const f32 {
    with(|a| {
        a.tick(dt);
        a.out.as_ptr()
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn size() -> u32 {
    with(|a| a.out.len() as u32)
}

/// 0 — сила, 1 — опьянение, 2 — вставать самому, 3 — наклон палубы вправо, 4 — вперёд, 5 — своя качка.
#[unsafe(no_mangle)]
pub extern "C" fn set(what: u32, x: f64) {
    with(|a| {
        match what {
            0 => a.power = x,
            1 => a.drunk = x,
            2 => a.stubborn = x > 0.5,
            3 => a.stage.tilt[0] = x,
            4 => a.stage.tilt[1] = x,
            _ => a.stage.swell = x,
        }
        a.apply();
    });
}

/// Взяться за тело пальцем. Возвращает расстояние до точки или −1.
#[unsafe(no_mangle)]
pub extern "C" fn grab(ox: f64, oy: f64, oz: f64, dx: f64, dy: f64, dz: f64) -> f64 {
    with(|a| {
        let Some((i, l, p, t)) = a.pick(v3(ox, oy, oz), v3(dx, dy, dz)) else { return -1.0 };
        let b = &a.stage.world.actors[i].body;
        let local = b.r[l].inv_rot(p - b.p[l]);
        a.stage.world.pins.push(Pin { actor: i, link: l, local, to: Hold::World, at: p, force: 700.0, hz: 2.6, pull: ZERO, tag: FINGER });
        a.finger = Some((i, t));
        t
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn drag(x: f64, y: f64, z: f64) {
    with(|a| {
        for p in a.stage.world.pins.iter_mut().filter(|p| p.tag == FINGER) {
            p.at = v3(x, y, z);
        }
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn drop_() {
    with(|a| {
        a.stage.world.pins.retain(|p| p.tag != FINGER);
        a.finger = None;
    });
}

/// Ткнуть вдоль луча: толчок импульсом j, пуля (bullet = 1) ранит, ладонь только толкает.
#[unsafe(no_mangle)]
pub extern "C" fn poke(ox: f64, oy: f64, oz: f64, dx: f64, dy: f64, dz: f64, j: f64, bullet: u32) -> u32 {
    with(|a| {
        let d = v3(dx, dy, dz);
        let Some((i, l, p, _)) = a.pick(v3(ox, oy, oz), d) else { return 0 };
        a.marks.push((p, j as f32));
        if bullet == 1 {
            a.stage.world.hit(i, l, p, d * j);
        } else {
            // Ладонь давит на торс, а не щёлкает по пальцу.
            let l = if [WRIST[0], WRIST[1], ELBOW[0], ELBOW[1], HEAD, NECK].contains(&l) { CHEST } else { l };
            let b = &mut a.stage.world.actors[i].body;
            b.impulse(l, p, (d + Z * 0.05).unit() * j);
        }
        1
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn throw(ox: f64, oy: f64, oz: f64, dx: f64, dy: f64, dz: f64, speed: f64, r: f64, mass: f64) {
    with(|a| {
        a.stage.throw(v3(ox, oy, oz), v3(dx, dy, dz) * speed, r, mass);
    });
}

/// Идти туда, куда ткнули на полу. Возвращает 1, если там есть пол.
#[unsafe(no_mangle)]
pub extern "C" fn walk(ox: f64, oy: f64, oz: f64, dx: f64, dy: f64, dz: f64) -> u32 {
    with(|a| {
        let (o, d) = (v3(ox, oy, oz), v3(dx, dy, dz));
        let hit = a.stage.world.solids.iter().filter_map(|s| reflex::shape::ray(o, d, &s.placed())).min_by(|x, y| x.0.total_cmp(&y.0));
        let Some((t, n)) = hit else { return 0 };
        if n.z < 0.5 {
            return 0;
        }
        let p = o + d * t;
        a.goal = Some(p);
        a.marks.push((p, 0.0));
        1
    })
}
