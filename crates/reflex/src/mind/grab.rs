//! Хват: теряя опору, тело ищет, за что уцепиться, — край, перила, соседа.

use super::upper::Arm;
use super::*;

#[derive(Copy, Clone, Debug, Default)]
pub struct Grasp {
    /// Метка связи, если рука держится.
    pub pin: Option<u32>,
    /// Куда тянется.
    pub to: Option<(Hold3, V3)>,
    /// Усталость хвата и пауза после срыва.
    pub tired: f64,
    pub idle: f64,
    pub held: f64,
}

/// Опора хвата без привязки к миру (Hold со значением по умолчанию).
#[derive(Copy, Clone, Debug, PartialEq, Default)]
pub struct Hold3(pub u32, pub u32, pub u32);

impl Hold3 {
    fn of(h: Hold) -> Hold3 {
        match h {
            Hold::World => Hold3(0, 0, 0),
            Hold::Solid(i) => Hold3(1, i as u32, 0),
            Hold::Actor(i, l) => Hold3(2, i as u32, l as u32),
        }
    }
    fn back(self) -> Hold {
        match self.0 {
            1 => Hold::Solid(self.1 as usize),
            2 => Hold::Actor(self.1 as usize, self.2 as usize),
            _ => Hold::World,
        }
    }
}

/// Ближайшее место на среде, за которое можно взяться: край ящика или перила.
fn edge(w: &World, x: V3, reach: f64) -> Option<(Hold, V3, f64)> {
    let mut best: Option<(Hold, V3, f64)> = None;
    for (i, s) in w.solids.iter().enumerate() {
        if !s.grip {
            continue;
        }
        let mut seg = |a: V3, b: V3, lift: f64| {
            let d = b - a;
            let t = ((x - a).dot(d) / d.len2().max(1e-9)).clamp(0.03, 0.97);
            let q = a + d * t;
            let l = (q - x).len();
            if l < reach && best.is_none_or(|b| l < b.2) {
                best = Some((Hold::Solid(i), q + Z * lift, l));
            }
        };
        match s.placed() {
            crate::shape::Placed::Capsule { a, b, .. } => seg(a, b, 0.0),
            crate::shape::Placed::Block { at, rot, half } => {
                for (sx, sy, ex, ey) in [(-1.0, -1.0, 1.0, -1.0), (1.0, -1.0, 1.0, 1.0), (1.0, 1.0, -1.0, 1.0), (-1.0, 1.0, -1.0, -1.0)] {
                    let p = |x: f64, y: f64| at + rot.rot(v3(half.x * x, half.y * y, half.z));
                    seg(p(sx, sy), p(ex, ey), 0.01);
                }
            }
        }
    }
    best
}

impl Mind {
    const HAND: V3 = v3(0.0, 0.0, -0.085);

    pub(super) fn hands(&mut self, w: &mut World, me: usize, h: f64) {
        let b = &w.actors[me].body;
        let scared = self.panic > 0.55 && self.sense.margin < -0.02 || matches!(self.act, Act::Fall | Act::Air);
        let awake = self.vigor() > 0.35;
        let mut drop = vec![];
        let mut take = vec![];
        for i in 0..2 {
            let mut g = self.grasp[i];
            let hand = b.at(WRIST[i], Self::HAND);
            let weak = self.hurt[WRIST[i]];
            if let Some(tag) = g.pin {
                g.held += h;
                let Some(p) = w.pins.iter().find(|p| p.tag == tag) else {
                    g = Grasp { idle: 0.4, ..Grasp::default() };
                    self.grasp[i] = g;
                    continue;
                };
                let load = p.pull.len();
                // Чем тяжелее висеть, тем быстрее сдают пальцы.
                g.tired += h * (0.06 + 1.5 * (load / 420.0 - 0.55).max(0.0).powi(2));
                let steady = matches!(self.act, Act::Stand) && self.panic < 0.25 && self.sense.margin > 0.03;
                let bored = steady && g.held > 1.1;
                let lying = matches!(self.act, Act::Down | Act::Rise);
                if g.tired > 1.0 || weak > 0.5 || !awake || bored || lying {
                    drop.push(tag);
                    g = Grasp { idle: if bored { 0.8 } else { 1.2 }, ..Grasp::default() };
                }
            } else {
                g.idle = (g.idle - h).max(0.0);
                g.to = None;
                if scared && awake && g.idle <= 0.0 && weak < 0.5 {
                    let s = b.p[SHOULDER[i]] + b.vel_at(CHEST, b.p[SHOULDER[i]]) * 0.12;
                    let reach = self.man.arm() + 0.16;
                    let mut best = edge(w, s, reach);
                    // Сосед тоже годится, если падаешь всерьёз.
                    if matches!(self.act, Act::Fall) || self.sense.lost > 0.12 {
                        for (k, a) in w.actors.iter().enumerate() {
                            if k == me || a.mind.as_ref().is_none_or(|m| matches!(m.act, Act::Down | Act::Fall)) {
                                continue;
                            }
                            for l in [SHOULDER[0], SHOULDER[1], ELBOW[0], ELBOW[1]] {
                                let q = a.body.c[l];
                                let d = (q - s).len();
                                if d < reach && best.is_none_or(|x| d < x.2) {
                                    best = Some((Hold::Actor(k, l), q, d));
                                }
                            }
                        }
                    }
                    if let Some((to, q, _)) = best {
                        // За спиной не нащупать.
                        let seen = (q - b.c[CHEST]).unit().dot(b.r[CHEST].rot(Y)) > -0.55;
                        if seen {
                            g.to = Some((Hold3::of(to), q));
                            if (hand - q).len() < 0.085 {
                                take.push((i, to, q));
                            }
                        }
                    }
                }
            }
            self.grasp[i] = g;
        }
        w.pins.retain(|p| !drop.contains(&p.tag));
        for (i, to, q) in take {
            let at = match to {
                Hold::World => q,
                Hold::Solid(s) => w.solids[s].rot.inv_rot(q - w.solids[s].pos),
                Hold::Actor(a, l) => w.actors[a].body.r[l].inv_rot(q - w.actors[a].body.p[l]),
            };
            let tag = (me as u32 + 1) * 16 + i as u32;
            w.pins.retain(|p| p.tag != tag);
            w.pins.push(Pin { actor: me, link: WRIST[i], local: Self::HAND, to, at, force: 620.0 * self.man.build.power * self.vigor(), hz: 9.0, pull: ZERO, tag });
            self.grasp[i] = Grasp { pin: Some(tag), to: Some((Hold3::of(to), at)), ..Grasp::default() };
        }
    }

    pub(super) fn grab_arm(&self, w: &World, b: &Body, i: usize) -> Option<(Arm, f64)> {
        let g = &self.grasp[i];
        let (to, q) = g.to?;
        let chest = b.r[CHEST];
        let pole = chest.rot(X) * (SIDE[i] * 0.7) - chest.rot(Z) * 0.6 - chest.rot(Y) * 0.3;
        let s = b.p[SHOULDER[i]];
        if g.pin.is_some() {
            let (x, _) = w.hold_at(to.back(), q);
            // Держится — и подтягивает себя к опоре: цель руки ближе, чем рука сейчас.
            let d = s - x;
            let keep = if self.act == Act::Air { 0.80 } else { 0.62 } * self.man.arm();
            let at = s - d.unit() * d.len().min(keep.max(d.len() - 0.16));
            let mut a = self.reach_arm(b, i, at, pole, 110.0);
            a.wrist = Q::ID;
            a.k = mix(110.0, 60.0, self.hurt[SHOULDER[i]]);
            return Some((a, 1.0));
        }
        let back = (s - q).unit_or(Z);
        Some((self.reach_arm(b, i, q + back * 0.07, pole, 90.0), 0.95))
    }
}
