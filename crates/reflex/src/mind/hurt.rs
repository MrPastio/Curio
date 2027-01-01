//! Боль: вздрогнуть, ослабеть там, куда попали, схватиться за рану. И заметить то, что летит в лицо.

use super::upper::Arm;
use super::*;

#[derive(Copy, Clone, Debug)]
pub struct Wound {
    pub link: usize,
    pub local: V3,
    pub t: f64,
    pub power: f64,
    /// Рука, которая зажимает рану.
    pub hand: usize,
}

impl Wound {
    /// Насколько болит сейчас.
    pub fn ache(&self) -> f64 {
        self.power * smooth(6.0, 0.4, self.t)
    }
}

impl Mind {
    /// Удар: импульс j, Н·с, в точке мира at.
    pub fn strike(&mut self, b: &Body, link: usize, at: V3, j: V3) {
        let p = j.len();
        let power = smooth(1.0, 26.0, p);
        let bone = match link {
            HEAD | NECK => 1.8,
            PELVIS | SPINE | CHEST => 1.0,
            _ => 0.45,
        };
        self.health = (self.health - 0.16 * power * bone).max(0.0);
        if link == HEAD {
            self.wake = (self.wake - 1.5 * power).max(0.0);
        }
        let mut fold = ZERO;
        // Нога или рука ниже места попадания на время отказывает.
        let leg = [0, 1].iter().find(|&&i| [HIP[i], KNEE[i], ANKLE[i], TOE[i]].contains(&link)).copied();
        let arm = [0, 1].iter().find(|&&i| [SHOULDER[i], ELBOW[i], WRIST[i]].contains(&link)).copied();
        if let Some(i) = leg {
            for l in [HIP[i], KNEE[i], ANKLE[i]] {
                self.hurt[l] = (self.hurt[l] + 1.9 * power * if l == link || l == KNEE[i] { 1.0 } else { 0.7 }).min(0.93);
            }
            self.foot[i].trust *= 1.0 - power;
            // Тело оседает на подбитую сторону.
            fold += b.r[PELVIS].rot(X).flat() * (SIDE[i] * 0.9 * power);
        }
        if let Some(i) = arm {
            for l in [SHOULDER[i], ELBOW[i], WRIST[i]] {
                self.hurt[l] = (self.hurt[l] + 1.1 * power).min(0.95);
            }
        }
        // Тело складывается вокруг места удара.
        let d = j.flat().unit_or(ZERO);
        let low = matches!(link, PELVIS | SPINE);
        fold += d * (power * if low { -1.1 } else { 0.5 });
        // Кость подкашивается сразу, а вздрагивает тело, когда боль дойдёт до спинного мозга и обратно.
        self.later.push((self.time + 2.0 * self.nerve.spinal, fold, 0.5 * power));
        let local = b.r[link].inv_rot(at - b.p[link]);
        let hand = match (arm, leg) {
            (Some(i), _) => 1 - i,
            (_, Some(i)) => i,
            _ => ((b.p[WRIST[0]] - at).len() > (b.p[WRIST[1]] - at).len()) as usize,
        };
        if power > 0.12 {
            self.wounds.retain(|w| w.hand != hand);
            self.wounds.push(Wound { link, local, t: 0.0, power, hand });
        }
    }

    pub(super) fn ache(&mut self, w: &World, me: usize, h: f64) {
        for (_, fold, fear) in self.later.extract_if(.., |x| x.0 <= self.time) {
            self.flinch = (self.flinch + fold).cap(1.3);
            self.panic = self.panic.max(fear);
        }
        for x in &mut self.wounds {
            x.t += h;
        }
        self.wounds.retain(|w| w.t < 6.0);
        for x in &mut self.hurt {
            // Первая секунда — шок, дальше хромает.
            *x *= 1.0 - h / if *x > 0.5 { 1.6 } else { 5.0 };
        }
        self.wake = (self.wake + h * 0.22).min(1.0);
        // Дыхание возвращается, если не добивать.
        if self.health > 0.12 {
            self.health = (self.health + h * 0.03).min(1.0);
        }
        // Удары, которые пришли от среды: мяч, ящик, чужое плечо.
        let a = &w.actors[me];
        if matches!(self.act, Act::Stand | Act::Step) {
            for (l, (f, _)) in a.load.iter().enumerate() {
                if [ANKLE[0], ANKLE[1], TOE[0], TOE[1], WRIST[0], WRIST[1]].contains(&l) {
                    continue;
                }
                if f.len() > 900.0 {
                    let d = f.flat().unit_or(ZERO);
                    self.later.push((self.time + self.nerve.spinal, d * (f.len() * h * 0.02), 0.0));
                }
            }
        }
        // Что летит в меня?
        let b = &a.body;
        let chest = b.c[CHEST];
        let mut near = (0.0, ZERO);
        for (i, o) in w.actors.iter().enumerate() {
            if i == me || o.mind.is_some() {
                continue;
            }
            let (p, v) = (o.body.pos, o.body.com_vel() - b.com_vel());
            let d = chest - p;
            let close = v.dot(d.unit());
            if close < 2.5 {
                continue;
            }
            let t = d.len() / close;
            let miss = (d - v * t + Z * (0.5 * G * t * t)).len();
            // Сзади не видно.
            let seen = b.r[HEAD].rot(Y).dot(-d.unit()) > -0.25;
            if t < 0.7 && miss < 0.8 && seen {
                let k = smooth(0.7, 0.55, t) * self.vigor() * (1.0 - 0.7 * self.drunk);
                if k > near.0 {
                    near = (k, p);
                }
            }
        }
        // Увидел — ещё не закрылся: картинке нужно дойти до рук.
        self.sight.put(near);
        let near = *self.sight.ago(self.nerve.visual * (1.0 + 0.4 * self.drunk), h);
        let rate = if near.0 > self.threat.0 { 0.06 } else { 0.30 };
        self.threat.0 += (near.0 - self.threat.0) * (1.0 - (-h / rate).exp());
        if near.0 > 0.0 {
            self.threat.1 = near.1;
        }
    }

    /// Закрыться руками от летящего.
    pub(super) fn shield_arm(&self, b: &Body, i: usize) -> Option<Arm> {
        if self.threat.0 < 0.03 {
            return None;
        }
        let head = b.c[HEAD];
        let d = (self.threat.1 - head).unit_or(Y);
        let right = b.r[CHEST].rot(X);
        let at = head + d * 0.34 - Z * 0.10 + right * (SIDE[i] * 0.10);
        let mut a = self.reach_arm(b, i, at, right * (SIDE[i] * 0.6) - Z * 0.8, 70.0);
        a.wrist = self.palm_on(b, i, d, Z + right * (-SIDE[i] * 0.3));
        Some(a)
    }

    pub(super) fn hold_wound(&self, b: &Body, i: usize) -> Option<(Arm, f64)> {
        let w = self.wounds.iter().find(|w| w.hand == i)?;
        let t = smooth(0.10, 0.35, w.t) * smooth(5.0, 3.5, w.t) * smooth(0.05, 0.3, w.power);
        let at = b.at(w.link, w.local);
        let chest = b.r[CHEST];
        if (at - b.p[SHOULDER[i]]).len() > 1.15 * self.man.arm() {
            return None;
        }
        let out = (at - b.c[w.link]).unit_or(chest.rot(Y));
        // Запястье чуть в стороне, ладонь — на ране.
        let side = (b.p[SHOULDER[i]] - at).unit_or(Z);
        let wrist = at + out * 0.05 + side * 0.07;
        let mut a = self.reach_arm(b, i, wrist, chest.rot(X) * (SIDE[i] * 0.8) - chest.rot(Z) * 0.5 - chest.rot(Y) * 0.4, 48.0);
        a.wrist = self.palm_on(b, i, out, -side);
        Some((a, t * (1.0 - self.brace)))
    }
}
