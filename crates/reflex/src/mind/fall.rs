//! Падение: подставить руки, спрятать голову, смягчить удар. И полёт, и лежание.

use super::upper::Arm;
use super::*;

/// Когда точка на высоте z со скоростью vz встретит пол.
fn landing(z: f64, vz: f64, g: f64) -> f64 {
    (vz + (vz * vz + 2.0 * g * z.max(0.0)).sqrt()) / g
}

impl Mind {
    /// Руки к месту удара. Чем ближе пол, тем сильнее защита перевешивает всё остальное.
    pub(super) fn brace_arms(&mut self, b: &Body, h: f64) -> [Option<Arm>; 2] {
        // Решает по тому, что дошло; куда тянуться, знает точно: своё плечо мозг чувствует и в падении.
        let (chest, _, v) = self.seen.chest;
        let high = chest.z - self.sense.below;
        let t = landing(high - 0.35, v.z, if self.act == Act::Air { G } else { 7.0 });
        // Руки идут вниз ещё до падения — как только стало ясно, что ногами уже не поймать.
        let doomed = match self.act {
            Act::Fall | Act::Air => 1.0,
            Act::Step => smooth(0.22, 0.45, self.sense.lost) * smooth(0.15, 0.45, self.sense.tilt),
            _ => 0.0,
        };
        // Страшно, когда пол близко и тело к нему летит, а не когда просто наклонился.
        let want = doomed * smooth(0.80, 0.35, t) * smooth(0.15, 0.9, -v.z + self.sense.tilt * 0.8);
        self.brace += (want - self.brace) * (1.0 - (-h / if want > self.brace { 0.05 } else { 0.25 }).exp());
        if self.brace < 0.02 {
            return [None; 2];
        }
        let r = b.r[CHEST];
        let (fwd, right) = (r.rot(Y), r.rot(X));
        // Куда валится: по скорости, а если она мала — по наклону груди.
        let dir = (v.flat() + r.rot(Z).flat() * 1.2).unit_or(fwd.flat().unit_or(Y));
        let back = dir.dot(fwd.flat().unit_or(Y)) < -0.3 || fwd.z > 0.55;
        [0, 1].map(|i| {
            let s = b.p[SHOULDER[i]];
            let hit = s + v * t.min(0.6);
            let side = (right * SIDE[i]).flat();
            let at = (hit + dir * if back { 0.06 } else { 0.16 } + side * if back { 0.30 } else { 0.14 }).with_z(self.sense.below + 0.05);
            let pole = if back { -fwd * 0.5 + right * (SIDE[i] * 0.8) } else { right * (SIDE[i] * 0.8) + r.rot(Z) * 0.25 - fwd * 0.2 };
            // Локоть не запирать: рука должна сложиться, а не сломаться.
            let d = at - s;
            let at = s + d.cap(0.90 * self.man.arm());
            let mut a = self.reach_arm(b, i, at, pole, 95.0);
            a.wrist = self.palm_on(b, i, Z, if back { side - dir * 0.3 } else { dir + side * 0.25 });
            Some(a)
        })
    }

    /// Ноги, которые уже не догонят: согнуть, чтобы сложиться, а не упасть столбом.
    pub(super) fn tumble(&mut self, out: &mut Limb) {
        let fwd = self.seen.chest.1.rot(Y);
        let back = smooth(-0.2, 0.6, fwd.z);
        for i in 0..2 {
            let sway = 0.18 * (self.sway[i] - 3.1).signum();
            let (flex, knee) = (mix(0.25, 0.95, back) + sway, mix(0.55, 1.15, back) + sway);
            out.drive[HIP[i]] = Drive { q: Q::about(X, flex).mul(Q::about(Y, -SIDE[i] * 0.16)), k: 75.0, d: 9.0, ..Drive::default() };
            out.drive[KNEE[i]] = Drive { angle: knee, k: 50.0, d: 5.0, ..Drive::default() };
            out.drive[ANKLE[i]] = Drive { q: Q::about(X, -0.2), k: 14.0, d: 1.2, ..Drive::default() };
            out.drive[TOE[i]] = Drive { k: 6.0, d: 0.4, ..Drive::default() };
        }
        self.lean = self.lean * 0.97;
    }

    /// Полёт: сначала искать опору ногами и руками, перед полом — собраться и подставить ноги.
    pub(super) fn fly(&mut self, b: &Body, out: &mut Limb) {
        let feet = (b.p[ANKLE[0]].z + b.p[ANKLE[1]].z) * 0.5 - self.man.sole - self.sense.below;
        let t = landing(feet, self.sense.vel.z, G);
        let ready = smooth(0.50, 0.22, t) * smooth(1.6, 0.9, self.sense.tilt);
        for i in 0..2 {
            let a = self.time * 7.5 + if i == 0 { 0.0 } else { std::f64::consts::PI } + self.sway[2];
            let pedal = (0.45 + 0.50 * a.sin(), 0.85 + 0.55 * (a + 1.1).sin());
            // Стопы — под центр масс с учётом сноса; колени мягкие.
            let hip = b.at(PELVIS, v3(SIDE[i] * self.man.hip, 0.0, 0.0));
            let (_, r) = self.forward();
            let under = (self.sense.com + self.sense.vel.flat() * 0.10 + r * (SIDE[i] * 0.13)).flat();
            let to = under.with_z(hip.z - 0.93 * self.man.leg());
            let (q, bend, _, _) = leg_ik(&self.man, hip, b.r[PELVIS], to, Q::about(Z, self.sense.yaw), b.r[PELVIS].rot(Y));
            let loose = Q::about(X, pedal.0).mul(Q::about(Y, -SIDE[i] * 0.14));
            out.drive[HIP[i]] = Drive { q: loose.slerp(q, ready), k: mix(70.0, 320.0, ready), d: mix(8.0, 26.0, ready), ..Drive::default() };
            out.drive[KNEE[i]] = Drive { angle: mix(pedal.1, bend, ready), k: mix(45.0, 230.0, ready), d: mix(5.0, 16.0, ready), ..Drive::default() };
            let flat = b.r[KNEE[i]].conj().mul(Q::about(Z, self.sense.yaw).mul(Q::about(X, -0.12)));
            out.drive[ANKLE[i]] = Drive { q: flat, k: 40.0, d: 3.0, ..Drive::default() };
            out.drive[TOE[i]] = Drive { k: 8.0, d: 0.4, ..Drive::default() };
        }
        self.lean = self.lean * 0.98;
    }

    /// Лежит: мышцы отпущены, но не мертвы.
    pub(super) fn lie(&mut self, b: &Body, out: &mut Limb) {
        let pain = self.wounds.iter().map(|w| w.ache()).fold(0.0, f64::max);
        let squirm = 0.10 + 0.5 * pain;
        let fwd = b.r[CHEST].rot(Y);
        let back = smooth(-0.2, 0.6, fwd.z);
        for i in 0..2 {
            let a = (self.time * (0.9 + 1.6 * pain) + self.sway[i]).sin() * squirm;
            out.drive[HIP[i]] =
                Drive { q: Q::about(X, mix(0.15, 0.45, back) + 0.6 * pain + 0.5 * a).mul(Q::about(Y, -SIDE[i] * 0.18)), k: 22.0 + 50.0 * pain, d: 5.0, ..Drive::default() };
            out.drive[KNEE[i]] = Drive { angle: 0.35 + 0.5 * back + 0.8 * pain + a, k: 16.0 + 40.0 * pain, d: 3.5, ..Drive::default() };
            out.drive[ANKLE[i]] = Drive { q: Q::about(X, -0.25), k: 6.0, d: 0.8, ..Drive::default() };
            out.drive[TOE[i]] = Drive { k: 4.0, d: 0.3, ..Drive::default() };
        }
        self.lean = ZERO;
    }
}
