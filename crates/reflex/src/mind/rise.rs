//! Подъём. Единственное место, где телу помогают: пока оно не поставило под себя ногу, таз поддерживает
//! внешняя сила (`Mind::help`). В играх на Euphoria здесь включают записанную анимацию; тут позы
//! по-прежнему держат мышцы, а руки и стопы упираются в настоящий пол.

use super::upper::Arm;
use super::*;

#[derive(Clone, Debug)]
pub struct Rise {
    pub t: f64,
    pub high: f64,
    pub pitch: f64,
    pub curl: f64,
    pub done: bool,
    pub failed: bool,
    /// Нога, которая стоит впереди.
    lead: usize,
    at: V3,
    yaw: f64,
    /// Куда упёрлись руки и где стоят стопы.
    palm: [V3; 2],
    foot: [V3; 2],
    /// Наибольшая помощь, доля веса.
    lift: f64,
    /// Сколько уже топчется на месте, с.
    wait: f64,
}

impl Rise {
    fn feet(&self, t: f64) -> V3 {
        self.foot[0].lerp(self.foot[1], t)
    }
}

/// Собраться на четвереньки, перенести вес на стопы, выпрямиться, с.
const PLAN: [f64; 3] = [0.95, 1.50, 2.45];

impl Mind {
    /// Ход подъёма для замеров: время, ведущая нога, ожидание, высота.
    pub fn rising_now(&self) -> Option<(f64, usize, f64, f64)> {
        self.rise.as_ref().map(|r| (r.t, r.lead, r.wait, r.high))
    }

    pub(super) fn gather(&mut self, b: &Body) -> Rise {
        // Голова остаётся там же, где лежала: встаёт лицом туда, куда указывает спина.
        let up = b.r[CHEST].rot(Z).flat();
        let dir = up.unit_or(self.forward().0);
        let yaw = (-dir.x).atan2(dir.y);
        let lead = if b.p[KNEE[0]].dot(dir) > b.p[KNEE[1]].dot(dir) { 0 } else { 1 };
        Rise { t: 0.0, high: 0.4, pitch: 1.2, curl: 0.0, done: false, failed: false, lead, at: b.p[PELVIS].flat() + dir * 0.10, yaw, palm: [ZERO; 2], foot: [ZERO; 2], lift: 0.0, wait: 0.0 }
    }

    pub(super) fn rising(&mut self, w: &World, b: &Body, h: f64, out: &mut Limb) {
        let mut r = self.rise.take().unwrap();
        // Слабый встаёт медленнее.
        let pace = h * mix(0.55, 1.0, self.vigor()) * (1.0 - 0.35 * self.drunk);
        let t = r.t;
        let m = b.mass;
        let floor = self.sense.below;
        let face = Q::about(Z, r.yaw);
        let (f, right) = (face.rot(Y), face.rot(X));
        let knee = self.man.shin;
        let p = b.p[PELVIS];
        // Следующее движение начинается, когда удалось предыдущее: сначала четвереньки, потом вес на стопах.
        let prone = b.r[PELVIS].rot(Y).z < -0.45 && p.z - floor > 0.8 * knee;
        let over = self.foot.iter().all(|f| f.load > 60.0) && (p - r.feet(0.5)).dot(f) < 0.16;
        let stuck = !prone && (PLAN[0]..PLAN[0] + 0.1).contains(&t) || !over && (PLAN[1]..PLAN[1] + 0.1).contains(&t);
        r.wait += if stuck { h } else { 0.0 };
        if !stuck || r.wait > 0.45 {
            r.t += pace;
        }
        let a = smooth(0.15, PLAN[0], t);
        let s = smooth(PLAN[0], PLAN[1], t);
        let e = smooth(PLAN[1], PLAN[2], t);
        r.pitch = mix(mix(1.30, 1.00, s), 0.08, e);
        r.curl = mix(0.10, 0.18, s) * (1.0 - e);
        let tall = self.man.leg() + self.man.sole;
        r.high = floor + mix(mix(0.15, knee + 0.07, a), mix(knee + 0.16, tall * 0.985, e), s);
        let goal = Q::about(Z, r.yaw).mul(Q::about(X, -r.pitch));
        // С колен таз уходит назад и вверх, на стопы, которые уже стоят на носках.
        if t < PLAN[0] {
            for i in 0..2 {
                let lead = if i == r.lead { 0.10 } else { -0.03 };
                r.foot[i] = r.at + right * (SIDE[i] * (self.man.hip + 0.03)) - f * (knee * 0.86 - lead);
            }
        }
        let at = r.at.lerp(r.feet(0.5) - f * 0.13, s).lerp(r.feet(0.5) + f * 0.02, e);

        // Помощь тазу: поднять на четвереньки, перенести вес на стопы и отпустить, когда ноги взяли его сами.
        let help = mix(1.0, 0.30, smooth(PLAN[1], PLAN[1] + 0.5, t)) * (1.0 - smooth(PLAN[2] - 0.30, PLAN[2] + 0.1, t));
        // Не вышло с первого раза — в следующий помощь больше.
        r.lift = (0.85 + 0.15 * self.tries as f64).min(1.3) * help;
        let v = b.vel_at(PELVIS, p);
        let pull = (at.with_z(r.high) - p) * 42.0 - v * 11.0 + Z * (G * 0.62 * a);
        let fmax = r.lift * m * G;
        let turn = (goal.mul(b.r[PELVIS].conj()).log().cap(1.1) * 330.0 - b.wo[PELVIS] * 46.0).cap((260.0 + 60.0 * self.tries as f64) * help.max(0.15));
        self.help = ((pull * m).cap(fmax), turn);

        let plant = t > PLAN[1] + 0.02;
        if plant {
            // Стопы приняли вес: дальше поднимает тот же рефлекс равновесия, что держит стоящего.
            for f in &mut self.foot {
                if !f.stance {
                    *f = Foot { stance: true, trust: 0.0, to_n: Z, yaw: r.yaw, load: f.load, ..Foot::default() };
                }
                f.trust = (f.trust + h / 0.3).min(1.0);
            }
            self.heading = r.yaw;
            self.rise = Some(r);
            self.legs(w, b, h, out);
            r = self.rise.take().unwrap();
        } else {
            self.lean = ZERO;
            for i in 0..2 {
                let hip = b.at(PELVIS, v3(SIDE[i] * self.man.hip, 0.0, 0.0));
                // Носок подвёрнут, пятка опускается, когда таз приходит на стопы.
                let heel = mix(1.25, 0.0, smooth(0.35, 1.0, s));
                let tuck = self.man.foot * 0.48 * heel.sin() - self.man.sole * (1.0 - heel.cos());
                let under = w.ground(r.foot[i], p.z.max(floor + 0.3)).map_or(floor, |g| g.0).max(floor - 0.45);
                let to = r.foot[i].with_z(under + self.man.sole + tuck.max(0.0) * 0.75);
                let foot = face.mul(Q::about(X, -heel));
                let (q, bend, _, _) = leg_ik(&self.man, hip, b.r[PELVIS], to, foot, f + right * (SIDE[i] * 0.25) - Z * ((1.0 - s) * 0.8));
                let k = mix(90.0, 320.0, a);
                out.drive[HIP[i]] = Drive { q, k, d: 0.08 * k, ..Drive::default() };
                out.drive[KNEE[i]] = Drive { angle: bend, k: 0.6 * k, d: 0.05 * k, ..Drive::default() };
                out.drive[ANKLE[i]] = Drive { q: b.r[KNEE[i]].conj().mul(foot), k: 45.0, d: 3.0, ..Drive::default() };
                out.drive[TOE[i]] = Drive { angle: (0.8 * heel).min(0.9), k: 10.0, d: 0.5, ..Drive::default() };
            }
        }
        for i in 0..2 {
            let s0 = b.p[SHOULDER[i]];
            let at = s0.flat() + f * 0.06 + right * (SIDE[i] * 0.06);
            r.palm[i] = at.with_z(w.ground(at, s0.z).map_or(floor, |g| g.0).max(floor - 0.45) + 0.06);
        }
        // Ноги под телом и почти прямые — дальше это обычное равновесие, с правом шагнуть.
        let tall_enough = self.sense.high > if self.sense.margin < 0.0 { 0.70 } else { 0.80 };
        if t > PLAN[1] + 0.25 && tall_enough && self.sense.tilt < 0.85 {
            r.done = true;
            self.panic = self.panic.max(0.25);
            self.hopeless = -0.35;
            self.need = self.genes.react;
            self.rest = 0.0;
        }
        r.failed = t > PLAN[2] + 1.2;
        self.rise = Some(r);
    }

    pub(super) fn rise_arm(&self, b: &Body, i: usize) -> Option<Arm> {
        let r = self.rise.as_ref()?;
        let chest = b.r[CHEST];
        let pole = chest.rot(X) * (SIDE[i] * 0.5) - chest.rot(Z) * 0.6;
        let s = smooth(PLAN[0], PLAN[1], r.t);
        let e = smooth(PLAN[1] + 0.15, PLAN[2], r.t);
        let mut a = self.reach_arm(b, i, r.palm[i], pole, 120.0);
        a.wrist = self.palm_on(b, i, Z, Q::about(Z, r.yaw).rot(Y));
        // Рука со стороны ведущей ноги переходит на колено.
        if i == r.lead {
            let k = b.p[KNEE[i]] + b.r[HIP[i]].rot(v3(0.0, 0.07, 0.06));
            let mut on = self.reach_arm(b, i, k, pole, 70.0);
            on.wrist = self.palm_on(b, i, b.r[HIP[i]].rot(Y), -b.r[HIP[i]].rot(Z));
            a = Arm { shoulder: a.shoulder.slerp(on.shoulder, s), elbow: mix(a.elbow, on.elbow, s), wrist: a.wrist.slerp(on.wrist, s), k: mix(a.k, on.k, s) };
        }
        let down = Arm { shoulder: Q::about(X, 0.15).mul(Q::about(Y, -SIDE[i] * 0.2)), elbow: 0.4, wrist: Q::ID, k: 30.0 };
        Some(Arm { shoulder: a.shoulder.slerp(down.shoulder, e), elbow: mix(a.elbow, down.elbow, e), wrist: a.wrist.slerp(down.wrist, e), k: mix(a.k, down.k, e) })
    }
}
