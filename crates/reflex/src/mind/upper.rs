//! Спина, голова и руки.

use super::support::*;
use super::*;

/// Чего хочет рука: плечо, локоть, кисть и насколько крепко.
#[derive(Copy, Clone, Debug)]
pub(super) struct Arm {
    pub shoulder: Q,
    pub elbow: f64,
    pub wrist: Q,
    pub k: f64,
}

impl Arm {
    fn toward(self, o: Arm, t: f64) -> Arm {
        if t <= 0.0 {
            return self;
        }
        Arm { shoulder: self.shoulder.slerp(o.shoulder, t), elbow: mix(self.elbow, o.elbow, t), wrist: self.wrist.slerp(o.wrist, t), k: mix(self.k, o.k, t) }
    }
}

impl Mind {
    /// Рука тянется запястьем в точку мира. pole — куда смотрит локоть.
    pub(super) fn reach_arm(&self, b: &Body, i: usize, at: V3, pole: V3, k: f64) -> Arm {
        let (q, e) = arm_ik(&self.man, b.p[SHOULDER[i]], b.r[CHEST], at, pole);
        Arm { shoulder: q, elbow: e, wrist: Q::ID, k }
    }

    /// Кисть ладонью к поверхности с нормалью n, пальцы вдоль dir.
    pub(super) fn palm_on(&self, b: &Body, i: usize, n: V3, dir: V3) -> Q {
        let z = -(dir - n * dir.dot(n)).unit_or(Y);
        let x = n * SIDE[i];
        b.r[ELBOW[i]].conj().mul(Q::from_mat(&M3::from_cols(x, z.cross(x), z)))
    }

    pub(super) fn trunk(&mut self, b: &Body, h: f64, out: &mut Limb) {
        let g = &self.genes;
        let yaw = self.sense.yaw;
        let local = Q::about(Z, -yaw).rot(self.lean);
        let mut bend = Q::exp(Z.cross(local) * 0.35);
        let (mut k, mut d) = (g.spine_k, g.spine_d);
        let chest = b.r[CHEST];
        let fwd = chest.rot(Y);
        let low = matches!(self.act, Act::Fall | Act::Air | Act::Down) && !(self.act == Act::Fall && self.staggering());
        // Вдох и выдох видны, только когда тело спокойно; после нагрузки дышат чаще.
        let breath = (self.time * 1.5 + self.sway[1]).sin() * 0.012;
        if low {
            // Спиной вниз — свернуться и спрятать затылок, лицом вниз — держать спину.
            let back = smooth(0.1, 0.8, fwd.z);
            let curl = 0.34 * back - 0.05 * smooth(0.1, 0.8, -fwd.z);
            bend = Q::about(X, -curl);
            k = if self.act == Act::Down { 90.0 } else { mix(140.0, 260.0, self.brace) };
            d = 16.0;
        }
        if let Some(r) = &self.rise {
            bend = Q::about(X, -r.curl);
            k *= 0.8;
        }
        // Боль сгибает к ране.
        let f = chest.inv_rot(self.flinch);
        bend = bend.mul(Q::exp(v3(-f.y, f.x, 0.0) * 0.5));
        for l in [SPINE, CHEST] {
            let dr = &mut out.drive[l];
            dr.q = bend.mul(Q::about(X, breath));
            dr.k = k;
            dr.d = d;
            if low {
                dr.ff = dr.ff * 0.0;
            }
        }
        // Голова держит горизонт и смотрит туда, где интересно или страшно.
        let mut gaze = Q::about(Z, yaw).rot(Y);
        let eye = b.at(HEAD, v3(0.0, 0.08, 0.05));
        if let Some(t) = self.look {
            gaze = (t - eye).unit_or(gaze);
        }
        if self.threat.0 > 0.2 {
            gaze = (self.threat.1 - eye).unit_or(gaze);
        }
        if self.panic > 0.4 && self.act != Act::Down {
            let to = self.sense.com + self.vf.flat() * 0.6;
            gaze = gaze.lerp((to.with_z(self.sense.floor) - eye).unit_or(gaze), 0.5 * self.panic).unit();
        }
        let side = Z.cross(-gaze).unit_or(chest.rot(X));
        let face = Q::from_mat(&M3::from_cols(side, side.cross(gaze).cross(side).unit(), side.cross(gaze)));
        let mut want = chest.conj().mul(face).log();
        let (mut hk, mut hd) = (1.0, 1.0);
        if low {
            let back = smooth(0.0, 0.7, fwd.z);
            let prone = smooth(0.0, 0.7, -fwd.z);
            want = v3(-0.85 * back + 0.75 * prone, 0.0, 0.35 * prone * (self.sway[0] - 3.1).signum());
            if self.act == Act::Down {
                (hk, hd) = (0.35, 0.8);
                want = want * 0.5;
            }
        }
        let want = want.cap(1.25);
        for (l, k, d) in [(NECK, 48.0, 4.2), (HEAD, 30.0, 2.4)] {
            out.drive[l].q = Q::exp(want * 0.46);
            out.drive[l].k = k * hk;
            out.drive[l].d = d * hd;
        }
        self.flinch = self.flinch * (1.0 - h / 0.45).max(0.0);
    }

    pub(super) fn arms(&mut self, w: &World, b: &Body, h: f64, out: &mut Limb) {
        let g = self.genes.clone();
        let (f, _) = self.forward();
        let miss = self.sense.xi - closest(&self.sense.hull, self.sense.xi);
        let want = if self.act == Act::Air { 1.0 } else { smooth(0.05, 0.25, miss.len()) };
        self.flail += (want - self.flail) * (1.0 - (-h / 0.12).exp());
        let dir = if miss.dot(f) >= 0.0 { -1.0 } else { 1.0 };
        self.phase += dir * g.flail * self.flail * h;
        let low = matches!(self.act, Act::Down);
        let fall = self.brace_arms(b, h);
        let stride = self.swing_arms(b);
        for i in 0..2 {
            let s = SIDE[i];
            let p = self.panic;
            let calm = Arm {
                shoulder: Q::about(X, 0.10 + stride[i]).mul(Q::about(Y, -s * 0.13)),
                elbow: 0.28 + 0.35 * stride[i].max(0.0),
                wrist: Q::ID,
                k: if stride[i] != 0.0 { 30.0 } else { 18.0 },
            };
            let spread = Arm { shoulder: Q::about(X, 0.25).mul(Q::about(Y, -s * (0.15 + g.arms_out * p))), elbow: 0.28 + 0.5 * p, wrist: Q::ID, k: g.arms_k };
            // Взмах: плечо описывает круг вперёд-вверх-назад.
            let a = self.phase + if i == 0 { 0.0 } else { 0.9 };
            let circle =
                Arm { shoulder: Q::about(X, 0.6 + 0.8 * a.cos()).mul(Q::about(Y, -s * (0.9 + 0.55 * a.sin()))), elbow: 0.5, wrist: Q::ID, k: g.arms_k };
            let mut q = calm.toward(spread, smooth(0.0, 0.5, p)).toward(circle, 0.65 * self.flail);
            if low {
                q = Arm { shoulder: Q::about(X, 0.35).mul(Q::about(Y, -s * 0.45)), elbow: 0.7, wrist: Q::ID, k: 9.0 };
            }
            if let Some(a) = self.shield_arm(b, i) {
                q = q.toward(a, self.threat.0);
            }
            if let Some((a, t)) = self.hold_wound(b, i) {
                q = q.toward(a, t);
            }
            if let Some(a) = fall[i] {
                q = q.toward(a, self.brace);
            }
            if let Some((a, t)) = self.grab_arm(w, b, i) {
                q = q.toward(a, t);
            }
            if let Some(a) = self.rise_arm(b, i) {
                q = a;
            }
            let (ff, k) = (if low || self.act == Act::Fall && self.brace > 0.5 { 0.3 } else { 1.0 }, q.k);
            let dr = &mut out.drive[SHOULDER[i]];
            (dr.q, dr.k, dr.d) = (q.shoulder, k, 1.9 + 0.065 * k);
            dr.ff = dr.ff * ff;
            let dr = &mut out.drive[ELBOW[i]];
            (dr.angle, dr.k, dr.d) = (q.elbow, 0.62 * k, 0.5 + 0.034 * k);
            dr.ff = dr.ff * ff;
            let dr = &mut out.drive[WRIST[i]];
            (dr.q, dr.k, dr.d) = (q.wrist, 2.5 + 0.11 * k, 0.15 + 0.005 * k);
            dr.ff = dr.ff * ff;
        }
    }

    /// Руки на ходу качаются в противофазе ногам.
    fn swing_arms(&self, b: &Body) -> [f64; 2] {
        if self.walk.len() < 0.05 || self.act == Act::Down {
            return [0.0; 2];
        }
        let (f, _) = self.forward();
        let d = (b.p[ANKLE[0]] - b.p[ANKLE[1]]).dot(f) * 0.75;
        [-d, d]
    }
}
