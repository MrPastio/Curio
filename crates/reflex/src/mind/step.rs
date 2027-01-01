//! Шаг: куда поставить ногу, как её перенести и как стоять на том, что есть.

use super::support::*;
use super::*;

impl Mind {
    /// Куда поставить ногу `i`, если на это осталось `t` секунд. Возвращает место и то, насколько точка
    /// захвата уйдёт мимо даже после следующего шага другой ногой.
    pub(super) fn plan(&self, b: &Body, i: usize, t: f64) -> (V3, f64) {
        let (s, g) = (&self.sense, &self.genes);
        let (f, r) = self.forward();
        let j = 1 - i;
        let other = hull(&self.sole(b, j));
        let going = self.walk.len() > 0.05;
        let p = closest(&other, if going { self.roll() } else { s.xi });
        let grow = (s.omega * t).exp();
        let xi = p + (s.xi - p) * grow;
        let want = self.walk.flat();
        let stride = want * (g.calm / ((s.omega * g.calm).exp() - 1.0));
        let dir = (xi - p).unit_or(ZERO) * ((xi - p).len() * 2.0).min(1.0);
        let to = xi - stride + dir * g.beyond + r * (SIDE[i] * g.wide);
        let to = self.reach(i, b.p[ANKLE[j]], to, f, r, t, b.p[ANKLE[i]]);
        // Второй шаг с новой опоры.
        let (foot, base) = (self.man.foot, to + f * (0.12 * self.man.foot));
        let near = |c: V3, x: V3| {
            let d = x - c;
            let (a, l) = (d.dot(f).clamp(-0.25 * foot, 0.45 * foot), d.dot(r).clamp(-0.04, 0.04));
            c + f * a + r * l
        };
        let p2 = near(base.flat(), xi);
        let miss = (xi - p2).len();
        let t2 = g.quick;
        let xi2 = p2 + (xi - p2) * (s.omega * t2).exp();
        let to2 = self.reach(j, to, xi2 + r * (SIDE[j] * g.wide), f, r, t2 * 1.6, b.p[ANKLE[j]]);
        let miss2 = (xi2 - near((to2 + f * (0.12 * foot)).flat(), xi2)).len();
        (to, miss.min(miss2))
    }

    /// Работа ног: перенести, поставить, понять, не пора ли шагнуть ещё.
    pub(super) fn footwork(&mut self, w: &World, b: &Body, h: f64) {
        // После падения ноги снова под телом: они стоят там, где оказались.
        for i in 0..2 {
            if !self.foot[i].stance && self.swing != Some(i) {
                self.foot[i] = Foot { stance: true, trust: 0.3, to_n: Z, yaw: b.r[ANKLE[i]].yaw(), load: self.foot[i].load, air: self.foot[i].air, ..Foot::default() };
            }
        }
        let g = self.genes.clone();
        let (f, r) = self.forward();
        // Поверхность под целью может ехать.
        if let Some(i) = self.swing {
            let foot = &mut self.foot[i];
            if let Some(s) = w.solids.get(foot.solid) {
                let v = s.vel_at(foot.to) * h;
                foot.to += v;
                foot.from += v;
            }
            foot.t += h;
            // Чем дальше уходит точка захвата, тем быстрее шаг.
            let hurry = if self.walk.len() > 0.05 { mix(g.calm, g.quick, smooth(0.06, 0.25, self.sense.lost)) } else { mix(g.calm, g.quick, smooth(-0.02, -0.16, self.sense.margin)) };
            foot.dur = foot.dur.min(hurry.max(foot.t + 0.10)).max(foot.t.min(foot.dur));
            let left = foot.dur - foot.t;
            if left > 0.25 * foot.dur {
                let (to, lost) = self.plan(b, i, left.max(0.02));
                self.sense.lost = lost;
                let old = self.foot[i].to;
                let to = old.lerp(to, 0.25);
                self.aim(w, b, i, to);
            }
            let foot = &self.foot[i];
            let landed = foot.load > 40.0 && foot.t > 0.6 * foot.dur;
            if landed || foot.t > foot.dur + 0.22 {
                let foot = &mut self.foot[i];
                foot.stance = true;
                foot.trust = 0.15;
                self.swing = None;
                self.rest = 0.0;
                self.need = 0.0;
            }
        }
        for foot in &mut self.foot {
            foot.trust = if foot.stance { (foot.trust + h / 0.05).min(1.0) } else { (foot.trust - h / 0.03).max(0.0) };
        }
        self.rest += h;
        let s = &self.sense;
        if self.swing.is_none() && self.walk.len() > 0.05 && self.rest > 0.035 && self.act != Act::Fall {
            // Ходьба — то же падение с подхватом: нога, которая сзади, идёт вперёд.
            let d = self.walk.unit();
            let back = if (b.p[ANKLE[0]] - b.p[ANKLE[1]]).dot(d) < 0.0 { 0 } else { 1 };
            let (to, lost) = self.plan(b, back, g.calm);
            self.sense.lost = lost;
            self.start_step(w, b, back, to, g.calm);
        } else if self.swing.is_none() {
            self.need = if s.margin < g.margin { self.need + h } else { (self.need - h).max(0.0) };
            let urgent = s.margin < -0.06;
            if self.need > g.react || urgent && self.need > 0.3 * g.react {
                let mut best: Option<(f64, usize, V3, f64, f64)> = None;
                // Раненая нога держит плохо: шагать лучше ею, стоять на здоровой.
                let sore = [0, 1].map(|i| self.hurt[HIP[i]].max(self.hurt[KNEE[i]]));
                let total = (self.foot[0].load + self.foot[1].load).max(1.0);
                let t = mix(g.calm, g.quick, smooth(-0.01, -0.12, s.margin));
                for i in 0..2 {
                    let (to, lost) = self.plan(b, i, t);
                    let cross = (to - b.p[ANKLE[1 - i]]).dot(r) * SIDE[i] < 0.05;
                    let way = (to - b.p[ANKLE[i]]).flat().len();
                    let price = lost * 4.0 + g.unload * self.foot[i].load / total + g.short * way + if cross { g.cross } else { 0.0 } + 0.5 * sore[1 - i];
                    if best.is_none_or(|x| price < x.0) {
                        best = Some((price, i, to, t, lost));
                    }
                }
                let (_, i, to, t, lost) = best.unwrap();
                self.sense.lost = lost;
                self.start_step(w, b, i, to, t);
            } else if self.rest > 0.7 && s.margin > 0.02 && self.vf.len() < 0.12 {
                // Спокойно поправить стойку: ноги слишком широко, узко или вразнобой.
                let (pr, pl) = (b.p[ANKLE[0]], b.p[ANKLE[1]]);
                let d = (pr - pl).flat();
                let turn = wrap(self.heading - s.yaw);
                let bad = !(0.12..0.34).contains(&d.dot(r)) || d.dot(f).abs() > 0.14 || turn.abs() > 0.5;
                if bad {
                    let mid = (pr + pl) * 0.5;
                    let far = if (pr - s.com).flat().len() > (pl - s.com).flat().len() { 0 } else { 1 };
                    let to = mid + r * (SIDE[far] * 0.1);
                    self.start_step(w, b, far, to, g.calm);
                }
            }
        }
        self.act = if self.swing.is_some() { Act::Step } else { Act::Stand };
    }

    /// Куда давить стопой на ходу: под центр масс, а чтобы разогнаться — позади него.
    fn roll(&self) -> V3 {
        let s = &self.sense;
        (s.xi - self.walk / s.omega - (self.walk - self.vf.flat()) * 0.22).flat()
    }

    /// Ограничить шаг длиной ноги, скоростью переноса и тем, чтобы ноги не скрещивались.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn reach(&self, i: usize, other: V3, to: V3, f: V3, r: V3, t: f64, now: V3) -> V3 {
        let l = self.man.leg();
        let d = (to - other).flat();
        let (mut a, mut c) = (d.dot(f), d.dot(r) * SIDE[i]);
        // Накрест — только перед опорной ногой и недалеко: иначе стопы цепляются.
        if c < 0.13 {
            if c < 0.02 && a > -0.15 {
                c = c.max(-0.30 * l);
                a = a.max(0.24);
            } else {
                c = 0.13;
            }
        }
        c = c.min(0.95 * l);
        a = a.clamp(-0.85 * l, 1.0 * l);
        let k = (a / (1.0 * l)).hypot(c / (0.95 * l));
        if k > 1.0 {
            a /= k;
            c /= k;
        }
        let x = (other + f * a + r * (c * SIDE[i])).flat();
        let m = x - now.flat();
        now.flat() + m.cap(0.08 + 4.6 * t)
    }

    pub(super) fn start_step(&mut self, w: &World, b: &Body, i: usize, to: V3, dur: f64) {
        let p = b.p[ANKLE[i]];
        let f = &mut self.foot[i];
        *f = Foot { stance: false, trust: 0.0, from: p, from_rot: b.r[ANKLE[i]], to, to_n: Z, yaw: self.sense.yaw + wrap(self.heading - self.sense.yaw).clamp(-0.7, 0.7), t: 0.0, dur, lift: 0.0, prev: p, ..*f };
        self.swing = Some(i);
        self.steps += 1;
        self.rest = 0.0;
        self.aim(w, b, i, to);
    }

    /// Поставить цель на настоящую опору: ступень, край, наклон.
    pub(super) fn aim(&mut self, w: &World, b: &Body, i: usize, to: V3) {
        let (fw, r) = self.forward();
        let o = b.p[ANKLE[1 - i]];
        // Путь проходит там, где стоит другая нога?
        let side = |p: V3| (p - o).dot(r) * SIDE[i];
        let near = ((self.foot[i].from + to) * 0.5 - o).dot(fw);
        let round = if side(to) < 0.05 && side(self.foot[i].from) > 0.05 || side(to) > 0.05 && side(self.foot[i].from) < 0.05 { fw * (0.20 - near).clamp(0.0, 0.2) } else { ZERO };
        let top = self.sense.floor + 0.55;
        // В пустоту не наступают: отступить по пути к опорной ноге, пока под подошвой не найдётся пол.
        let firm = |q: V3| {
            let a = w.ground(q + fw * 0.10, top).map(|g| g.0);
            let c = w.ground(q - fw * 0.03, top).map(|g| g.0);
            matches!((a, c), (Some(a), Some(c)) if a > self.sense.floor - 0.45 && c > self.sense.floor - 0.45 && (a - c).abs() < 0.13)
        };
        let to = (0..9).map(|k| to.lerp(o.with_z(to.z) + r * (SIDE[i] * 0.16), k as f64 / 8.0)).find(|q| firm(*q)).unwrap_or(to);
        let g = w.ground(to, top);
        let f = &mut self.foot[i];
        let (z, n, s) = match g {
            Some((z, n, s)) if z > self.sense.floor - 0.6 => (z, n, s),
            _ => (self.sense.floor - 0.15, Z, 0),
        };
        f.to = v3(to.x, to.y, z);
        f.to_n = n;
        f.solid = s;
        f.round = round;
        // Поднять стопу над всем, что лежит на пути.
        let mut high: f64 = 0.0;
        for k in 1..6 {
            let q = f.from.lerp(f.to, k as f64 / 6.0);
            if let Some((z, ..)) = w.ground(q, top) {
                high = high.max(z - mix(f.from.z - self.man.sole, f.to.z, k as f64 / 6.0));
            }
        }
        let d = (f.to - f.from).flat().len();
        f.lift = f.lift.max((0.045 + 0.07 * d + high.max(0.0) * 1.15).min(0.5));
    }

    /// Мышцы ног: опорные держат вес и выравнивают таз, свободная несёт стопу к цели.
    pub(super) fn legs(&mut self, w: &World, b: &Body, h: f64, out: &mut Limb) {
        let g = self.genes.clone();
        let (f, r) = self.forward();
        let (c, xi, omega) = (self.sense.com, self.sense.xi, self.sense.omega);
        let m = b.mass;

        // Опорные точки обеих стоп.
        let mut holds = [Foothold { at: ZERO, n: Z, cap: 0.0 }; 8];
        let (mut mid, mut trust) = (ZERO, 0.0);
        for i in 0..2 {
            let sore = self.hurt[HIP[i]].max(self.hurt[KNEE[i]]).max(self.hurt[ANKLE[i]]);
            let t = self.foot[i].trust * self.foot[i].stance as u8 as f64 * (1.0 - sore);
            let pts = self.sole(b, i);
            for (k, p) in pts.into_iter().enumerate() {
                let firm = w.ground(p, p.z + 0.06).is_some_and(|g| p.z - g.0 < 0.07);
                holds[i * 4 + k] = Foothold { at: p, n: self.foot[i].to_n, cap: if firm { t * 1.6 * m * G } else { 0.0 } };
            }
            let c = b.at(ANKLE[i], v3(0.0, 0.17 * self.man.foot, -self.man.sole));
            mid += c * t;
            trust += t;
        }
        let mid = if trust > 0.01 { mid / trust } else { c };

        // Прогиб в поясе навстречу падению: торс крутится вперёд, таз уходит назад.
        let miss = xi - closest(&self.sense.hull, xi);
        let e = miss.cap(0.3);
        let want = self.walk * 0.06 + self.flinch * 0.5 + f * (e.dot(f) * g.bow).clamp(-0.25, 0.7) + r * (e.dot(r) * g.sidle).clamp(-0.35, 0.35);
        self.lean = self.lean.lerp(want, 1.0 - (-h / 0.06).exp());
        let sw = |k: usize, hz: f64| (self.time * hz * std::f64::consts::TAU + self.sway[k]).sin();
        let idle = 1.0 - self.panic;
        let calm = f * (0.006 * sw(0, 0.19) + 0.004 * sw(1, 0.43)) + r * (0.010 * sw(2, 0.13) + 0.004 * sw(3, 0.37));

        // Поворачиваться не быстрее, чем успевают ноги.
        let yaw = self.sense.yaw + wrap(self.heading - self.sense.yaw).clamp(-0.45, 0.45);
        let tilt = Q::exp(Z.cross(self.lean));
        let pelvis = tilt.mul(Q::about(Z, yaw));

        // Высота таза: почти прямые ноги, но не дальше, чем они достают.
        let leg = self.man.leg();
        let mut high = self.sense.floor + self.man.sole + leg * 0.988 - g.crouch * self.panic;
        for i in 0..2 {
            if self.foot[i].stance {
                let hip = b.at(PELVIS, v3(SIDE[i] * self.man.hip, 0.0, 0.0));
                let a = b.p[ANKLE[i]];
                let d = (hip - a).flat().len().min(0.9 * leg);
                high = high.min(a.z + ((0.99 * leg).powi(2) - d * d).sqrt());
            }
        }
        let (mut pelvis, mut high) = (pelvis, high);
        if let Some(r) = &self.rise {
            high = high.min(r.high);
            pelvis = Q::about(Z, yaw).mul(Q::about(X, -r.pitch));
        }
        let sore = (0..2).map(|i| self.hurt[KNEE[i]]).fold(0.0, f64::max);
        let high = high - 0.07 * sore;
        let dz = high - b.p[PELVIS].z;

        let err = pelvis.mul(b.r[PELVIS].conj()).log();
        let turn = err * g.upright - b.wo[PELVIS] * g.upright_d;

        let to = mid + calm * idle;
        // Просить у пола только то, что он может дать: давить можно лишь внутри опоры.
        let r0 = closest(&self.sense.hull, if self.walk.len() > 0.05 { self.roll() } else { xi + (xi - to.flat()) * g.hold });
        let mut force = (c.flat() - r0) * (omega * omega) * smooth(0.25, 0.6, self.sense.high);
        force.z = (G + g.lift * dz - g.lift_d * self.sense.vel.z).clamp(0.25 * G, 2.4 * G);
        let force = force * m;
        let fs = share(&holds, c, force, turn, 0.7, g.spin_cost, &mut self.warm);

        let mut ff = [0.0; 64];
        ff[..b.n].copy_from_slice(&b.bias);
        for i in 0..2 {
            for k in 0..4 {
                let mut t = [0.0; 64];
                b.transpose(ANKLE[i], holds[i * 4 + k].at, fs[i * 4 + k], ZERO, &mut t[..b.n]);
                for d in 0..b.n {
                    ff[d] -= t[d];
                }
            }
        }

        for i in 0..2 {
            let hip = b.at(PELVIS, v3(SIDE[i] * self.man.hip, 0.0, 0.0));
            let knee_to = (Q::about(Z, self.foot[i].yaw).rot(Y) * 0.6 + f * 0.4 + r * (SIDE[i] * 0.06)).unit();
            let (k, d, q, bend, foot);
            if self.foot[i].stance {
                let shift = ((to - c).flat() * 0.6).cap(0.05);
                let hip = hip + shift + Z * dz.clamp(-0.08, 0.05);
                let sole = Q::arc(Z, self.foot[i].to_n).mul(Q::about(Z, b.r[ANKLE[i]].yaw()));
                (q, bend, foot, _) = leg_ik(&self.man, hip, pelvis, b.p[ANKLE[i]], sole, knee_to);
                (k, d) = (g.stance_k, g.stance_d);
                self.foot[i].was = None;
                self.foot[i].w = (ZERO, 0.0);
            } else {
                let (p, rot) = self.carry(i);
                let prev = self.foot[i].prev;
                self.foot[i].prev = p;
                let vel = ((p - prev) / h).cap(7.0);
                // Таз уедет, пока мышца отработает: целиться с упреждением.
                let hip = hip + b.vel_at(PELVIS, hip) * 0.02;
                let (a, kb, _, _) = leg_ik(&self.man, hip, b.r[PELVIS], p + vel * 0.02, rot, knee_to);
                (q, bend) = (a, kb);
                // Стопу держит голеностоп — от настоящей голени, а не от задуманной.
                foot = b.r[KNEE[i]].conj().mul(rot);
                (k, d) = (g.swing_k, g.swing_d);
                let ft = &mut self.foot[i];
                if let Some((q0, b0)) = ft.was {
                    let w = ((q0.conj().mul(q).log() / h).cap(14.0), ((bend - b0) / h).clamp(-16.0, 16.0));
                    ft.w = (ft.w.0.lerp(w.0, 0.4), mix(ft.w.1, w.1, 0.4));
                }
                ft.was = Some((q, bend));
            }
            let gain = |k: f64, d: f64, q: Q, angle: f64, l: usize| {
                let x = b.links[l].dof;
                let ff = if b.links[l].n == 3 { v3(ff[x], ff[x + 1], ff[x + 2]) } else { v3(ff[x], 0.0, 0.0) };
                Drive { q, angle, w: ZERO, k, d, ff, force: 1.0 }
            };
            let w = self.foot[i].w;
            out.drive[HIP[i]] = Drive { w: w.0, ..gain(k, d, q, 0.0, HIP[i]) };
            out.drive[KNEE[i]] = Drive { w: X * w.1, ..gain(k * 0.6, d * 0.45, Q::ID, bend, KNEE[i]) };
            let (ak, ad) = if self.foot[i].stance { (70.0, 7.0) } else { (110.0, 5.0) };
            out.drive[ANKLE[i]] = gain(ak, ad, foot, 0.0, ANKLE[i]);
            let up = if self.foot[i].stance { 0.0 } else { 0.35 };
            out.drive[TOE[i]] = Drive { k: 14.0, d: 0.6, angle: up, ..Drive::default() };
        }
        // Остальное тело несёт свой вес само.
        for l in [SPINE, CHEST, NECK, HEAD, SHOULDER[0], ELBOW[0], WRIST[0], SHOULDER[1], ELBOW[1], WRIST[1]] {
            let x = b.links[l].dof;
            out.drive[l].ff = if b.links[l].n == 3 { v3(ff[x], ff[x + 1], ff[x + 2]) } else { v3(ff[x], 0.0, 0.0) };
        }
    }

    /// Где сейчас должна быть переносимая стопа: лодыжка и поворот.
    pub(super) fn carry(&self, i: usize) -> (V3, Q) {
        let f = &self.foot[i];
        let s = (f.t / f.dur.max(0.05)).clamp(0.0, 1.0);
        // Сначала оторвать, потом нести.
        let u = smooth(0.0, 1.0, (s - 0.06) / 0.94);
        let e = mix(u, s, 0.25);
        let end = Q::arc(Z, f.to_n).mul(Q::about(Z, f.yaw));
        let to = f.to + f.to_n * self.man.sole;
        let mut p = f.from.lerp(to, e);
        let bump = (std::f64::consts::PI * s.powf(0.62)).sin().max(0.0);
        p.z = mix(f.from.z, to.z, smooth(0.0, 0.8, s)) + f.lift * bump;
        // Опоры не оказалось — дотянуться вниз.
        p.z -= (f.t - f.dur).max(0.0) * 1.6;
        // Накрест — обнести вокруг опорной ноги спереди.
        p += f.round * (std::f64::consts::PI * s).sin();
        let d = (to - f.from).flat();
        let fwd = Q::about(Z, f.yaw).rot(Y);
        let run = d.dot(fwd);
        // Отрыв с носка, приход на пятку — тем сильнее, чем шире шаг вперёд.
        let pitch = -0.40 * smooth(0.08, 0.3, s) * (1.0 - smooth(0.35, 0.75, s)) * run.abs().min(0.6) / 0.6 * smooth(0.28, 0.45, f.dur) + 0.30 * smooth(0.55, 0.95, s) * run.clamp(0.0, 0.6) / 0.6;
        (p, f.from_rot.slerp(end, smooth(0.0, 0.7, s)).mul(Q::about(X, pitch)))
    }
}
