//! Шаг: куда поставить ногу, как её перенести и как стоять на том, что есть.

use super::support::*;
use super::*;

/// Насколько бедро разгибается назад, рад.
const BACK: f64 = 24.0 * std::f64::consts::PI / 180.0;

impl Mind {
    /// Куда поставить ногу `i`, если на это осталось `t` секунд. Возвращает место и то, насколько точка
    /// захвата уйдёт мимо даже после следующего шага другой ногой.
    pub(super) fn plan(&self, i: usize, t: f64) -> (V3, f64) {
        let (s, g) = (&self.sense, &self.genes);
        let (f, r) = self.forward();
        let j = 1 - i;
        let (other, at) = (hull(&self.seen.sole[j]), self.seen.ankle);
        let going = self.walk.len() > 0.05;
        let p = closest(&other, if going { self.roll() } else { s.xi + s.drift });
        let grow = (s.omega * t).exp();
        let xi = p + (s.xi - p) * grow + s.drift * (grow - 1.0);
        let want = self.course.flat();
        let stride = want * (g.calm / ((s.omega * g.calm).exp() - 1.0));
        let dir = (xi - p).unit_or(ZERO) * ((xi - p).len() * 2.0).min(1.0);
        // На точку захвата встают серединой стопы, а не лодыжкой: сзади у стопы опоры почти нет.
        let sole = f * (0.17 * self.man.foot);
        let to = xi - stride + dir * g.beyond + r * (SIDE[i] * g.wide) - sole;
        let to = self.reach(i, at[j], to, f, r, t, at[i]);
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
        let to2 = self.reach(j, to, xi2 + r * (SIDE[j] * g.wide) - sole, f, r, t2 * 1.6, at[j]);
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
                let (to, lost) = self.plan(i, left.max(0.02));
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
        // Спокойный шаг начинается с переноса веса: пока он не на другой ноге, эту не поднять. Спасаясь, ждать
        // некогда, там нога идёт сразу.
        let ready = match &mut self.shift {
            Some((i, t, _)) => {
                *t += h;
                let on = margin(&hull(&self.seen.sole[1 - *i]), s.xi).0;
                let (i, t) = (*i, *t);
                if on > 0.015 - g.inward && t > 0.2 || self.walk.len() > 0.05 && t > 0.7 {
                    Some(i)
                } else {
                    if t > 1.3 || s.margin < -0.02 {
                        self.shift = None;
                        self.rest = 0.0;
                    }
                    None
                }
            }
            None => None,
        };
        if let Some(i) = ready {
            let (_, _, to) = self.shift.take().unwrap();
            let to = to.unwrap_or_else(|| self.plan(i, g.calm).0);
            self.start_step(w, b, i, to, g.calm);
        } else if self.shift.is_some() {
            // Вес ещё переносится.
        } else if self.swing.is_none() && self.walk.len() > 0.05 && self.rest > 0.035 && self.act != Act::Fall {
            // Ходьба — то же падение с подхватом: нога, которая сзади, идёт вперёд.
            let d = self.walk.unit();
            let back = if (b.p[ANKLE[0]] - b.p[ANKLE[1]]).dot(d) < 0.0 { 0 } else { 1 };
            if self.vf.flat().len() < 0.15 && self.rest > 0.4 {
                self.shift = Some((back, 0.0, None));
            } else {
                let (to, lost) = self.plan(back, g.calm);
                self.sense.lost = lost;
                self.start_step(w, b, back, to, g.calm);
            }
        } else if self.swing.is_none() {
            // Сразу после касания чувства ещё показывают ногу в воздухе. Новый шаг по такой картинке — шаг от
            // собственного прошлого, поэтому тело ждёт, пока стопы подтвердят опору, если только не летит явно мимо.
            let blind = self.rest < self.late() + self.nerve.tissue.lag() + 0.02;
            // Запас до края нужен тому, кого несёт. Стоящий у самого края стоит, а не падает.
            let edge = if blind { -0.16 } else { g.margin * smooth(0.04, 0.22, self.vf.flat().len()) };
            self.need = if s.margin < edge { self.need + h } else { (self.need - h).max(0.0) };
            let urgent = s.margin < -0.06;
            if self.need > self.nerve.decide || urgent && self.need > 0.3 * self.nerve.decide {
                let mut best: Option<(f64, usize, V3, f64, f64)> = None;
                // Раненая нога держит плохо: шагать лучше ею, стоять на здоровой.
                let sore = [0, 1].map(|i| self.hurt[HIP[i]].max(self.hurt[KNEE[i]]));
                let total = (self.foot[0].load + self.foot[1].load).max(1.0);
                let t = mix(g.calm, g.quick, smooth(0.01, 0.01 - g.haste, s.margin));
                for i in 0..2 {
                    let (to, lost) = self.plan(i, t);
                    let cross = (to - self.seen.ankle[1 - i]).dot(r) * SIDE[i] < 0.05;
                    let way = (to - self.seen.ankle[i]).flat().len();
                    let price = lost * 4.0 + g.unload * self.foot[i].load / total + g.short * way + if cross { g.cross } else { 0.0 } + 0.5 * sore[1 - i];
                    if best.is_none_or(|x| price < x.0) {
                        best = Some((price, i, to, t, lost));
                    }
                }
                let (_, i, to, t, lost) = best.unwrap();
                self.sense.lost = lost;
                self.saves += 1;
                self.fresh = true;
                self.start_step(w, b, i, to, t);
            } else if self.rest > if self.fresh { self.late() + 0.05 } else { 0.7 } && s.margin > 0.0 && self.vf.len() < if self.fresh { 0.45 } else { 0.12 } {
                // После спасительного шага отставшую ногу приставляют сразу, не давая телу застыть вразножку.
                // Спокойно поправить стойку: ноги слишком широко, узко или вразнобой.
                let (pr, pl) = (b.p[ANKLE[0]], b.p[ANKLE[1]]);
                let d = (pr - pl).flat();
                let turn = wrap(self.heading - s.yaw);
                let bad = !(0.12..0.34).contains(&d.dot(r)) || d.dot(f).abs() > 0.14 || turn.abs() > 0.5;
                self.fresh = false;
                if bad {
                    // Приставляют к той ноге, над которой тело.
                    let far = if (pr - s.xi).flat().len() > (pl - s.xi).flat().len() { 0 } else { 1 };
                    let to = [pl, pr][far] + r * (SIDE[far] * 0.20);
                    self.shift = Some((far, 0.0, Some(to)));
                }
            }
        }
        if self.swing.is_some() {
            self.shift = None;
        }
        self.act = if self.swing.is_some() { Act::Step } else { Act::Stand };
    }

    /// Куда давить стопой на ходу: под центр масс, а чтобы разогнаться — позади него.
    fn roll(&self) -> V3 {
        let s = &self.sense;
        (s.xi - self.course / s.omega - (self.course - self.vf.flat()) * 0.22).flat()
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
        let mut x = (other + f * a + r * (c * SIDE[i])).flat();
        // Назад нога уходит недалеко: бедро разгибается на 24°, и откинутый таз отнимает у неё ещё столько же.
        let hip = self.hip_seen(i) + self.sense.vel * t;
        let back = l * (BACK - self.seen.pelvis.1.rot(Z).dot(f).atan2(1.0).min(0.0).abs()).max(0.0).sin();
        x += f * (-back - (x - hip.flat()).dot(f)).max(0.0);
        let m = x - now.flat();
        now.flat() + m.cap(0.08 + 4.6 * t)
    }

    pub(super) fn start_step(&mut self, w: &World, b: &Body, i: usize, to: V3, dur: f64) {
        let p = b.p[ANKLE[i]];
        let f = &mut self.foot[i];
        *f = Foot { stance: false, trust: 0.0, from: p, from_rot: b.r[ANKLE[i]], to, to_n: Z, yaw: self.sense.yaw + wrap(self.heading - self.sense.yaw).clamp(-0.7, 0.7), t: 0.0, dur, lift: 0.0, was: None, w: (ZERO, 0.0), a: (ZERO, 0.0), ..*f };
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
            let pts = self.seen.sole[i];
            for (k, p) in pts.into_iter().enumerate() {
                let firm = w.ground(p, p.z + 0.06).is_some_and(|g| p.z - g.0 < 0.07);
                holds[i * 4 + k] = Foothold { at: p, n: self.foot[i].to_n, cap: if firm { t * 1.6 * m * G } else { 0.0 } };
            }
            let c = (pts[0] + pts[1]) * 0.27 + (pts[2] + pts[3]) * 0.23;
            mid += c * t;
            trust += t;
        }
        let mut mid = if trust > 0.01 { mid / trust } else { c };
        if let Some((i, t, _)) = self.shift {
            let p = self.seen.sole[1 - i];
            mid = mid.lerp((p[0] + p[1]) * 0.27 + (p[2] + p[3]) * 0.23, 0.97 * smooth(0.0, 0.5, t));
        }
        // На одной ноге центр масс держат не над ней, а чуть внутрь, к ноге в воздухе: туда и упадут, и там её
        // поставят. Перевалиться наружу, через собственную стопу, — значит ловить себя далёким шагом вбок.
        if let Some(i) = self.swing.or(self.shift.map(|s| s.0)) {
            mid += r * (SIDE[i] * g.inward);
        }

        // Прогиб в поясе навстречу падению: торс крутится вперёд, таз уходит назад.
        let miss = xi - closest(&self.sense.hull, xi);
        let e = miss.cap(0.3);
        let ahead = e.dot(f) * if e.dot(f) > 0.0 { g.bow } else { -g.arch };
        let want = self.walk * 0.06 + self.flinch * 0.5 + f * ahead.clamp(-0.25, 0.7) + r * (e.dot(r) * g.sidle).clamp(-0.35, 0.35);
        self.lean = self.lean.lerp(want, 1.0 - (-h / 0.06).exp());
        let sw = |k: usize, hz: f64| (self.time * hz * std::f64::consts::TAU + self.sway[k]).sin();
        let idle = 1.0 - self.panic;
        let calm = f * (0.005 * sw(0, 0.19) + 0.0035 * sw(1, 0.43)) + r * (0.0032 * sw(2, 0.13) + 0.0018 * sw(3, 0.37));

        // Поворачиваться не быстрее, чем успевают ноги.
        let yaw = self.sense.yaw + wrap(self.heading - self.sense.yaw).clamp(-0.45, 0.45);
        let tilt = Q::exp(Z.cross(self.lean));
        let pelvis = tilt.mul(Q::about(Z, yaw));

        // Высота таза: почти прямые ноги, но не дальше, чем они достают.
        let leg = self.man.leg();
        let mut high = self.sense.floor + self.man.sole + leg * 0.988 - g.crouch * self.panic;
        for i in 0..2 {
            if self.foot[i].stance {
                let (hip, a) = (self.hip_seen(i), self.seen.ankle[i]);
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
        let high = high - 0.16 * sore;
        let (_, rp, wp) = self.seen.pelvis;
        let dz = high - self.seen.pelvis.0.z;

        let err = pelvis.mul(rp.conj()).log();
        let turn = err * g.upright - wp * g.upright_d;

        // Нога, которую резко выносят вперёд, толкает таз назад. Тело это знает заранее и упирается опорной
        // ногой одновременно с махом, а не после того, как таз уже повело.
        let mut swing = ZERO;
        for i in 0..2 {
            if !self.foot[i].stance {
                let d = b.links[HIP[i]].dof;
                let t = |k: usize| b.wish[d + k] - b.bias[d + k] + b.alien[d + k];
                swing += b.r[HIP[i]].rot(v3(t(0), t(1), t(2))).cap(160.0);
            }
        }
        let turn = turn + swing * g.brace;

        // Против ветра и против верёвки стоят наклонившись: центр масс уходит навстречу чужой силе.
        let drift = self.sense.drift;
        let to = mid + calm * idle - drift.cap(0.07);
        // Просить у пола только то, что он может дать: давить можно лишь внутри опоры.
        let r0 = closest(&self.sense.hull, if self.walk.len() > 0.05 { self.roll() } else { xi + drift + (xi - to.flat()) * g.hold });
        let r0 = if self.hold > 0.0 { mid.flat() } else { r0 };
        // Часть этого давления упругость голеностопа даст сама: мышцам остаётся разница.
        self.tonus = self.nerve.tonus * g.spring;
        let own = (c - to).flat().cap(LEAN) * self.tonus + self.astray * g.amend;
        let mut force = (c.flat() - r0 + own) * (omega * omega) * smooth(0.25, 0.6, self.sense.high);
        force.z = (G + g.lift * dz - g.lift_d * self.sense.vel.z).clamp(0.25 * G, 2.4 * G);
        let force = force * m;
        let fs = share(&holds, c, force, turn, 0.7, g.spin_cost, &mut self.warm);
        let got = fs.iter().fold(ZERO, |s, f| s + *f) / m;
        self.aimed = Some(((c - got / (omega * omega)).flat(), to.flat()));

        let sole = [self.sole(b, 0), self.sole(b, 1)];
        let mut ff = [0.0; 64];
        // Свой вес и инерцию мышцы знают, а чужую силу — нет: о ней тело узнаёт только по тому, как его повело.
        for d in 0..b.n {
            ff[d] = b.bias[d] - b.alien[d];
        }
        for i in 0..2 {
            for k in 0..4 {
                let mut t = [0.0; 64];
                b.transpose(if k < 2 { ANKLE[i] } else { TOE[i] }, sole[i][k], fs[i * 4 + k], ZERO, &mut t[..b.n]);
                for d in 0..b.n {
                    ff[d] -= t[d];
                }
            }
        }

        for i in 0..2 {
            let hip = b.at(PELVIS, v3(SIDE[i] * self.man.hip, 0.0, 0.0));
            let knee_to = (Q::about(Z, self.foot[i].yaw).rot(Y) * 0.6 + f * 0.4 + r * (SIDE[i] * 0.06)).unit();
            let (k, d, q, bend, foot, wait);
            if self.foot[i].stance {
                let shift = (to - c).flat().cap(LEAN);
                let hip = self.hip_seen(i) + shift + Z * dz.clamp(-0.08, 0.05);
                let sole = Q::arc(Z, self.foot[i].to_n).mul(Q::about(Z, b.r[ANKLE[i]].yaw()));
                (q, bend, foot, _) = leg_ik(&self.man, hip, pelvis, self.seen.ankle[i], sole, knee_to);
                (k, d, wait) = (g.stance_k, g.stance_d, self.nerve.spinal);
                self.foot[i].was = None;
                self.foot[i].w = (ZERO, 0.0);
                self.foot[i].a = (ZERO, 0.0);
            } else {
                // Пока мышца отработает, и нога, и таз будут уже не здесь: целиться с упреждением.
                let lag = self.nerve.tissue.lag();
                let (p, rot) = self.carry(i, lag);
                let hip = hip + b.vel_at(PELVIS, hip) * lag;
                let (a, kb, _, _) = leg_ik(&self.man, hip, b.r[PELVIS], p, rot, knee_to);
                (q, bend) = (a, kb);
                // Стопу держит голеностоп — от настоящей голени, а не от задуманной.
                foot = b.r[KNEE[i]].conj().mul(rot);
                // К касанию нога мягчеет заранее: пока тело узнает, что стопа на полу, она не должна его подбросить.
                let soon = smooth(0.70, 1.0, (self.foot[i].t + lag) / self.foot[i].dur.max(0.05)) * g.soft;
                (k, d, wait) = (mix(g.swing_k, g.stance_k, soon), mix(g.swing_d, g.stance_d, soon), 0.0);
                let ft = &mut self.foot[i];
                if let Some((q0, b0)) = ft.was {
                    let w = ((q0.conj().mul(q).log() / h).cap(14.0), ((bend - b0) / h).clamp(-16.0, 16.0));
                    let old = ft.w;
                    ft.w = (ft.w.0.lerp(w.0, 0.4), mix(ft.w.1, w.1, 0.4));
                    let a = ((ft.w.0 - old.0) / h, (ft.w.1 - old.1) / h);
                    ft.a = (ft.a.0.lerp(a.0.cap(260.0), 0.4), mix(ft.a.1, a.1.clamp(-400.0, 400.0), 0.4));
                }
                ft.was = Some((q, bend));
            }
            let gain = |k: f64, d: f64, q: Q, angle: f64, l: usize| {
                let x = b.links[l].dof;
                let ff = if b.links[l].n == 3 { v3(ff[x], ff[x + 1], ff[x + 2]) } else { v3(ff[x], 0.0, 0.0) };
                Drive { q, angle, w: ZERO, k, d, ff, force: 1.0, wait }
            };
            let w = self.foot[i].w;
            out.drive[HIP[i]] = Drive { w: w.0, ..gain(k, d, q, 0.0, HIP[i]) };
            out.drive[KNEE[i]] = Drive { w: X * w.1, ..gain(k * 0.6, d * 0.45, Q::ID, bend, KNEE[i]) };
            if !self.foot[i].stance {
                // Разогнать и остановить ногу мышцы умеют заранее: её вес и длину мозг знает наизусть.
                let (a, n) = (self.foot[i].a, b.links[HIP[i]].dof);
                let want = [a.0.x, a.0.y, a.0.z, a.1];
                let t: [f64; 4] = std::array::from_fn(|r| (0..4).map(|c| b.inertia(n + r, n + c) * want[c]).sum::<f64>() * g.heft);
                out.drive[HIP[i]].ff += v3(t[0], t[1], t[2]);
                out.drive[KNEE[i]].ff += X * t[3];
            }
            // Голеностоп стоящего держит большую часть веса одной упругостью икры, без нервов.
            let share = self.foot[i].trust / (self.foot[0].trust + self.foot[1].trust).max(0.3);
            let stiff = (self.nerve.tonus * m * G * self.man.com * share).max(70.0);
            let (ak, ad) = if self.foot[i].stance { (stiff, 7.0 + 0.02 * stiff) } else { (110.0, 5.0) };
            out.drive[ANKLE[i]] = gain(ak, ad, foot, 0.0, ANKLE[i]);
            // Пальцы цепляются за пол и добавляют опоре последние сантиметры; в переносе они подняты.
            out.drive[TOE[i]] = if self.foot[i].stance { gain(20.0, 0.8, Q::ID, 0.0, TOE[i]) } else { Drive { k: 14.0, d: 0.6, angle: 0.35, ..Drive::default() } };
        }
        // Остальное тело несёт свой вес само.
        for l in [SPINE, CHEST, NECK, HEAD, SHOULDER[0], ELBOW[0], WRIST[0], SHOULDER[1], ELBOW[1], WRIST[1]] {
            let x = b.links[l].dof;
            out.drive[l].ff = if b.links[l].n == 3 { v3(ff[x], ff[x + 1], ff[x + 2]) } else { v3(ff[x], 0.0, 0.0) };
        }
    }

    /// Где сейчас должна быть переносимая стопа: лодыжка и поворот.
    pub(super) fn carry(&self, i: usize, lead: f64) -> (V3, Q) {
        let f = &self.foot[i];
        let s = ((f.t + lead) / f.dur.max(0.05)).clamp(0.0, 1.0);
        // Сначала оторвать, потом нести.
        let u = smooth(0.0, 1.0, (s - 0.06) / 0.94);
        let e = mix(u, s, 0.25);
        let end = Q::arc(Z, f.to_n).mul(Q::about(Z, f.yaw));
        let to = f.to + f.to_n * self.man.sole;
        let mut p = f.from.lerp(to, e);
        let bump = (std::f64::consts::PI * s.powf(0.62)).sin().max(0.0);
        p.z = mix(f.from.z, to.z, smooth(0.0, 0.8, s)) + f.lift * bump;
        // Опоры не оказалось — дотянуться вниз. Но сперва дать чувствам время сообщить о касании.
        p.z -= (f.t - f.dur - self.nerve.spinal - self.nerve.tissue.lag()).max(0.0) * 1.6;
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
