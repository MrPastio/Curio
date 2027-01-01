//! Глаза: куда смотрят, как туда перескакивают и когда моргают.
//!
//! Глаз не поворачивается плавно. Он стоит на точке, потом прыгает (саккада) и стоит снова, а пока голова
//! качается и падает, доворачивает навстречу ей (вестибулоокулярный рефлекс). Поэтому взгляд живого
//! человека приколот к миру, даже когда тело летит с лестницы.
//!
//! Голова идёт за глазами, а не наоборот: маленький поворот глаза делают сами, к большому голова
//! подключается чуть позже.

use super::*;

/// Чем занят: от этого зависит, как часто моргают (Bentivoglio и др., 1997, 150 человек).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub enum Task {
    #[default]
    Rest,
    Talk,
    Read,
}

impl Task {
    /// Морганий в минуту.
    pub fn blinks(self) -> f64 {
        match self {
            Task::Rest => 17.0,
            Task::Talk => 26.0,
            Task::Read => 4.5,
        }
    }
}

const DEG: f64 = std::f64::consts::PI / 180.0;
/// Дальше глаз в глазнице не повернётся: вбок и по вертикали, рад.
const REACH: [f64; 2] = [38.0 * DEG, 28.0 * DEG];
/// Сомкнуть веки, подержать, раскрыть, с.
const BLINK: [f64; 3] = [0.080, 0.025, 0.170];

/// Длительность саккады, с: T = 2,2·A + 21 мс, A в градусах.
pub fn saccade_time(amp: f64) -> f64 {
    0.021 + 0.0022 * amp / DEG
}

#[derive(Clone, Debug)]
struct Jump {
    from: V3,
    t: f64,
    dur: f64,
}

#[derive(Clone, Debug)]
pub struct Eyes {
    pub task: Task,
    /// Направление взгляда в мире.
    pub gaze: V3,
    /// Веки: 0 — открыты, 1 — закрыты.
    pub lid: f64,
    /// Куда тянется лицо.
    pub face: V3,
    /// Сколько всего моргнул и сколько раз перевёл взгляд — для замеров.
    pub blinks: u32,
    pub jumps: u32,
    /// Где точка, на которой стоит взгляд, относительно того, на что смотрит: вправо и вверх, рад.
    off: [f64; 2],
    jump: Option<Jump>,
    /// Цель заметил, но глаз ещё не тронулся.
    notice: f64,
    next: f64,
    blink: Option<f64>,
    until: f64,
    head: Line<Q>,
    line: u32,
    aim: V3,
}

impl Default for Eyes {
    fn default() -> Eyes {
        Eyes {
            task: Task::Rest,
            gaze: Y,
            lid: 0.0,
            face: Y,
            blinks: 0,
            jumps: 0,
            off: [0.0; 2],
            jump: None,
            notice: 0.0,
            next: 0.5,
            blink: None,
            until: -1.0,
            head: Line::default(),
            line: 0,
            aim: ZERO,
        }
    }
}

/// Повернуть направление вправо и вверх.
fn turn(d: V3, right: f64, up: f64) -> V3 {
    let r = d.cross(Z).unit_or(X);
    Q::about(Z, -right).mul(Q::exp(r * up)).rot(d)
}

fn angle(a: V3, b: V3) -> f64 {
    a.cross(b).len().atan2(a.dot(b))
}

/// Плавный рывок: разгон чуть резче торможения, как у настоящей саккады.
fn jerk(u: f64) -> f64 {
    let u = u.clamp(0.0, 1.0).powf(0.9);
    u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)
}

impl Eyes {
    /// Промежуток до следующего моргания: распределение логнормальное, среднее задаёт занятие.
    fn pause(&self, rng: &mut Rng) -> f64 {
        let s = 0.6;
        let mean = 60.0 / self.task.blinks();
        (mean * (s * rng.gauss() - 0.5 * s * s).exp()).max(0.35)
    }

    /// Моргнуть сейчас.
    pub fn wink(&mut self) {
        if self.blink.is_none() {
            self.blink = Some(0.0);
            self.blinks += 1;
        }
    }

    /// Веки. awake — сознание: без него глаза закрываются сами.
    fn lids(&mut self, awake: f64, rng: &mut Rng, h: f64) {
        if self.until < 0.0 {
            self.until = self.pause(rng) * rng.unit();
        }
        self.until -= h;
        if self.until <= 0.0 {
            self.wink();
            self.until = self.pause(rng);
        }
        let mut shut = 0.0;
        if let Some(t) = &mut self.blink {
            *t += h;
            let t = *t;
            let [a, b, c] = BLINK;
            // Закрываются быстро, раскрываются вдвое дольше и с замедлением.
            shut = if t < a { smooth(0.0, a, t) } else { (1.0 - ((t - a - b) / c).clamp(0.0, 1.0)).powf(1.7) };
            if t > a + b + c {
                self.blink = None;
            }
        }
        let faint = smooth(0.45, 0.15, awake);
        self.lid = shut.max(mix(self.lid.min(faint), faint, 1.0 - (-h / 0.12).exp()));
    }

    /// Один шаг. eye, head — где глаза и как повёрнута голова; rest — куда тело смотрит само собой;
    /// what — на что смотреть и насколько срочно.
    #[allow(clippy::too_many_arguments)]
    fn step(&mut self, eye: V3, head: Q, rest: V3, what: Option<(V3, f64)>, awake: f64, nerve: &Nerve, rng: &mut Rng, h: f64) {
        self.head.put(head);
        self.lids(awake, rng, h);
        let base = what.map_or(rest, |(p, _)| (p - eye).unit_or(rest));
        if self.aim == ZERO {
            (self.aim, self.gaze, self.face) = (base, base, rest);
        }
        // Пора ли перевести взгляд.
        self.next -= h;
        if self.next <= 0.0 {
            let (s, mean) = match (self.task, what.is_some()) {
                (Task::Read, _) => (0.0, 0.24),
                (_, true) => (1.3, 0.9),
                (_, false) => (7.0, 1.3),
            };
            self.off = if self.task == Task::Read {
                // Строка: прыжки по два градуса, потом возврат на следующую.
                self.line += 1;
                let (k, row) = (self.line % 9, self.line / 9 % 12);
                [(k as f64 - 4.0) * 2.0 * DEG, -(row as f64 - 5.0) * 0.8 * DEG]
            } else {
                [rng.gauss().clamp(-2.0, 2.0) * s * DEG, rng.gauss().clamp(-2.0, 2.0) * 0.5 * s * DEG]
            };
            self.next = mean * (0.5 * rng.gauss() - 0.125).exp();
        }
        let want = turn(base, self.off[0], self.off[1]);
        // За плавно едущей целью глаз едет плавно, за прыгнувшей — прыгает.
        let miss = angle(self.aim, want);
        if let Some(j) = &mut self.jump {
            j.t += h;
            if j.t >= j.dur {
                self.jump = None;
            }
            self.aim = want;
            self.notice = 0.0;
        } else if miss > 1.2 * DEG {
            self.notice += h;
            let hurry = what.map_or(0.0, |w| w.1);
            // Заметил — ещё не посмотрел: 200 мс, на угрозу вдвое быстрее. Свой перевод взгляда задуман заранее.
            let wait = if miss < 12.0 * DEG && hurry < 0.5 { 0.03 } else { mix(nerve.visual + 0.05, 0.05, hurry) };
            if self.notice > wait {
                self.jump = Some(Jump { from: self.gaze, t: 0.0, dur: saccade_time(angle(self.gaze, want)) });
                self.jumps += 1;
                self.aim = want;
                self.notice = 0.0;
                // Большой перевод взгляда почти всегда прячется за морганием.
                if rng.unit() < 0.85 * smooth(22.0 * DEG, 42.0 * DEG, miss) {
                    self.wink();
                    self.until = self.pause(rng);
                }
            }
        } else {
            self.notice = 0.0;
            self.aim = self.aim.lerp(want, 1.0 - (-h / 0.05).exp()).unit_or(want);
        }
        let to = match &self.jump {
            Some(j) => {
                let axis = j.from.cross(self.aim).unit_or(Z);
                Q::exp(axis * (angle(j.from, self.aim) * jerk(j.t / j.dur))).rot(j.from)
            }
            None => self.aim,
        };
        // Глаз сидит в голове и узнаёт о её повороте чуть позже: отсюда дрожь взгляда при ударе.
        let felt = *self.head.ago(nerve.vor, h);
        let e = felt.inv_rot(to);
        let (yaw, pitch) = ((-e.x).atan2(e.y), e.z.clamp(-1.0, 1.0).asin());
        let k = ((yaw / REACH[0]).powi(2) + (pitch / REACH[1]).powi(2)).sqrt().max(1.0);
        let (yaw, pitch) = (yaw / k, pitch / k);
        self.gaze = head.rot(v3(-yaw.sin() * pitch.cos(), yaw.cos() * pitch.cos(), pitch.sin()));
        // Голова берёт на себя то, что дальше десяти градусов, и трогается следом за глазом.
        let a = angle(rest, self.aim);
        let share = if a > 1e-6 { 0.85 * ((a - 10.0 * DEG) / a).max(0.0) } else { 0.0 };
        let axis = rest.cross(self.aim).unit_or(Z);
        let face = Q::exp(axis * (a * share)).rot(rest);
        self.face = self.face.lerp(face, 1.0 - (-h / 0.07).exp()).unit_or(rest);
    }
}

impl Mind {
    /// На что смотреть: угроза важнее просьбы режиссёра, а падающий смотрит туда, куда летит.
    pub(super) fn watch(&mut self, b: &Body, h: f64) {
        let eye = b.at(HEAD, v3(0.0, 0.08, 0.05));
        let rest = Q::about(Z, self.sense.yaw).rot(v3(0.0, 1.0, -0.06)).unit();
        let mut what = self.look.map(|p| (p, 0.0));
        if self.panic > 0.45 && self.act != Act::Down {
            what = Some(((self.sense.com + self.vf.flat() * 0.6).with_z(self.sense.floor), 0.7));
            // Под ноги смотрят перед собой, а не сквозь себя.
            if let Some((p, _)) = &mut what {
                *p = eye + ((*p - eye).unit_or(rest).lerp(rest, 0.45)) * 2.0;
            }
        }
        if self.threat.0 > 0.2 {
            what = Some((self.threat.1, 1.0));
        }
        let Mind { eyes, nerve, rng, .. } = self;
        eyes.step(eye, b.r[HEAD], rest, what, self.wake, nerve, rng, h);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sit(task: Task, seconds: f64, seed: u64, mut head: impl FnMut(f64) -> Q, what: Option<(V3, f64)>, mut each: impl FnMut(f64, &Eyes)) -> Eyes {
        let (mut e, mut rng, n) = (Eyes { task, ..Eyes::default() }, Rng::new(seed), Nerve::default());
        let h = 1.0 / 240.0;
        for i in 0..(seconds / h) as usize {
            let t = i as f64 * h;
            e.step(ZERO, head(t), Y, what, 1.0, &n, &mut rng, h);
            each(t, &e);
        }
        e
    }

    #[test]
    fn blinks_as_often_as_people_do() {
        for (task, want) in [(Task::Rest, 17.0), (Task::Talk, 26.0), (Task::Read, 4.5)] {
            let n: u32 = (0..6).map(|k| sit(task, 600.0, k, |_| Q::ID, None, |_, _| {}).blinks).sum();
            let rate = n as f64 / 60.0;
            assert!((rate - want).abs() < 0.15 * want, "{task:?}: {rate:.1} в минуту, у людей {want}");
        }
    }

    #[test]
    fn a_saccade_takes_as_long_as_it_should() {
        for a in [5.0, 15.0, 30.0] {
            let at = Q::about(Z, a * DEG).rot(Y) * 100.0;
            let (mut from, mut to, mut last) = (None, 0.0, Y);
            let (h, mut e, mut rng) = (1.0 / 1000.0, Eyes::default(), Rng::new(1));
            e.next = 9.0;
            for i in 0..600 {
                let t = i as f64 * h;
                e.step(ZERO, Q::ID, Y, if t < 0.05 { None } else { Some((at, 0.0)) }, 1.0, &Nerve::default(), &mut rng, h);
                if angle(e.gaze, last) > 1e-5 && t > 0.055 {
                    from.get_or_insert(t);
                    to = t;
                }
                last = e.gaze;
            }
            let (got, want) = (to - from.unwrap(), saccade_time(a * DEG));
            assert!((got - want).abs() < 0.012, "{a}°: {got:.3} с, нужно {want:.3}");
        }
    }

    #[test]
    fn gaze_stays_on_the_world_while_the_head_shakes() {
        // Голову трясёт на ±8° с частотой 2 Гц: взгляд уходит с точки меньше чем на полтора градуса.
        let p = Y * 3.0;
        let mut worst = 0.0f64;
        sit(Task::Rest, 4.0, 3, |t| Q::about(Z, 8.0 * DEG * (t * 2.0 * std::f64::consts::TAU).sin()), Some((p, 0.0)), |t, e| {
            if t > 0.5 && e.jump.is_none() {
                worst = worst.max(angle(e.gaze, e.aim));
            }
        });
        assert!(worst < 1.5 * DEG, "взгляд мотает на {:.1}°", worst / DEG);
    }
}
