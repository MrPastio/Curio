//! Опыты, которые ставили на людях, — на нашем теле. Ими пользуются отбор (`examples/evolve.rs`),
//! линейка (`examples/human.rs`) и тесты: все меряют одно и то же одним способом.

use crate::human::*;
use crate::math::*;
use crate::mind::*;
use crate::stage::*;

pub const H: f64 = 1.0 / 240.0;
/// Вес взрослого мужчины, Н.
pub const BW: f64 = 76.0 * 9.81;

#[derive(Copy, Clone, Debug, PartialEq)]
pub enum Try {
    /// Сила по направлению deg (0 — вперёд, 90 — влево, 180 — назад): грудь или пояс, Н, с.
    Push { chest: bool, deg: f64, n: f64, dur: f64 },
    /// Платформа рывком уезжает из-под ног: ускорение, м/с², 0,3 с, потом тормозит. deg — куда валит тело.
    Platform { deg: f64, a: f64 },
    /// Отпустили из наклона вперёд, градусы от вертикали.
    Lean(f64),
    /// Просто стоит; идёт со скоростью, м/с; стоит на качающейся палубе.
    Still,
    Walk(f64),
    Deck,
    /// Сбили с ног: встанет ли и устоит ли потом. Направление, градусы.
    Rise(f64),
}

#[derive(Clone, Debug, Default)]
pub struct Out {
    /// Спасительных шагов.
    pub steps: u32,
    /// Когда упал, с от начала воздействия.
    pub fell: Option<f64>,
    /// Когда первая стопа ушла с опоры.
    pub off: Option<f64>,
    /// Когда успокоился.
    pub settle: f64,
    pub tilt: f64,
    /// Насколько ушёл от места, м, и вбок от пути.
    pub gone: V3,
    /// Средние: усилие, дёрганость моментов, дрожь стойки до воздействия.
    pub effort: f64,
    pub jerk: f64,
    /// Размах центра масс до воздействия (у `Still` — за весь опыт), м: вперёд-назад и вбок.
    pub sway: [f64; 2],
    /// Сколько раз падал (считает только `Rise`).
    pub falls: u32,
    /// Расчёт разошёлся.
    pub broke: bool,
}

pub fn dir(deg: f64) -> V3 {
    let a = deg.to_radians();
    v3(-a.sin(), a.cos(), 0.0)
}

/// Поставить тело под наклоном: прямое, стопы на полу, висит на тросе. Голеностоп дальше 24° не гнётся,
/// остальное добирает пятка.
pub fn lean_over(s: &mut Stage, deg: f64) {
    let a = &mut s.world.actors[0];
    let b = &mut a.body;
    let t = deg.to_radians();
    b.place();
    let ball = |b: &crate::body::Body, h: &Human| {
        let p: Vec<V3> = (0..2).flat_map(|i| h.sole_points(i)[2..].iter().map(move |q| (i, *q)).collect::<Vec<_>>()).map(|(i, q)| b.at(ANKLE[i], q)).collect();
        let low = p.iter().map(|p| p.z).fold(f64::INFINITY, f64::min);
        (p.iter().fold(ZERO, |s, p| s + *p) / p.len() as f64).with_z(low)
    };
    let m = a.mind.as_mut().unwrap();
    let was = ball(b, &m.man);
    b.rot = Q::about(X, -t).mul(b.rot);
    for i in 0..2 {
        b.q[ANKLE[i]] = Q::about(X, t.min(0.42)).mul(b.q[ANKLE[i]]);
    }
    b.place();
    b.pos += was - ball(b, &m.man);
    // Испытуемый ждёт: отпустили его сейчас, а узнает он об этом через нервы.
    m.hold = m.nerve.postural;
}

/// Провести опыт. set — поменять что-нибудь в голове перед началом.
pub fn run(what: Try, seed: u64, total: f64, set: impl FnOnce(&mut Mind)) -> Out {
    let mut s = Stage::new(if what == Try::Deck { Kind::Deck } else { Kind::Floor }, seed);
    {
        let a = &mut s.world.actors[0];
        let m = a.mind.as_mut().unwrap();
        set(m);
        a.body.tissue = Some(m.nerve.tissue);
    }
    let t0 = match what {
        Try::Lean(d) => {
            lean_over(&mut s, d);
            0.0
        }
        Try::Still | Try::Deck => 0.0,
        _ => 0.8 + 0.13 * (seed % 7) as f64,
    };
    let mut o = Out { settle: total, ..Out::default() };
    let (mut last, mut n, mut base) = ([0.0; 64], 0.0, None);
    let (mut c1, mut c2, mut cn) = (ZERO, ZERO, 0.0);
    let mut act = Act::Stand;
    for i in 0..((t0 + total) / H) as usize {
        let t = i as f64 * H - t0;
        match what {
            Try::Push { chest, deg, n, dur } if (0.0..dur).contains(&t) => {
                let b = &mut s.world.actors[0].body;
                let (l, at) = if chest { (CHEST, v3(0.0, 0.0, 0.1)) } else { (PELVIS, v3(0.0, 0.0, 0.05)) };
                let at = b.at(l, at);
                b.push.push((l, at, dir(deg) * n));
            }
            Try::Rise(deg) if (0.0..0.2).contains(&t) => {
                let b = &mut s.world.actors[0].body;
                let at = b.at(CHEST, v3(0.0, 0.0, 0.1));
                b.push.push((CHEST, at, dir(deg) * 1100.0));
            }
            Try::Platform { deg, a } if t >= 0.0 => {
                let v = if t < 0.3 { a * t } else { (a * (0.6 - t)).max(0.0) };
                s.world.solids[0].vel = dir(deg) * -v;
            }
            Try::Walk(v) => s.world.actors[0].mind.as_mut().unwrap().walk = if t >= 0.0 { Y * v } else { ZERO },
            _ => {}
        }
        s.step(H);
        let a = &s.world.actors[0];
        let (b, m) = (&a.body, a.mind.as_ref().unwrap());
        if !b.sane() {
            return Out { broke: true, fell: Some(0.0), ..o };
        }
        let c = b.com();
        let quiet = matches!(what, Try::Still | Try::Deck);
        if quiet && t > 3.0 || !quiet && t < 0.0 && i > 60 {
            c1 += c;
            c2 += c.mulv(c);
            cn += 1.0;
        }
        if t >= 0.0 {
            base.get_or_insert(b.pos);
            if o.off.is_none() && t > 0.02 && (0..2).any(|i| a.load[ANKLE[i]].0.z + a.load[TOE[i]].0.z < 5.0) {
                o.off = Some(t);
            }
            let low = b.p[PELVIS].z - if what == Try::Deck { s.world.ground(b.p[PELVIS], b.p[PELVIS].z).map_or(-1.4, |g| g.0) } else { 0.0 };
            if matches!(what, Try::Rise(_)) {
                o.falls += (m.act == Act::Down && act != Act::Down) as u32;
                act = m.act;
            } else if low < 0.55 || m.sense.tilt > 1.35 || m.act == Act::Down {
                o.fell = Some(t);
                break;
            }
            o.tilt = o.tilt.max(b.r[CHEST].rot(Z).z.clamp(-1.0, 1.0).acos());
            let calm = m.swing.is_none() && m.sense.margin > 0.01 && (b.com_vel() - m.sense.ride).len() < 0.12;
            if !calm {
                o.settle = total;
            } else if o.settle == total {
                o.settle = t;
            }
        }
        for (d, t) in b.torque.iter().enumerate().skip(6) {
            o.effort += (t / 150.0).powi(2);
            o.jerk += ((t - last[d]) / 150.0).abs();
            last[d] = *t;
        }
        n += 1.0;
    }
    let a = &s.world.actors[0];
    let m = a.mind.as_ref().unwrap();
    o.steps = m.saves;
    if matches!(what, Try::Rise(_)) && !(matches!(m.act, Act::Stand | Act::Step) && m.sense.high > 0.88) {
        o.fell = Some(total);
    }
    o.gone = a.body.pos - base.unwrap_or(a.body.pos);
    (o.effort, o.jerk) = (o.effort / n, o.jerk / n);
    if cn > 0.0 {
        let v = c2 / cn - (c1 / cn).mulv(c1 / cn);
        o.sway = [v.y.max(0.0).sqrt(), v.x.max(0.0).sqrt()];
    }
    o
}

/// Сколько процентов веса нужно, чтобы шагнула половина людей, если тянуть `dur` секунд.
///
/// Долгая тяга: пояс 10 % (Robert и др., 2018), плечи 7–8,75 % (диссертация York U., 14 мужчин, рывок за
/// плечи). Для коротких чисел в открытом доступе нет, здесь вывод: маятник, который сразу упёрся носками,
/// не вернётся, если сила больше F∞ / (1 − e^(−ωT)).
pub fn step_threshold(chest: bool, deg: f64, dur: f64) -> f64 {
    let long = if chest { 0.08 } else { 0.10 };
    // Назад держат чуть хуже, вбок заметно лучше: 45,6 и 70,5 Н против 50,3 (Sturnieks и др., 2013).
    let (s, c) = deg.to_radians().sin_cos();
    let side = 1.0 / ((c / if c > 0.0 { 1.0 } else { 0.91 }).powi(2) + (s / 1.40).powi(2)).sqrt();
    long * side / (1.0 - (-3.15 * dur).exp())
}
