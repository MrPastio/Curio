//! Прогоны без картинки. `lab` — таблица толчков; `lab сцена угол сила [секунд] [длительность]` — один
//! прогон с подробностями и записью для раскадровки.

use reflex::human::*;
use reflex::math::*;
use reflex::mind::Act;
use reflex::shape::Placed;
use reflex::stage::*;
use reflex::world::*;
use std::io::Write;

const H: f64 = 1.0 / 240.0;

fn dump(f: &mut impl Write, w: &World, t: f64) {
    let _ = write!(f, "{t:.3}");
    let mut put = |p: Placed, l: usize, who: usize| {
        if let Placed::Capsule { a, b, ra, rb } = p {
            let _ = write!(f, " {:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{ra:.3},{rb:.3},{l},{who}", a.x, a.y, a.z, b.x, b.y, b.z);
        } else if let Placed::Block { at, rot, half } = p {
            let _ = write!(f, " box");
            for i in 0..8 {
                let s = v3((i & 1) as f64 * 2.0 - 1.0, (i >> 1 & 1) as f64 * 2.0 - 1.0, (i >> 2) as f64 * 2.0 - 1.0);
                let c = at + rot.rot(half.mulv(s));
                let _ = write!(f, ",{:.3},{:.3},{:.3}", c.x, c.y, c.z);
            }
        }
    };
    for s in &w.solids {
        put(s.placed(), 90, 99);
    }
    for (k, a) in w.actors.iter().enumerate() {
        for g in &a.geoms {
            put(g.shape.place(a.body.p[g.link], a.body.r[g.link]), g.link, if a.mind.is_some() { k } else { 50 });
        }
    }
    if let Some(m) = w.actors.iter().find_map(|a| a.mind.as_ref()) {
        let _ = write!(f, " xi,{:.3},{:.3},{:.3},{:.3},{:.3}", m.sense.xi.x, m.sense.xi.y, m.sense.com.x, m.sense.com.y, m.sense.floor);
    }
    let _ = writeln!(f);
}

fn main() {
    let arg: Vec<String> = std::env::args().skip(1).collect();
    let num = |i: usize, d: f64| arg.get(i).and_then(|x| x.parse().ok()).unwrap_or(d);
    if arg.is_empty() {
        let t0 = std::time::Instant::now();
        let mut total = 0.0;
        for n in [0.0, 150.0, 250.0, 350.0, 450.0, 600.0] {
            let mut line = format!("{n:4} Н ");
            for ang in [0.0f64, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0] {
                let mut s = Stage::new(Kind::Floor, 1);
                let d = v3(-ang.to_radians().sin(), ang.to_radians().cos(), 0.0);
                let (mut fell, mut up) = (None, None);
                for i in 0..240 * 10 {
                    let t = i as f64 * H;
                    if (0.6..0.8).contains(&t) {
                        let b = &mut s.world.actors[0].body;
                        let at = b.at(CHEST, v3(0.0, 0.0, 0.1));
                        b.push.push((CHEST, at, d * n));
                    }
                    s.step(H);
                    total += H;
                    let m = s.world.actors[0].mind.as_ref().unwrap();
                    if m.sense.high < 0.6 && fell.is_none() {
                        fell = Some(t);
                    }
                    if fell.is_some() && up.is_none() && m.act == Act::Stand && m.sense.high > 0.9 && m.sense.tilt < 0.3 {
                        up = Some(t);
                    }
                }
                let m = s.world.actors[0].mind.as_ref().unwrap();
                line += &match (fell, up) {
                    (None, _) => format!("| {ang:3.0}° стоит, {:2} шаг ", m.steps),
                    (Some(a), Some(b)) => format!("| {ang:3.0}° упал, встал {:3.1}с", b - a),
                    (Some(_), None) => format!("| {ang:3.0}° упал {:?}   ", m.act),
                };
            }
            println!("{line}");
        }
        println!("{total:.0} с модели за {:.2} с", t0.elapsed().as_secs_f64());
        return;
    }
    let kind = KINDS[num(0, 0.0) as usize];
    let (ang, n, dur, hold) = (num(1, 0.0).to_radians(), num(2, 0.0), num(3, 5.0), num(4, 0.2));
    let mut s = Stage::new(kind, num(5, 1.0) as u64);
    let d = v3(-ang.sin(), ang.cos(), 0.0);
    let mut film = std::io::BufWriter::new(std::fs::File::create(std::env::var("FILM").unwrap_or("film.txt".into())).unwrap());
    let mode = arg.get(6).cloned().unwrap_or_default();
    s.swell = num(7, 1.0);
    for i in 0..(dur / H) as usize {
        let t = i as f64 * H;
        if (0.6..0.6 + hold).contains(&t) && mode.is_empty() {
            let b = &mut s.world.actors[0].body;
            let at = b.at(CHEST, v3(0.0, 0.0, 0.1));
            b.push.push((CHEST, at, d * n));
        }
        if i == 200 && mode == "seed" {
            let mut r = Rng::new(num(5, 1.0) as u64 * 7 + 3);
            let a = r.range(0.0, std::f64::consts::TAU);
            let j = r.range(90.0, 230.0);
            let b = &mut s.world.actors[0].body;
            b.impulse(CHEST, b.c[CHEST], v3(-a.sin(), a.cos(), 0.0) * j);
        }
        if i == 144 {
            let b = &s.world.actors[0].body;
            match mode.as_str() {
                "ball" => {
                    let at = b.c[CHEST] - d * 4.0;
                    s.throw(at + Z * 0.2, d * n + Z * 1.2, 0.14, 5.0);
                }
                "walk" => s.world.actors[0].mind.as_mut().unwrap().walk = d * n,
                m if m.starts_with("hit") => {
                    let l: usize = m[3..].parse().unwrap();
                    let at = b.c[l] - d * 0.05;
                    s.world.hit(0, l, at, d * n);
                }
                _ => {}
            }
        }
        s.step(H);
        if i % 6 == 0 {
            dump(&mut film, &s.world, t);
        }
        let a = &s.world.actors[0];
        let (b, m) = (&a.body, a.mind.as_ref().unwrap());
        if !b.sane() {
            println!("взорвалось на {t}");
            return;
        }
        if i % 12 == 0 {
            let q = &m.sense;
            if let Some(r) = m.rising_now() {
                println!("      подъём t {:.2} ведущая {} ждёт {:.2} помощь {:4.0} Н {:4.0} Нм цель выс {:.2} таз {:.2}", r.0, r.1, r.2, m.help.0.len(), m.help.1.len(), r.3, b.p[0].z);
            }
            println!(
                "{t:5.2} {:?} таз {:5.2} {:5.2} {:5.2} выс {:4.2} кси {:5.2} {:5.2} запас {:6.3} наклон {:3.0}° груз {:4.0} {:4.0} опора {:4.2} нога {:?} мимо {:4.2} страх {:3.1} защита {:3.1} хват {:?} {:?} ск {:.2}",
                m.act, b.p[0].x, b.p[0].y, b.p[0].z, q.high, q.xi.x, q.xi.y, q.margin, q.tilt.to_degrees(), m.foot[0].load, m.foot[1].load, q.grounded, m.swing, q.lost, m.panic, 0.0,
                m.grasp[0].pin, m.grasp[1].pin, b.com_vel().len()
            );
        }
    }
}
