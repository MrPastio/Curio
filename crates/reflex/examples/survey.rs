//! Опрос: случайные удары во всех средах. Считает, сколько раз тело встало, за сколько, держалось ли за
//! что-нибудь и не сломалась ли физика.

use reflex::human::*;
use reflex::math::*;
use reflex::mind::Act;
use reflex::stage::*;

fn main() {
    let h = 1.0 / 240.0;
    let runs: u64 = std::env::args().nth(1).and_then(|x| x.parse().ok()).unwrap_or(24);
    for kind in KINDS {
        let (mut fell, mut rose, mut wait, mut held, mut broke, mut fast, mut worst) = (0, 0, 0.0, 0, 0, 0.0f64, vec![]);
        for k in 0..runs {
            let mut r = Rng::new(k * 7 + 3);
            let mut s = Stage::new(kind, k);
            let a = r.range(0.0, std::f64::consts::TAU);
            let (d, j) = (v3(-a.sin(), a.cos(), 0.0), r.range(90.0, 230.0));
            let (mut down, mut up, mut grip) = (None, None, false);
            for i in 0..240 * 14 {
                let t = i as f64 * h;
                s.step(h);
                if i == 200 {
                    let b = &mut s.world.actors[0].body;
                    b.impulse(CHEST, b.c[CHEST], d * j);
                }
                let (b, m) = (&s.world.actors[0].body, s.world.actors[0].mind.as_ref().unwrap());
                if !b.sane() {
                    broke += 1;
                    break;
                }
                for l in 0..LINKS {
                    fast = fast.max(b.vel_at(l, b.c[l]).len());
                }
                grip |= m.grasp.iter().any(|g| g.pin.is_some());
                if matches!(m.act, Act::Down | Act::Fall) && !m.staggering() && down.is_none() {
                    down = Some(t);
                }
                if down.is_some() && up.is_none() && m.act == Act::Stand && m.sense.tilt < 0.3 && m.sense.high > 0.9 {
                    up = Some(t);
                }
            }
            held += grip as u32;
            if let Some(a) = down {
                fell += 1;
                if let Some(b) = up {
                    rose += 1;
                    wait += b - a;
                } else {
                    worst.push(k);
                }
            }
        }
        println!("{kind:?}: упал {fell}/{runs}, встал {rose} за {:.1} с, хватался {held}, сломалось {broke}, скорость звена до {fast:.0} м/с, не встал: {worst:?}", wait / (rose.max(1)) as f64);
    }
}
