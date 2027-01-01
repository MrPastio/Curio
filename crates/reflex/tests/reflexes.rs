//! Рефлексы: не «похоже ли на правду», а проверяемые свойства — удержался, подставил руки раньше головы,
//! не шагнул в пустоту, ухватился.

use reflex::human::*;
use reflex::math::*;
use reflex::mind::{Act, Mind};
use reflex::stage::*;

const H: f64 = 1.0 / 240.0;

fn run(s: &mut Stage, seconds: f64, mut each: impl FnMut(&mut Stage, f64)) {
    for _ in 0..(seconds / H) as usize {
        let t = s.world.time;
        each(s, t);
        s.step(H);
        for a in &s.world.actors {
            assert!(a.body.sane(), "физика разошлась на {t:.2} с");
        }
    }
}

fn mind(s: &Stage) -> &Mind {
    s.world.actors[0].mind.as_ref().unwrap()
}

fn shove(s: &mut Stage, t: f64, from: f64, dur: f64, f: V3) {
    if (from..from + dur).contains(&t) {
        let b = &mut s.world.actors[0].body;
        let at = b.at(CHEST, v3(0.0, 0.0, 0.1));
        b.push.push((CHEST, at, f));
    }
}

fn dir(deg: f64) -> V3 {
    let a = deg.to_radians();
    v3(-a.sin(), a.cos(), 0.0)
}

#[test]
fn stands_quietly() {
    let mut s = Stage::new(Kind::Floor, 1);
    run(&mut s, 20.0, |_, _| {});
    let m = mind(&s);
    assert_eq!(m.steps, 0);
    assert!(m.sense.tilt < 0.09 && s.world.actors[0].body.pos.flat().len() < 0.12);
}

#[test]
fn catches_a_strong_push_from_any_side() {
    // 60 Н·с — толчок двумя руками с шагом вперёд.
    for k in 0..12 {
        let mut s = Stage::new(Kind::Floor, k);
        let d = dir(k as f64 * 30.0);
        run(&mut s, 6.0, |s, t| {
            shove(s, t, 0.5, 0.2, d * 300.0);
            assert!(mind(s).sense.high > 0.6, "упал от толчка под {}°", k * 30);
        });
        let m = mind(&s);
        assert!(m.steps > 0, "даже не шагнул");
        assert!(matches!(m.act, Act::Stand) && m.sense.tilt < 0.25);
    }
}

#[test]
fn hands_meet_the_floor_before_the_head() {
    for (deg, seed) in [(0.0, 1), (20.0, 2), (-20.0, 3), (90.0, 4), (180.0, 5), (200.0, 6)] {
        let mut s = Stage::new(Kind::Floor, seed);
        let (mut hand, mut head) = (None, None);
        run(&mut s, 3.0, |s, t| {
            shove(s, t, 0.5, 0.2, dir(deg) * 1300.0);
            let a = &s.world.actors[0];
            if (0..2).any(|i| a.load[WRIST[i]].0.z > 20.0 || a.load[ELBOW[i]].0.z > 20.0) {
                hand.get_or_insert(t);
            }
            if a.load[HEAD].0.z > 20.0 {
                head.get_or_insert(t);
            }
        });
        let hand = hand.expect("рук не подставил");
        assert!(head.is_none_or(|h| hand < h), "под {deg}° голова встретила пол раньше рук");
    }
}

#[test]
fn gets_up_after_a_fall() {
    let mut ok = 0;
    for k in 0..10 {
        let mut s = Stage::new(Kind::Floor, k);
        let mut down = false;
        run(&mut s, 14.0, |s, t| {
            shove(s, t, 0.5, 0.2, dir(k as f64 * 36.0) * 1200.0);
            down |= mind(s).act == Act::Down;
        });
        assert!(down, "не упал от 240 Н·с");
        ok += (mind(&s).act == Act::Stand && mind(&s).sense.high > 0.9) as u32;
    }
    assert!(ok >= 9, "встал только {ok} раз из 10");
}

#[test]
fn grabs_the_rail_when_falling_into_it() {
    let mut held = 0;
    for k in 0..6 {
        let mut s = Stage::new(Kind::Rails, k);
        let mut grip = false;
        run(&mut s, 3.0, |s, t| {
            shove(s, t, 0.5, 0.2, dir(if k % 2 == 0 { 90.0 } else { -90.0 }) * 700.0);
            grip |= mind(s).grasp.iter().any(|g| g.pin.is_some());
        });
        held += grip as u32;
    }
    assert!(held >= 4, "ухватился только {held} раз из 6");
}

#[test]
fn does_not_step_into_the_void() {
    // Спиной к краю, до него полметра: слабый толчок должен кончиться на крыше.
    for k in 0..5 {
        let mut s = Stage::new(Kind::Roof, k);
        run(&mut s, 5.0, |s, t| shove(s, t, 0.5, 0.2, v3(0.0, 150.0, 0.0)));
        assert!(s.world.actors[0].body.pos.z > 0.7, "шагнул с крыши");
    }
}

#[test]
fn a_shot_leg_gives_way() {
    let mut s = Stage::new(Kind::Floor, 1);
    let mut low = 9.0f64;
    run(&mut s, 2.5, |s, t| {
        if (t - 0.5).abs() < H * 0.5 {
            let at = s.world.actors[0].body.c[HIP[0]];
            s.world.hit(0, HIP[0], at, v3(0.0, -18.0, 0.0));
        }
        low = low.min(mind(s).sense.high);
    });
    assert!(low < 0.9, "нога держит как ни в чём не бывало");
    assert!(mind(&s).wounds.iter().any(|w| w.link == HIP[0]));
}

#[test]
fn covers_the_face_from_a_ball_it_can_see() {
    let near = |seen: bool| {
        let mut s = Stage::new(Kind::Floor, 1);
        let y = if seen { 1.0 } else { -1.0 };
        let mut best = 9.0f64;
        run(&mut s, 1.2, |s, t| {
            if (t - 0.5).abs() < H * 0.5 {
                let head = s.world.actors[0].body.c[HEAD];
                s.throw(head + v3(0.0, 4.5 * y, 0.05), v3(0.0, -9.0 * y, 2.2), 0.12, 2.0);
            }
            let b = &s.world.actors[0].body;
            if t < 0.95 {
                best = best.min((b.c[WRIST[0]] - b.c[HEAD]).len());
            }
        });
        best
    };
    let (front, back) = (near(true), near(false));
    assert!(front < 0.42, "руки не подняты: {front:.2} м до лица");
    assert!(back > front + 0.15, "закрылся от того, чего не видел");
}

#[test]
fn balances_on_a_rolling_deck() {
    let mut s = Stage::new(Kind::Deck, 1);
    run(&mut s, 20.0, |s, _| assert!(mind(s).sense.high > 0.6, "не удержался на палубе"));
}

#[test]
fn walks_by_falling_forward() {
    let mut s = Stage::new(Kind::Floor, 1);
    run(&mut s, 8.0, |s, t| {
        let m = s.world.actors[0].mind.as_mut().unwrap();
        m.walk = if t > 0.5 { v3(0.0, 1.1, 0.0) } else { ZERO };
        assert!(m.sense.high > 0.75);
    });
    let p = s.world.actors[0].body.pos;
    assert!(p.y > 3.0 && p.x.abs() < 0.8, "ушёл в {p:?}");
}

#[test]
fn the_same_seed_gives_the_same_take() {
    let take = || {
        let mut s = Stage::new(Kind::Crowd, 9);
        run(&mut s, 3.0, |s, t| shove(s, t, 0.5, 0.2, v3(40.0, 800.0, 0.0)));
        s.world.actors.iter().flat_map(|a| a.body.p.clone()).collect::<Vec<_>>()
    };
    assert_eq!(take(), take());
}

#[test]
fn nothing_explodes_under_random_blows() {
    for (k, kind) in KINDS.iter().enumerate() {
        for seed in 0..4 {
            let mut s = Stage::new(*kind, seed);
            let mut r = Rng::new(seed * 31 + k as u64);
            run(&mut s, 8.0, |s, _| {
                if r.unit() < H * 1.2 {
                    let l = (r.unit() * LINKS as f64) as usize;
                    let j = v3(r.gauss(), r.gauss(), r.gauss() * 0.5).unit() * r.range(5.0, 160.0);
                    let at = s.world.actors[0].body.c[l];
                    s.world.hit(0, l, at, j);
                }
            });
            let b = &s.world.actors[0].body;
            let fast = (0..LINKS).map(|l| b.vel_at(l, b.c[l]).len()).fold(0.0, f64::max);
            assert!(fast < 40.0, "{kind:?}: звено летит со скоростью {fast:.0} м/с");
        }
    }
}
