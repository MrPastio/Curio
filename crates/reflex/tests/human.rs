//! Тело против людей. Каждый тест — опыт из литературы с тем же воздействием и тем, что вышло у испытуемых;
//! источники — docs/REFLEX.md. Допуски широкие: у живых разброс тоже немаленький.

use reflex::human::*;
use reflex::math::*;
use reflex::mind::*;
use reflex::stage::*;
use reflex::trial::*;

fn push(chest: bool, deg: f64, n: f64, dur: f64) -> Try {
    Try::Push { chest, deg, n, dur }
}

/// Сила, от которой шагает половина проб, в долях веса.
fn threshold(chest: bool, deg: f64, dur: f64) -> f64 {
    let (mut lo, mut hi) = (0.01, 0.9);
    for _ in 0..7 {
        let x = 0.5 * (lo + hi);
        let n = (0..4).filter(|&k| run(push(chest, deg, x * BW, dur), k, dur + 1.2, |_| {}).steps > 0).count();
        if n >= 2 { hi = x } else { lo = x }
    }
    0.5 * (lo + hi)
}

#[test]
fn nobody_knows_about_a_push_before_the_nerves_do() {
    // Грудь толкнули: пока весть в пути, активный момент голеностопа тот же, что и без толчка.
    let trace = |n: f64| {
        let mut s = Stage::new(Kind::Floor, 1);
        let mut v = vec![];
        for i in 0..480 {
            let b = &mut s.world.actors[0].body;
            if (240..288).contains(&i) {
                let at = b.at(CHEST, v3(0.0, 0.0, 0.1));
                b.push.push((CHEST, at, Y * n));
            }
            s.step(H);
            let b = &s.world.actors[0].body;
            v.push((0..2).map(|k| b.active[b.links[ANKLE[k]].dof]).sum::<f64>());
        }
        v
    };
    let (calm, hit) = (trace(0.0), trace(200.0));
    let late = (240..480).find(|&i| (calm[i] - hit[i]).abs() > 8.0).expect("не отозвался") - 240;
    let ms = late as f64 * H * 1e3;
    // Возбуждение через 80–140 мс, сила ещё на 10–17 мс позже.
    assert!((85.0..180.0).contains(&ms), "голеностоп ответил через {ms:.0} мс");
}

#[test]
fn a_foot_leaves_the_ground_when_a_human_foot_would() {
    // McIlroy и Maki, 1993: в среднем 250 мс, самый быстрый — 160.
    let mut t = vec![];
    for k in 0..8 {
        let o = run(Try::Platform { deg: 0.0, a: 2.0 + 0.2 * k as f64 }, k, 1.5, |_| {});
        t.extend(o.off);
    }
    assert!(t.len() >= 6, "на платформе почти не шагает");
    let mean = t.iter().sum::<f64>() / t.len() as f64;
    let first = t.iter().copied().fold(9.0, f64::min);
    assert!(first > 0.14, "самый быстрый отрыв {:.0} мс", first * 1e3);
    assert!((0.19..0.40).contains(&mean), "в среднем {:.0} мс", mean * 1e3);
}

#[test]
fn a_steady_pull_makes_it_step_at_about_a_tenth_of_its_weight() {
    // Robert и др., 2018: пояс, дольше 1,5 с, половина шагает при ~10 % веса.
    let f = threshold(false, 0.0, 1.5);
    assert!((0.06..0.14).contains(&f), "шагает при {:.1} % веса", f * 100.0);
}

#[test]
fn a_short_push_needs_more_force_than_a_long_one() {
    let (a, b, c) = (threshold(true, 0.0, 0.1), threshold(true, 0.0, 0.3), threshold(true, 0.0, 1.5));
    assert!(a > 1.6 * b && b > 1.2 * c, "пороги {a:.2} {b:.2} {c:.2} не падают с длительностью");
}

#[test]
fn released_from_a_lean_it_recovers_about_as_far_as_people_do() {
    // Thelen, 2000: молодые мужчины — до 32°. Ниже 15° падать стыдно, дальше 40° держать нечем.
    let ok = |d: f64| (0..4).filter(|&k| run(Try::Lean(d), k, 3.5, |_| {}).fell.is_none()).count();
    assert!(ok(15.0) >= 3, "не поймал себя из 15°");
    assert!(ok(22.0) >= 2, "не поймал себя из 22°");
    assert!(ok(42.0) == 0, "поймал себя из 42°: люди так не умеют");
}

#[test]
fn hard_shoves_knock_it_down_and_soft_ones_do_not() {
    let fell = |n: f64| (0..12).filter(|&k| run(push(true, k as f64 * 30.0, n, 0.2), k, 4.0, |_| {}).fell.is_some()).count();
    assert!(fell(110.0) == 0, "падает от слабого толчка");
    assert!(fell(700.0) >= 10, "держит 140 Н·с: живой человек от такого падает");
}

#[test]
fn quiet_standing_is_alive_but_small() {
    let o = run(Try::Still, 2, 30.0, |_| {});
    assert!(o.fell.is_none() && o.steps == 0);
    for s in o.sway {
        assert!((0.0005..0.012).contains(&s), "центр масс гуляет на {:.1} мм", s * 1e3);
    }
}

#[test]
fn leans_into_a_steady_wind() {
    // Ровная сила в спину 5 % веса: центр масс уходит назад, навстречу ей, и стоит там.
    let mut s = Stage::new(Kind::Floor, 1);
    let mut com = [0.0; 2];
    for i in 0..240 * 6 {
        let b = &mut s.world.actors[0].body;
        if i > 240 * 2 {
            let (at, grow) = (b.c[CHEST], ((i - 480) as f64 / 240.0).min(1.0));
            b.push.push((CHEST, at, Y * (0.05 * BW * grow)));
        }
        s.step(H);
        if i == 470 {
            com[0] = s.world.actors[0].body.com().y;
        }
    }
    com[1] = s.world.actors[0].body.com().y;
    let m = s.world.actors[0].mind.as_ref().unwrap();
    assert_eq!(m.saves, 0, "от ровного ветра не шагают");
    assert!(com[1] < com[0] - 0.008, "не наклонился навстречу: {:.3} → {:.3}", com[0], com[1]);
}

#[test]
fn delays_are_not_up_for_evolution() {
    for bad in ["react", "delay", "late", "emd", "postural", "spinal"] {
        assert!(!Genes::NAMES.contains(&bad), "задержка {bad} снова среди генов");
    }
    let n = reflex::nerve::Nerve::default();
    assert!((0.080..=0.140).contains(&n.postural) && (0.010..=0.017).contains(&n.tissue.emd));
}
