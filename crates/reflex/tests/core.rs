//! Физика без рефлексов: законы сохранения, покой, суставы.

use reflex::body::*;
use reflex::human::*;
use reflex::math::*;
use reflex::shape::Shape;
use reflex::world::*;

const H: f64 = 1.0 / 240.0;

fn loose(b: &mut Body) {
    for l in &mut b.links {
        l.drag = 0.0;
        l.range = Range::None;
    }
}

#[test]
fn momentum_is_kept_in_free_flight() {
    let (mut b, _, _) = human(MAN);
    loose(&mut b);
    b.gravity = ZERO;
    let mut r = Rng::new(3);
    for v in b.v.iter_mut() {
        *v = r.range(-2.0, 2.0);
    }
    b.update();
    let (v0, h0) = (b.com_vel(), b.spin().0);
    let e0 = b.energy();
    for _ in 0..4800 {
        b.update();
        b.advance(1.0 / 9600.0);
        b.integrate(1.0 / 9600.0);
    }
    b.update();
    let (v1, h1) = (b.com_vel(), b.spin().0);
    println!("v {v0:?} → {v1:?}\nL {h0:?} → {h1:?}\nE {e0} → {}", b.energy());
    assert!((v1 - v0).len() < 0.02 * v0.len().max(1.0));
    assert!((h1 - h0).len() < 0.02 * h0.len());
    assert!((b.energy() - e0).abs() < 0.03 * e0);
}

#[test]
fn pendulum_has_the_right_period() {
    let mut l = Body::rigid(1e9, v3(1e9, 1e9, 1e9), ZERO, Q::ID).links.remove(0);
    l.name = "base";
    let bob = Link { name: "bob", parent: Some(0), joint: Joint::Ball, com: v3(0.0, 0.0, -1.0), mass: 1.0, inertia: v3(1e-4, 1e-4, 1e-4), ..l.clone() };
    let mut b = Body::new(vec![l, bob]);
    b.q[1] = Q::about(X, 0.1);
    let h = 1e-3;
    let (mut t, mut last, mut hits) = (0.0, 0.1, vec![]);
    while hits.len() < 3 {
        b.update();
        b.push.push((0, b.c[0], v3(0.0, 0.0, 9.81 * 1e9)));
        b.update();
        b.advance(h);
        b.push.clear();
        b.integrate(h);
        t += h;
        let a = b.q[1].log().x;
        if last > 0.0 && a <= 0.0 {
            hits.push(t);
        }
        last = a;
    }
    let period = hits[1] - hits[0];
    println!("период {period}");
    assert!((period - std::f64::consts::TAU / 9.81f64.sqrt()).abs() < 0.01);
}

#[test]
fn crate_rests_and_slides_like_friction_says() {
    let mut w = World::new().floor();
    let half = v3(0.2, 0.2, 0.2);
    let b = Body::rigid(20.0, v3(0.53, 0.53, 0.53), v3(0.0, 0.0, 0.21), Q::ID);
    w.actors.push(Actor::thing(b, vec![Geom { link: 0, shape: Shape::Block { at: ZERO, rot: Q::ID, half }, mu: 0.5, group: 0, hits: 0 }]));
    for _ in 0..480 {
        w.step(H);
    }
    let b = &w.actors[0].body;
    println!("{:?} {:?}", b.pos, b.v);
    assert!((b.pos.z - 0.2).abs() < 0.004 && b.v.iter().all(|v| v.abs() < 0.01));
    w.actors[0].body.v[0] = 3.0;
    let x0 = w.actors[0].body.pos.x;
    for _ in 0..720 {
        w.step(H);
    }
    let mu = (0.5f64 * 0.85).sqrt();
    let want = 9.0 / (2.0 * mu * 9.81);
    println!("путь {} ждали {want}", w.actors[0].body.pos.x - x0);
    assert!((w.actors[0].body.pos.x - x0 - want).abs() < 0.08 * want);
}

#[test]
fn limp_body_falls_and_lies_still() {
    let mut w = World::new().floor();
    let (mut b, g, _) = human(MAN);
    b.rot = Q::about(X, 0.1);
    w.actors.push(Actor::thing(b, g));
    for _ in 0..240 * 6 {
        w.step(H);
        assert!(w.actors[0].body.sane());
    }
    let b = &w.actors[0].body;
    let low = b.c.iter().map(|c| c.z).fold(f64::INFINITY, f64::min);
    let fast = (0..LINKS).map(|i| b.vel_at(i, b.c[i]).len()).fold(0.0, f64::max);
    println!("таз {:?}, нижнее {low}, скорость {fast}", b.pos);
    assert!(b.pos.z < 0.25 && low > 0.0 && fast < 0.15);
}
