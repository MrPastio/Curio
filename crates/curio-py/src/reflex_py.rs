//! Живое тело: мир `reflex` для `curio.figure.reflex`. Длины здесь в сантиметрах, как во всём Curio.
use pyo3::{exceptions::PyValueError, prelude::*};
use reflex::{
    human::{Build, LINKS, NAMES},
    math::{Q, V3, X, Y, Z, v3},
    mind::{Act, eyes::Task},
    stage,
    world::{Solid, World},
};

type P3 = [f64; 3];

const STEP: f64 = 1.0 / 240.0;

fn m(p: P3) -> V3 {
    v3(p[0], p[1], p[2]) * 0.01
}
fn raw(p: P3) -> V3 {
    v3(p[0], p[1], p[2])
}
fn cm(p: V3) -> P3 {
    [p.x * 100.0, p.y * 100.0, p.z * 100.0]
}
fn rows(q: Q) -> [P3; 3] {
    q.mat().0.map(|r| [r.x, r.y, r.z])
}

struct Force {
    who: usize,
    link: usize,
    f: V3,
    left: f64,
}

#[pyclass(name = "ReflexWorld", module = "curio._native", unsendable)]
struct PyWorld {
    world: World,
    forces: Vec<Force>,
}

impl PyWorld {
    fn actor(&self, i: usize) -> PyResult<&reflex::world::Actor> {
        self.world.actors.get(i).ok_or_else(|| PyValueError::new_err("reflex: нет такого тела"))
    }
    fn link(name: &str) -> PyResult<usize> {
        NAMES.iter().position(|n| *n == name).ok_or_else(|| PyValueError::new_err(format!("reflex: нет звена {name}")))
    }
}

#[pymethods]
impl PyWorld {
    #[new]
    fn new() -> PyWorld {
        PyWorld { world: World::new(), forces: vec![] }
    }

    /// Ящик среды: центр, полуразмеры, поворот (рысканье, наклон вперёд, крен) в градусах.
    fn block(&mut self, at: P3, half: P3, turn: P3, grip: bool, friction: f64) -> usize {
        let t = turn.map(f64::to_radians);
        let rot = Q::about(Z, t[0]).mul(Q::about(X, -t[1])).mul(Q::about(Y, t[2]));
        let mut s = Solid::block(m(at), m(half)).turned(rot);
        s.grip = grip;
        s.mu = friction;
        self.world.solids.push(s);
        self.world.solids.len() - 1
    }

    fn rail(&mut self, a: P3, b: P3, radius: f64) -> usize {
        self.world.solids.push(Solid::rail(m(a), m(b), radius * 0.01));
        self.world.solids.len() - 1
    }

    /// Ведомая опора: скорость, см/с, и вращение, градусы/с.
    fn drive(&mut self, solid: usize, vel: P3, spin: P3) -> PyResult<()> {
        let s = self.world.solids.get_mut(solid).ok_or_else(|| PyValueError::new_err("reflex: нет такой опоры"))?;
        s.vel = m(vel);
        s.spin = raw(spin.map(f64::to_radians));
        Ok(())
    }

    fn solid(&self, i: usize) -> PyResult<(P3, [P3; 3])> {
        let s = self.world.solids.get(i).ok_or_else(|| PyValueError::new_err("reflex: нет такой опоры"))?;
        Ok((cm(s.pos), rows(s.rot)))
    }

    /// Человек. shape — рост, масса, головы, ноги, плечи, таз, кисть, стопа, руки, шея, толщина, сила.
    fn person(&mut self, shape: [f64; 12], at: P3, heading: f64, seed: u64) -> PyResult<usize> {
        let [height, mass, heads, legs, shoulders, hips, hand, foot, arms, neck, girth, power] = shape;
        if !(shape.iter().all(|x| x.is_finite() && *x > 0.0) && (40.0..260.0).contains(&height)) {
            return Err(PyValueError::new_err("reflex: размеры тела должны быть положительными, рост от 40 до 260 см"));
        }
        let b = Build { height: height * 0.01, mass, heads, legs, shoulders, hips, hand, foot, arms, neck, girth, power };
        Ok(stage::person(&mut self.world, b, m(at), heading.to_radians(), seed))
    }

    fn ball(&mut self, at: P3, vel: P3, radius: f64, mass: f64) -> usize {
        let mut a = stage::ball(m(at), radius * 0.01, mass);
        let v = m(vel);
        a.body.v[..3].copy_from_slice(&[v.x, v.y, v.z]);
        self.world.actors.push(a);
        self.world.actors.len() - 1
    }

    /// Давить на звено силой, Н, столько-то секунд.
    fn push(&mut self, who: usize, link: &str, force: P3, seconds: f64) -> PyResult<()> {
        self.actor(who)?;
        self.forces.push(Force { who, link: PyWorld::link(link)?, f: raw(force), left: seconds });
        Ok(())
    }

    /// Ударить: импульс, Н·с, в центр звена. Тело чувствует боль.
    fn hit(&mut self, who: usize, link: &str, impulse: P3) -> PyResult<()> {
        let l = PyWorld::link(link)?;
        let at = self.actor(who)?.body.c[l];
        self.world.hit(who, l, at, raw(impulse));
        Ok(())
    }

    /// Намерения и состояние: скорость ходьбы (см/с), курс, точка взгляда, сила, опьянение, здоровье, вставать ли,
    /// чем занят (rest, talk, read — от этого зависит, как часто моргает).
    #[pyo3(signature = (who, walk=None, heading=None, look=None, strength=None, drunk=None, health=None, rise=None, task=None))]
    #[allow(clippy::too_many_arguments)]
    fn will(
        &mut self, who: usize, walk: Option<P3>, heading: Option<f64>, look: Option<P3>, strength: Option<f64>, drunk: Option<f64>, health: Option<f64>,
        rise: Option<bool>, task: Option<&str>,
    ) -> PyResult<()> {
        self.actor(who)?;
        let mind = self.world.actors[who].mind.as_mut().ok_or_else(|| PyValueError::new_err("reflex: это вещь, а не тело"))?;
        if let Some(w) = walk {
            mind.walk = m(w).flat();
        }
        if let Some(h) = heading {
            mind.heading = h.to_radians();
        }
        if let Some(p) = look {
            mind.look = Some(m(p));
        }
        mind.strength = strength.unwrap_or(mind.strength);
        mind.drunk = drunk.unwrap_or(mind.drunk);
        mind.health = health.unwrap_or(mind.health);
        mind.stubborn = rise.unwrap_or(mind.stubborn);
        if let Some(t) = task {
            mind.eyes.task = match t {
                "rest" => Task::Rest,
                "talk" => Task::Talk,
                "read" => Task::Read,
                _ => return Err(PyValueError::new_err(format!("reflex: нет занятия {t}, есть rest, talk, read"))),
            };
        }
        Ok(())
    }

    /// Прожить seconds секунд.
    fn advance(&mut self, seconds: f64) -> PyResult<()> {
        for _ in 0..(seconds / STEP).round() as usize {
            for f in &mut self.forces {
                let b = &mut self.world.actors[f.who].body;
                let at = b.c[f.link];
                b.push.push((f.link, at, f.f));
                f.left -= STEP;
            }
            self.forces.retain(|f| f.left > 0.0);
            self.world.step(STEP);
            if self.world.actors.iter().any(|a| !a.body.sane()) {
                return Err(PyValueError::new_err("reflex: расчёт разошёлся"));
            }
        }
        Ok(())
    }

    /// Лицо сейчас: где глаза, см, куда смотрят (единичный вектор), насколько сомкнуты веки и насколько страшно, 0…1.
    fn face(&self, who: usize) -> PyResult<(P3, P3, f64, f64)> {
        let a = self.actor(who)?;
        let mind = a.mind.as_ref().ok_or_else(|| PyValueError::new_err("reflex: это вещь, а не тело"))?;
        let g = mind.eyes.gaze;
        Ok((cm(a.body.at(reflex::human::HEAD, v3(0.0, 0.08, 0.05))), [g.x, g.y, g.z], mind.eyes.lid, mind.panic))
    }

    /// Тело сейчас: действие, звенья (начало в см, поворот), нагрузка на кисти, Н, и доля чужой помощи при подъёме.
    #[allow(clippy::type_complexity)]
    fn state(&self, who: usize) -> PyResult<(&'static str, Vec<(P3, [P3; 3])>, [f64; 2], f64)> {
        let a = self.actor(who)?;
        let b = &a.body;
        let Some(mind) = &a.mind else {
            return Ok(("вещь", vec![(cm(b.pos), rows(b.rot))], [0.0; 2], 0.0));
        };
        let act = match mind.act {
            Act::Stand => "stand",
            Act::Step => "step",
            Act::Fall => "fall",
            Act::Air => "air",
            Act::Down => "down",
            Act::Rise => "rise",
        };
        let links = (0..LINKS).map(|i| (cm(b.p[i]), rows(b.r[i]))).collect();
        let hand = [0, 1].map(|i| {
            let held = mind.grasp[i].pin.is_some() as u8 as f64 * 100.0;
            a.load[reflex::human::WRIST[i]].0.len() + held
        });
        Ok((act, links, hand, mind.help.0.len() / (b.mass * 9.81)))
    }
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyWorld>()
}
