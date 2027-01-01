//! Нервы и мышечная ткань: сколько времени проходит от события до силы.
//!
//! Здесь только физиология. Отбор (`examples/evolve.rs`) этих чисел не видит: он награждает живучесть и
//! при первой возможности убирает задержки совсем, как уже случилось с прежним геном `react`.
//! Источники и надёжность каждого числа — docs/REFLEX.md, раздел «Задержки».

use crate::math::Rng;

#[derive(Clone, Debug, PartialEq)]
pub struct Nerve {
    /// Спинальный ответ: растяжение мышцы, касание стопы, боль, с до начала возбуждения мышцы.
    pub spinal: f64,
    /// Постуральный ответ: толчок → возбуждение мышц ног и рук, с (у людей 80–140 мс).
    pub postural: f64,
    /// Сколько ещё держать тревогу, прежде чем решиться на шаг, с.
    pub decide: f64,
    /// Увиденное: от картинки до команды, с.
    pub visual: f64,
    /// Вестибулоокулярный рефлекс, с.
    pub vor: f64,
    /// Упругость голеностопа без всяких нервов, доля от m·g·h.
    pub tonus: f64,
    pub tissue: Tissue,
}

/// Ткань: между командой и силой стоят сцепление с сухожилием и химия.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Tissue {
    /// Электромеханическая задержка, с.
    pub emd: f64,
    /// Постоянные времени возбуждения и расслабления, с.
    pub rise: f64,
    pub fall: f64,
    /// Скорость сустава, на которой мышца уже не успевает тянуть, рад/с: десять своих длин в секунду
    /// (волокно 10 см) на плече 4 см.
    pub quick: f64,
}

impl Tissue {
    /// Опоздание силы за командой при плавном движении: мозг знает о нём и командует заранее.
    pub fn lag(&self) -> f64 {
        self.emd + self.rise
    }
}

impl Default for Nerve {
    fn default() -> Nerve {
        Nerve {
            spinal: 0.040,
            postural: 0.105,
            decide: 0.030,
            visual: 0.150,
            vor: 0.010,
            tonus: 0.75,
            tissue: Tissue { emd: 0.012, rise: 0.015, fall: 0.050, quick: 25.0 },
        }
    }
}

impl Nerve {
    /// Люди немного разные: постуральная задержка гуляет в пределах измеренных 80–140 мс.
    pub fn someone(rng: &mut Rng) -> Nerve {
        let n = Nerve::default();
        let mut vary = |x: f64| x * (1.0 + 0.07 * rng.gauss().clamp(-2.0, 2.0));
        Nerve { spinal: vary(n.spinal), postural: vary(n.postural), decide: vary(n.decide), visual: vary(n.visual), ..n }
    }
}

const DEPTH: usize = 128;

/// Линия задержки: кладут каждый шаг, читают то, что было столько-то секунд назад.
#[derive(Clone, Debug)]
pub struct Line<T> {
    buf: Vec<T>,
    at: usize,
}

impl<T> Default for Line<T> {
    fn default() -> Line<T> {
        Line { buf: vec![], at: 0 }
    }
}

impl<T: Clone> Line<T> {
    /// До первого события всё было так же, как сейчас.
    pub fn put(&mut self, x: T) {
        if self.buf.is_empty() {
            self.buf = vec![x; DEPTH];
            return;
        }
        self.at = (self.at + 1) % DEPTH;
        self.buf[self.at] = x;
    }
    pub fn ago(&self, seconds: f64, h: f64) -> &T {
        let k = ((seconds / h).round().max(0.0) as usize).min(DEPTH - 1);
        &self.buf[(self.at + DEPTH - k) % DEPTH]
    }
    pub fn ready(&self) -> bool {
        !self.buf.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn line_returns_the_past() {
        let mut l = Line::default();
        for i in 0..300 {
            l.put(i);
        }
        assert_eq!(*l.ago(0.0, 0.01), 299);
        assert_eq!(*l.ago(0.1, 0.01), 289);
        let mut fresh = Line::default();
        fresh.put(7);
        assert_eq!(*fresh.ago(0.2, 0.01), 7);
    }
}
