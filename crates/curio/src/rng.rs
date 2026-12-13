//! Генератор случайных чисел, совместимый с `numpy.random.default_rng(seed)`.
//!
//! Цепочка та же, что в NumPy: целое зерно → `SeedSequence` (пул из четырёх 32-битных слов) →
//! `PCG64` (128-битный LCG с выходом XSL-RR). Распределения `random`, `random_f32`, `uniform`,
//! `integers`, `standard_normal` дают те же числа в том же порядке, поэтому сцена, написанная
//! с зерном в Python, и её перенос на Rust рисуют один и тот же снег, ту же дрожь линии.

use crate::ziggurat::{FI, KI, WI, ZIGGURAT_NOR_INV_R, ZIGGURAT_NOR_R};

const INIT_A: u32 = 0x43b0_d7e5;
const MULT_A: u32 = 0x931e_8875;
const INIT_B: u32 = 0x8b51_f9dd;
const MULT_B: u32 = 0x58f3_8ded;
const MIX_MULT_L: u32 = 0xca01_f9dd;
const MIX_MULT_R: u32 = 0x4973_f715;
const POOL: usize = 4;
const PCG_MULT: u128 = (2_549_297_995_355_413_924u128 << 64) + 4_865_540_595_714_422_341u128;

fn hashmix(value: u32, hc: &mut u32) -> u32 {
    let mut v = value ^ *hc;
    *hc = hc.wrapping_mul(MULT_A);
    v = v.wrapping_mul(*hc);
    v ^ (v >> 16)
}

fn mix(x: u32, y: u32) -> u32 {
    let r = MIX_MULT_L.wrapping_mul(x).wrapping_sub(MIX_MULT_R.wrapping_mul(y));
    r ^ (r >> 16)
}

/// Пул `SeedSequence(seed)`: энтропия — зерно, разложенное на 32-битные слова (младшие первыми).
fn seed_pool(seed: u128) -> [u32; POOL] {
    let mut ent = Vec::new();
    let mut n = seed;
    if n == 0 {
        ent.push(0);
    }
    while n > 0 {
        ent.push((n & 0xffff_ffff) as u32);
        n >>= 32;
    }
    let mut pool = [0u32; POOL];
    let mut hc = INIT_A;
    for (i, p) in pool.iter_mut().enumerate() {
        *p = hashmix(ent.get(i).copied().unwrap_or(0), &mut hc);
    }
    for src in 0..POOL {
        for dst in 0..POOL {
            if src != dst {
                let h = hashmix(pool[src], &mut hc);
                pool[dst] = mix(pool[dst], h);
            }
        }
    }
    for &e in ent.iter().skip(POOL) {
        for p in pool.iter_mut() {
            let h = hashmix(e, &mut hc);
            *p = mix(*p, h);
        }
    }
    pool
}

/// `SeedSequence.generate_state(n, uint64)`.
fn generate_state_u64(pool: &[u32; POOL], n: usize) -> Vec<u64> {
    let mut hc = INIT_B;
    let words: Vec<u32> = (0..2 * n)
        .map(|i| {
            let mut d = pool[i % POOL] ^ hc;
            hc = hc.wrapping_mul(MULT_B);
            d = d.wrapping_mul(hc);
            d ^ (d >> 16)
        })
        .collect();
    (0..n)
        .map(|i| words[2 * i] as u64 | ((words[2 * i + 1] as u64) << 32))
        .collect()
}

/// PCG64 с распределениями `numpy.random.Generator`.
#[derive(Clone, Debug)]
pub struct Rng {
    state: u128,
    inc: u128,
    has32: bool,
    buf32: u32,
}

impl Rng {
    /// То же, что `numpy.random.default_rng(seed)`.
    pub fn new(seed: u64) -> Self {
        Self::from_u128(seed as u128)
    }

    pub fn from_u128(seed: u128) -> Self {
        let v = generate_state_u64(&seed_pool(seed), 4);
        let s = ((v[0] as u128) << 64) | v[1] as u128;
        let i = ((v[2] as u128) << 64) | v[3] as u128;
        let mut r = Rng { state: 0, inc: (i << 1) | 1, has32: false, buf32: 0 };
        r.step();
        r.state = r.state.wrapping_add(s);
        r.step();
        r
    }

    #[inline]
    fn step(&mut self) {
        self.state = self.state.wrapping_mul(PCG_MULT).wrapping_add(self.inc);
    }

    /// Сырые 64 бита (`PCG64.random_raw`).
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.step();
        let s = self.state;
        ((s >> 64) as u64 ^ s as u64).rotate_right((s >> 122) as u32)
    }

    /// 32 бита: половинки одного 64-битного числа по очереди, как в NumPy.
    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        if self.has32 {
            self.has32 = false;
            return self.buf32;
        }
        let n = self.next_u64();
        self.has32 = true;
        self.buf32 = (n >> 32) as u32;
        n as u32
    }

    /// `random()`: равномерно в [0, 1), 53 бита.
    #[inline]
    pub fn random(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0)
    }

    /// `random(dtype=float32)`: равномерно в [0, 1), 24 бита.
    #[inline]
    pub fn random_f32(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 * (1.0 / 16_777_216.0)
    }

    /// `uniform(lo, hi)`.
    #[inline]
    pub fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.random()
    }

    /// `integers(lo, hi)`: целое в [lo, hi) (метод Лемира, как в NumPy).
    pub fn integers(&mut self, lo: i64, hi: i64) -> i64 {
        assert!(hi > lo, "integers: пустой диапазон {lo}..{hi}");
        let rng = (hi - 1).wrapping_sub(lo) as u64;
        let off = lo as u64;
        let v = if rng == 0 {
            0
        } else if rng <= 0xffff_ffff {
            if rng == 0xffff_ffff {
                self.next_u32() as u64
            } else {
                self.lemire32(rng as u32) as u64
            }
        } else if rng == u64::MAX {
            self.next_u64()
        } else {
            self.lemire64(rng)
        };
        off.wrapping_add(v) as i64
    }

    fn lemire32(&mut self, rng: u32) -> u32 {
        let excl = rng.wrapping_add(1);
        let mut m = self.next_u32() as u64 * excl as u64;
        let mut left = m as u32;
        if left < excl {
            let thr = (u32::MAX - rng) % excl;
            while left < thr {
                m = self.next_u32() as u64 * excl as u64;
                left = m as u32;
            }
        }
        (m >> 32) as u32
    }

    fn lemire64(&mut self, rng: u64) -> u64 {
        let excl = rng.wrapping_add(1);
        let mut m = self.next_u64() as u128 * excl as u128;
        let mut left = m as u64;
        if left < excl {
            let thr = (u64::MAX - rng) % excl;
            while left < thr {
                m = self.next_u64() as u128 * excl as u128;
                left = m as u64;
            }
        }
        (m >> 64) as u64
    }

    /// `standard_normal()`: зиккурат NumPy с его таблицами.
    pub fn standard_normal(&mut self) -> f64 {
        loop {
            let mut r = self.next_u64();
            let idx = (r & 0xff) as usize;
            r >>= 8;
            let sign = r & 1;
            let rabs = (r >> 1) & 0x000f_ffff_ffff_ffff;
            let mut x = rabs as f64 * WI[idx];
            if sign == 1 {
                x = -x;
            }
            if rabs < KI[idx] {
                return x;
            }
            if idx == 0 {
                loop {
                    let xx = -ZIGGURAT_NOR_INV_R * (-self.random()).ln_1p();
                    let yy = -(-self.random()).ln_1p();
                    if yy + yy > xx * xx {
                        return if (rabs >> 8) & 1 == 1 { -(ZIGGURAT_NOR_R + xx) } else { ZIGGURAT_NOR_R + xx };
                    }
                }
            } else if (FI[idx - 1] - FI[idx]) * self.random() + FI[idx] < (-0.5 * x * x).exp() {
                return x;
            }
        }
    }

    /// `normal(loc, scale)`.
    #[inline]
    pub fn normal(&mut self, loc: f64, scale: f64) -> f64 {
        loc + scale * self.standard_normal()
    }

    /// `random(n)` пачкой.
    pub fn random_vec(&mut self, n: usize) -> Vec<f64> {
        (0..n).map(|_| self.random()).collect()
    }

    /// `uniform(lo, hi, n)` пачкой.
    pub fn uniform_vec(&mut self, lo: f64, hi: f64, n: usize) -> Vec<f64> {
        (0..n).map(|_| self.uniform(lo, hi)).collect()
    }

    /// `normal(size=n)` пачкой.
    pub fn normal_vec(&mut self, n: usize) -> Vec<f64> {
        (0..n).map(|_| self.standard_normal()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Эталоны — из NumPy 2.x: np.random.default_rng(seed).<метод>.
    #[test]
    fn raw_matches_numpy() {
        // np.random.PCG64(0).random_raw(3)
        let mut r = Rng::new(0);
        let got: Vec<u64> = (0..3).map(|_| r.next_u64()).collect();
        assert_eq!(got, vec![0xa30f_ebcf_d9c2_825f, 0x4510_bdf8_82d9_d721, 0x0a7d_3da9_4ecd_e8b8]);
    }

    #[test]
    fn distributions_match_numpy() {
        // g = default_rng(12345); g.random(); g.uniform(-3, 5); g.integers(0, 100);
        // g.standard_normal(); g.random(dtype=float32)
        let mut g = Rng::new(12345);
        assert_eq!(g.random(), 0.22733602246716966);
        assert_eq!(g.uniform(-3.0, 5.0), -0.46593328232197706);
        assert_eq!(g.integers(0, 100), 20);
        assert_eq!(g.standard_normal(), -0.2591732349343976);
        assert_eq!(g.random_f32(), 0.797_365_43_f32);
        // default_rng(2**40 + 7).standard_normal(4): зерно из двух слов
        let mut g = Rng::new((1u64 << 40) + 7);
        let v = g.normal_vec(4);
        assert_eq!(v, vec![-1.1736649114648445, 0.06201849635364083, -0.3598967237617475, -0.6379003791127793]);
    }
}
