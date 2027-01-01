//! Линейка человека: опыты, которые ставили на людях, и те же числа на выходе.
//! `human` — всё; `human порог|падение|отрыв|наклон|покой` — один опыт. Что намерили у людей — docs/REFLEX.md.

use reflex::trial::*;

/// Все пробы сразу, по ядрам.
fn many<T: Send>(n: u64, f: impl Fn(u64) -> T + Sync) -> Vec<T> {
    let next = std::sync::atomic::AtomicU64::new(0);
    let out = std::sync::Mutex::new(vec![]);
    std::thread::scope(|s| {
        for _ in 0..std::thread::available_parallelism().map_or(2, |x| x.get()) {
            s.spawn(|| {
                loop {
                    let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if k >= n {
                        break;
                    }
                    let x = f(k);
                    out.lock().unwrap().push((k, x));
                }
            });
        }
    });
    let mut v = out.into_inner().unwrap();
    v.sort_by_key(|x| x.0);
    v.into_iter().map(|x| x.1).collect()
}

fn push(chest: bool, deg: f64, n: f64, dur: f64, seed: u64, total: f64) -> Out {
    run(Try::Push { chest, deg, n, dur }, seed, total, |_| {})
}

/// Сила, при которой событие случается в половине проб.
fn half(mut lo: f64, mut hi: f64, hit: impl Fn(f64, u64) -> bool + Sync) -> f64 {
    for _ in 0..7 {
        let x = 0.5 * (lo + hi);
        if many(6, |k| hit(x, k)).iter().filter(|x| **x).count() >= 3 { hi = x } else { lo = x }
    }
    0.5 * (lo + hi)
}

fn ms(o: &[Out]) -> String {
    let t: Vec<f64> = o.iter().filter_map(|o| o.off).collect();
    let n = t.len().max(1) as f64;
    format!("в среднем {:.0} мс, самый быстрый {:.0}", t.iter().sum::<f64>() / n * 1e3, t.iter().copied().fold(9.0, f64::min) * 1e3)
}

fn main() {
    let what = std::env::args().nth(1).unwrap_or_default();
    let on = |k: &str| what.is_empty() || what == k;
    if on("порог") {
        println!("порог шага, % веса");
        for (name, chest) in [("пояс", false), ("грудь", true)] {
            for (way, deg) in [("вперёд", 0.0), ("назад", 180.0), ("вбок", 90.0)] {
                let mut line = format!("  {name:6} {way:7}");
                for dur in [0.1, 0.2, 0.3, 0.5, 1.5] {
                    let f = half(5.0, 700.0, |n, k| push(chest, deg, n, dur, k, dur + 1.2).steps > 0);
                    line += &format!(" | {dur:.1} с {:5.1} (жду {:4.1})", f / BW * 100.0, step_threshold(chest, deg, dur) * 100.0);
                }
                println!("{line}");
            }
        }
    }
    if on("падение") {
        let line: Vec<String> = [0.0, 45.0, 90.0, 135.0, 180.0]
            .iter()
            .map(|&d| format!("{d:.0}°: {:.0} Н", half(50.0, 1500.0, |n, k| push(true, d, n, 0.2, k, 4.0).fell.is_some())))
            .collect();
        println!("порог падения, толчок в грудь 0,2 с: {}", line.join(", "));
        for n in [110.0, 190.0, 270.0, 350.0, 430.0] {
            let (mut st, mut fell) = ([0; 5], 0);
            for o in many(32, |k| push(true, k as f64 * 11.25, n, 0.2, k, 4.0)) {
                if o.fell.is_some() { fell += 1 } else { st[(o.steps as usize).min(4)] += 1 }
            }
            println!("  {n:.0} Н: спасительных шагов 0/1/2/3/4+ {st:?}, упал {fell} из 32");
        }
    }
    if on("отрыв") {
        for a in [1.5, 2.0, 3.0, 4.5] {
            let o = many(12, |k| run(Try::Platform { deg: (k % 2) as f64 * 180.0, a }, k, 3.0, |_| {}));
            println!("отрыв стопы, платформа {a} м/с²: {}, упал {} из 12", ms(&o), o.iter().filter(|o| o.fell.is_some()).count());
        }
        for n in [150.0, 250.0, 350.0] {
            println!("отрыв стопы, толчок {n:.0} Н: {}", ms(&many(12, |k| push(true, k as f64 * 30.0, n, 0.2, k, 2.0))));
        }
    }
    if on("наклон") {
        for d in [10.0, 15.0, 20.0, 24.0, 28.0, 32.0, 36.0, 40.0] {
            let o = many(8, |k| run(Try::Lean(d), k, 4.0, |_| {}));
            println!("отпустили из наклона {d:.0}°: шагов {:?}, {}, упал {} из 8", o.iter().map(|o| o.steps).collect::<Vec<_>>(), ms(&o), o.iter().filter(|o| o.fell.is_some()).count());
        }
    }
    if on("покой") {
        let o = many(4, |k| run(Try::Still, k, 40.0, |_| {}));
        let m = |i: usize| o.iter().map(|o| o.sway[i]).sum::<f64>() / o.len() as f64 * 1e3;
        println!("покой: центр масс гуляет на {:.1} мм вперёд-назад и {:.1} мм вбок, шагов {}", m(0), m(1), o.iter().map(|o| o.steps).sum::<u32>());
    }
}
