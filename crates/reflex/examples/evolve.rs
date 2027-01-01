//! Отбор рефлексов. Популяция наборов коэффициентов проходит одинаковые серии опытов; следующая строится
//! вокруг лучших (диагональный CMA-ES). Лучший — не самый стойкий, а самый похожий на человека: слабый
//! толчок держит на месте, от среднего делает шаг, от сильного два-три. Задержки отбору не подвластны.
//! Запуск: `evolve [поколений] [файл]`.

use reflex::math::*;
use reflex::mind::*;
use reflex::trial::*;

/// Насколько опыт непохож на то, что делают люди. Ноль — не отличить.
fn strange(g: &Genes, what: Try, seed: u64) -> f64 {
    let total = match what {
        Try::Push { dur, .. } if dur > 1.0 => 2.6,
        // Долго: иначе отбор не увидит, что тело устояло, но полминуты топчется на месте.
        Try::Push { .. } => 9.0,
        Try::Rise(_) => 8.0,
        Try::Walk(_) => 5.0,
        Try::Deck => 9.0,
        _ => 3.0,
    };
    let o = run(what, seed, total, |m| m.genes = g.clone());
    if o.broke {
        return 30.0;
    }
    // Упасть — чем раньше, тем хуже: так у отбора есть наклон, по которому можно спускаться.
    let fall = |price: f64| o.fell.map_or(0.0, |t| price * (1.0 + (1.0 - t / total).max(0.0)));
    let extra = |most: u32| o.steps.saturating_sub(most) as f64;
    let manner = 0.35 * o.effort + 6.0 * o.jerk + 0.5 * o.tilt + if matches!(what, Try::Push { .. } | Try::Lean(_)) { 0.5 * o.settle } else { 0.5 };
    manner
        + match what {
            Try::Push { chest, deg, n, dur } => {
                let x = n / BW / step_threshold(chest, deg, dur);
                if x < 0.85 {
                    // Слабый толчок держат на месте.
                    fall(12.0) + 1.5 * extra(0).min(3.0)
                } else if x < 2.2 {
                    fall(10.0) + 0.6 * extra(1) + if x > 1.25 && o.steps == 0 { 1.0 } else { 0.0 }
                } else {
                    // Сильный: два-три шага, а на пределе можно и упасть.
                    fall(mix(8.0, 1.0, smooth(2.4, 3.6, x))) + 0.5 * extra(2)
                }
            }
            // Молодые мужчины восстанавливаются одним шагом до 32°, без запрета чаще делают два.
            Try::Lean(d) => fall(if d < 31.0 { 9.0 } else { 3.0 }) + 0.6 * extra(2),
            Try::Platform { .. } => fall(8.0) + 0.5 * extra(2),
            Try::Walk(v) => fall(14.0) + 2.0 * (v * total * 0.8 - o.gone.y).max(0.0) + 2.0 * o.gone.x.abs(),
            Try::Deck => fall(10.0) + 0.3 * extra(4),
            // Упал, встал с первого раза и больше не падает.
            Try::Rise(_) => fall(7.0) + 2.5 * o.falls.saturating_sub(1) as f64,
            // Центр масс стоящего гуляет на 3–6 мм.
            Try::Still => fall(20.0) + 2.0 * extra(0) + 120.0 * ((o.sway[0] - 0.006).max(0.0) + (o.sway[1] - 0.005).max(0.0)),
        }
}

/// Набор опытов одного поколения.
fn day(round: u64) -> Vec<(Try, u64)> {
    let mut r = Rng::new(round);
    let mut v = vec![];
    for k in 0..12u64 {
        let deg = (k as f64 + r.range(-0.4, 0.4)) / 12.0 * 720.0;
        let (n, dur) = if k % 5 == 4 { (r.range(350.0, 1500.0), 0.05) } else { (r.range(60.0, 430.0), 0.2) };
        v.push((Try::Push { chest: true, deg, n, dur }, k));
    }
    for (k, chest) in [(0u64, true), (1, false), (2, true), (3, false)] {
        let deg = [0.0, 0.0, 180.0, 90.0][k as usize];
        let n = step_threshold(chest, deg, 1.5) * BW * r.range(0.6, 0.84);
        v.push((Try::Push { chest, deg, n, dur: 1.5 }, k));
    }
    for k in 0..4 {
        v.push((Try::Lean([12.0, 19.0, 25.0, 31.0][k as usize] + r.range(-3.0, 1.0)), k));
    }
    v.push((Try::Platform { deg: r.range(0.0, 360.0), a: r.range(1.5, 3.0) }, 1));
    for k in 0..3 {
        v.push((Try::Walk([0.8, 1.0, 1.25][k as usize] + r.range(-0.1, 0.1)), round % 5 + k));
    }
    v.push((Try::Deck, round % 5));
    v.push((Try::Still, round % 5));
    for k in 0..2 {
        v.push((Try::Rise(r.range(0.0, 360.0)), round % 7 + k));
    }
    v
}

/// Средняя непохожесть и доля опытов, где тело не упало.
pub fn score(g: &Genes, round: u64) -> (f64, f64) {
    let d = day(round);
    let s: Vec<f64> = d.iter().map(|(t, k)| strange(g, *t, *k)).collect();
    let n = s.len() as f64;
    // Одна катастрофа не должна прятаться за хорошим средним.
    let worst = s.iter().map(|x| x * x).sum::<f64>();
    (0.6 * s.iter().sum::<f64>() / n + 0.4 * (worst / n).sqrt(), s.iter().filter(|x| **x < 8.0).count() as f64 / n)
}

fn main() {
    let arg: Vec<String> = std::env::args().skip(1).collect();
    let step: f64 = arg.get(2).and_then(|x| x.parse().ok()).unwrap_or(0.13);
    let gens: usize = arg.first().and_then(|x| x.parse().ok()).unwrap_or(40);
    let file = arg.get(1).cloned().unwrap_or("genes.txt".into());
    let lim = Genes::LIMITS;
    let n = lim.len();
    let unit = |x: &[f64]| Genes::from_slice(&x.iter().zip(lim).map(|(x, (a, b))| a + (b - a) * x.clamp(0.0, 1.0)).collect::<Vec<_>>());
    let start = std::fs::read_to_string(&file)
        .ok()
        .map(|t| t.split_whitespace().filter_map(|x| x.parse().ok()).collect::<Vec<f64>>())
        .filter(|v| v.len() == n)
        .unwrap_or(Genes::default().to_vec());
    let mut mean: Vec<f64> = start.iter().zip(lim).map(|(x, (a, b))| (x - a) / (b - a)).collect();
    let (lambda, mu) = (18usize, 7usize);
    let wt: Vec<f64> = (0..mu).map(|i| ((mu as f64 + 0.5).ln() - (i as f64 + 1.0).ln()).max(0.0)).collect();
    let sum: f64 = wt.iter().sum();
    let wt: Vec<f64> = wt.iter().map(|w| w / sum).collect();
    let mueff = 1.0 / wt.iter().map(|w| w * w).sum::<f64>();
    let nf = n as f64;
    let (cs, ds) = ((mueff + 2.0) / (nf + mueff + 5.0), 1.0 + (mueff + 2.0) / (nf + mueff + 5.0));
    let cc = 4.0 / (nf + 4.0);
    let c1 = 2.0 / ((nf + 1.3).powi(2) + mueff) * (nf + 2.0) / 3.0;
    let cmu = (2.0 * (mueff - 2.0 + 1.0 / mueff) / ((nf + 2.0).powi(2) + mueff) * (nf + 2.0) / 3.0).min(1.0 - c1);
    let chi = nf.sqrt() * (1.0 - 1.0 / (4.0 * nf) + 1.0 / (21.0 * nf * nf));
    let (mut sigma, mut c, mut ps, mut pc) = (step, vec![1.0f64; n], vec![0.0f64; n], vec![0.0f64; n]);
    let mut rng = Rng::new(77);
    // Серии, которых отбор не видел: по ним и судить, стало ли лучше.
    let exam = |g: &Genes| {
        let r: Vec<(f64, f64)> = (0..4).map(|k| score(g, 9_990 + k)).collect();
        (r.iter().map(|x| x.0).sum::<f64>() / 4.0, r.iter().map(|x| x.1).sum::<f64>() * 25.0)
    };
    let (a, b) = exam(&unit(&mean));
    println!("до отбора: оценка {a:.2}, без провала {b:.0}% опытов");
    for gen_ in 0..gens {
        let zs: Vec<Vec<f64>> = (0..lambda).map(|_| (0..n).map(|_| rng.gauss()).collect()).collect();
        let xs: Vec<Vec<f64>> = zs.iter().map(|z| (0..n).map(|i| mean[i] + sigma * c[i].sqrt() * z[i]).collect()).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        let res = std::sync::Mutex::new(vec![(0.0, 0.0); lambda]);
        std::thread::scope(|s| {
            for _ in 0..std::thread::available_parallelism().map_or(2, |x| x.get()) {
                s.spawn(|| {
                    loop {
                        let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if k >= lambda {
                            break;
                        }
                        let out: f64 = xs[k].iter().map(|x| (x - x.clamp(0.0, 1.0)).powi(2)).sum();
                        let (a, b) = score(&unit(&xs[k]), gen_ as u64 / 2);
                        res.lock().unwrap()[k] = (a + 20.0 * out, b);
                    }
                });
            }
        });
        let res = res.into_inner().unwrap();
        let mut ord: Vec<usize> = (0..lambda).collect();
        ord.sort_by(|a, b| res[*a].0.total_cmp(&res[*b].0));
        let z: Vec<f64> = (0..n).map(|i| (0..mu).map(|k| wt[k] * zs[ord[k]][i]).sum()).collect();
        for i in 0..n {
            mean[i] = (mean[i] + sigma * c[i].sqrt() * z[i]).clamp(0.0, 1.0);
            ps[i] = (1.0 - cs) * ps[i] + (cs * (2.0 - cs) * mueff).sqrt() * z[i];
        }
        let l = ps.iter().map(|x| x * x).sum::<f64>().sqrt();
        let hs = (l / (1.0 - (1.0 - cs).powi(2 * (gen_ as i32 + 1))).sqrt() / chi < 1.4 + 2.0 / (nf + 1.0)) as u8 as f64;
        for i in 0..n {
            pc[i] = (1.0 - cc) * pc[i] + hs * (cc * (2.0 - cc) * mueff).sqrt() * c[i].sqrt() * z[i];
            let rank: f64 = (0..mu).map(|k| wt[k] * c[i] * zs[ord[k]][i].powi(2)).sum();
            c[i] = (1.0 - c1 - cmu) * c[i] + c1 * pc[i] * pc[i] + cmu * rank;
        }
        sigma *= ((cs / ds) * (l / chi - 1.0)).exp();
        let g = unit(&mean);
        println!("{gen_:3} лучший {:.2} ({:.0}% без провала), медиана {:.2}, шаг {sigma:.3}", res[ord[0]].0, res[ord[0]].1 * 100.0, res[ord[lambda / 2]].0);
        let _ = std::fs::write(&file, g.to_vec().iter().map(|x| format!("{x:.5}")).collect::<Vec<_>>().join(" "));
    }
    let g = unit(&mean);
    if gens == 0 {
        return;
    }
    let (a, b) = exam(&g);
    println!("после отбора: оценка {a:.2}, без провала {b:.0}% опытов");
    for (n, v) in Genes::NAMES.iter().zip(g.to_vec()) {
        println!("{n} = {v:.4}");
    }
}
