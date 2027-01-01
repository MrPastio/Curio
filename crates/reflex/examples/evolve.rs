//! Отбор рефлексов. Популяция наборов коэффициентов переживает одинаковые серии толчков; следующая
//! строится вокруг лучших (диагональный CMA-ES). Запуск: `evolve [поколений] [файл]`.

use reflex::human::*;
use reflex::math::*;
use reflex::mind::*;
use reflex::world::*;

const H: f64 = 1.0 / 240.0;

pub fn trial(g: &Genes, ang: f64, newton: f64, dur: f64, seed: u64) -> f64 {
    let mut w = World::new().floor();
    let (b, geoms, h) = human(MAN);
    let mut a = Actor::thing(b, geoms);
    let mut m = Mind::new(h, seed);
    m.genes = g.clone();
    a.mind = Some(Box::new(m));
    w.actors.push(a);
    let d = v3(-ang.sin(), ang.cos(), 0.0);
    let total = 4.5;
    let (mut settle, mut tilt, mut effort, mut jerk, mut n) = (total, 0.0f64, 0.0, 0.0, 0.0);
    let mut last = vec![0.0; 64];
    for i in 0..(total / H) as usize {
        let t = i as f64 * H;
        if (0.4..0.4 + dur).contains(&t) {
            let b = &mut w.actors[0].body;
            let at = b.at(CHEST, v3(0.0, 0.0, 0.1));
            b.push.push((CHEST, at, d * newton));
        }
        w.step(H);
        let b = &w.actors[0].body;
        let m = w.actors[0].mind.as_ref().unwrap();
        if !b.sane() {
            return 40.0;
        }
        if b.p[PELVIS].z < 0.55 || m.sense.tilt > 1.35 {
            return 9.0 + (total - t) * 2.0;
        }
        tilt = tilt.max(m.sense.tilt);
        let quiet = m.sense.margin > 0.015 && m.swing.is_none() && b.com_vel().len() < 0.12;
        if !quiet {
            settle = total;
        } else if settle == total {
            settle = t;
        }
        for (d, t) in b.torque.iter().enumerate().skip(6) {
            effort += (t / 150.0).powi(2);
            jerk += ((t - last[d]) / 150.0).abs();
            last[d] = *t;
        }
        n += 1.0;
    }
    let b = &w.actors[0].body;
    let m = w.actors[0].mind.as_ref().unwrap();
    let end = if settle >= total - 0.3 { 2.0 } else { 0.0 };
    0.7 * settle + end + 0.10 * m.steps as f64 + 0.30 * b.p[0].flat().len() + 1.2 * tilt + 0.35 * effort / n + 6.0 * jerk / n
}

pub fn score(g: &Genes, round: u64) -> (f64, f64) {
    let mut r = Rng::new(round);
    let (mut s, mut up, mut n) = (0.0, 0.0, 0.0);
    for k in 0..24 {
        let ang = (k as f64 + r.range(-0.4, 0.4)) / 12.0 * std::f64::consts::TAU;
        let (f, d) = if k % 4 == 3 { (r.range(500.0, 1300.0), 0.05) } else { (r.range(110.0, 430.0), 0.2) };
        let x = trial(g, ang, f, d, k);
        s += x;
        up += (x < 9.0) as u8 as f64;
        n += 1.0;
    }
    (s / n, up / n)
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
    println!("до отбора: оценка {a:.2}, устоял в {b:.0}% толчков");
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
        println!("{gen_:3} лучший {:.2} ({:.0}% устояли), медиана {:.2}, шаг {sigma:.3}", res[ord[0]].0, res[ord[0]].1 * 100.0, res[ord[lambda / 2]].0);
        let _ = std::fs::write(&file, g.to_vec().iter().map(|x| format!("{x:.5}")).collect::<Vec<_>>().join(" "));
    }
    let g = unit(&mean);
    if gens == 0 {
        return;
    }
    let (a, b) = exam(&g);
    println!("после отбора: оценка {a:.2}, устоял в {b:.0}% толчков");
    for (n, v) in Genes::NAMES.iter().zip(g.to_vec()) {
        println!("{n} = {v:.4}");
    }
}
