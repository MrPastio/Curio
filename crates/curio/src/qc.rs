//! Проверка ролика на рябь: где кадр меняется, хотя должен стоять (`curio qc`).
//!
//! Меряется по яркости 0..1 (среднее каналов), порог `thr` — изменение, которое уже видно глазом:
//! - change — доля пикселей, изменившихся между соседними кадрами (карта — что «живёт»);
//! - flicker — «туда-обратно» за три кадра: дрожь линии, мерцание штриха, зерно по кадрам;
//! - held — переходы без изменений между живыми соседями: рисунок «на двойках»;
//! - static — зоны, которые обязаны стоять: доля изменившихся пикселей в худшем переходе;
//! - cuts — склейки (меняется больше половины кадра и его крупный план): в статистику не входят.

use std::fmt::Write as _;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use crate::img;

/// Видимое изменение яркости; шум кодека h264 (crf ≤ 18) заметно ниже.
pub const THR: f64 = 8.0 / 255.0;
/// Склейка: меняется больше половины пикселей…
pub const CUT: f64 = 0.5;
/// …и меняется крупный план (кадр, уменьшенный в 32 раза): дрожь и рябь там исчезают.
pub const CUT_COARSE: f64 = 0.04;

#[derive(Debug, thiserror::Error)]
pub enum QcError {
    #[error("неверные параметры проверки: {0}")]
    Invalid(String),
    #[error("в источнике нет кадров")]
    Empty,
    #[error("кадр {0}×{1} не совпадает с первым {2}×{3}")]
    Size(usize, usize, usize, usize),
    #[error("{0}")]
    Io(#[from] std::io::Error),
    #[error("не читается кадр {0}: {1}")]
    Frame(String, String),
    #[error("ffmpeg: {0}")]
    Ffmpeg(String),
    #[error("нет такого файла или папки: {0}")]
    Missing(String),
}

/// Кадр как яркость: `h × w` float32 0..1.
#[derive(Clone, Debug)]
pub struct Luma {
    pub w: usize,
    pub h: usize,
    pub v: Vec<f32>,
}

impl Luma {
    /// Из пикселей `h × w × c` (c ≥ 1) uint8: среднее первых трёх каналов, как в NumPy.
    pub fn from_u8(px: &[u8], w: usize, h: usize, c: usize) -> Luma {
        Luma::from_pixels(px, w, h, c, |b| b as f32 / 255.0)
    }

    /// Из uint16 (16-битный PNG).
    pub fn from_u16(px: &[u16], w: usize, h: usize, c: usize) -> Luma {
        Luma::from_pixels(px, w, h, c, |b| b as f32 / 65535.0)
    }

    /// Из float (уже 0..1).
    pub fn from_f32(px: &[f32], w: usize, h: usize, c: usize) -> Luma {
        Luma::from_pixels(px, w, h, c, |b| b)
    }

    fn from_pixels<T: Copy>(px: &[T], w: usize, h: usize, c: usize, norm: impl Fn(T) -> f32) -> Luma {
        // Сразу пишем яркость, без промежуточного RGB-кадра во float32.
        let v = px.chunks_exact(c).map(|p| match p {
            [a] => norm(*a),
            [a, b] => (norm(*a) + norm(*b)) / 2.0,
            [a, b, d, ..] => (norm(*a) + norm(*b) + norm(*d)) / 3.0,
            [] => unreachable!(),
        }).collect();
        Luma { w, h, v }
    }

    /// Уменьшить (INTER_AREA).
    pub fn resized(&self, w: usize, h: usize) -> Luma {
        Luma { w, h, v: img::resize_area(&self.v, self.w, self.h, 1, w, h) }
    }

    /// Масштаб как `cv2.resize(fx=scale, fy=scale)`.
    pub fn scaled(&self, scale: f64) -> Luma {
        if scale == 1.0 {
            return self.clone();
        }
        let w = ((self.w as f64 * scale).round_ties_even() as usize).max(1);
        let h = ((self.h as f64 * scale).round_ties_even() as usize).max(1);
        self.resized(w, h)
    }
}

/// Зона, которая обязана стоять: имя, маска, рамка (для карты).
#[derive(Clone, Debug)]
pub struct Zone {
    pub name: String,
    pub mask: Vec<bool>,
    pub rect: Option<(i64, i64, i64, i64)>,
}

/// Рамки `(x0, y0, x1, y1)` в пикселях исходного кадра → зоны в кадре анализа `w × h`.
pub fn rect_zones(rects: &[(f64, f64, f64, f64)], w: usize, h: usize, scale: f64) -> Vec<Zone> {
    rects
        .iter()
        .map(|&(a, b, c, d)| {
            let r = |v: f64| (v * scale).round_ties_even() as i64;
            let (x0, y0, x1, y1) = (r(a), r(b), r(c), r(d));
            let mut mask = vec![false; w * h];
            for y in y0.max(0)..y1.min(h as i64) {
                for x in x0.max(0)..x1.min(w as i64) {
                    mask[y as usize * w + x as usize] = true;
                }
            }
            Zone { name: format!("{x0},{y0}–{x1},{y1}"), mask, rect: Some((x0, y0, x1, y1)) }
        })
        .collect()
}

/// Зона из маски `h × w` (0..1) исходного кадра.
pub fn mask_zone(m: &[f32], mw: usize, mh: usize, w: usize, h: usize) -> Zone {
    let m = if (mw, mh) != (w, h) { img::resize_area(m, mw, mh, 1, w, h) } else { m.to_vec() };
    Zone { name: "маска".into(), mask: m.iter().map(|&v| v > 0.5).collect(), rect: None }
}

/// Накопитель проверки: кадры подаются по одному.
pub struct Ripple {
    thr: f32,
    cell: usize,
    zones: Vec<Zone>,
    rep: Option<Report>,
    acc: Vec<f64>,
    prev2: Option<Vec<f32>>,
    prev: Option<Vec<f32>>,
    coarse_prev: Option<Vec<f32>>,
}

/// Итог проверки.
#[derive(Clone, Debug)]
pub struct Report {
    pub w: usize,
    pub h: usize,
    pub thr: f64,
    pub cell: usize,
    pub zones: Vec<Zone>,
    pub n: usize,
    pub change: Vec<f64>,
    pub flicker: Vec<f64>,
    pub cuts: Vec<usize>,
    pub statics: Vec<Vec<f64>>,
    pub heat_change: Vec<f32>,
    pub heat_flicker: Vec<f32>,
    pub n_change: usize,
    pub n_flicker: usize,
    /// Средний кадр — подложка карты.
    pub reference: Vec<f32>,
}

impl Ripple {
    /// `thr` — порог (0..1), `cell` — клетка сетки «где дрожит» в пикселях кадра анализа.
    pub fn new(thr: f64, cell: usize, zones: Vec<Zone>) -> Ripple {
        Ripple { thr: thr as f32, cell, zones, rep: None, acc: Vec::new(), prev2: None, prev: None, coarse_prev: None }
    }

    /// Размер кадров (после первого кадра).
    pub fn size(&self) -> Option<(usize, usize)> {
        self.rep.as_ref().map(|r| (r.w, r.h))
    }

    /// Задать зоны, если их можно построить только по размеру первого кадра.
    pub fn set_zones(&mut self, zones: Vec<Zone>) {
        self.zones = zones;
    }

    pub fn push(&mut self, cur: Luma) -> Result<(), QcError> {
        let (w, h) = (cur.w, cur.h);
        if self.rep.is_none() {
            for z in &self.zones {
                if z.mask.len() != w * h || !z.mask.contains(&true) {
                    return Err(QcError::Invalid(format!("зона {} не содержит пикселей кадра", z.name)));
                }
            }
            self.rep = Some(Report {
                w,
                h,
                thr: self.thr as f64,
                cell: self.cell,
                zones: std::mem::take(&mut self.zones),
                n: 0,
                change: Vec::new(),
                flicker: Vec::new(),
                cuts: Vec::new(),
                statics: Vec::new(),
                heat_change: vec![0.0; w * h],
                heat_flicker: vec![0.0; w * h],
                n_change: 0,
                n_flicker: 0,
                reference: Vec::new(),
            });
            let r = self.rep.as_mut().expect("отчёт");
            r.statics = vec![Vec::new(); r.zones.len()];
            self.acc = vec![0.0; w * h];
        }
        let thr = self.thr;
        let rep = self.rep.as_mut().expect("отчёт");
        if (w, h) != (rep.w, rep.h) {
            return Err(QcError::Size(w, h, rep.w, rep.h));
        }
        for (a, &v) in self.acc.iter_mut().zip(&cur.v) {
            *a += v as f64;
        }
        rep.n += 1;
        let coarse = cur.resized((w / 32).max(1), (h / 32).max(1)).v;
        if let (Some(prev), Some(cprev)) = (&self.prev, &self.coarse_prev) {
            let k = rep.change.len();
            let moved: Vec<bool> = cur.v.iter().zip(prev).map(|(&c, &p)| (c - p).abs() > thr).collect();
            let frac = moved.iter().filter(|&&m| m).count() as f64 / moved.len() as f64;
            rep.change.push(frac);
            let coarse_d = coarse.iter().zip(cprev).map(|(&a, &b)| (a - b).abs() as f64).sum::<f64>() / coarse.len() as f64;
            let cut = frac > CUT && coarse_d > CUT_COARSE;
            if cut {
                rep.cuts.push(k);
            } else {
                for (hc, &m) in rep.heat_change.iter_mut().zip(&moved) {
                    *hc += m as u8 as f32;
                }
                rep.n_change += 1;
            }
            for (z, lst) in rep.zones.iter().zip(rep.statics.iter_mut()) {
                let total = z.mask.iter().filter(|&&m| m).count();
                let ch = z.mask.iter().zip(&moved).filter(|(m, d)| **m && **d).count();
                lst.push(if total > 0 { ch as f64 / total as f64 } else { 0.0 });
            }
            if let Some(prev2) = &self.prev2 {
                if cut || (k > 0 && rep.cuts.contains(&(k - 1))) {
                    rep.flicker.push(0.0);
                } else {
                    let mut cnt = 0usize;
                    for i in 0..cur.v.len() {
                        let d0 = prev[i] - prev2[i];
                        let d1 = cur.v[i] - prev[i];
                        let (a0, a1) = (d0.abs(), d1.abs());
                        let back = a0 > thr && a1 > thr && d0 * d1 < 0.0 && (cur.v[i] - prev2[i]).abs() < 0.5 * a0.min(a1);
                        if back {
                            rep.heat_flicker[i] += 1.0;
                            cnt += 1;
                        }
                    }
                    rep.flicker.push(cnt as f64 / cur.v.len() as f64);
                    rep.n_flicker += 1;
                }
            }
        }
        self.prev2 = self.prev.take();
        self.prev = Some(cur.v);
        self.coarse_prev = Some(coarse);
        Ok(())
    }

    pub fn finish(mut self) -> Result<Report, QcError> {
        let mut rep = self.rep.take().ok_or(QcError::Empty)?;
        let n = rep.n as f64;
        rep.reference = self.acc.iter().map(|&a| (a / n) as f32).collect();
        Ok(rep)
    }
}

/// Сводка по зоне.
#[derive(Clone, Debug)]
pub struct ZoneStat {
    pub zone: String,
    pub worst: f64,
    pub worst_at: usize,
    pub mean: f64,
}

/// Сводка проверки.
#[derive(Clone, Debug)]
pub struct Stat {
    pub frames: usize,
    pub change_mean: f64,
    pub change_max: f64,
    pub flicker_mean: f64,
    pub flicker_max: f64,
    pub flicker_at: usize,
    pub still_share: f64,
    pub held: f64,
    pub cuts: Vec<usize>,
    pub hot: Vec<(usize, usize, usize, usize, f64)>,
    pub statics: Vec<ZoneStat>,
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

fn argmax(v: &[f64]) -> usize {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best
}

fn pct(v: f64, d: usize) -> String {
    format!("{:.*}%", d, v * 100.0)
}

impl Report {
    /// Доля переходов «стоит, хотя соседи живут» — признак рисунка на двойках.
    pub fn held(&self) -> f64 {
        let c = &self.change;
        if c.len() < 3 {
            return 0.0;
        }
        let live: Vec<bool> = c.iter().map(|&x| x > 1e-4).collect();
        let n = live.len() - 2;
        (0..n).filter(|&i| !live[i + 1] && live[i] && live[i + 2]).count() as f64 / n as f64
    }

    fn heat_norm(&self) -> (Vec<f32>, Vec<f32>) {
        let nc = self.n_change.max(1) as f32;
        let nf = self.n_flicker.max(1) as f32;
        (self.heat_change.iter().map(|&v| v / nc).collect(), self.heat_flicker.iter().map(|&v| v / nf).collect())
    }

    /// Клетки сетки с самой плотной дрожью: (x0, y0, x1, y1, доля кадров × пикселей).
    pub fn hot_cells(&self, top: usize) -> Vec<(usize, usize, usize, usize, f64)> {
        let (_, hf) = self.heat_norm();
        let c = self.cell;
        let (gh, gw) = (self.h / c, self.w / c);
        if gh == 0 || gw == 0 {
            return Vec::new();
        }
        let mut g: Vec<(usize, f64)> = (0..gh * gw)
            .map(|k| {
                let (y, x) = (k / gw, k % gw);
                let mut s = 0f64;
                for yy in y * c..(y + 1) * c {
                    for xx in x * c..(x + 1) * c {
                        s += hf[yy * self.w + xx] as f64;
                    }
                }
                (k, s / (c * c) as f64)
            })
            .collect();
        g.sort_by(|a, b| b.1.total_cmp(&a.1).then(b.0.cmp(&a.0)));
        g.into_iter()
            .take(top)
            .take_while(|&(_, v)| v > 0.0)
            .map(|(k, v)| {
                let (y, x) = (k / gw, k % gw);
                (x * c, y * c, (x + 1) * c, (y + 1) * c, v)
            })
            .collect()
    }

    pub fn stat(&self) -> Stat {
        let mut c: Vec<f64> = self.change.iter().enumerate().filter(|(i, _)| !self.cuts.contains(i)).map(|(_, &x)| x).collect();
        if c.is_empty() {
            c.push(0.0);
        }
        let f = if self.flicker.is_empty() { vec![0.0] } else { self.flicker.clone() };
        let (hc, _) = self.heat_norm();
        let still = hc.iter().filter(|&&v| v < 0.02).count() as f64 / hc.len() as f64;
        let statics = self
            .zones
            .iter()
            .zip(&self.statics)
            .map(|(z, v)| {
                let v = if v.is_empty() { vec![0.0] } else { v.clone() };
                let at = argmax(&v);
                ZoneStat { zone: z.name.clone(), worst: v[at], worst_at: at, mean: mean(&v) }
            })
            .collect();
        let fat = argmax(&f);
        Stat {
            frames: self.n,
            change_mean: mean(&c),
            change_max: c.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
            flicker_mean: mean(&f),
            flicker_max: f[fat],
            flicker_at: fat + 1,
            still_share: still,
            held: self.held(),
            cuts: self.cuts.clone(),
            hot: self.hot_cells(5),
            statics,
        }
    }

    pub fn summary(&self) -> String {
        let s = self.stat();
        let mut o = String::new();
        let _ = writeln!(o, "кадров {}, склеек {}", s.frames, s.cuts.len());
        let _ = writeln!(o, "меняется за кадр: в среднем {}, максимум {}", pct(s.change_mean, 2), pct(s.change_max, 2));
        let _ = writeln!(o, "«туда-обратно» за кадр: в среднем {}, максимум {} (кадр {})", pct(s.flicker_mean, 3), pct(s.flicker_max, 3), s.flicker_at);
        let _ = writeln!(o, "стоит весь ролик (меняется реже 2% переходов): {} кадра", pct(s.still_share, 1));
        let _ = write!(o, "на двойках: {} переходов", pct(s.held, 0));
        for z in &s.statics {
            let _ = write!(o, "\nзона {}: в худшем переходе меняется {} (переход {}), в среднем {}", z.zone, pct(z.worst, 2), z.worst_at, pct(z.mean, 3));
        }
        if !s.hot.is_empty() {
            let _ = write!(o, "\nгде дрожит сильнее всего (x0,y0–x1,y1: доля):");
            for (a, b, c, d, v) in &s.hot {
                let _ = write!(o, "\n  {a},{b}–{c},{d}: {}", pct(*v, 2));
            }
        }
        o
    }

    /// Карта BGR uint8 `h × w × 3`: тусклый кадр, поверх — что меняется (синий) и что дрожит (красный).
    pub fn heat(&self, gain: Option<f64>) -> Vec<u8> {
        let (hc, hf) = self.heat_norm();
        let gain = gain.unwrap_or_else(|| {
            let pos: Vec<f32> = hf.iter().copied().filter(|&v| v > 0.0).collect();
            let p = if pos.is_empty() { 1.0 } else { crate::np::percentile(&pos, 99.0) };
            1.0 / p.max(1e-6)
        }) as f32;
        let (w, h) = (self.w, self.h);
        let mut img = vec![0f32; w * h * 3];
        for i in 0..w * h {
            let base = self.reference.get(i).copied().unwrap_or(0.0) * 0.45;
            let blue = (hc[i].sqrt() * 1.2).clamp(0.0, 1.0);
            let red = (hf[i] * gain).clamp(0.0, 1.0);
            let px = [base.max(blue * 0.9), base.max(blue * 0.35), base];
            for (k, (v, t)) in px.iter().zip([0.15f32, 0.25, 1.0]).enumerate() {
                img[i * 3 + k] = v * (1.0 - red) + t * red;
            }
        }
        for z in &self.zones {
            if let Some((x0, y0, x1, y1)) = z.rect {
                let mut put = |x: i64, y: i64| {
                    if x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h {
                        let i = (y as usize * w + x as usize) * 3;
                        img[i..i + 3].copy_from_slice(&[0.2, 1.0, 0.2]);
                    }
                };
                let (xa, xb, ya, yb) = (x0.min(x1 - 1), x0.max(x1 - 1), y0.min(y1 - 1), y0.max(y1 - 1));
                for x in xa..=xb {
                    put(x, ya);
                    put(x, yb);
                }
                for y in ya..=yb {
                    put(xa, y);
                    put(xb, y);
                }
            }
        }
        img.iter().map(|&v| (v.clamp(0.0, 1.0) * 255.0) as u8).collect()
    }
}

/// Записать BGR (или серую) uint8-картинку в PNG.
pub fn write_png(path: &Path, px: &[u8], w: usize, h: usize, c: usize, fast: bool) -> Result<(), QcError> {
    let color = match c {
        1 => png::ColorType::Grayscale,
        3 => png::ColorType::Rgb,
        4 => png::ColorType::Rgba,
        _ => return Err(QcError::Frame(path.display().to_string(), format!("каналов {c}"))),
    };
    // в PNG — RGB: переставить синий и красный
    let mut data = px.to_vec();
    if c >= 3 {
        for p in data.chunks_exact_mut(c) {
            p.swap(0, 2);
        }
    }
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let tmp = path.with_extension("part.png");
    {
        let f = std::io::BufWriter::new(std::fs::File::create(&tmp)?);
        let mut enc = png::Encoder::new(f, w as u32, h as u32);
        enc.set_color(color);
        enc.set_depth(png::BitDepth::Eight);
        enc.set_compression(if fast { png::Compression::Fast } else { png::Compression::Balanced });
        let mut wr = enc.write_header().map_err(|e| QcError::Frame(path.display().to_string(), e.to_string()))?;
        wr.write_image_data(&data).and_then(|_| wr.finish()).map_err(|e| QcError::Frame(path.display().to_string(), e.to_string()))?;
    }
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// Прочитать PNG как яркость.
fn read_png(path: &Path) -> Result<Luma, QcError> {
    let err = |e: String| QcError::Frame(path.display().to_string(), e);
    let mut dec = png::Decoder::new(BufReader::new(std::fs::File::open(path)?));
    dec.set_transformations(png::Transformations::EXPAND);
    let mut r = dec.read_info().map_err(|e| err(e.to_string()))?;
    let mut buf = vec![0; r.output_buffer_size().ok_or_else(|| err("слишком большой кадр".into()))?];
    let info = r.next_frame(&mut buf).map_err(|e| err(e.to_string()))?;
    let (w, h) = (info.width as usize, info.height as usize);
    let c = info.color_type.samples();
    // порядок каналов как у cv2.imread (BGR)
    fn bgr<T>(v: &mut [T], c: usize) {
        if c >= 3 {
            for p in v.chunks_exact_mut(c) {
                p.swap(0, 2);
            }
        }
    }
    let data = &mut buf[..info.buffer_size()];
    if info.bit_depth == png::BitDepth::Sixteen {
        let mut v: Vec<u16> = data.as_chunks::<2>().0.iter().copied().map(u16::from_be_bytes).collect();
        bgr(&mut v, c);
        Ok(Luma::from_u16(&v, w, h, c))
    } else {
        bgr(data, c);
        Ok(Luma::from_u8(data, w, h, c))
    }
}

/// Читатель кадров PAM из `ffmpeg … -f image2pipe -c:v pam -`.
struct Pam<R: BufRead> {
    r: R,
}

impl<R: BufRead> Pam<R> {
    fn next(&mut self) -> Result<Option<Luma>, QcError> {
        let (mut w, mut h, mut c) = (0usize, 0usize, 0usize);
        let mut line = String::new();
        let mut started = false;
        loop {
            line.clear();
            if self.r.read_line(&mut line)? == 0 {
                return if started { Err(QcError::Ffmpeg("обрыв кадра".into())) } else { Ok(None) };
            }
            started = true;
            let mut it = line.split_whitespace();
            match (it.next(), it.next()) {
                (Some("WIDTH"), Some(v)) => w = v.parse().unwrap_or(0),
                (Some("HEIGHT"), Some(v)) => h = v.parse().unwrap_or(0),
                (Some("DEPTH"), Some(v)) => c = v.parse().unwrap_or(0),
                (Some("ENDHDR"), _) => break,
                _ => {}
            }
        }
        let mut px = vec![0u8; w * h * c];
        self.r.read_exact(&mut px)?;
        // порядок каналов как у OpenCV (BGR): от него зависит порядок сложения в среднем
        if c >= 3 {
            for p in px.chunks_exact_mut(c) {
                p.swap(0, 2);
            }
        }
        Ok(Some(Luma::from_u8(&px, w, h, c)))
    }
}

/// Декодер ffmpeg: кадры PAM в трубу; `frames` — сколько кадров отдать (None — все).
fn ffmpeg_frames(src: &Path, frames: Option<usize>) -> Result<(std::process::Child, Pam<BufReader<std::process::ChildStdout>>), QcError> {
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-v", "error", "-xerror", "-nostdin", "-i"]).arg(src);
    if let Some(n) = frames {
        cmd.args(["-frames:v", &n.to_string()]);
    }
    let mut child = cmd
        .args(["-f", "image2pipe", "-c:v", "pam", "-pix_fmt", "rgb24", "-"])
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .map_err(|e| QcError::Ffmpeg(format!("не запускается ({e}); нужен ffmpeg в PATH")))?;
    let out = child.stdout.take().expect("stdout");
    Ok((child, Pam { r: BufReader::with_capacity(1 << 20, out) }))
}

/// Частота кадров видео по строке потока ffmpeg (`… 24 fps …`).
pub fn video_fps(src: &Path) -> Option<f64> {
    let out = Command::new("ffmpeg").args(["-hide_banner", "-nostdin", "-i"]).arg(src).output().ok()?;
    let text = String::from_utf8_lossy(&out.stderr);
    let line = text.lines().find(|l| l.contains("Video:"))?;
    let mut prev = "";
    for tok in line.split([',', ' ']) {
        if tok == "fps" {
            return prev.parse().ok();
        }
        if !tok.is_empty() {
            prev = tok;
        }
    }
    None
}

const IMAGE_EXT: [&str; 5] = ["png", "jpg", "jpeg", "tif", "tiff"];

/// Кадры источника (видео или папка с кадрами) как яркость, с `start`/`stop` в секундах.
pub fn for_each_frame(src: &Path, start: f64, stop: Option<f64>, fps: f64, mut f: impl FnMut(Luma) -> Result<(), QcError>) -> Result<(), QcError> {
    let range = |rate: f64| ((start * rate).round_ties_even() as usize, stop.map(|s| (s * rate).round_ties_even() as usize));
    if src.is_dir() {
        let mut names: Vec<PathBuf> = std::fs::read_dir(src)?
            .map(|e| e.map(|e| e.path()))
            .collect::<Result<Vec<_>, _>>()?
            .into_iter()
            .filter(|p| !p.to_string_lossy().ends_with(".part.png"))
            .filter(|p| p.extension().and_then(|e| e.to_str()).is_some_and(|e| IMAGE_EXT.contains(&e.to_lowercase().as_str())))
            .collect();
        names.sort_by(|a, b| a.file_name().cmp(&b.file_name()));
        let (i0, i1) = range(fps);
        let end = i1.unwrap_or(names.len()).min(names.len());
        for p in names.get(i0..end).unwrap_or(&[]) {
            let is_png = p.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("png"));
            let l = if is_png {
                read_png(p)?
            } else {
                let mut frame = None;
                decode(p, 0, Some(1), |l| {
                    frame = Some(l);
                    Ok(())
                })?;
                frame.ok_or_else(|| QcError::Frame(p.display().to_string(), "пусто".into()))?
            };
            f(l)?;
        }
        return Ok(());
    }
    if !src.exists() {
        return Err(QcError::Missing(src.display().to_string()));
    }
    let vfps = video_fps(src).unwrap_or(fps);
    let (i0, i1) = range(vfps);
    decode(src, i0, i1, f)
}

fn decode(src: &Path, i0: usize, i1: Option<usize>, mut f: impl FnMut(Luma) -> Result<(), QcError>) -> Result<(), QcError> {
    let (mut child, mut pam) = ffmpeg_frames(src, i1)?;
    let mut i = 0usize;
    let res: Result<(), QcError> = (|| {
        while let Some(l) = pam.next()? {
            if i1.is_some_and(|e| i >= e) {
                break;
            }
            if i >= i0 {
                f(l)?;
            }
            i += 1;
        }
        Ok(())
    })();
    drop(pam);
    if res.is_err() {
        let _ = child.kill();
    }
    let st = child.wait()?;
    res?;
    if !st.success() {
        return Err(QcError::Ffmpeg(format!("не декодируется {} ({st})", src.display())));
    }
    Ok(())
}

/// Настройки проверки; `statics` — рамки в пикселях исходного кадра, `mask` — маска (данные, w, h).
#[derive(Clone, Debug, Default)]
pub struct Options {
    pub thr: f64,
    pub statics: Vec<(f64, f64, f64, f64)>,
    pub mask: Option<(Vec<f32>, usize, usize)>,
    pub start: f64,
    pub stop: Option<f64>,
    pub fps: f64,
    pub scale: f64,
    pub cell: usize,
}

impl Options {
    pub fn new() -> Options {
        Options { thr: THR, statics: Vec::new(), mask: None, start: 0.0, stop: None, fps: 24.0, scale: 1.0, cell: 64 }
    }

    /// Зоны для кадра анализа `w × h`.
    pub fn zones(&self, w: usize, h: usize) -> Vec<Zone> {
        match &self.mask {
            Some((m, mw, mh)) => vec![mask_zone(m, *mw, *mh, w, h)],
            None => rect_zones(&self.statics, w, h, self.scale),
        }
    }

    /// Накопитель с этими настройками.
    pub fn ripple(&self) -> Ripple {
        Ripple::new(self.thr, 8.max((self.cell as f64 * self.scale) as usize), Vec::new())
    }

    /// Подать кадр: масштаб и зоны (по первому кадру).
    pub fn push(&self, rp: &mut Ripple, l: Luma) -> Result<(), QcError> {
        if !self.scale.is_finite() || self.scale <= 0.0 || !(0.0..=1.0).contains(&self.thr) {
            return Err(QcError::Invalid("нужны положительный масштаб и порог от 0 до 1".into()));
        }
        let l = if self.scale == 1.0 { l } else { l.scaled(self.scale) };
        if rp.size().is_none() {
            if self.mask.as_ref().is_some_and(|(_, w, h)| *w == 0 || *h == 0)
                || self.statics.iter().any(|&(a, b, c, d)| ![a, b, c, d].iter().all(|v| v.is_finite()))
            {
                return Err(QcError::Invalid("пустая маска или некорректные координаты".into()));
            }
            rp.set_zones(self.zones(l.w, l.h));
        }
        rp.push(l)
    }
}

/// Прогнать ролик (видео или папку кадров) и вернуть отчёт.
pub fn ripple_path(src: &Path, o: &Options) -> Result<Report, QcError> {
    let mut rp = o.ripple();
    for_each_frame(src, o.start, o.stop, o.fps, |l| o.push(&mut rp, l))?;
    rp.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(w: usize, h: usize, f: impl Fn(usize, usize) -> f32) -> Luma {
        Luma { w, h, v: (0..w * h).map(|i| f(i % w, i / w)).collect() }
    }

    #[test]
    fn luma_preserves_channel_order_and_depth() {
        let rgb = [7u8, 39, 223, 0, 7, 39, 223, 255];
        let expected = (7.0f32 / 255.0 + 39.0 / 255.0 + 223.0 / 255.0) / 3.0;
        assert_eq!(Luma::from_u8(&rgb, 2, 1, 4).v, [expected; 2]);
        assert_eq!(Luma::from_u16(&rgb.map(|x| u16::from(x) * 257), 2, 1, 4).v, [expected; 2]);
        assert_eq!(Luma::from_f32(&[0.1, 0.2], 2, 1, 1).v, [0.1, 0.2]);
    }

    #[test]
    fn still_video_has_no_change() {
        let mut r = Ripple::new(THR, 8, Vec::new());
        for _ in 0..6 {
            r.push(frame(64, 48, |x, _| (x % 8) as f32 / 8.0)).unwrap();
        }
        let s = r.finish().unwrap().stat();
        assert_eq!(s.change_max, 0.0);
        assert_eq!(s.flicker_max, 0.0);
    }

    #[test]
    fn flicker_is_found() {
        let mut r = Ripple::new(THR, 8, Vec::new());
        for i in 0..8 {
            r.push(frame(32, 32, |x, y| if (x / 4 + y / 4 + i) % 2 == 0 && x < 16 { 1.0 } else { 0.0 })).unwrap();
        }
        let s = r.finish().unwrap().stat();
        assert!(s.flicker_mean > 0.1, "{}", s.flicker_mean);
    }
}
