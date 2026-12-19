//! Лист: прозрачный холст cairo со стеком систем координат и кистями.
//!
//! Пиксели — BGRA uint8 с предумноженной альфой (little-endian `ARGB32` cairo). Контуры — SVG-пути
//! или ломаные. Кисти: заливка `shape`, обводка `line`, мазок с нажимом `ink`, пятно `dot`,
//! свечение `glow`, штрих `mark`, прядь `hair`, перенос готового листа `stamp`, маска `mask_a8`.

use std::collections::HashMap;
use std::f64::consts::PI;
use std::sync::{Arc, Mutex, OnceLock};

use cairo::{Antialias, Context, FillRule, Format, ImageSurface, LineCap, LineJoin, LinearGradient, Pattern, RadialGradient};

use crate::core::Pt;
use crate::ink::{self, Stroke};

pub use cairo::Error as CairoError;

/// Контур: SVG-путь (`M…`) или ломаная.
#[derive(Clone, Copy)]
pub enum Path<'a> {
    Svg(&'a str),
    Pts(&'a [Pt]),
}

/// Чем красить: цвет `#RRGGBB` или готовый узор cairo (градиент).
#[derive(Clone)]
pub enum Paint {
    Rgb([f64; 3]),
    Pattern(Pattern),
}

impl Paint {
    /// Цвет из строки `RRGGBB` (решётка не нужна).
    pub fn hex(h: &str) -> Result<Paint, LeafError> {
        Ok(Paint::Rgb(rgb(h)?))
    }
}

#[derive(Debug, thiserror::Error)]
pub enum LeafError {
    #[error("cairo: {0}")]
    Cairo(#[from] cairo::Error),
    #[error("неверный цвет {0:?}: нужен RRGGBB")]
    Color(String),
    #[error("путь должен начинаться с M: {0:?}")]
    Path(String),
    #[error(transparent)]
    Svg(#[from] ink::SvgError),
    #[error("для градиента нужно хотя бы два цвета")]
    Grad,
    #[error("буфер {0}×{1} не подходит для листа")]
    Buffer(usize, usize),
}

/// `RRGGBB` → (r, g, b) в 0..1.
pub fn rgb(h: &str) -> Result<[f64; 3], LeafError> {
    let h = h.trim_start_matches('#');
    let b = (0..h.len() / 2)
        .map(|i| u8::from_str_radix(&h[2 * i..2 * i + 2], 16))
        .collect::<Result<Vec<u8>, _>>()
        .map_err(|_| LeafError::Color(h.into()))?;
    if b.len() != 3 || h.len() != 6 {
        return Err(LeafError::Color(h.into()));
    }
    Ok([b[0] as f64 / 255.0, b[1] as f64 / 255.0, b[2] as f64 / 255.0])
}

/// Линейный градиент от (x, y) к (u, v); цвета `RRGGBB[AA]`, позиции — по порядку или явно.
pub fn grad(x: f64, y: f64, u: f64, v: f64, stops: &[(Option<f64>, &str)]) -> Result<Paint, LeafError> {
    if stops.len() < 2 {
        return Err(LeafError::Grad);
    }
    let g = LinearGradient::new(x, y, u, v);
    let n = stops.len();
    for (i, (t, c)) in stops.iter().enumerate() {
        let t = t.unwrap_or(i as f64 / (n - 1) as f64);
        let c = c.trim_start_matches('#');
        let col = rgb(&c[..6.min(c.len())])?;
        let a = if c.len() >= 8 {
            u8::from_str_radix(&c[6..8], 16).map_err(|_| LeafError::Color(c.into()))? as f64 / 255.0
        } else {
            1.0
        };
        g.add_color_stop_rgba(t, col[0], col[1], col[2], a);
    }
    Ok(Paint::Pattern(Pattern::clone(&g)))
}

type Polys = Arc<Vec<Vec<Pt>>>;

fn cache() -> &'static Mutex<(HashMap<String, Polys>, HashMap<(String, u64), Polys>)> {
    static C: OnceLock<Mutex<(HashMap<String, Polys>, HashMap<(String, u64), Polys>)>> = OnceLock::new();
    C.get_or_init(|| Mutex::new((HashMap::new(), HashMap::new())))
}

/// Ломаные SVG-пути (шаг 2), с кэшем: неподвижные рисунки разбираются один раз.
pub fn svg_paths(d: &str) -> Result<Polys, LeafError> {
    let mut c = cache().lock().expect("кэш путей");
    if let Some(p) = c.0.get(d) {
        return Ok(p.clone());
    }
    let p: Polys = Arc::new(ink::svg(d, 2.0)?);
    if c.0.len() > 4096 {
        c.0.clear();
    }
    c.0.insert(d.to_string(), p.clone());
    Ok(p)
}

/// Мазки по SVG-пути ширины `w`, с кэшем.
fn svg_strokes(d: &str, w: f64) -> Result<Polys, LeafError> {
    let key = (d.to_string(), w.to_bits());
    if let Some(p) = cache().lock().expect("кэш мазков").1.get(&key) {
        return Ok(p.clone());
    }
    let o = Stroke { tin: 0.33, tout: 0.52, cap: false, ..Stroke::default() };
    let mut out = Vec::new();
    for a in svg_paths(d)?.iter() {
        if let Some(polys) = ink::stroke_poly(a, w, &o) {
            out.extend(polys);
        }
    }
    let p: Polys = Arc::new(out);
    let mut c = cache().lock().expect("кэш мазков");
    if c.1.len() > 2048 {
        c.1.clear();
    }
    c.1.insert(key, p.clone());
    Ok(p)
}

/// Прозрачный лист.
pub struct Leaf {
    surf: ImageSurface,
    cr: Context,
    w: usize,
    h: usize,
    /// Свой буфер, если лист создан без внешней памяти.
    _own: Option<Box<[u8]>>,
}

impl Leaf {
    /// Пустой лист `w × h`.
    pub fn new(w: usize, h: usize) -> Result<Leaf, LeafError> {
        let mut buf = vec![0u8; w * h * 4].into_boxed_slice();
        // SAFETY: буфер живёт в самом листе (`_own`) и не двигается: Box держит память на месте.
        let mut leaf = unsafe { Leaf::over(buf.as_mut_ptr(), w, h)? };
        leaf._own = Some(buf);
        Ok(leaf)
    }

    /// Лист — копия готовых пикселей (`w × h × 4`).
    pub fn from_px(px: &[u8], w: usize, h: usize) -> Result<Leaf, LeafError> {
        if px.len() != w * h * 4 {
            return Err(LeafError::Buffer(w, h));
        }
        let mut leaf = Leaf::new(w, h)?;
        leaf.px_mut().copy_from_slice(px);
        leaf.surf.mark_dirty();
        Ok(leaf)
    }

    /// Лист поверх чужого буфера `w × h × 4` (строка — ровно `4w` байт).
    ///
    /// # Safety
    /// Буфер должен жить дольше листа и не двигаться; писать в него параллельно с рисованием нельзя.
    pub unsafe fn over(ptr: *mut u8, w: usize, h: usize) -> Result<Leaf, LeafError> {
        let stride = Format::ARgb32.stride_for_width(w as u32).map_err(LeafError::Cairo)?;
        if stride as usize != w * 4 {
            return Err(LeafError::Buffer(w, h));
        }
        // SAFETY: обещано вызывающим.
        let surf = unsafe { ImageSurface::create_for_data_unsafe(ptr, Format::ARgb32, w as i32, h as i32, stride)? };
        let cr = Context::new(&surf)?;
        cr.set_line_cap(LineCap::Round);
        cr.set_line_join(LineJoin::Round);
        Ok(Leaf { surf, cr, w, h, _own: None })
    }

    pub fn width(&self) -> usize {
        self.w
    }
    pub fn height(&self) -> usize {
        self.h
    }
    pub fn context(&self) -> &Context {
        &self.cr
    }
    pub fn surface(&self) -> &ImageSurface {
        &self.surf
    }

    /// Пиксели BGRA (после всех операций cairo).
    pub fn px(&self) -> &[u8] {
        self.surf.flush();
        let p = self.surf.to_raw_none();
        // SAFETY: данные поверхности живут, пока жив лист; размер — stride × h.
        unsafe {
            let data = cairo::ffi::cairo_image_surface_get_data(p);
            std::slice::from_raw_parts(data, self.w * self.h * 4)
        }
    }

    pub fn px_mut(&mut self) -> &mut [u8] {
        self.surf.flush();
        let p = self.surf.to_raw_none();
        // SAFETY: как в `px`, плюс `&mut self` — других ссылок нет.
        unsafe {
            let data = cairo::ffi::cairo_image_surface_get_data(p);
            std::slice::from_raw_parts_mut(data, self.w * self.h * 4)
        }
    }

    /// Начало (x, y), поворот `r` (радианы), масштаб `z` по X и `sy` по Y. Снимается `pop`.
    pub fn push(&self, x: f64, y: f64, z: f64, r: f64, sy: f64) -> Result<(), LeafError> {
        self.cr.save()?;
        self.cr.translate(x, y);
        self.cr.rotate(r);
        self.cr.scale(z, sy);
        Ok(())
    }

    pub fn pop(&self) -> Result<(), LeafError> {
        self.cr.restore()?;
        Ok(())
    }

    /// `push` + работа + `pop`.
    pub fn at<T>(&mut self, x: f64, y: f64, z: f64, r: f64, sy: f64, f: impl FnOnce(&mut Leaf) -> T) -> Result<T, LeafError> {
        self.push(x, y, z, r, sy)?;
        let out = f(self);
        self.pop()?;
        Ok(out)
    }

    /// Построить контур (без заливки).
    pub fn trace(&self, q: Path) -> Result<(), LeafError> {
        match q {
            Path::Svg(d) => {
                if !d.starts_with('M') {
                    return Err(LeafError::Path(d.into()));
                }
                for line in svg_paths(d)?.iter() {
                    self.trace_pts(line);
                }
            }
            Path::Pts(p) => self.trace_pts(p),
        }
        Ok(())
    }

    fn trace_pts(&self, p: &[Pt]) {
        if let Some((first, rest)) = p.split_first() {
            self.cr.move_to(first[0], first[1]);
            for q in rest {
                self.cr.line_to(q[0], q[1]);
            }
        }
    }

    /// Ограничить рисование контуром до `pop`.
    pub fn clip_push(&self, q: Path) -> Result<(), LeafError> {
        self.cr.save()?;
        self.trace(q)?;
        self.cr.clip();
        Ok(())
    }

    /// Источник цвета с прозрачностью `a` (у линейного градиента альфа каждой точки × a).
    pub fn pigment(&self, col: &Paint, a: f64) -> Result<(), LeafError> {
        match col {
            Paint::Rgb(c) => self.cr.set_source_rgba(c[0], c[1], c[2], a),
            Paint::Pattern(p) => {
                if a != 1.0 {
                    if let Ok(g) = LinearGradient::try_from(p.clone()) {
                        let (x0, y0, x1, y1) = g.linear_points()?;
                        let faded = LinearGradient::new(x0, y0, x1, y1);
                        for i in 0..g.color_stop_count()? {
                            let (t, r, gg, b, al) = g.color_stop_rgba(i)?;
                            faded.add_color_stop_rgba(t, r, gg, b, al * a);
                        }
                        self.cr.set_source(&faded)?;
                        return Ok(());
                    }
                }
                self.cr.set_source(p)?;
            }
        }
        Ok(())
    }

    /// Залить контур.
    pub fn shape(&self, q: Path, col: &Paint, a: f64) -> Result<(), LeafError> {
        self.trace(q)?;
        self.pigment(col, a)?;
        self.cr.fill()?;
        Ok(())
    }

    /// Обвести контур линией ширины `w`.
    pub fn line(&self, q: Path, col: &Paint, w: f64, a: f64) -> Result<(), LeafError> {
        self.trace(q)?;
        self.pigment(col, a)?;
        self.cr.set_line_width(w);
        self.cr.stroke()?;
        Ok(())
    }

    /// Мазок тушью с нажимом ширины `w`.
    pub fn ink(&self, q: Path, col: &Paint, w: f64, a: f64) -> Result<(), LeafError> {
        match q {
            Path::Svg(d) => {
                for poly in svg_strokes(d, w)?.iter() {
                    self.shape(Path::Pts(poly), col, a)?;
                }
            }
            Path::Pts(p) => {
                let o = Stroke { tin: 0.34, tout: 0.52, cap: false, ..Stroke::default() };
                for poly in ink::stroke_poly(p, w, &o).unwrap_or_default() {
                    self.shape(Path::Pts(&poly), col, a)?;
                }
            }
        }
        Ok(())
    }

    /// Эллипс-пятно с центром (x, y), полуосями rx, ry и поворотом r.
    pub fn dot(&mut self, x: f64, y: f64, rx: f64, ry: f64, col: &Paint, a: f64, r: f64) -> Result<(), LeafError> {
        self.push(x, y, rx, r, ry)?;
        self.cr.arc(0.0, 0.0, 1.0, 0.0, 2.0 * PI);
        let res = self.pigment(col, a).and_then(|_| Ok(self.cr.fill()?));
        self.pop()?;
        res
    }

    /// Мягкое свечение-эллипс цвета `col` (только цвет, без градиента).
    pub fn glow(&mut self, x: f64, y: f64, rx: f64, ry: f64, col: [f64; 3], a: f64, r: f64) -> Result<(), LeafError> {
        self.push(x, y, rx, r, ry)?;
        let g = RadialGradient::new(0.0, 0.0, 0.0, 0.0, 0.0, 1.0);
        for (u, v) in [(0.0, 1.0), (0.4, 0.69), (0.78, 0.15), (1.0, 0.0)] {
            g.add_color_stop_rgba(u, col[0], col[1], col[2], a * v);
        }
        self.cr.rectangle(-1.0, -1.0, 2.0, 2.0);
        let res = self.cr.set_source(&g).and_then(|_| self.cr.fill());
        self.pop()?;
        Ok(res?)
    }

    /// Штрих-лепесток от (x, y) к (u, v) ширины `w`.
    pub fn mark(&self, x: f64, y: f64, u: f64, v: f64, w: f64, col: &Paint, a: f64) -> Result<(), LeafError> {
        let (dx, dy) = (u - x, v - y);
        let k = w * 0.5 / crate::np::py_hypot(dx, dy).max(0.01);
        let p = [
            [x, y],
            [x + 0.37 * dx - dy * k, y + 0.37 * dy + dx * k],
            [u, v],
            [x + 0.43 * dx + dy * k, y + 0.43 * dy - dx * k],
        ];
        self.shape(Path::Pts(&p), col, a)
    }

    /// Прядь: изогнутый лепесток от (x, y) к (u, v), изгиб (dx, dy), ширина `w`.
    #[allow(clippy::too_many_arguments)]
    pub fn hair(&self, x: f64, y: f64, u: f64, v: f64, dx: f64, dy: f64, w: f64, col: &Paint, a: f64) -> Result<(), LeafError> {
        let length = crate::np::py_hypot(x - u, y - v).max(0.01);
        let ox = (y - v) / length * w * 0.68;
        let oy = (u - x) / length * w * 0.68;
        let mx = (x + u) / 2.0 + dx;
        let my = (y + v) / 2.0 + dy;
        let c = &self.cr;
        c.move_to(x, y);
        c.curve_to(x * 0.5 + 0.5 * mx, y * 0.5 + 0.5 * my, mx - ox, my - oy, u, v);
        c.curve_to(mx + ox, my + oy, x * 0.5 + 0.5 * mx + ox, y * 0.5 + 0.5 * my + oy, x, y);
        self.pigment(col, a)?;
        c.fill()?;
        Ok(())
    }

    /// Положить готовый лист в текущих координатах по левому верхнему углу.
    pub fn stamp(&self, leaf: &Leaf, x: f64, y: f64, a: f64) -> Result<(), LeafError> {
        self.cr.save()?;
        let res = self.cr.set_source_surface(&leaf.surf, x, y).and_then(|_| self.cr.paint_with_alpha(a));
        self.cr.restore()?;
        Ok(res?)
    }

    /// Покрасить по маске A8 (`h × w`, 0..255) с левым верхним углом (x, y) — надписи.
    pub fn mask_a8(&self, mask: &[u8], w: usize, h: usize, x: f64, y: f64, col: &Paint, a: f64) -> Result<(), LeafError> {
        let stride = Format::A8.stride_for_width(w as u32)? as usize;
        let mut data = vec![0u8; stride * h];
        for r in 0..h {
            data[r * stride..r * stride + w].copy_from_slice(&mask[r * w..(r + 1) * w]);
        }
        let surf = ImageSurface::create_for_data(data, Format::A8, w as i32, h as i32, stride as i32)?;
        self.pigment(col, a)?;
        self.cr.mask_surface(&surf, x, y)?;
        Ok(())
    }

    /// Замкнутые кольца из одного массива точек: кольцо `i` — точки `starts[i]..starts[i + 1]`
    /// (последнее — до конца). Кольца короче двух точек пропускаются.
    pub fn trace_rings(&self, xy: &[Pt], starts: &[usize]) {
        for (i, &s) in starts.iter().enumerate() {
            let e = starts.get(i + 1).copied().unwrap_or(xy.len()).min(xy.len());
            if s >= e {
                continue;
            }
            self.trace_pts(&xy[s..e]);
            self.cr.close_path();
        }
    }

    /// Залить кольца (многоугольники с дырами) одним путём: `even_odd` — правило чёт-нечет.
    pub fn fill_rings(&self, xy: &[Pt], starts: &[usize], col: &Paint, a: f64, even_odd: bool) -> Result<(), LeafError> {
        self.cr.save()?;
        self.cr.set_fill_rule(if even_odd { FillRule::EvenOdd } else { FillRule::Winding });
        self.trace_rings(xy, starts);
        let r = self.pigment(col, a).and_then(|_| self.cr.fill().map_err(LeafError::from));
        self.cr.restore()?;
        r
    }

    /// Ограничить рисование кольцами (чёт-нечет) до `pop`.
    pub fn clip_rings(&self, xy: &[Pt], starts: &[usize]) -> Result<(), LeafError> {
        self.cr.save()?;
        self.cr.set_fill_rule(FillRule::EvenOdd);
        self.trace_rings(xy, starts);
        self.cr.clip();
        self.cr.set_fill_rule(FillRule::Winding);
        Ok(())
    }

    /// Сглаживание и правило заливки (для масок).
    pub fn set_fill(&self, even_odd: bool) {
        self.cr.set_antialias(Antialias::Good);
        self.cr.set_fill_rule(if even_odd { FillRule::EvenOdd } else { FillRule::Winding });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn draws_opaque_square() {
        let leaf = Leaf::new(40, 30).unwrap();
        leaf.shape(Path::Svg("M0 0 H40 V30 H0Z"), &Paint::hex("ff0000").unwrap(), 1.0).unwrap();
        let px = leaf.px();
        // BGRA: красный — третий байт
        assert_eq!(&px[0..4], &[0, 0, 255, 255]);
    }

    #[test]
    fn hex_colors() {
        assert!(rgb("12ab3").is_err());
        assert_eq!(rgb("#000000").unwrap(), [0.0, 0.0, 0.0]);
    }
}
