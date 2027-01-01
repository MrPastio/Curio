//! Растр по сетке для объёмных фигур: глубина и нормали поверхностей в узлах регулярной сетки экрана.
//!
//! Поверхность — треугольники с глубиной и нормалью в вершинах. В узле сетки остаётся ближний
//! треугольник (z-буфер), глубина и нормаль интерполируются барицентрически. Порядок обхода
//! (сетка за сеткой, треугольник за треугольником, узлы рамки построчно) и арифметика те же,
//! что у векторной версии на NumPy, поэтому при равной глубине выигрывает тот же треугольник
//! и результат совпадает до бита.
//!
//! Сетка `(x0, y0, s, nx, ny)`: узел `(i, j)` лежит в `(x0 + i·s, y0 + j·s)`.

use crate::par;

/// Регулярная сетка узлов на экране.
#[derive(Clone, Copy, Debug)]
pub struct Grid {
    pub x0: f64,
    pub y0: f64,
    pub s: f64,
    pub nx: usize,
    pub ny: usize,
}

impl Grid {
    /// `grid_over(bounds, step, pad)`: сетка с запасом `pad` шагов вокруг рамки.
    pub fn over(bounds: [f64; 4], step: f64, pad: f64) -> Grid {
        let [minx, miny, maxx, maxy] = bounds;
        let x0 = minx - pad * step;
        let y0 = miny - pad * step;
        let nx = ((maxx - x0) / step).ceil() as i64 + 2;
        let ny = ((maxy - y0) / step).ceil() as i64 + 2;
        Grid { x0, y0, s: step, nx: nx.max(0) as usize, ny: ny.max(0) as usize }
    }
}

/// Сетка треугольников: экранные координаты, глубина и (по желанию) нормаль в вершинах.
pub struct Mesh<'a> {
    /// `(V, 2)` экран
    pub uv: &'a [f64],
    /// `(V,)` глубина
    pub d: &'a [f64],
    /// `(V, 3)` нормаль в мире (в `layer` — любые `width` чисел на вершину)
    pub n: Option<&'a [f64]>,
    /// `(T, 3)` индексы вершин
    pub tri: &'a [i64],
}

/// Ближний слой: глубина `ny × nx` (`inf` вне сеток) и нормаль `ny × nx × 3`, если нужна.
pub fn rasterize(meshes: &[Mesh], g: Grid, want_normal: bool) -> (Vec<f64>, Option<Vec<f64>>) {
    let (depth, mut nrm) = layer(meshes, g, if want_normal { 3 } else { 0 });
    if let Some(nb) = nrm.as_mut() {
        for (k, d) in depth.iter().enumerate() {
            if d.is_finite() {
                let q = &mut nb[3 * k..3 * k + 3];
                let len = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]).sqrt().max(1e-9);
                for v in q.iter_mut() {
                    *v /= len;
                }
            }
        }
    }
    (depth, nrm)
}

/// То же для любых величин в вершинах: `Mesh::n` — `(V, width)`, на выходе `ny × nx × width` без
/// нормировки. Так по коже едут кровь, пот, загар и координаты самой кожи.
pub fn layer(meshes: &[Mesh], g: Grid, width: usize) -> (Vec<f64>, Option<Vec<f64>>) {
    let (nx, ny) = (g.nx, g.ny);
    let mut depth = vec![f64::INFINITY; nx * ny];
    let mut nrm = if width > 0 { Some(vec![0f64; nx * ny * width]) } else { None };
    if meshes.is_empty() || nx == 0 || ny == 0 {
        return (depth, nrm);
    }
    // Полосы строк считаются параллельно; в каждой — все треугольники в исходном порядке,
    // поэтому победитель при равной глубине тот же, что при последовательном обходе.
    let band = 16usize;
    let xmax = g.x0 + (nx as f64 - 1.0) * g.s;
    let ymax = g.y0 + (ny as f64 - 1.0) * g.s;
    let mut normals_out = nrm.take();
    let work = |jb: usize, dep: &mut [f64], nb: Option<&mut [f64]>| {
        let jlo = jb * band;
        let jhi = (jlo + band).min(ny);
        let mut nb = nb;
        for m in meshes {
            let nt = m.tri.len() / 3;
            for t in 0..nt {
                let ia = m.tri[3 * t] as usize;
                let ib = m.tri[3 * t + 1] as usize;
                let ic = m.tri[3 * t + 2] as usize;
                let (ax, ay) = (m.uv[2 * ia], m.uv[2 * ia + 1]);
                let (bx, by) = (m.uv[2 * ib], m.uv[2 * ib + 1]);
                let (cx, cy) = (m.uv[2 * ic], m.uv[2 * ic + 1]);
                let lox = ax.min(bx).min(cx);
                let hix = ax.max(bx).max(cx);
                let loy = ay.min(by).min(cy);
                let hiy = ay.max(by).max(cy);
                if !(hix >= g.x0 && lox <= xmax && hiy >= g.y0 && loy <= ymax) {
                    continue;
                }
                let i0 = ((lox - g.x0) / g.s).ceil().clamp(0.0, nx as f64) as i64;
                let i1 = ((hix - g.x0) / g.s).floor().clamp(-1.0, nx as f64 - 1.0) as i64;
                let j0 = ((loy - g.y0) / g.s).ceil().clamp(0.0, ny as f64) as i64;
                let j1 = ((hiy - g.y0) / g.s).floor().clamp(-1.0, ny as f64 - 1.0) as i64;
                if i1 < i0 || j1 < j0 {
                    continue;
                }
                let js = j0.max(jlo as i64);
                let je = j1.min(jhi as i64 - 1);
                if je < js {
                    continue;
                }
                let v0x = bx - ax;
                let v0y = by - ay;
                let v1x = cx - ax;
                let v1y = cy - ay;
                let den = v0x * v1y - v1x * v0y;
                if den.abs() <= 1e-12 {
                    continue;
                }
                let (da, db, dc) = (m.d[ia], m.d[ib], m.d[ic]);
                for jj in js..=je {
                    let py = g.y0 + jj as f64 * g.s;
                    let v2y = py - ay;
                    let row = (jj as usize - jlo) * nx;
                    for ii in i0..=i1 {
                        let px = g.x0 + ii as f64 * g.s;
                        let v2x = px - ax;
                        let l1 = (v2x * v1y - v1x * v2y) / den;
                        let l2 = (v0x * v2y - v2x * v0y) / den;
                        let l0 = 1.0 - l1 - l2;
                        let e = -1e-6;
                        if !(l0 >= e && l1 >= e && l2 >= e) {
                            continue;
                        }
                        let d = l0 * da + l1 * db + l2 * dc;
                        let k = row + ii as usize;
                        if d < dep[k] {
                            dep[k] = d;
                            if let (Some(nb), Some(n)) = (nb.as_deref_mut(), m.n) {
                                for (c, qc) in nb[width * k..width * (k + 1)].iter_mut().enumerate() {
                                    *qc = l0 * n[width * ia + c] + l1 * n[width * ib + c] + l2 * n[width * ic + c];
                                }
                            }
                        }
                    }
                }
            }
        }
    };
    let ntri: usize = meshes.iter().map(|m| m.tri.len() / 3).sum();
    let cost = ntri * 8 + nx * ny;
    match normals_out.as_mut() {
        Some(nb) => par::chunks2_mut(&mut depth, band * nx, nb, band * nx * width, cost, |jb, dep, n| {
            work(jb, dep, Some(n))
        }),
        None => par::chunks_mut(&mut depth, band * nx, cost, |jb, dep| work(jb, dep, None)),
    }
    (depth, normals_out)
}

/// Для каждого узла — индекс ближайшего валидного узла (для валидного — он сам).
///
/// Это `cv2.distanceTransformWithLabels(~valid, DIST_L2, 3, DIST_LABEL_PIXEL)`: фаска 5×5 с весами
/// 1, 1.4, 2.1969 в фиксированной точке, два прохода, при равенстве побеждает первый найденный сосед.
pub fn nearest_valid(valid: &[bool], w: usize, h: usize) -> Vec<usize> {
    const SHIFT: u32 = 16;
    let fix = |x: f64| (x * (1u32 << SHIFT) as f64).round() as u32;
    let hv = fix(1.0);
    let diag = fix(1.4);
    let long = fix(2.1969);
    const INIT: u32 = i32::MAX as u32;
    const B: usize = 2;
    let pw = w + 2 * B;
    let mut tmp = vec![INIT; pw * (h + 2 * B)];
    let mut lab = vec![usize::MAX; w * h];
    let at = |x: usize, y: usize| (y + B) * pw + x + B;
    for y in 0..h {
        for x in 0..w {
            let k = y * w + x;
            if valid[k] {
                tmp[at(x, y)] = 0;
                lab[k] = k;
            }
        }
    }
    // прямой проход: соседи сверху и слева
    const FWD: [(isize, isize, u8); 8] =
        [(-1, -2, 2), (1, -2, 2), (-2, -1, 2), (-1, -1, 1), (0, -1, 0), (1, -1, 1), (2, -1, 2), (-1, 0, 0)];
    const BWD: [(isize, isize, u8); 8] =
        [(1, 2, 2), (-1, 2, 2), (2, 1, 2), (1, 1, 1), (0, 1, 0), (-1, 1, 1), (-2, 1, 2), (1, 0, 0)];
    let cost = [hv, diag, long];
    let idx = |x: usize, y: usize, dx: isize, dy: isize| -> usize {
        ((y as isize + dy + B as isize) as usize) * pw + (x as isize + dx + B as isize) as usize
    };
    for y in 0..h {
        for x in 0..w {
            if valid[y * w + x] {
                continue;
            }
            let mut t0 = INIT;
            let mut l0 = usize::MAX;
            for &(dx, dy, c) in &FWD {
                let t = tmp[idx(x, y, dx, dy)].wrapping_add(cost[c as usize]);
                if t0 > t {
                    t0 = t;
                    l0 = lab[((y as isize + dy) as usize) * w + (x as isize + dx) as usize];
                }
            }
            tmp[at(x, y)] = t0;
            lab[y * w + x] = l0;
        }
    }
    for y in (0..h).rev() {
        for x in (0..w).rev() {
            let mut t0 = tmp[at(x, y)];
            if t0 <= hv {
                continue;
            }
            let mut l0 = lab[y * w + x];
            for &(dx, dy, c) in &BWD {
                let t = tmp[idx(x, y, dx, dy)].wrapping_add(cost[c as usize]);
                if t0 > t {
                    t0 = t;
                    l0 = lab[((y as isize + dy) as usize) * w + (x as isize + dx) as usize];
                }
            }
            tmp[at(x, y)] = t0;
            lab[y * w + x] = l0;
        }
    }
    lab
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_triangle_depth() {
        let uv = [0.0, 0.0, 10.0, 0.0, 0.0, 10.0];
        let d = [1.0, 2.0, 3.0];
        let tri = [0i64, 1, 2];
        let m = Mesh { uv: &uv, d: &d, n: None, tri: &tri };
        let g = Grid { x0: 0.0, y0: 0.0, s: 1.0, nx: 11, ny: 11 };
        let (dep, _) = rasterize(&[m], g, false);
        assert_eq!(dep[0], 1.0);
        assert!((dep[5] - 1.5).abs() < 1e-12);
        assert!(dep[10 * 11 + 10].is_infinite());
    }

    #[test]
    fn nearest_is_self_for_valid() {
        let valid = [true, false, false, false, false, true];
        let lab = nearest_valid(&valid, 3, 2);
        assert_eq!(lab[0], 0);
        assert_eq!(lab[5], 5);
        assert_eq!(lab[1], 0);
        assert_eq!(lab[4], 5);
    }
}
