//! Объёмные фигуры: цепочки сечений и нормали сетки.
use std::array::from_fn;
pub type Point = [f64; 3];
pub type Matrix = [Point; 3];

// Умножение двух матриц 3×3 в порядке BLAS (GEMM).
pub(crate) fn scalar(a: Point, b: Point) -> f64 {
    a[2].mul_add(b[2], a[1].mul_add(b[1], a[0] * b[0]))
}

// Для матрицы 3×3 на вектор BLAS сначала умножает вторую пару, затем
// прибавляет первую и третью с одним округлением на каждую пару (GEMV).
pub(crate) fn matvec_row(a: Point, b: Point) -> f64 {
    a[2].mul_add(b[2], a[0].mul_add(b[0], a[1] * b[1]))
}

// Порядок слагаемых как у einsum для последней оси длиной 3.
pub(crate) fn dot(a: Point, b: Point) -> f64 {
    a[0] * b[0] + a[2] * b[2] + a[1] * b[1]
}

pub(crate) fn norm([x, y, z]: Point) -> f64 {
    (x * x + y * y + z * z).sqrt()
}

pub(crate) fn cross(a: Point, b: Point) -> Point {
    from_fn(|i| {
        let j = (i + 1) % 3;
        let k = (i + 2) % 3;
        a[j] * b[k] - a[k] * b[j]
    })
}

pub(crate) fn sub(a: Point, b: Point) -> Point {
    from_fn(|i| a[i] - b[i])
}

/// Сплайн Катмулла — Рома вдоль цепочки с зажатыми концами.
/// Строка хранит центр и полуоси эллипса либо точки свободного сечения.
pub fn densify(x: &[Point], width: usize, per: usize) -> Option<Vec<Point>> {
    if width == 0 || x.is_empty() || !x.len().is_multiple_of(width) || per == 0 {
        return None;
    }
    let n = x.len() / width;
    let size = (n - 1)
        .checked_mul(per)?
        .checked_add(1)?
        .checked_mul(width)?;
    let mut out = Vec::new();
    out.try_reserve_exact(size).ok()?;
    for i in 0..n - 1 {
        out.extend_from_slice(&x[i * width..(i + 1) * width]);
        for j in 1..per {
            let t = j as f64 / per as f64;
            let t2 = t * t;
            let t3 = t2 * t;
            for k in 0..width {
                let [a, b, c, d] =
                    [i.saturating_sub(1), i, i + 1, (i + 2).min(n - 1)].map(|r| x[r * width + k]);
                out.push(from_fn(|h| {
                    let (a, b, c, d) = (a[h], b[h], c[h], d[h]);
                    0.5 * (2. * b
                        + (-a + c) * t
                        + (2. * a - 5. * b + 4. * c - d) * t2
                        + (-a + 3. * b - 3. * c + d) * t3)
                }));
            }
        }
    }
    out.extend_from_slice(&x[(n - 1) * width..]);
    Some(out)
}

fn unit(p: Point) -> Point {
    let len = norm(p).max(1e-9);
    p.map(|x| x / len)
}

/// Ориентация определяется обходом всего кольца, включая вогнутые складки.
pub fn mesh_normals(p: &[Point], width: usize) -> Vec<Point> {
    if width == 0 || p.is_empty() {
        return vec![];
    }
    let centers: Vec<Point> = p
        .chunks_exact(width)
        .map(|row| from_fn(|k| row.iter().map(|q| q[k]).sum::<f64>() / width as f64))
        .collect();
    let mut out = Vec::with_capacity(p.len());
    for (i, row) in p.chunks_exact(width).enumerate() {
        let a = i.saturating_sub(1);
        let b = (i + 1).min(centers.len() - 1);
        let axis = if a == b {
            [0., 0., 1.]
        } else {
            unit(sub(centers[b], centers[a]))
        };
        let rel = |j| sub(row[j], centers[i]);
        let mut area = [0.; 3];
        for j in 0..width {
            let c = cross(rel(j), rel((j + 1) % width));
            area = from_fn(|k| area[k] + c[k]);
        }
        let sign = if dot(area, axis) < 0. { -1. } else { 1. };
        for j in 0..width {
            let tangent = sub(row[(j + 1) % width], row[(j + width - 1) % width]);
            let along = sub(p[b * width + j], p[a * width + j]);
            let normal = cross(tangent, if norm(along) > 1e-6 { along } else { axis });
            let len = norm(normal);
            out.push(if len > 1e-9 {
                normal.map(|x| x * sign / len)
            } else {
                unit(rel(j))
            });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn spline_keeps_controls() {
        let x = [[1.; 3], [3.; 3], [5.; 3], [7.; 3]];
        let y = densify(&x, 2, 2).unwrap();
        assert_eq!(y, [x[0], x[1], [3.; 3], [5.; 3], x[2], x[3]]);
        assert!(densify(&x, 3, 2).is_none());
        assert!(densify(&x, 1, usize::MAX).is_none());
    }

    #[test]
    fn normals_face_out_in_both_orders() {
        let mut ring = [[1., 0., 0.], [0., 1., 0.], [-1., 0., 0.], [0., -1., 0.]];
        for _ in 0..2 {
            assert_eq!(mesh_normals(&ring, 4), ring);
            ring.reverse();
        }
        assert_eq!(mesh_normals(&[[0.; 3]; 6], 3), [[0.; 3]; 6]);
    }
}
