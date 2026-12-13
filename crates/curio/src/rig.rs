//! Повороты суставов, прямая кинематика и постановка конечности по двум звеньям.
use crate::geometry::{Matrix, Point, matvec_row, norm, scalar, sub};
use std::array::from_fn;

const ID: Matrix = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];

fn mul(a: Matrix, b: Matrix) -> Matrix {
    a.map(|row| from_fn(|j| scalar(row, b.map(|r| r[j]))))
}

/// Оси в порядке композиции, углы в градусах.
pub fn local(turns: &[(u8, f64)]) -> Option<Matrix> {
    let mut m = ID;
    for &(axis, deg) in turns {
        if axis > 2 {
            return None;
        }
        if deg == 0. {
            continue;
        }
        let (s, c) = deg.to_radians().sin_cos();
        let k = axis as usize;
        let (i, j) = ((k + 1) % 3, (k + 2) % 3);
        let mut r = ID;
        r[k][k] = c + (1. - c);
        r[i][i] = c;
        r[j][j] = c;
        r[i][j] = -s;
        r[j][i] = s;
        m = mul(m, r);
    }
    Some(m)
}

pub struct Pose {
    pub positions: Vec<Point>,
    pub world: Vec<Matrix>,
    pub local: Vec<Matrix>,
}

/// Родитель идёт до ребёнка. Корневой сустав задаётся мировой позой.
pub fn forward(
    root: Point,
    rotation: Matrix,
    parents: &[Option<usize>],
    offsets: &[Point],
    turns: &[Vec<(u8, f64)>],
) -> Option<Pose> {
    let n = parents.len();
    if n != offsets.len() || n != turns.len() {
        return None;
    }
    let mut p: Vec<Point> = Vec::with_capacity(n);
    let mut world: Vec<Matrix> = Vec::with_capacity(n);
    let mut rotations = Vec::with_capacity(n);
    for (i, parent) in parents.iter().enumerate() {
        let l = local(&turns[i])?;
        rotations.push(l);
        if let Some(j) = *parent {
            if j >= i {
                return None;
            }
            p.push(from_fn(|k| p[j][k] + matvec_row(world[j][k], offsets[i])));
            world.push(mul(world[j], l));
        } else {
            p.push(root);
            world.push(mul(rotation, l));
        }
    }
    Some(Pose {
        positions: p,
        world,
        local: rotations,
    })
}

fn unit(x: Point) -> Point {
    let n = norm(x);
    if n < 1e-12 {
        [0., 1., 0.]
    } else {
        x.map(|v| v / n)
    }
}

fn perpendicular(v: Point, u: Point) -> Point {
    let axis = unit(u);
    let k = v[0] * axis[0] + v[1] * axis[1] + v[2] * axis[2];
    from_fn(|i| v[i] - axis[i] * k)
}

pub struct Limb {
    pub joint: Point,
    pub target: Point,
    pub overshoot: Option<f64>,
    pub too_close: Option<f64>,
}

/// Полюс задаёт сторону сгиба. Если цель вне зоны досягаемости, сохраняем обе длины.
pub fn two_bone(a: Point, mut target: Point, l1: f64, l2: f64, pole: Point) -> Limb {
    let mut d = sub(target, a);
    let mut dist = norm(d);
    let reach = l1 + l2;
    let min = (l1 - l2).abs() + 1e-3;
    let mut overshoot = None;
    let mut too_close = None;
    if dist > reach * 0.9995 {
        overshoot = Some(dist - reach);
        let dir = unit(d);
        target = from_fn(|k| a[k] + dir[k] * reach * 0.9995);
        d = sub(target, a);
        dist = reach * 0.9995;
    }
    if dist < min {
        too_close = Some(dist);
        let dir = unit(d);
        target = from_fn(|k| a[k] + dir[k] * min);
        d = sub(target, a);
        dist = min;
    }
    let u = d.map(|x| x / dist);
    let along = (l1 * l1 - l2 * l2 + dist * dist) / (2. * dist);
    let height = (l1 * l1 - along * along).max(0.).sqrt();
    let mut side = perpendicular(sub(pole, a), u);
    if norm(side) < 1e-6 {
        let fallback = if u[2].abs() < 0.9 {
            [0., 0., 1.]
        } else {
            [0., 1., 0.]
        };
        side = perpendicular(fallback, u);
    }
    let side = unit(side);
    let joint = from_fn(|k| a[k] + u[k] * along + side[k] * height);
    Limb {
        joint,
        target,
        overshoot,
        too_close,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn parent_rotates_offset() {
        let p = forward(
            [1., 2., 3.],
            ID,
            &[None, Some(0)],
            &[[0.; 3], [2., 0., 0.]],
            &[vec![(2, 90.)], vec![(2, -90.)]],
        )
        .unwrap();
        assert!(norm(sub(p.positions[1], [1., 4., 3.])) < 1e-12);
        assert!(norm(sub(p.world[1][0], ID[0])) < 1e-12);
        assert!(forward([0.; 3], ID, &[Some(0)], &[[0.; 3]], &[vec![]]).is_none());
        assert!(local(&[(3, 45.)]).is_none());
    }
    #[test]
    fn lengths_survive_unreachable_and_collinear_targets() {
        for d in [0., 4., 12.] {
            let r = two_bone([0.; 3], [0., d, 0.], 3., 2., [0., 10., 0.]);
            assert!((norm(r.joint) - 3.).abs() < 1e-12);
            assert!((norm(sub(r.target, r.joint)) - 2.).abs() < 1e-12);
            assert_eq!(r.too_close.is_some(), d == 0.);
            assert_eq!(r.overshoot.is_some(), d == 12.);
        }
    }
}
