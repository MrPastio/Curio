//! Ткань: наружные нормали, глубина и ограничения длины.
use crate::conv::flat;
use curio::fabric::{self, Tube};
use numpy::{
    IntoPyArray, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3, PyUntypedArrayMethods,
    ndarray::{Array2, Array3},
};
use pyo3::{exceptions::PyValueError, prelude::*};

fn shape_error() -> PyErr {
    PyValueError::new_err("fabric: несовместимые размеры сетки, осей или радиусов")
}

#[pyfunction]
fn tube_depth<'py>(
    py: Python<'py>,
    q: PyReadonlyArray2<'py, f64>,
    centers: PyReadonlyArray2<'py, f64>,
    u: PyReadonlyArray2<'py, f64>,
    v: PyReadonlyArray2<'py, f64>,
    r: PyReadonlyArray2<'py, f64>,
    caps: (bool, bool),
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    if q.shape()[1] != 3
        || centers.shape()[1] != 3
        || u.shape() != centers.shape()
        || v.shape() != centers.shape()
        || r.shape()[0] != centers.shape()[0]
    {
        return Err(shape_error());
    }
    let (q, c, u, v, r) = (flat(&q), flat(&centers), flat(&u), flat(&v), flat(&r));
    let tube = Tube::new(
        c.as_chunks().0,
        u.as_chunks().0,
        v.as_chunks().0,
        &r,
        [caps.0, caps.1],
    )
    .ok_or_else(shape_error)?;
    let (pen, dir) = py.detach(|| {
        let mut pen = Vec::with_capacity(q.len() / 3);
        let mut dir = Vec::with_capacity(q.len());
        for &p in q.as_chunks().0 {
            let (d, n) = tube.depth(p);
            pen.push(d);
            dir.extend(n);
        }
        (pen, dir)
    });
    let dir = Array2::from_shape_vec((pen.len(), 3), dir).map_err(|_| shape_error())?;
    Ok((
        pen.into_pyarray(py).into_any(),
        dir.into_pyarray(py).into_any(),
    ))
}

#[pyfunction]
fn hoop_limit<'py>(
    py: Python<'py>,
    q: PyReadonlyArray2<'py, f64>,
    rest: PyReadonlyArray1<'py, f64>,
    iters: usize,
    sheet: bool,
) -> PyResult<Bound<'py, PyAny>> {
    if q.shape() != [rest.len(), 3] {
        return Err(shape_error());
    }
    let mut x = flat(&q).into_owned();
    fabric::hoop(x.as_chunks_mut().0, &flat(&rest), iters, sheet);
    Ok(Array2::from_shape_vec((rest.len(), 3), x)
        .map_err(|_| shape_error())?
        .into_pyarray(py)
        .into_any())
}

#[pyfunction]
fn constrain<'py>(
    py: Python<'py>,
    grid: PyReadonlyArray3<'py, f64>,
    rows: PyReadonlyArray1<'py, f64>,
    sheet: bool,
    rest: Option<PyReadonlyArray2<'py, f64>>,
) -> PyResult<Bound<'py, PyAny>> {
    let n = rows.len();
    let w = grid.shape()[1];
    if grid.shape() != [n + 1, w, 3] || rest.as_ref().is_some_and(|r| r.shape() != [n, w]) {
        return Err(shape_error());
    }
    let mut x = flat(&grid).into_owned();
    let rows = flat(&rows);
    let rest = rest.as_ref().map(flat);
    py.detach(|| fabric::constrain(x.as_chunks_mut().0, w, &rows, rest.as_deref(), sheet));
    Ok(Array3::from_shape_vec((n + 1, w, 3), x)
        .map_err(|_| shape_error())?
        .into_pyarray(py)
        .into_any())
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(cloth_contact, m)?)?;
    m.add_function(wrap_pyfunction!(mesh_normals, m)?)?;
    m.add_function(wrap_pyfunction!(densify, m)?)?;
    m.add_function(wrap_pyfunction!(tube_depth, m)?)?;
    m.add_function(wrap_pyfunction!(hoop_limit, m)?)?;
    m.add_function(wrap_pyfunction!(constrain, m)?)?;
    Ok(())
}

fn grid_out<'py>(
    py: Python<'py>,
    data: Vec<[f64; 3]>,
    width: usize,
) -> PyResult<Bound<'py, PyAny>> {
    Ok(
        Array3::from_shape_vec((data.len() / width, width, 3), data.into_flattened())
            .map_err(|_| shape_error())?
            .into_pyarray(py)
            .into_any(),
    )
}

#[pyfunction]
fn mesh_normals<'py>(
    py: Python<'py>,
    grid: PyReadonlyArray3<'py, f64>,
) -> PyResult<Bound<'py, PyAny>> {
    let w = grid.shape()[1];
    if w == 0 || grid.shape()[2] != 3 {
        return Err(shape_error());
    }
    let data = flat(&grid);
    grid_out(
        py,
        py.detach(|| curio::geometry::mesh_normals(data.as_chunks().0, w)),
        w,
    )
}

#[pyfunction]
fn densify<'py>(
    py: Python<'py>,
    grid: PyReadonlyArray3<'py, f64>,
    per: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let w = grid.shape()[1];
    if grid.shape()[2] != 3 {
        return Err(shape_error());
    }
    let data = flat(&grid);
    grid_out(
        py,
        py.detach(|| curio::geometry::densify(data.as_chunks().0, w, per))
            .ok_or_else(shape_error)?,
        w,
    )
}

#[pyfunction]
fn cloth_contact<'py>(
    py: Python<'py>,
    base: PyReadonlyArray3<'py, f64>,
    pushed: PyReadonlyArray3<'py, f64>,
    hit: PyReadonlyArray2<'py, bool>,
    sheet: bool,
    stiffness: f64,
    motion: Option<(PyReadonlyArray3<'py, f64>, f64)>,
) -> PyResult<Bound<'py, PyAny>> {
    let w = base.shape()[1];
    if w == 0
        || base.shape()[2] != 3
        || pushed.shape() != base.shape()
        || hit.shape() != &base.shape()[..2]
        || motion
            .as_ref()
            .is_some_and(|(prev, _)| prev.shape() != base.shape())
    {
        return Err(shape_error());
    }
    let contact = fabric::Contact {
        sheet,
        stiffness,
        friction: motion.as_ref().map_or(0., |(_, f)| *f),
    };
    let prev = motion.as_ref().map(|(prev, _)| flat(prev));
    let base = flat(&base);
    let hit = flat(&hit);
    let mut out = flat(&pushed).into_owned();
    py.detach(|| {
        contact.apply(
            base.as_chunks().0,
            out.as_chunks_mut().0,
            &hit,
            w,
            prev.as_ref().map(|x| x.as_chunks().0),
        )
    });
    Ok(Array3::from_shape_vec((hit.len() / w, w, 3), out)
        .map_err(|_| shape_error())?
        .into_pyarray(py)
        .into_any())
}
