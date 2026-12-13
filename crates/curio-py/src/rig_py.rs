//! Привязка кинематики к массивам NumPy.
use crate::conv::flat;
use curio::{
    geometry::{Matrix, Point},
    rig,
};
use numpy::{
    IntoPyArray, PyReadonlyArray2, PyUntypedArrayMethods,
    ndarray::{Array2, Array3},
};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyTuple};

fn invalid() -> PyErr {
    PyValueError::new_err("rig: неверные размеры, оси или порядок суставов")
}

#[pyfunction]
fn local_matrix(turns: Vec<(u8, f64)>) -> PyResult<Matrix> {
    rig::local(&turns).ok_or_else(invalid)
}

#[pyfunction]
fn forward<'py>(
    py: Python<'py>,
    root: Point,
    rotation: Matrix,
    parents: Vec<Option<usize>>,
    offsets: PyReadonlyArray2<'py, f64>,
    turns: Vec<Vec<(u8, f64)>>,
) -> PyResult<Bound<'py, PyTuple>> {
    let n = parents.len();
    if offsets.shape() != [n, 3] {
        return Err(invalid());
    }
    let data = flat(&offsets);
    let pose =
        rig::forward(root, rotation, &parents, data.as_chunks().0, &turns).ok_or_else(invalid)?;
    let positions = Array2::from_shape_vec((n, 3), pose.positions.into_flattened())
        .map_err(|_| invalid())?
        .into_pyarray(py);
    let matrices = |m: Vec<Matrix>| {
        Array3::from_shape_vec((n, 3, 3), m.into_flattened().into_flattened())
            .map(|a| a.into_pyarray(py).into_any())
            .map_err(|_| invalid())
    };
    PyTuple::new(
        py,
        [
            positions.into_any(),
            matrices(pose.world)?,
            matrices(pose.local)?,
        ],
    )
}

#[pyfunction]
fn two_bone(
    a: Point,
    t: Point,
    l1: f64,
    l2: f64,
    pole: Point,
) -> (Point, Point, Option<f64>, Option<f64>) {
    let r = rig::two_bone(a, t, l1, l2, pole);
    (r.joint, r.target, r.overshoot, r.too_close)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(local_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(forward, m)?)?;
    m.add_function(wrap_pyfunction!(two_bone, m)?)?;
    Ok(())
}
