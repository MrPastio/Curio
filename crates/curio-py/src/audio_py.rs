//! Звуковые буферы NumPy, отсчёты по строкам.
use crate::conv::flat;
use curio::audio::{self, Biquad};
use numpy::{
    IntoPyArray, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods, ndarray::Array2,
};
use pyo3::{exceptions::PyValueError, prelude::*};

fn invalid() -> PyErr {
    PyValueError::new_err("неверный размер звукового буфера, окна или шага")
}

fn output<'py>(py: Python<'py>, data: Vec<f64>, ch: usize) -> PyResult<Bound<'py, PyAny>> {
    Ok(Array2::from_shape_vec((data.len() / ch, ch), data)
        .map_err(|_| invalid())?
        .into_pyarray(py)
        .into_any())
}

#[pyfunction]
fn audio_blocks<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f64>,
    filters: [Biquad; 2],
    window: usize,
    hop: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let ch = x.shape()[1];
    if ch == 0 || window == 0 || hop == 0 {
        return Err(invalid());
    }
    let data = flat(&x);
    Ok(py
        .detach(|| audio::blocks(&data, ch, filters, window, hop))
        .into_pyarray(py)
        .into_any())
}

#[pyfunction]
fn audio_limit<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f64>,
    ceiling: f64,
    radius: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let ch = x.shape()[1];
    if ch == 0 || !ceiling.is_finite() || ceiling < 0. {
        return Err(invalid());
    }
    let data = flat(&x);
    output(
        py,
        py.detach(|| audio::limit(&data, ch, ceiling, radius)),
        ch,
    )
}

#[pyfunction]
fn audio_flux<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    hop: usize,
) -> PyResult<Bound<'py, PyAny>> {
    if hop == 0 {
        return Err(invalid());
    }
    let data = flat(&x);
    Ok(py
        .detach(|| audio::flux(&data, hop))
        .into_pyarray(py)
        .into_any())
}

#[pyfunction]
fn audio_convolve<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f64>,
    ir: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyAny>> {
    let (a, b) = (x.shape()[1], ir.shape()[1]);
    let (x, ir) = (flat(&x), flat(&ir));
    let out = py
        .detach(|| audio::convolve(&x, a, &ir, b))
        .ok_or_else(invalid)?;
    output(py, out, a.max(b))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(audio_blocks, m)?)?;
    m.add_function(wrap_pyfunction!(audio_limit, m)?)?;
    m.add_function(wrap_pyfunction!(audio_flux, m)?)?;
    m.add_function(wrap_pyfunction!(audio_convolve, m)?)?;
    Ok(())
}
