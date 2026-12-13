//! Обёртки `curio.post`: цвет, виньетка, свечение, зерно, бумага, 8 бит.

use numpy::ndarray::{ArrayD, IxDyn};
use numpy::{IntoPyArray, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use curio::post;

use crate::conv::{F32Arr, flat, out_like, plane_out, seed_of};

fn vec_of(v: Vec<f64>, c: usize, what: &str) -> PyResult<Vec<f32>> {
    if v.len() != c {
        return Err(PyValueError::new_err(format!("{what}: нужно {c} чисел по каналам, а не {}", v.len())));
    }
    Ok(v.into_iter().map(|x| x as f32).collect())
}

#[pyfunction]
#[pyo3(signature = (img, exposure=1.0, lift=vec![0.0, 0.0, 0.0], gamma=1.0, gain=vec![1.0, 1.0, 1.0], sat=1.0, tint=None))]
#[allow(clippy::too_many_arguments)]
fn grade<'py>(py: Python<'py>, img: &Bound<'py, PyAny>, exposure: f64, lift: Vec<f64>, gamma: f64, gain: Vec<f64>, sat: f64, tint: Option<Vec<f64>>) -> PyResult<Bound<'py, PyAny>> {
    let a = F32Arr::read(img)?;
    let (_, _, c) = a.whc()?;
    let g = post::Grade {
        exposure,
        lift: vec_of(lift, c, "lift")?,
        gamma,
        gain: vec_of(gain, c, "gain")?,
        sat,
        tint: tint.map(|t| vec_of(t, c, "tint")).transpose()?,
    };
    let out = py.detach(|| post::grade(&a.data, c, &g));
    out_like(py, &a, out)
}

#[pyfunction]
#[pyo3(signature = (img, amount=0.35, power=2.2, cx=0.5, cy=0.5))]
fn vignette<'py>(py: Python<'py>, img: &Bound<'py, PyAny>, amount: f64, power: f64, cx: f64, cy: f64) -> PyResult<Bound<'py, PyAny>> {
    let a = F32Arr::read(img)?;
    let (w, h, c) = a.whc()?;
    let out = py.detach(|| post::vignette(&a.data, w, h, c, amount, power, cx, cy));
    out_like(py, &a, out)
}

#[pyfunction]
#[pyo3(signature = (img, thresh=0.7, sigma=18.0, amount=0.5))]
fn bloom<'py>(py: Python<'py>, img: &Bound<'py, PyAny>, thresh: f64, sigma: f64, amount: f64) -> PyResult<Bound<'py, PyAny>> {
    let a = F32Arr::read(img)?;
    let (w, h, c) = a.whc()?;
    let out = py.detach(|| post::bloom(&a.data, w, h, c, thresh, sigma, amount));
    out_like(py, &a, out)
}

#[pyfunction]
#[pyo3(signature = (img, amount=0.02, seed=0))]
fn grain<'py>(py: Python<'py>, img: &Bound<'py, PyAny>, amount: f64, seed: i64) -> PyResult<Bound<'py, PyAny>> {
    let a = F32Arr::read(img)?;
    let (w, h, c) = a.whc()?;
    let s = seed_of(seed)?;
    let out = py.detach(|| post::grain(&a.data, w, h, c, amount, s));
    out_like(py, &a, out)
}

#[pyfunction]
#[pyo3(signature = (img, paper, paper_amt=1.0, seed=0, grain_amt=0.018))]
fn finish<'py>(py: Python<'py>, img: &Bound<'py, PyAny>, paper: Option<PyReadonlyArray2<'py, f32>>, paper_amt: f64, seed: i64, grain_amt: f64) -> PyResult<Bound<'py, PyAny>> {
    let a = F32Arr::read(img)?;
    let (w, h, c) = a.whc()?;
    let s = seed_of(seed)?;
    let p = paper.as_ref().map(|p| (flat(p), p.shape().to_vec()));
    if let Some((_, sh)) = &p {
        if sh.as_slice() != [h, w] {
            return Err(PyValueError::new_err("бумага должна быть размером с кадр"));
        }
    }
    let out = py.detach(|| post::finish(&a.data, w, h, c, p.as_ref().map(|(v, _)| &v[..]), paper_amt, s, grain_amt));
    out_like(py, &a, out)
}

#[pyfunction]
fn to_bgr8<'py>(py: Python<'py>, img: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let a = F32Arr::read(img)?;
    let (w, h, c) = a.whc()?;
    let out = py.detach(|| post::to_bgr8(&a.data, w, h, c));
    Ok(ArrayD::from_shape_vec(IxDyn(&a.shape), out).expect("форма").into_pyarray(py).into_any())
}

/// Множитель бумаги `h × w`; `wm` — маска подписи 0..1 (float32 h × w).
#[pyfunction]
fn paper<'py>(py: Python<'py>, h: usize, w: usize, seed: i64, wm: PyReadonlyArray2<'py, f32>) -> PyResult<Bound<'py, PyAny>> {
    let s = seed_of(seed)?;
    let (wh, ww) = (wm.shape()[0], wm.shape()[1]);
    let m = flat(&wm);
    let out = py.detach(|| post::paper(h, w, s, &m, ww, wh));
    Ok(plane_out(py, h, w, out))
}

/// Пиксели отрезка, как `cv2.line` на float-картинке (8-связный, с отсечением по кадру w × h).
#[pyfunction]
fn line_points(w: i64, h: i64, p1: (i64, i64), p2: (i64, i64)) -> Vec<(i64, i64)> {
    post::line_points(w, h, p1, p2)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(line_points, m)?)?;
    m.add_function(wrap_pyfunction!(grade, m)?)?;
    m.add_function(wrap_pyfunction!(vignette, m)?)?;
    m.add_function(wrap_pyfunction!(bloom, m)?)?;
    m.add_function(wrap_pyfunction!(grain, m)?)?;
    m.add_function(wrap_pyfunction!(finish, m)?)?;
    m.add_function(wrap_pyfunction!(to_bgr8, m)?)?;
    m.add_function(wrap_pyfunction!(paper, m)?)?;
    Ok(())
}
