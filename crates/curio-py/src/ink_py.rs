//! Обёртки `curio.core` и `curio.ink`.

use std::cell::RefCell;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyList;

use curio::core;
use curio::np;
use curio::ink::{self, Stroke};

use crate::conv::{plane_out, pts_out, read_f64, read_pts, seed_of};

/// Рисунок нажима мазка: функция Python `t → множитель` или таблица `(t, множитель)`,
/// которую ядро интерполирует как `np.interp` (без обратных вызовов в Python).
pub enum Prof<'py> {
    None,
    Call(Bound<'py, PyAny>, RefCell<Option<PyErr>>),
    Table(Vec<f64>, Vec<f64>),
}

impl<'py> Prof<'py> {
    pub fn read(prof: Option<Bound<'py, PyAny>>) -> PyResult<Prof<'py>> {
        let Some(p) = prof else { return Ok(Prof::None) };
        if p.is_callable() {
            return Ok(Prof::Call(p, RefCell::new(None)));
        }
        let (t, w): (Bound<'py, PyAny>, Bound<'py, PyAny>) =
            p.extract().map_err(|_| PyValueError::new_err("prof — функция или пара (t, множитель)"))?;
        let (t, w) = (read_f64(&t)?, read_f64(&w)?);
        if t.is_empty() || t.len() != w.len() {
            return Err(PyValueError::new_err("prof: t и множители — непустые и одной длины"));
        }
        Ok(Prof::Table(t, w))
    }

    pub fn eval(&self, t: f64) -> f64 {
        match self {
            Prof::None => 1.0,
            Prof::Table(xp, fp) => np::interp(t, xp, fp),
            Prof::Call(p, err) => match p.call1((t,)).and_then(|v| v.extract::<f64>()) {
                Ok(v) => v,
                Err(e) => {
                    err.borrow_mut().get_or_insert(e);
                    f64::NAN
                }
            },
        }
    }

    pub fn is_some(&self) -> bool {
        !matches!(self, Prof::None)
    }

    /// Ошибка из функции нажима, если была.
    pub fn take_err(self) -> PyResult<()> {
        match self {
            Prof::Call(_, e) => e.into_inner().map_or(Ok(()), Err),
            _ => Ok(()),
        }
    }
}

#[pyfunction]
#[pyo3(signature = (h, w, scale=60.0, octaves=5, seed=0))]
fn fbm<'py>(py: Python<'py>, h: usize, w: usize, scale: f64, octaves: u32, seed: i64) -> PyResult<Bound<'py, PyAny>> {
    let s = seed_of(seed)?;
    let v = py.detach(|| core::fbm(h, w, scale, octaves, s));
    Ok(plane_out(py, h, w, v))
}

#[pyfunction]
#[pyo3(signature = (pts, closed=false, per=10))]
fn catmull<'py>(py: Python<'py>, pts: &Bound<'py, PyAny>, closed: bool, per: usize) -> PyResult<Bound<'py, PyAny>> {
    Ok(pts_out(py, core::catmull(&read_pts(pts)?, closed, per)))
}

#[pyfunction]
#[pyo3(signature = (pts, step=2.0))]
fn resample<'py>(py: Python<'py>, pts: &Bound<'py, PyAny>, step: f64) -> PyResult<Bound<'py, PyAny>> {
    Ok(pts_out(py, core::resample(&read_pts(pts)?, step)))
}

#[pyfunction]
fn normals<'py>(py: Python<'py>, pts: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    Ok(pts_out(py, core::normals(&read_pts(pts)?)))
}

#[pyfunction]
#[pyo3(signature = (cp, step=2.5, closed=false))]
fn bez<'py>(py: Python<'py>, cp: &Bound<'py, PyAny>, step: f64, closed: bool) -> PyResult<Bound<'py, PyAny>> {
    Ok(pts_out(py, ink::bez(&read_pts(cp)?, step, closed)))
}

#[pyfunction]
#[pyo3(signature = (pts, tension=0.33, closed=false))]
fn smooth_bez<'py>(py: Python<'py>, pts: &Bound<'py, PyAny>, tension: f64, closed: bool) -> PyResult<Bound<'py, PyAny>> {
    Ok(pts_out(py, ink::smooth_bez(&read_pts(pts)?, tension, closed)))
}

#[pyfunction]
#[pyo3(signature = (d, step=2.5))]
fn svg<'py>(py: Python<'py>, d: &str, step: f64) -> PyResult<Bound<'py, PyList>> {
    let paths = ink::svg(d, step).map_err(|e| PyValueError::new_err(e.to_string()))?;
    PyList::new(py, paths.into_iter().map(|p| pts_out(py, p)))
}

#[pyfunction]
#[pyo3(signature = (q, amp, seed, wl=90.0, closed=false))]
fn boil<'py>(py: Python<'py>, q: &Bound<'py, PyAny>, amp: f64, seed: i64, wl: f64, closed: bool) -> PyResult<Bound<'py, PyAny>> {
    Ok(pts_out(py, ink::boil(&read_pts(q)?, amp, seed_of(seed)?, wl, closed)))
}

#[pyfunction]
#[pyo3(signature = (q, w, tin=0.18, tout=0.3, wmin=0.08, prof=None, light=None, lk=0.0, wn=0.0, seed=0, cap=true, closed=false))]
#[allow(clippy::too_many_arguments)]
fn stroke_poly<'py>(
    py: Python<'py>,
    q: &Bound<'py, PyAny>,
    w: f64,
    tin: f64,
    tout: f64,
    wmin: f64,
    prof: Option<Bound<'py, PyAny>>,
    light: Option<(f64, f64)>,
    lk: f64,
    wn: f64,
    seed: i64,
    cap: bool,
    closed: bool,
) -> PyResult<Option<Bound<'py, PyList>>> {
    let pts = read_pts(q)?;
    let prof = Prof::read(prof)?;
    let call = |t: f64| prof.eval(t);
    let o = Stroke {
        tin,
        tout,
        wmin,
        prof: if prof.is_some() { Some(&call) } else { None },
        light,
        lk,
        wn,
        seed: seed_of(seed)?,
        cap,
        closed,
    };
    let r = ink::stroke_poly(&pts, w, &o);
    prof.take_err()?;
    match r {
        None => Ok(None),
        Some(polys) => Ok(Some(PyList::new(py, polys.into_iter().map(|p| pts_out(py, p)))?)),
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(fbm, m)?)?;
    m.add_function(wrap_pyfunction!(catmull, m)?)?;
    m.add_function(wrap_pyfunction!(resample, m)?)?;
    m.add_function(wrap_pyfunction!(normals, m)?)?;
    m.add_function(wrap_pyfunction!(bez, m)?)?;
    m.add_function(wrap_pyfunction!(smooth_bez, m)?)?;
    m.add_function(wrap_pyfunction!(svg, m)?)?;
    m.add_function(wrap_pyfunction!(boil, m)?)?;
    m.add_function(wrap_pyfunction!(stroke_poly, m)?)?;
    Ok(())
}
