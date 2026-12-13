//! Обёртки `curio.qc`: накопитель кадров, проверка ролика с диска, отчёт.

use numpy::{PyArrayDyn, PyArrayMethods, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyOSError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use curio::qc::{self, Luma, Options, QcError};

use crate::conv::{flat, plane_out};

fn err(e: QcError) -> PyErr {
    match e {
        QcError::Io(_) | QcError::Frame(..) | QcError::Ffmpeg(_) | QcError::Missing(_) => PyOSError::new_err(e.to_string()),
        _ => PyValueError::new_err(e.to_string()),
    }
}

fn options(thr: f64, cell: usize, scale: f64, rects: Option<Vec<(f64, f64, f64, f64)>>, mask: Option<PyReadonlyArray2<'_, f32>>) -> Options {
    let mut o = Options::new();
    o.thr = thr;
    o.cell = cell;
    o.scale = scale;
    o.statics = rects.unwrap_or_default();
    o.mask = mask.map(|m| (flat(&m).into_owned(), m.shape()[1], m.shape()[0]));
    o
}

/// Кадр (uint8, uint16 или float, h × w[× c]) → яркость.
fn luma_of(img: &Bound<'_, PyAny>) -> PyResult<Luma> {
    let dims = |s: &[usize]| -> PyResult<(usize, usize, usize)> {
        if s.contains(&0) {
            return Err(PyValueError::new_err("пустой кадр"));
        }
        match s {
            [h, w] => Ok((*w, *h, 1)),
            [h, w, c] => Ok((*w, *h, *c)),
            _ => Err(PyValueError::new_err("кадр должен быть h × w или h × w × c")),
        }
    };
    if let Ok(a) = img.cast::<PyArrayDyn<u8>>() {
        let r = a.readonly();
        let (w, h, c) = dims(r.shape())?;
        return Ok(Luma::from_u8(&flat(&r), w, h, c));
    }
    if let Ok(a) = img.cast::<PyArrayDyn<u16>>() {
        let r = a.readonly();
        let (w, h, c) = dims(r.shape())?;
        return Ok(Luma::from_u16(&flat(&r), w, h, c));
    }
    let np = img.py().import("numpy")?;
    let a = np.call_method1("ascontiguousarray", (img, "float32"))?;
    let a = a.cast::<PyArrayDyn<f32>>().map_err(|_| PyTypeError::new_err("кадр — массив чисел"))?;
    let r = a.readonly();
    let (w, h, c) = dims(r.shape())?;
    Ok(Luma::from_f32(&flat(&r), w, h, c))
}

/// Накопитель: кадры подаются по одному (push), итог — finish().
#[pyclass(name = "QcRipple", module = "curio._native", unsendable)]
pub struct PyRipple {
    o: Options,
    rp: Option<qc::Ripple>,
}

#[pymethods]
impl PyRipple {
    #[new]
    #[pyo3(signature = (thr=qc::THR, cell=64, scale=1.0, rects=None, mask=None))]
    fn new(thr: f64, cell: usize, scale: f64, rects: Option<Vec<(f64, f64, f64, f64)>>, mask: Option<PyReadonlyArray2<'_, f32>>) -> Self {
        let o = options(thr, cell, scale, rects, mask);
        let rp = Some(o.ripple());
        PyRipple { o, rp }
    }

    fn push(&mut self, img: &Bound<'_, PyAny>) -> PyResult<()> {
        let l = luma_of(img)?;
        let rp = self.rp.as_mut().ok_or_else(|| PyValueError::new_err("проверка уже закончена"))?;
        self.o.push(rp, l).map_err(err)
    }

    fn finish(&mut self) -> PyResult<PyReport> {
        let rp = self.rp.take().ok_or_else(|| PyValueError::new_err("проверка уже закончена"))?;
        Ok(PyReport { r: rp.finish().map_err(err)? })
    }
}

/// Проверить видео или папку кадров с диска.
#[pyfunction]
#[pyo3(signature = (src, thr=qc::THR, cell=64, scale=1.0, rects=None, mask=None, start=0.0, stop=None, fps=24.0))]
#[allow(clippy::too_many_arguments)]
fn qc_ripple_path(py: Python<'_>, src: std::path::PathBuf, thr: f64, cell: usize, scale: f64, rects: Option<Vec<(f64, f64, f64, f64)>>, mask: Option<PyReadonlyArray2<'_, f32>>, start: f64, stop: Option<f64>, fps: f64) -> PyResult<PyReport> {
    let mut o = options(thr, cell, scale, rects, mask);
    o.start = start;
    o.stop = stop;
    o.fps = fps;
    let r = py.detach(|| qc::ripple_path(&src, &o)).map_err(err)?;
    Ok(PyReport { r })
}

/// Отчёт проверки.
#[pyclass(name = "QcReport", module = "curio._native")]
pub struct PyReport {
    r: qc::Report,
}

#[pymethods]
impl PyReport {
    #[getter]
    fn n(&self) -> usize {
        self.r.n
    }
    #[getter]
    fn shape(&self) -> (usize, usize) {
        (self.r.h, self.r.w)
    }
    #[getter]
    fn thr(&self) -> f64 {
        self.r.thr
    }
    #[getter]
    fn cell(&self) -> usize {
        self.r.cell
    }
    #[getter]
    fn change(&self) -> Vec<f64> {
        self.r.change.clone()
    }
    #[getter]
    fn flicker(&self) -> Vec<f64> {
        self.r.flicker.clone()
    }
    #[getter]
    fn cuts(&self) -> Vec<usize> {
        self.r.cuts.clone()
    }
    #[getter]
    fn held(&self) -> f64 {
        self.r.held()
    }
    #[getter]
    fn heat_change<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> {
        plane_out(py, self.r.h, self.r.w, self.r.heat_change.clone())
    }
    #[getter]
    fn heat_flicker<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> {
        plane_out(py, self.r.h, self.r.w, self.r.heat_flicker.clone())
    }
    #[getter(r#ref)]
    fn reference<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> {
        plane_out(py, self.r.h, self.r.w, self.r.reference.clone())
    }

    #[pyo3(signature = (top=5))]
    fn hot_cells(&self, top: usize) -> Vec<(usize, usize, usize, usize, f64)> {
        self.r.hot_cells(top)
    }

    fn stat<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let s = self.r.stat();
        let d = PyDict::new(py);
        d.set_item("frames", s.frames)?;
        d.set_item("change_mean", s.change_mean)?;
        d.set_item("change_max", s.change_max)?;
        d.set_item("flicker_mean", s.flicker_mean)?;
        d.set_item("flicker_max", s.flicker_max)?;
        d.set_item("flicker_at", s.flicker_at)?;
        d.set_item("still_share", s.still_share)?;
        d.set_item("held", s.held)?;
        d.set_item("cuts", s.cuts)?;
        d.set_item("hot", s.hot)?;
        let st = s
            .statics
            .iter()
            .map(|z| {
                let e = PyDict::new(py);
                e.set_item("zone", &z.zone)?;
                e.set_item("worst", z.worst)?;
                e.set_item("worst_at", z.worst_at)?;
                e.set_item("mean", z.mean)?;
                Ok(e)
            })
            .collect::<PyResult<Vec<_>>>()?;
        d.set_item("static", st)?;
        Ok(d)
    }

    fn summary(&self) -> String {
        self.r.summary()
    }

    /// Карта BGR uint8 h × w × 3.
    #[pyo3(signature = (gain=None))]
    fn heat<'py>(&self, py: Python<'py>, gain: Option<f64>) -> Bound<'py, PyAny> {
        let v = self.r.heat(gain);
        let a = numpy::ndarray::Array3::from_shape_vec((self.r.h, self.r.w, 3), v).expect("форма");
        numpy::IntoPyArray::into_pyarray(a, py).into_any()
    }

    /// Записать карту в PNG.
    #[pyo3(signature = (path, gain=None))]
    fn save_heat(&self, path: std::path::PathBuf, gain: Option<f64>) -> PyResult<std::path::PathBuf> {
        qc::write_png(&path, &self.r.heat(gain), self.r.w, self.r.h, 3, false).map_err(err)?;
        Ok(path)
    }
}

/// Записать uint8-картинку BGR(A) или серую в PNG (через временный файл).
#[pyfunction]
#[pyo3(signature = (path, img, fast=false))]
fn write_png(py: Python<'_>, path: std::path::PathBuf, img: &Bound<'_, PyAny>, fast: bool) -> PyResult<()> {
    let a = img.cast::<PyArrayDyn<u8>>().map_err(|_| PyTypeError::new_err("кадр должен быть uint8"))?;
    let r = a.readonly();
    let (h, w, c) = match r.shape() {
        [h, w] => (*h, *w, 1),
        [h, w, c] => (*h, *w, *c),
        _ => return Err(PyValueError::new_err("кадр должен быть h × w или h × w × c")),
    };
    let v = flat(&r);
    py.detach(|| qc::write_png(&path, &v, w, h, c, fast)).map_err(err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyRipple>()?;
    m.add_class::<PyReport>()?;
    m.add_function(wrap_pyfunction!(qc_ripple_path, m)?)?;
    m.add_function(wrap_pyfunction!(write_png, m)?)?;
    Ok(())
}
