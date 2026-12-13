//! Обёртки ядер `curio.paint`: маска формы, свет, наложение в слой, фильтр, Собель.

use numpy::{PyArray1, PyArray3, PyArrayMethods, PyReadonlyArray2, PyReadwriteArray3, PyUntypedArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyList;

use curio::img::{self, Border};
use curio::paint::{self, Col, Light, Mode};

use crate::conv::{flat, plane_out, read_pts};

/// Маска многоугольников (пиксели кадра W × H) с полем pad: (маска float32 h × w, x0, y0) или None.
#[pyfunction]
#[pyo3(signature = (polys, pad, even_odd, fw, fh))]
fn mask<'py>(py: Python<'py>, polys: &Bound<'py, PyList>, pad: f64, even_odd: bool, fw: usize, fh: usize) -> PyResult<Option<(Bound<'py, PyAny>, i64, i64)>> {
    let ps = polys.iter().map(|p| read_pts(&p)).collect::<PyResult<Vec<_>>>()?;
    let m = py.detach(|| paint::mask(&ps, pad, even_odd, fw, fh)).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    Ok(m.map(|m| (plane_out(py, m.h, m.w, m.a), m.x0, m.y0)))
}

/// Маска 0..1 всего кадра fw × fh из многоугольников (мир) при масштабе res и растушёвке soft.
#[pyfunction]
#[pyo3(signature = (polys, res, fw, fh, soft=0.0, even_odd=false))]
fn raster<'py>(py: Python<'py>, polys: &Bound<'py, PyList>, res: f64, fw: usize, fh: usize, soft: f64, even_odd: bool) -> PyResult<Bound<'py, PyAny>> {
    let ps = polys.iter().map(|p| read_pts(&p)).collect::<PyResult<Vec<_>>>()?;
    let out = py.detach(|| paint::raster(&ps, res, fw, fh, soft, even_odd)).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    Ok(plane_out(py, fh, fw, out))
}

/// Цвет объёмного света h × w × 3 для маски m.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn lightmap<'py>(py: Python<'py>, m: PyReadonlyArray2<'py, f32>, puff_px: f64, lit: f64, d: [f32; 3], key: [f32; 3], amb: [f32; 3]) -> PyResult<Bound<'py, PyAny>> {
    let (h, w) = (m.shape()[0], m.shape()[1]);
    let v = flat(&m);
    let l = Light { d, key, amb };
    let out = py.detach(|| paint::lightmap(&v, w, h, puff_px, lit, &l));
    let arr = numpy::ndarray::Array3::from_shape_vec((h, w, 3), out).expect("форма");
    Ok(numpy::IntoPyArray::into_pyarray(arr, py).into_any())
}

fn mode_of(mode: &str, clip: bool) -> PyResult<Mode> {
    Ok(match mode {
        "over" => Mode::Over,
        "multiply" => Mode::Multiply,
        "add" => Mode::Add { clip },
        "screen" => Mode::Screen,
        _ => return Err(PyValueError::new_err(format!("режим {mode:?}: нужен over, multiply, add или screen"))),
    })
}

/// Положить краску col (3 числа или массив rh × rw × 3, float32/float64) с покрытием a (rh × rw)
/// в слой buf (H × W × 4 float32) начиная с (fx0, fy0).
#[pyfunction]
#[pyo3(signature = (buf, fx0, fy0, a, col, mode="over", clip_add=true))]
#[allow(clippy::too_many_arguments)]
fn composite<'py>(py: Python<'py>, mut buf: PyReadwriteArray3<'py, f32>, fx0: usize, fy0: usize, a: PyReadonlyArray2<'py, f32>, col: &Bound<'py, PyAny>, mode: &str, clip_add: bool) -> PyResult<()> {
    let md = mode_of(mode, clip_add)?;
    let (bh, bw, bc) = (buf.shape()[0], buf.shape()[1], buf.shape()[2]);
    let (rh, rw) = (a.shape()[0], a.shape()[1]);
    if bc != 4 || fx0 + rw > bw || fy0 + rh > bh {
        return Err(PyValueError::new_err("область не помещается в слой H × W × 4"));
    }
    let av = flat(&a);
    let b = buf.as_slice_mut().map_err(|_| PyValueError::new_err("слой должен быть непрерывным массивом"))?;
    let per_shape = |s: &[usize]| s == [rh, rw, 3];
    macro_rules! run {
        ($t:ty) => {{
            if let Ok(c) = col.cast::<PyArray1<$t>>() {
                let r = c.readonly();
                let v = flat(&r);
                if v.len() != 3 {
                    return Err(PyValueError::new_err("цвет — три числа"));
                }
                let cc = [v[0], v[1], v[2]];
                py.detach(|| paint::composite::<$t>(b, bw, fx0, fy0, rw, rh, &av, Col::Const(cc), md));
                return Ok(());
            }
            if let Ok(c) = col.cast::<PyArray3<$t>>() {
                let r = c.readonly();
                if !per_shape(r.shape()) {
                    return Err(PyValueError::new_err("цвет по пикселям должен быть rh × rw × 3"));
                }
                let v = flat(&r);
                py.detach(|| paint::composite::<$t>(b, bw, fx0, fy0, rw, rh, &av, Col::Per(&v), md));
                return Ok(());
            }
        }};
    }
    run!(f32);
    run!(f64);
    Err(PyTypeError::new_err("цвет — массив float32 или float64"))
}

/// cv2.filter2D(img, -1, k, borderType=…) для float32 h × w.
#[pyfunction]
#[pyo3(signature = (img, k, border="reflect101"))]
fn filter2d<'py>(py: Python<'py>, img: PyReadonlyArray2<'py, f32>, k: PyReadonlyArray2<'py, f32>, border: &str) -> PyResult<Bound<'py, PyAny>> {
    let b: Border = crate::border_of(border)?;
    let (h, w) = (img.shape()[0], img.shape()[1]);
    let (kh, kw) = (k.shape()[0], k.shape()[1]);
    let (iv, kv) = (flat(&img), flat(&k));
    let out = py.detach(|| paint::filter2d(&iv, w, h, &kv, kw, kh, b));
    Ok(plane_out(py, h, w, out))
}

/// Производные Собеля 3×3 (как cv2.Sobel(img, CV_32F, 1, 0) и (0, 1)): (gx, gy).
#[pyfunction]
fn sobel<'py>(py: Python<'py>, img: PyReadonlyArray2<'py, f32>) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let (h, w) = (img.shape()[0], img.shape()[1]);
    let v = flat(&img);
    let (gx, gy) = py.detach(|| img::sobel(&v, w, h, Border::Reflect101));
    Ok((plane_out(py, h, w, gx), plane_out(py, h, w, gy)))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(mask, m)?)?;
    m.add_function(wrap_pyfunction!(raster, m)?)?;
    m.add_function(wrap_pyfunction!(lightmap, m)?)?;
    m.add_function(wrap_pyfunction!(composite, m)?)?;
    m.add_function(wrap_pyfunction!(filter2d, m)?)?;
    m.add_function(wrap_pyfunction!(sobel, m)?)?;
    Ok(())
}
