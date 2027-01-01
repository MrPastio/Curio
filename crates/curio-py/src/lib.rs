//! Модуль `curio._native`: движок Curio на Rust для Python-API пакета `curio`.
//!
//! Python-модули пакета — тонкие обёртки: принимают и отдают массивы NumPy, считают здесь.
//! Тяжёлые функции отпускают GIL, поэтому процессы и потоки рендера не ждут друг друга.

use numpy::ndarray::{ArrayD, IxDyn};
use numpy::{IntoPyArray, PyArrayDyn, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyList, PyTuple};

use curio::img::{self, Border};
use curio::raster;
use curio::rng::Rng;

mod audio_py;
mod conv;
mod fabric_py;
mod dynamics_py;
mod flesh_py;
mod hand_py;
mod ink_py;
mod leaf_py;
mod paint_py;
mod post_py;
mod qc_py;
mod reflex_py;
mod rig_py;
use conv::{F32Arr, out_like, read_f64, read_i64};

pub(crate) fn border_of(name: &str) -> PyResult<Border> {
    Ok(match name {
        "replicate" => Border::Replicate,
        "reflect101" | "default" => Border::Reflect101,
        "reflect" => Border::Reflect,
        "wrap" => Border::Wrap,
        _ => return Err(PyValueError::new_err(format!("неизвестный край {name}"))),
    })
}

/// Размытие по Гауссу: картинка `h×w` или `h×w×c` (float32/float64), ksize 0 — по sigma.
#[pyfunction]
#[pyo3(signature = (img, sigma, ksize=0, border="reflect101"))]
fn gaussian_blur<'py>(
    py: Python<'py>,
    img: &Bound<'py, PyAny>,
    sigma: f64,
    ksize: usize,
    border: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let a = F32Arr::read(img)?;
    let b = border_of(border)?;
    let (w, h, c) = a.whc()?;
    let out = py.detach(|| img::gaussian_blur(&a.data, w, h, c, ksize, sigma, b));
    out_like(py, &a, out)
}

/// `curio.core.blur`: ядро int(3σ)·2+1, край повторяется, σ ≤ 0,3 — без изменений.
#[pyfunction]
fn blur<'py>(py: Python<'py>, img: &Bound<'py, PyAny>, sigma: f64) -> PyResult<Bound<'py, PyAny>> {
    if sigma <= 0.3 {
        return Ok(img.clone());
    }
    let a = F32Arr::read(img)?;
    let (w, h, c) = a.whc()?;
    let out = py.detach(|| img::blur(&a.data, w, h, c, sigma));
    out_like(py, &a, out)
}

/// `cv2.resize` для float-картинки: interp — "cubic", "area" или "linear".
#[pyfunction]
#[pyo3(signature = (img, dw, dh, interp="linear"))]
fn resize<'py>(py: Python<'py>, img: &Bound<'py, PyAny>, dw: usize, dh: usize, interp: &str) -> PyResult<Bound<'py, PyAny>> {
    let mut a = F32Arr::read(img)?;
    let (w, h, c) = a.whc()?;
    let out = py.detach(|| match interp {
        "cubic" => Ok(img::resize_cubic(&a.data, w, h, c, dw, dh)),
        "area" => Ok(img::resize_area(&a.data, w, h, c, dw, dh)),
        "linear" => Ok(img::resize_linear(&a.data, w, h, c, dw, dh)),
        _ => Err(()),
    })
    .map_err(|_| PyValueError::new_err(format!("неизвестная интерполяция {interp}")))?;
    a.shape[0] = dh;
    a.shape[1] = dw;
    out_like(py, &a, out)
}

/// Ближний слой сеток в узлах сетки. meshes — список (uv, d, n, tri); grid — (x0, y0, s, nx, ny).
#[pyfunction]
#[pyo3(signature = (meshes, grid, want_normal=false))]
fn rasterize<'py>(
    py: Python<'py>,
    meshes: &Bound<'py, PyList>,
    grid: (f64, f64, f64, i64, i64),
    want_normal: bool,
) -> PyResult<Bound<'py, PyTuple>> {
    raster_layer(py, meshes, grid, if want_normal { 3 } else { 0 }, true)
}

/// Ближний слой любых величин в вершинах: `[(uv, d, a (V, K), tri)…]` → `(глубина, (ny, nx, K))`.
#[pyfunction]
fn rasterize_attrs<'py>(
    py: Python<'py>,
    meshes: &Bound<'py, PyList>,
    grid: (f64, f64, f64, i64, i64),
    width: usize,
) -> PyResult<Bound<'py, PyTuple>> {
    if width == 0 || width > 64 {
        return Err(PyValueError::new_err("rasterize_attrs: от 1 до 64 величин на вершину"));
    }
    raster_layer(py, meshes, grid, width, false)
}

fn raster_layer<'py>(
    py: Python<'py>,
    meshes: &Bound<'py, PyList>,
    grid: (f64, f64, f64, i64, i64),
    width: usize,
    unit: bool,
) -> PyResult<Bound<'py, PyTuple>> {
    let (x0, y0, s, nx, ny) = grid;
    let g = raster::Grid { x0, y0, s, nx: nx.max(0) as usize, ny: ny.max(0) as usize };
    let mut owned = Vec::new();
    for m in meshes.iter() {
        let t: (Bound<PyAny>, Bound<PyAny>, Bound<PyAny>, Bound<PyAny>) = m.extract()?;
        let uv = read_f64(&t.0)?;
        let d = read_f64(&t.1)?;
        let n = if width > 0 { Some(read_f64(&t.2)?) } else { None };
        let tri = read_i64(&t.3)?;
        if uv.len() != 2 * d.len() || tri.len() % 3 != 0 || n.as_ref().is_some_and(|v| v.len() != width * d.len()) {
            return Err(PyValueError::new_err("rasterize: uv (V,2), d (V,), n (V,3), tri (T,3)"));
        }
        if tri.iter().any(|&i| i < 0 || i as usize >= d.len()) {
            return Err(PyValueError::new_err("rasterize: индекс вершины вне сетки"));
        }
        owned.push((uv, d, n, tri));
    }
    let (depth, nrm) = py.detach(|| {
        let ms: Vec<raster::Mesh> = owned
            .iter()
            .map(|(uv, d, n, tri)| raster::Mesh { uv, d, n: n.as_deref(), tri })
            .collect();
        if unit { raster::rasterize(&ms, g, width > 0) } else { raster::layer(&ms, g, width) }
    });
    let dep = ArrayD::from_shape_vec(IxDyn(&[g.ny, g.nx]), depth).expect("форма").into_pyarray(py);
    let nr: Bound<PyAny> = match nrm {
        Some(v) => ArrayD::from_shape_vec(IxDyn(&[g.ny, g.nx, width]), v).expect("форма").into_pyarray(py).into_any(),
        None => py.None().into_bound(py),
    };
    PyTuple::new(py, [dep.into_any(), nr])
}

/// Индекс ближайшего валидного узла для каждого узла (как distanceTransformWithLabels).
#[pyfunction]
fn nearest_valid<'py>(py: Python<'py>, valid: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyArrayDyn<i64>>> {
    let arr = valid.cast::<PyArrayDyn<bool>>()?.readonly();
    let shape = arr.shape().to_vec();
    if shape.len() != 2 {
        return Err(PyValueError::new_err("nearest_valid: нужна маска h×w"));
    }
    let v: Vec<bool> = arr.as_array().iter().copied().collect();
    let (h, w) = (shape[0], shape[1]);
    let lab = py.detach(|| raster::nearest_valid(&v, w, h));
    let out: Vec<i64> = lab.into_iter().map(|k| if k == usize::MAX { -1 } else { k as i64 }).collect();
    Ok(ArrayD::from_shape_vec(IxDyn(&[h, w]), out).expect("форма").into_pyarray(py))
}

/// Сколько потоков брать на тяжёлый вызов (0 — по числу ядер). В процессах рендера — 1.
#[pyfunction]
fn set_threads(n: usize) {
    curio::par::set_threads(n);
}

/// Генератор, совместимый с `numpy.random.default_rng(seed)` (для проверок и сцен).
#[pyclass(name = "Rng", module = "curio._native")]
struct PyRng(Rng);

#[pymethods]
impl PyRng {
    #[new]
    fn new(seed: u64) -> Self {
        PyRng(Rng::new(seed))
    }
    fn random<'py>(&mut self, py: Python<'py>, n: usize) -> Bound<'py, PyArrayDyn<f64>> {
        ArrayD::from_shape_vec(IxDyn(&[n]), self.0.random_vec(n)).expect("форма").into_pyarray(py)
    }
    fn random_f32<'py>(&mut self, py: Python<'py>, n: usize) -> Bound<'py, PyArrayDyn<f32>> {
        let v: Vec<f32> = (0..n).map(|_| self.0.random_f32()).collect();
        ArrayD::from_shape_vec(IxDyn(&[n]), v).expect("форма").into_pyarray(py)
    }
    fn uniform<'py>(&mut self, py: Python<'py>, lo: f64, hi: f64, n: usize) -> Bound<'py, PyArrayDyn<f64>> {
        ArrayD::from_shape_vec(IxDyn(&[n]), self.0.uniform_vec(lo, hi, n)).expect("форма").into_pyarray(py)
    }
    fn normal<'py>(&mut self, py: Python<'py>, n: usize) -> Bound<'py, PyArrayDyn<f64>> {
        ArrayD::from_shape_vec(IxDyn(&[n]), self.0.normal_vec(n)).expect("форма").into_pyarray(py)
    }
    fn integers(&mut self, lo: i64, hi: i64) -> PyResult<i64> {
        if hi <= lo {
            return Err(PyValueError::new_err("integers: hi должно быть больше lo"));
        }
        Ok(self.0.integers(lo, hi))
    }
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(set_threads, m)?)?;
    m.add_function(wrap_pyfunction!(gaussian_blur, m)?)?;
    m.add_function(wrap_pyfunction!(blur, m)?)?;
    m.add_function(wrap_pyfunction!(rasterize, m)?)?;
    m.add_function(wrap_pyfunction!(rasterize_attrs, m)?)?;
    m.add_function(wrap_pyfunction!(resize, m)?)?;
    m.add_function(wrap_pyfunction!(nearest_valid, m)?)?;
    m.add_class::<PyRng>()?;
    audio_py::register(m)?;
    fabric_py::register(m)?;
    flesh_py::register(m)?;
    dynamics_py::register(m)?;
    reflex_py::register(m)?;
    hand_py::register(m)?;
    ink_py::register(m)?;
    leaf_py::register(m)?;
    post_py::register(m)?;
    paint_py::register(m)?;
    qc_py::register(m)?;
    rig_py::register(m)?;
    Ok(())
}
