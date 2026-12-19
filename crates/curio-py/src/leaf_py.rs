//! Обёртка листа `curio.brush.Leaf`: холст cairo поверх массива NumPy.

use numpy::ndarray::{ArrayD, IxDyn};
use numpy::{IntoPyArray, PyArray3, PyArrayDyn, PyArrayMethods, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;

use curio::ink::{self, Stroke};
use curio::leaf::{Leaf, LeafError, Paint, Path};
use curio::warp;

use crate::conv::{flat, read_pts};
use crate::ink_py::Prof;

fn err(e: LeafError) -> PyErr {
    match e {
        LeafError::Color(_) | LeafError::Path(_) | LeafError::Svg(_) | LeafError::Grad | LeafError::Buffer(..) => {
            PyValueError::new_err(e.to_string())
        }
        LeafError::Cairo(_) => PyRuntimeError::new_err(e.to_string()),
    }
}

/// Контур: строка SVG или точки (n, 2).
enum OwnedPath {
    Svg(String),
    Pts(Vec<[f64; 2]>),
}

impl OwnedPath {
    fn read(q: &Bound<'_, PyAny>) -> PyResult<OwnedPath> {
        if let Ok(s) = q.extract::<String>() {
            return Ok(OwnedPath::Svg(s));
        }
        Ok(OwnedPath::Pts(read_pts(q)?))
    }
    fn path(&self) -> Path<'_> {
        match self {
            OwnedPath::Svg(s) => Path::Svg(s),
            OwnedPath::Pts(p) => Path::Pts(p),
        }
    }
}

/// Краска: строка RRGGBB или адрес узора cairo (cairo_pattern_t*) целым числом.
fn paint(col: &Bound<'_, PyAny>) -> PyResult<Paint> {
    if let Ok(s) = col.extract::<String>() {
        return Paint::hex(&s).map_err(err);
    }
    if let Ok(ptr) = col.extract::<usize>() {
        if ptr == 0 {
            return Err(PyValueError::new_err("пустой узор cairo"));
        }
        // SAFETY: адрес живого cairo_pattern_t из cairocffi; from_raw_none берёт свою ссылку.
        let p = unsafe { cairo::Pattern::from_raw_none(ptr as *mut cairo::ffi::cairo_pattern_t) };
        return Ok(Paint::Pattern(p));
    }
    Err(PyTypeError::new_err("цвет — строка RRGGBB или градиент"))
}

#[pyclass(name = "Leaf", module = "curio._native", unsendable)]
pub struct PyLeaf {
    leaf: Leaf,
    _px: Py<PyAny>,
}

#[pymethods]
impl PyLeaf {
    /// Лист поверх массива px (uint8 h×w×4, непрерывный): рисунок пишется прямо в него.
    #[new]
    fn new(px: Bound<'_, PyAny>) -> PyResult<Self> {
        let arr = px.cast::<PyArray3<u8>>().map_err(|_| PyTypeError::new_err("px — массив uint8 высота × ширина × 4"))?;
        if !arr.is_c_contiguous() || arr.shape()[2] != 4 {
            return Err(PyValueError::new_err("px должен быть непрерывным массивом высота × ширина × 4"));
        }
        let (h, w) = (arr.shape()[0], arr.shape()[1]);
        let ptr = arr.data() as *mut u8;
        // SAFETY: массив держим ссылкой `_px`, он не двигается (NumPy не переносит данные живого массива).
        let leaf = unsafe { Leaf::over(ptr, w, h) }.map_err(err)?;
        Ok(PyLeaf { leaf, _px: px.unbind() })
    }

    /// Адрес cairo_surface_t (для cairocffi).
    #[getter]
    fn surface_ptr(&self) -> usize {
        self.leaf.surface().to_raw_none() as usize
    }

    /// Адрес cairo_t (для cairocffi).
    #[getter]
    fn context_ptr(&self) -> usize {
        self.leaf.context().to_raw_none() as usize
    }

    fn push(&self, x: f64, y: f64, z: f64, r: f64, sy: f64) -> PyResult<()> {
        self.leaf.push(x, y, z, r, sy).map_err(err)
    }

    fn pop(&self) -> PyResult<()> {
        self.leaf.pop().map_err(err)
    }

    fn trace(&self, q: &Bound<'_, PyAny>) -> PyResult<()> {
        self.leaf.trace(OwnedPath::read(q)?.path()).map_err(err)
    }

    fn clip_push(&self, q: &Bound<'_, PyAny>) -> PyResult<()> {
        self.leaf.clip_push(OwnedPath::read(q)?.path()).map_err(err)
    }

    #[pyo3(signature = (col, a=1.0))]
    fn pigment(&self, col: &Bound<'_, PyAny>, a: f64) -> PyResult<()> {
        self.leaf.pigment(&paint(col)?, a).map_err(err)
    }

    #[pyo3(signature = (q, col, a=1.0))]
    fn shape(&self, q: &Bound<'_, PyAny>, col: &Bound<'_, PyAny>, a: f64) -> PyResult<()> {
        self.leaf.shape(OwnedPath::read(q)?.path(), &paint(col)?, a).map_err(err)
    }

    #[pyo3(signature = (q, col, w=1.0, a=1.0))]
    fn line(&self, q: &Bound<'_, PyAny>, col: &Bound<'_, PyAny>, w: f64, a: f64) -> PyResult<()> {
        self.leaf.line(OwnedPath::read(q)?.path(), &paint(col)?, w, a).map_err(err)
    }

    #[pyo3(signature = (q, col, w=1.0, a=1.0))]
    fn ink(&self, q: &Bound<'_, PyAny>, col: &Bound<'_, PyAny>, w: f64, a: f64) -> PyResult<()> {
        self.leaf.ink(OwnedPath::read(q)?.path(), &paint(col)?, w, a).map_err(err)
    }

    #[pyo3(signature = (x, y, rx, ry, col, a=1.0, r=0.0))]
    #[allow(clippy::too_many_arguments)]
    fn dot(&mut self, x: f64, y: f64, rx: f64, ry: f64, col: &Bound<'_, PyAny>, a: f64, r: f64) -> PyResult<()> {
        let p = paint(col)?;
        self.leaf.dot(x, y, rx, ry, &p, a, r).map_err(err)
    }

    #[pyo3(signature = (x, y, rx, ry, col, a=1.0, r=0.0))]
    #[allow(clippy::too_many_arguments)]
    fn glow(&mut self, x: f64, y: f64, rx: f64, ry: f64, col: &str, a: f64, r: f64) -> PyResult<()> {
        let c = curio::leaf::rgb(col).map_err(err)?;
        self.leaf.glow(x, y, rx, ry, c, a, r).map_err(err)
    }

    #[pyo3(signature = (x, y, u, v, w, col, a=1.0))]
    #[allow(clippy::too_many_arguments)]
    fn mark(&self, x: f64, y: f64, u: f64, v: f64, w: f64, col: &Bound<'_, PyAny>, a: f64) -> PyResult<()> {
        self.leaf.mark(x, y, u, v, w, &paint(col)?, a).map_err(err)
    }

    #[pyo3(signature = (x, y, u, v, dx, dy, w, col, a=1.0))]
    #[allow(clippy::too_many_arguments)]
    fn hair(&self, x: f64, y: f64, u: f64, v: f64, dx: f64, dy: f64, w: f64, col: &Bound<'_, PyAny>, a: f64) -> PyResult<()> {
        self.leaf.hair(x, y, u, v, dx, dy, w, &paint(col)?, a).map_err(err)
    }

    #[pyo3(signature = (other, x=0.0, y=0.0, a=1.0))]
    fn stamp(&self, other: PyRef<'_, PyLeaf>, x: f64, y: f64, a: f64) -> PyResult<()> {
        self.leaf.stamp(&other.leaf, x, y, a).map_err(err)
    }

    /// Залить кольца одним путём: точки (n, 2) подряд, `starts` — начало каждого кольца.
    #[pyo3(signature = (xy, starts, col, a=1.0, even_odd=true))]
    fn fill_rings(&self, xy: &Bound<'_, PyAny>, starts: Vec<usize>, col: &Bound<'_, PyAny>, a: f64, even_odd: bool) -> PyResult<()> {
        let p = read_pts(xy)?;
        self.leaf.fill_rings(&p, &starts, &paint(col)?, a, even_odd).map_err(err)
    }

    /// Ограничить рисование кольцами (чёт-нечет) до `pop`.
    fn clip_rings(&self, xy: &Bound<'_, PyAny>, starts: Vec<usize>) -> PyResult<()> {
        let p = read_pts(xy)?;
        self.leaf.clip_rings(&p, &starts).map_err(err)
    }

    /// Мазок с нажимом (`curio.ink.stroke_poly`) и заливка за один вызов; `False` — мазка нет.
    #[pyo3(signature = (q, w, col, a=1.0, tin=0.18, tout=0.3, wmin=0.08, prof=None, closed=false, cap=true))]
    #[allow(clippy::too_many_arguments)]
    fn stroke(
        &self,
        q: &Bound<'_, PyAny>,
        w: f64,
        col: &Bound<'_, PyAny>,
        a: f64,
        tin: f64,
        tout: f64,
        wmin: f64,
        prof: Option<Bound<'_, PyAny>>,
        closed: bool,
        cap: bool,
    ) -> PyResult<bool> {
        let pts = read_pts(q)?;
        let col = paint(col)?;
        let prof = Prof::read(prof)?;
        let call = |t: f64| prof.eval(t);
        let o = Stroke { tin, tout, wmin, prof: if prof.is_some() { Some(&call) } else { None }, cap, closed, ..Stroke::default() };
        // Ошибку нажима проверяем до заливки: мазок с NaN не рисуем.
        let polys = ink::stroke_poly(&pts, w, &o);
        prof.take_err()?;
        match polys {
            None => Ok(false),
            Some(v) if v.is_empty() => Ok(false),
            Some(v) => {
                let starts: Vec<usize> = v.iter().scan(0, |acc, p| { let s = *acc; *acc += p.len(); Some(s) }).collect();
                let flat: Vec<[f64; 2]> = v.into_iter().flatten().collect();
                self.leaf.fill_rings(&flat, &starts, &col, a, false).map_err(err)?;
                Ok(true)
            }
        }
    }

    /// Покрасить по маске uint8 (h×w) с левым верхним углом (x, y).
    #[pyo3(signature = (mask, x, y, col, a=1.0))]
    fn mask_a8(&self, mask: PyReadonlyArray2<'_, u8>, x: f64, y: f64, col: &Bound<'_, PyAny>, a: f64) -> PyResult<()> {
        let (h, w) = (mask.shape()[0], mask.shape()[1]);
        let m = flat(&mask);
        self.leaf.mask_a8(&m, w, h, x, y, &paint(col)?, a).map_err(err)
    }
}

/// `over(back, front)`: наложить лист BGRA на лист BGRA (uint8, предумноженная альфа).
#[pyfunction]
fn over_u8<'py>(py: Python<'py>, back: &Bound<'py, PyAny>, front: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let b = back.cast::<PyArrayDyn<u8>>()?.readonly();
    let f = front.cast::<PyArrayDyn<u8>>()?.readonly();
    if b.shape() != f.shape() || b.shape().last() != Some(&4) {
        return Err(PyValueError::new_err("over: нужны два листа одного размера, 4 канала"));
    }
    let shape = b.shape().to_vec();
    let (bv, fv) = (flat(&b), flat(&f));
    let out = py.detach(|| warp::over_u8(&bv, &fv));
    Ok(ArrayD::from_shape_vec(IxDyn(&shape), out).expect("форма").into_pyarray(py).into_any())
}

fn dims(s: &[usize]) -> PyResult<(usize, usize, usize, bool)> {
    match s {
        [h, w] => Ok((*w, *h, 1, false)),
        [h, w, c] => Ok((*w, *h, *c, true)),
        _ => Err(PyValueError::new_err("нужна картинка h×w или h×w×c")),
    }
}

/// Выполнить `$body` над картинкой uint8 или float32: `$v` — плоские данные (без копии, если можно).
macro_rules! with_img {
    ($img:expr, |$v:ident, $w:ident, $h:ident, $c:ident, $has_c:ident| $body:expr) => {{
        if let Ok(a) = $img.cast::<PyArrayDyn<u8>>() {
            let r = a.readonly();
            let ($w, $h, $c, $has_c) = dims(r.shape())?;
            let $v = flat(&r);
            $body
        } else if let Ok(a) = $img.cast::<PyArrayDyn<f32>>() {
            let r = a.readonly();
            let ($w, $h, $c, $has_c) = dims(r.shape())?;
            let $v = flat(&r);
            $body
        } else {
            Err(PyTypeError::new_err("картинка должна быть uint8 или float32"))
        }
    }};
}

fn img_out<'py, T: numpy::Element>(py: Python<'py>, v: Vec<T>, dw: usize, dh: usize, c: usize, has_c: bool) -> Bound<'py, PyAny> {
    // Как cv2: один канал возвращается плоской картинкой h × w.
    let shape: Vec<usize> = if has_c && c > 1 { vec![dh, dw, c] } else { vec![dh, dw] };
    ArrayD::from_shape_vec(IxDyn(&shape), v).expect("форма").into_pyarray(py).into_any()
}

fn warp_err(e: warp::WarpError) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// `cv2.warpAffine(img, m, (dw, dh), flags=INTER_LINEAR)` для uint8 или float32 (h×w[×c]), за краем 0.
#[pyfunction]
fn warp_affine<'py>(py: Python<'py>, img: &Bound<'py, PyAny>, m: [[f64; 3]; 2], dw: usize, dh: usize) -> PyResult<Bound<'py, PyAny>> {
    let mm = [m[0][0], m[0][1], m[0][2], m[1][0], m[1][1], m[1][2]];
    with_img!(img, |v, w, h, c, has_c| {
        let out = py.detach(|| warp::warp_affine(&v, w, h, c, &mm, dw, dh)).map_err(warp_err)?;
        Ok(img_out(py, out, dw, dh, c, has_c))
    })
}

/// `cv2.remap(img, mapx, mapy, INTER_LINEAR, borderMode=…)`; border: "zero", "reflect101", "replicate", "reflect", "wrap".
#[pyfunction]
#[pyo3(signature = (img, mapx, mapy, border="reflect101"))]
fn remap<'py>(py: Python<'py>, img: &Bound<'py, PyAny>, mapx: PyReadonlyArray2<'py, f32>, mapy: PyReadonlyArray2<'py, f32>, border: &str) -> PyResult<Bound<'py, PyAny>> {
    let edge = if border == "zero" { warp::Edge::Zero } else { warp::Edge::Border(crate::border_of(border)?) };
    let (dh, dw) = (mapx.shape()[0], mapx.shape()[1]);
    if mapy.shape() != mapx.shape() {
        return Err(PyValueError::new_err("карты x и y должны быть одного размера"));
    }
    let (mx, my) = (flat(&mapx), flat(&mapy));
    with_img!(img, |v, w, h, c, has_c| {
        let out = py.detach(|| warp::remap(&v, w, h, c, &mx, &my, dw, dh, edge)).map_err(warp_err)?;
        Ok(img_out(py, out, dw, dh, c, has_c))
    })
}

/// Матрица камеры `curio.brush.pan`: центр (x, y), масштаб z, угол в градусах, кадр dw × dh.
#[pyfunction]
fn pan_matrix(x: f64, y: f64, z: f64, angle: f64, dw: usize, dh: usize) -> [[f64; 3]; 2] {
    let m = warp::pan_matrix(x, y, z, angle, dw, dh);
    [[m[0], m[1], m[2]], [m[3], m[4], m[5]]]
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(pan_matrix, m)?)?;
    m.add_class::<PyLeaf>()?;
    m.add_function(wrap_pyfunction!(over_u8, m)?)?;
    m.add_function(wrap_pyfunction!(warp_affine, m)?)?;
    m.add_function(wrap_pyfunction!(remap, m)?)?;
    Ok(())
}
