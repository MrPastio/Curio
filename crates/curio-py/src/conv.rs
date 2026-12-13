//! Перевод массивов NumPy в срезы Rust и обратно.

use std::borrow::Cow;

use numpy::ndarray::{ArrayD, Dimension, IxDyn};
use numpy::{Element, IntoPyArray, PyArrayDyn, PyArrayMethods, PyReadonlyArray, PyUntypedArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyList, PyTuple};

/// Плоские данные массива в порядке C: без копии, если массив непрерывный.
pub fn flat<'a, T: Element + Copy, D: Dimension>(r: &'a PyReadonlyArray<'_, T, D>) -> Cow<'a, [T]> {
    match r.as_slice() {
        Ok(s) => Cow::Borrowed(s),
        Err(_) => Cow::Owned(r.as_array().iter().copied().collect()),
    }
}

/// Картинка float как плоский f32 с формой и исходным типом.
pub struct F32Arr {
    pub data: Vec<f32>,
    pub shape: Vec<usize>,
    pub f64_in: bool,
}

impl F32Arr {
    pub fn read(obj: &Bound<'_, PyAny>) -> PyResult<F32Arr> {
        if let Ok(a) = obj.cast::<PyArrayDyn<f32>>() {
            let r = a.readonly();
            let shape = r.shape().to_vec();
            let data = match r.as_slice() {
                Ok(s) => s.to_vec(),
                Err(_) => r.as_array().iter().copied().collect(),
            };
            return Ok(F32Arr { data, shape, f64_in: false });
        }
        if let Ok(a) = obj.cast::<PyArrayDyn<f64>>() {
            let r = a.readonly();
            let shape = r.shape().to_vec();
            let data = r.as_array().iter().map(|&v| v as f32).collect();
            return Ok(F32Arr { data, shape, f64_in: true });
        }
        Err(PyTypeError::new_err("нужен массив NumPy float32 или float64"))
    }

    /// Ширина, высота, каналы для `h×w` или `h×w×c`.
    pub fn whc(&self) -> PyResult<(usize, usize, usize)> {
        match self.shape.as_slice() {
            [h, w] => Ok((*w, *h, 1)),
            [h, w, c] => Ok((*w, *h, *c)),
            _ => Err(PyValueError::new_err("нужна картинка h×w или h×w×c")),
        }
    }
}

/// Результат той же формы и того же типа, что вход.
pub fn out_like<'py>(py: Python<'py>, a: &F32Arr, v: Vec<f32>) -> PyResult<Bound<'py, PyAny>> {
    if a.f64_in {
        let w: Vec<f64> = v.into_iter().map(|x| x as f64).collect();
        let arr = ArrayD::from_shape_vec(IxDyn(&a.shape), w).map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(arr.into_pyarray(py).into_any())
    } else {
        let arr = ArrayD::from_shape_vec(IxDyn(&a.shape), v).map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(arr.into_pyarray(py).into_any())
    }
}

/// Любой числовой массив → плоский f64.
pub fn read_f64(obj: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    if let Ok(a) = obj.cast::<PyArrayDyn<f64>>() {
        let r = a.readonly();
        return Ok(match r.as_slice() {
            Ok(s) => s.to_vec(),
            Err(_) => r.as_array().iter().copied().collect(),
        });
    }
    if let Ok(a) = obj.cast::<PyArrayDyn<f32>>() {
        return Ok(a.readonly().as_array().iter().map(|&v| v as f64).collect());
    }
    let np = obj.py().import("numpy")?;
    let a = np.call_method1("ascontiguousarray", (obj, "float64"))?;
    read_f64(&a)
}

/// Любой целочисленный массив → плоский i64.
pub fn read_i64(obj: &Bound<'_, PyAny>) -> PyResult<Vec<i64>> {
    if let Ok(a) = obj.cast::<PyArrayDyn<i64>>() {
        let r = a.readonly();
        return Ok(match r.as_slice() {
            Ok(s) => s.to_vec(),
            Err(_) => r.as_array().iter().copied().collect(),
        });
    }
    let np = obj.py().import("numpy")?;
    let a = np.call_method1("ascontiguousarray", (obj, "int64"))?;
    read_i64(&a)
}

/// Точки `(n, 2)` из любого объекта, похожего на массив.
pub fn read_pts(obj: &Bound<'_, PyAny>) -> PyResult<Vec<[f64; 2]>> {
    // Быстрый путь: список или кортеж пар-кортежей — без NumPy.
    if let Ok(seq) = obj.cast::<PyList>() {
        if let Some(p) = seq.iter().map(|i| i.extract::<(f64, f64)>().ok().map(|(x, y)| [x, y])).collect::<Option<Vec<_>>>() {
            return Ok(p);
        }
    } else if let Ok(seq) = obj.cast::<PyTuple>() {
        if let Some(p) = seq.iter().map(|i| i.extract::<(f64, f64)>().ok().map(|(x, y)| [x, y])).collect::<Option<Vec<_>>>() {
            return Ok(p);
        }
    }
    let v = read_f64(obj)?;
    if v.len() % 2 != 0 {
        return Err(PyValueError::new_err("нужны точки формы (n, 2)"));
    }
    Ok(v.chunks_exact(2).map(|c| [c[0], c[1]]).collect())
}

/// Точки `(n, 2)` → массив NumPy float64.
pub fn pts_out<'py>(py: Python<'py>, p: Vec<[f64; 2]>) -> Bound<'py, PyAny> {
    let n = p.len();
    let flat: Vec<f64> = p.into_iter().flatten().collect();
    ArrayD::from_shape_vec(IxDyn(&[n, 2]), flat).expect("форма").into_pyarray(py).into_any()
}

/// Плоскость `h × w` float32 → массив NumPy.
pub fn plane_out<'py>(py: Python<'py>, h: usize, w: usize, v: Vec<f32>) -> Bound<'py, PyAny> {
    ArrayD::from_shape_vec(IxDyn(&[h, w]), v).expect("форма").into_pyarray(py).into_any()
}

/// Зерно генератора: неотрицательное целое (как в NumPy).
pub fn seed_of(seed: i64) -> PyResult<u64> {
    u64::try_from(seed).map_err(|_| PyValueError::new_err("зерно должно быть неотрицательным"))
}
