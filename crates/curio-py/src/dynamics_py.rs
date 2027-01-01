//! Динамика тела для `curio.figure.dynamics`.
use crate::conv::read_f64;
use curio::{
    dynamics::{self, Drive, Fiber, Load, Model, Push, Segment, Track},
    geometry::{Matrix, Point},
};
use numpy::{
    IntoPyArray, PyArray2, PyArray3, PyArray4,
    ndarray::{Array2, Array3, Array4},
};
use pyo3::{exceptions::PyValueError, prelude::*};

fn invalid(what: &str) -> PyErr {
    PyValueError::new_err(format!("dynamics: {what}"))
}

fn cube(rows: Vec<Vec<Point>>) -> Array3<f64> {
    let (n, m) = (rows.len(), rows.first().map_or(0, Vec::len));
    Array3::from_shape_vec((n, m, 3), rows.into_iter().flatten().flatten().collect()).expect("форма")
}

type SegmentIn = (f64, Point, Matrix);
type FiberIn = (Vec<(usize, Point)>, f64, f64, f64, f64);

/// Модель тела: `parents`, `offsets`, звенья `(масса, центр, инерция)`, приводы `(частота, затухание,
/// заранее, предел, своё, уступка, прицел)`, волокна `(точки, покой, сила, крутизна, вязкость)`.
#[pyclass(name = "Body", module = "curio._native", frozen)]
struct PyBody(Model);

type Out<'py> = (Bound<'py, PyArray4<f64>>, Bound<'py, PyArray3<f64>>, Bound<'py, PyArray2<f64>>);

#[pymethods]
impl PyBody {
    #[new]
    fn new(parents: Vec<Option<usize>>, offsets: Vec<Point>, segments: Vec<SegmentIn>, drives: Vec<(f64, f64, f64, f64, f64, f64, f64)>, fibers: Vec<FiberIn>) -> PyResult<Self> {
        let n = parents.len();
        if fibers.iter().any(|f| f.0.len() < 2 || f.0.iter().any(|p| p.0 >= n) || f.1 <= 0.) {
            return Err(invalid("у волокна от двух точек на существующих звеньях и положительная длина"));
        }
        Ok(PyBody(Model {
            parents,
            offsets,
            segments: segments.into_iter().map(|(mass, com, inertia)| Segment { mass, com, inertia }).collect(),
            drives: drives.into_iter().map(|(freq, damp, ahead, limit, own, give, aim)| Drive { freq, damp, ahead, limit, own, give, aim }).collect(),
            fibers: fibers.into_iter().map(|(points, rest, force, toe, damp)| Fiber { points, rest, force, toe, damp }).collect(),
        }))
    }

    /// Прогон: root `(T, 3)`, local `(T, J, 3, 3)`; грузы `(сустав, точка, кг, t0, t1, ramp, aware)`,
    /// толчки `(сустав, точка, сила Н, t0, t1)`. → повороты, моменты мышц, натяжения.
    #[pyo3(signature = (fps, root, local, loads=vec![], pushes=vec![], substeps=8, start=None))]
    #[allow(clippy::too_many_arguments)]
    fn run<'py>(
        &self,
        py: Python<'py>,
        fps: f64,
        root: &Bound<'py, PyAny>,
        local: &Bound<'py, PyAny>,
        loads: Vec<(usize, Point, f64, f64, f64, f64, f64)>,
        pushes: Vec<(usize, Point, Point, f64, f64)>,
        substeps: usize,
        start: Option<Vec<Matrix>>,
    ) -> PyResult<Out<'py>> {
        let (root, flat) = (read_f64(root)?, read_f64(local)?);
        let j = self.0.parents.len();
        let frames = root.len() / 3;
        if root.len() != 3 * frames || flat.len() != frames * j * 9 {
            return Err(invalid("root (T, 3) и local (T, J, 3, 3)"));
        }
        if loads.iter().any(|l| l.0 >= j) || pushes.iter().any(|p| p.0 >= j) {
            return Err(invalid("нет такого звена"));
        }
        let track = Track {
            fps,
            root: root.as_chunks::<3>().0.to_vec(),
            local: flat
                .chunks(9 * j)
                .map(|f| f.as_chunks::<9>().0.iter().map(|m| [[m[0], m[1], m[2]], [m[3], m[4], m[5]], [m[6], m[7], m[8]]]).collect())
                .collect(),
        };
        let loads: Vec<Load> = loads.into_iter().map(|(joint, at, mass, t0, t1, ramp, aware)| Load { joint, at, mass, t0, t1, ramp, aware }).collect();
        let pushes: Vec<Push> = pushes.into_iter().map(|(joint, at, force, t0, t1)| Push { joint, at, force, t0, t1 }).collect();
        let sim = py
            .detach(|| dynamics::simulate(&self.0, &track, &loads, &pushes, substeps, start.as_deref()))
            .ok_or_else(|| invalid("движение не посчиталось: проверьте кадры и приводы"))?;
        let t = sim.local.len();
        let l: Vec<f64> = sim.local.into_iter().flatten().flatten().flatten().collect();
        let f = self.0.fibers.len();
        Ok((
            Array4::from_shape_vec((t, j, 3, 3), l).expect("форма").into_pyarray(py),
            cube(sim.torque).into_pyarray(py),
            Array2::from_shape_vec((t, f), sim.tension.into_iter().flatten().collect()).expect("форма").into_pyarray(py),
        ))
    }
}

/// Поправка пути центра масс: press, acc `(T, 2)`, arm `(T,)`, support — контуры опоры по кадрам.
#[pyfunction]
#[pyo3(signature = (fps, press, acc, arm, support, stay=0.002, ease=1e-4, rounds=200))]
#[allow(clippy::too_many_arguments)]
fn plan_mass<'py>(py: Python<'py>, fps: f64, press: Vec<[f64; 2]>, acc: Vec<[f64; 2]>, arm: Vec<f64>, support: Vec<Vec<[f64; 2]>>, stay: f64, ease: f64, rounds: usize) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let x = py
        .detach(|| dynamics::plan(fps, &press, &acc, &arm, &support, stay, ease, rounds))
        .ok_or_else(|| invalid("план центра масс не сошёлся"))?;
    Ok(Array2::from_shape_vec((x.len(), 2), x.into_iter().flatten().collect()).expect("форма").into_pyarray(py))
}

/// Колебания мягких тканей: at `(T, N, 3)` → отклонения `(T, N, 3)`.
#[pyfunction]
fn wobble<'py>(py: Python<'py>, fps: f64, at: Vec<Vec<Point>>, freq: Vec<f64>, damp: Vec<f64>, limit: Vec<f64>) -> PyResult<Bound<'py, PyArray3<f64>>> {
    let x = py.detach(|| dynamics::wobble(fps, &at, &freq, &damp, &limit)).ok_or_else(|| invalid("разная длина рядов"))?;
    Ok(cube(x).into_pyarray(py))
}

/// Мягкое, которое висит под своим весом: at `(T, 3)`, turn `(T, 3, 3)` → путь `(T, 3)` в осях кости от
/// места без веса. body — (масса, жёсткость до и после натяжения, запас ткани, вязкость, стенка), wear —
/// (жёсткость одежды, её вязкость, место). Единицы — см, кг, с.
#[pyfunction]
#[allow(clippy::type_complexity)]
fn hang<'py>(py: Python<'py>, fps: f64, at: Vec<Point>, turn: Vec<[[f64; 3]; 3]>, body: (f64, f64, f64, f64, f64, f64), wear: (f64, f64, Point), gravity: f64) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let h = dynamics::Hang { mass: body.0, loose: body.1, tight: body.2, slack: body.3, drag: body.4, wall: body.5, hold: wear.0, rub: wear.1, seat: wear.2 };
    let x = py.detach(|| dynamics::hang(fps, &at, &turn, &h, gravity)).ok_or_else(|| invalid("разная длина рядов или пустое тело"))?;
    Ok(Array2::from_shape_vec((x.len(), 3), x.into_iter().flatten().collect()).expect("форма").into_pyarray(py))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyBody>()?;
    m.add_function(wrap_pyfunction!(plan_mass, m)?)?;
    m.add_function(wrap_pyfunction!(wobble, m)?)?;
    m.add_function(wrap_pyfunction!(hang, m)?)?;
    Ok(())
}
