//! Кисти и поля расстояния предметов.
use crate::conv::flat;
use curio::geometry::Point;
use curio::hand::{Angles, Digit, Matrix, Palm, Profile, Search, Shape, Solid};
use numpy::{IntoPyArray, PyReadonlyArray2, PyUntypedArrayMethods, ndarray::Array2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

#[pyclass(frozen, name = "Solid", module = "curio._native")]
struct PySolid(Solid);

fn points<'py>(py: Python<'py>, data: Vec<Point>) -> PyResult<Bound<'py, PyAny>> {
    Ok(
        Array2::from_shape_vec((data.len(), 3), data.into_flattened())
            .map_err(|e| PyValueError::new_err(e.to_string()))?
            .into_pyarray(py)
            .into_any(),
    )
}

#[pymethods]
impl PySolid {
    #[new]
    #[pyo3(signature=(at,rotation,kind,size,center_z=0.,edge=0.))]
    fn new(
        at: Point,
        rotation: Matrix,
        kind: &str,
        size: Point,
        center_z: f64,
        edge: f64,
    ) -> PyResult<Self> {
        let shape = match kind {
            "ellipsoid" => Shape::Ellipsoid(size),
            "cylinder" => Shape::Cylinder {
                radius: size[0],
                height: size[2],
            },
            "box" => Shape::Box {
                half: size,
                center_z,
                edge,
            },
            _ => return Err(PyValueError::new_err("неизвестная форма предмета")),
        };
        Ok(Self(Solid {
            at,
            rotation,
            shape,
        }))
    }

    fn distance<'py>(
        &self,
        py: Python<'py>,
        q: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyAny>> {
        if q.shape()[1] != 3 {
            return Err(PyValueError::new_err("нужны точки (N,3)"));
        }
        let data = flat(&q);
        let d = py.detach(|| {
            data.as_chunks()
                .0
                .iter()
                .map(|&p| self.0.distance(p))
                .collect::<Vec<_>>()
        });
        Ok(d.into_pyarray(py).into_any())
    }

    fn depth<'py>(
        &self,
        py: Python<'py>,
        q: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
        if q.shape()[1] != 3 {
            return Err(PyValueError::new_err("нужны точки (N,3)"));
        }
        let data = flat(&q);
        let (d, n): (Vec<_>, Vec<_>) =
            py.detach(|| data.as_chunks().0.iter().map(|&p| self.0.depth(p)).unzip());
        Ok((d.into_pyarray(py).into_any(), points(py, n)?))
    }
}

type Spec = (Point, Point, [f64; 4], f64, f64, bool);
fn digit((base, lengths, widths, spread, converge, thumb): Spec) -> Digit {
    Digit {
        base,
        lengths,
        widths,
        spread,
        converge,
        thumb,
    }
}

#[pyfunction]
fn finger_segments<'py>(
    py: Python<'py>,
    spec: Spec,
    angles: Angles,
) -> PyResult<Bound<'py, PyAny>> {
    let mut data = Vec::with_capacity(42);
    for s in digit(spec).segments(angles) {
        data.extend(s.a);
        data.extend(s.b);
        data.extend(s.d);
        data.extend(s.n);
        data.extend([s.r0, s.r1]);
    }
    Ok(Array2::from_shape_vec((3, 14), data)
        .map_err(|e| PyValueError::new_err(e.to_string()))?
        .into_pyarray(py)
        .into_any())
}

#[pyclass(frozen, name = "Grasp", module = "curio._native")]
struct PyGrasp {
    palm: Palm,
    step: f64,
    twist_max: f64,
}

#[pymethods]
impl PyGrasp {
    #[new]
    fn new(
        wrist: Point,
        rotation: Matrix,
        scale: f64,
        mirror: f64,
        profiles: (Vec<Profile>, Vec<Profile>),
        step: f64,
        options: (f64, f64),
    ) -> PyResult<Self> {
        if !step.is_finite() || step <= 0. {
            return Err(PyValueError::new_err("Шаг сгиба должен быть положительным"));
        }
        let palm = Palm {
            wrist,
            rotation,
            scale,
            mirror,
            shaft: profiles.0,
            tip: profiles.1,
            squeeze: options.0,
        };
        Ok(Self {
            palm,
            step,
            twist_max: options.1,
        })
    }

    fn search(
        &self,
        py: Python<'_>,
        spec: Spec,
        angles: Angles,
        limits: [(f64, f64); 3],
        opening: bool,
        target: &Bound<'_, PyAny>,
    ) -> PyResult<Angles> {
        let digit = digit(spec);
        let search = Search {
            step: self.step,
            twist_max: self.twist_max,
            limits,
        };
        let mut samples = Vec::new();
        if let Ok(solid) = target.cast::<PySolid>() {
            let field = &solid.get().0;
            return py.detach(|| {
                search.run(&digit, angles, opening, |segments| {
                    self.palm.samples(segments, &mut samples);
                    Ok(samples.iter().any(|&(p, r)| field.distance(p) < r))
                })
            });
        }
        search.run(&digit, angles, opening, |segments| {
            self.palm.samples(segments, &mut samples);
            let (q, r): (Vec<_>, Vec<_>) = samples.iter().copied().unzip();
            target
                .call1((points(py, q)?, r.into_pyarray(py)))?
                .extract()
        })
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySolid>()?;
    m.add_class::<PyGrasp>()?;
    m.add_function(wrap_pyfunction!(finger_segments, m)?)?;
    Ok(())
}
