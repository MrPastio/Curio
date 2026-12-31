//! Плоть: поле мышц, сетка кожи и линии контура для `curio.figure.anatomy`.
use crate::conv::{read_f64, read_i64};
use curio::{
    flesh::{self, Flesh, Link, Node, Tube, Zone},
    geometry::Point,
};
use numpy::{
    IntoPyArray,
    ndarray::{Array1, Array2},
};
use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{PyList, PyTuple},
};

fn invalid(what: &str) -> PyErr {
    PyValueError::new_err(format!("flesh: {what}"))
}

/// Объёмы зоны одним массивом: nodes `(N, 8)` — центр, ось ширины, полуширина, полутолщина;
/// counts — сколько узлов у каждого объёма; k — радиус слияния, отрицательный — вычитание.
fn tubes(nodes: &[f64], counts: &[i64], k: &[f64]) -> PyResult<Vec<Tube>> {
    let rows = nodes.as_chunks::<8>();
    let total: i64 = counts.iter().sum();
    if !rows.1.is_empty() || counts.len() != k.len() || counts.iter().any(|&n| n < 1) || total as usize != rows.0.len() {
        return Err(invalid("nodes (N, 8), counts и k должны сходиться"));
    }
    let mut at = 0;
    counts
        .iter()
        .zip(k)
        .map(|(&n, &k)| {
            let part = &rows.0[at..at + n as usize];
            at += n as usize;
            let nodes = part
                .iter()
                .map(|r| Node { c: [r[0], r[1], r[2]], u: [r[3], r[4], r[5]], ru: r[6], rv: r[7] })
                .collect();
            Tube::new(nodes, k.abs(), k < 0.0).ok_or_else(|| invalid("нужны конечные узлы и положительные полуоси"))
        })
        .collect()
}

fn points<'py>(py: Python<'py>, v: Vec<Point>) -> Bound<'py, PyAny> {
    Array2::from_shape_vec((v.len(), 3), v.into_flattened()).expect("форма").into_pyarray(py).into_any()
}

type ZoneIn<'py> = (Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>, Vec<(usize, Point, f64, f64, f64)>, Vec<usize>);

/// Тело в позе. zones — список `(nodes, counts, k, links, cuts)`, link — `(зона, центр, r1, r2, k)`.
#[pyclass(name = "Flesh", module = "curio._native", frozen)]
struct PyFlesh(Flesh);

impl PyFlesh {
    fn check(&self, zone: usize) -> PyResult<()> {
        if zone < self.0.zones.len() { Ok(()) } else { Err(invalid("нет такой зоны")) }
    }
}

#[pymethods]
impl PyFlesh {
    #[new]
    fn new(zones: Vec<ZoneIn<'_>>) -> PyResult<Self> {
        let total = zones.len();
        let zones = zones
            .into_iter()
            .map(|(nodes, counts, k, links, cuts)| {
                if links.iter().map(|l| l.0).chain(cuts.iter().copied()).any(|z| z >= total) {
                    return Err(invalid("связь с несуществующей зоной"));
                }
                Ok(Zone {
                    tubes: tubes(&read_f64(&nodes)?, &read_i64(&counts)?, &read_f64(&k)?)?,
                    links: links.into_iter().map(|(zone, center, r1, r2, k)| Link { zone, center, r1, r2, k }).collect(),
                    cuts,
                })
            })
            .collect::<PyResult<Vec<_>>>()?;
        Ok(PyFlesh(Flesh { zones }))
    }

    /// Сетка кожи зоны: вершины, нормали, вогнутость, треугольники.
    fn skin<'py>(&self, py: Python<'py>, zone: usize, h: f64, overlap: f64) -> PyResult<Bound<'py, PyTuple>> {
        self.check(zone)?;
        if !(h > 0.05 && h.is_finite()) {
            return Err(invalid("шаг сетки — больше 0,05 см"));
        }
        let s = py.detach(|| self.0.skin(zone, h, overlap));
        let tri: Vec<i64> = s.tri.iter().flatten().map(|&i| i as i64).collect();
        let tri = Array2::from_shape_vec((s.tri.len(), 3), tri).expect("форма").into_pyarray(py).into_any();
        PyTuple::new(py, [points(py, s.v), points(py, s.n), Array1::from_vec(s.hollow).into_pyarray(py).into_any(), tri])
    }

    /// Поле зоны в точках `(n, 3)`; stitched — вместе со стыками соседних зон.
    #[pyo3(signature = (zone, points, stitched=true))]
    fn field<'py>(&self, py: Python<'py>, zone: usize, points: &Bound<'py, PyAny>, stitched: bool) -> PyResult<Bound<'py, PyAny>> {
        self.check(zone)?;
        let p = read_f64(points)?;
        let f: Vec<f64> = py.detach(|| {
            p.as_chunks::<3>().0.iter().map(|&p| if stitched { self.0.field(zone, p) } else { self.0.alone(zone, p) }).collect()
        });
        Ok(Array1::from_vec(f).into_pyarray(py).into_any())
    }

    /// Где лучи из точек внутри тела выходят наружу (NaN — точка снаружи или луч не вышел).
    #[pyo3(signature = (zone, origins, dirs, reach, stitched=true))]
    fn exits<'py>(
        &self,
        py: Python<'py>,
        zone: usize,
        origins: &Bound<'py, PyAny>,
        dirs: &Bound<'py, PyAny>,
        reach: f64,
        stitched: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.check(zone)?;
        let (o, d) = (read_f64(origins)?, read_f64(dirs)?);
        if o.len() != d.len() || o.len() % 3 != 0 {
            return Err(invalid("origins и dirs — одинаковые (n, 3)"));
        }
        let t: Vec<f64> = py.detach(|| {
            let (o, d) = (o.as_chunks::<3>().0, d.as_chunks::<3>().0);
            o.iter().zip(d).map(|(&o, &d)| self.0.exit(zone, o, d, reach, stitched).unwrap_or(f64::NAN)).collect()
        });
        Ok(Array1::from_vec(t).into_pyarray(py).into_any())
    }
}

/// Линии контура сетки: список массивов `(m, 6)` — точка и нормаль. eye — камера или None (ортография).
#[pyfunction]
fn mesh_contours<'py>(
    py: Python<'py>,
    v: &Bound<'py, PyAny>,
    n: &Bound<'py, PyAny>,
    tri: &Bound<'py, PyAny>,
    eye: Option<Point>,
    forward: Point,
) -> PyResult<Bound<'py, PyList>> {
    let (v, n, t) = (read_f64(v)?, read_f64(n)?, read_i64(tri)?);
    let count = v.len() / 3;
    if v.len() % 3 != 0 || n.len() != v.len() || t.len() % 3 != 0 || t.iter().any(|&i| i < 0 || i as usize >= count) {
        return Err(invalid("сетка: v и n (V, 3), tri (T, 3)"));
    }
    let lines = py.detach(|| {
        let tri: Vec<[u32; 3]> = t.as_chunks::<3>().0.iter().map(|t| t.map(|i| i as u32)).collect();
        flesh::contours(v.as_chunks().0, n.as_chunks().0, &tri, eye, forward)
    });
    let out = PyList::empty(py);
    for l in lines {
        let flat: Vec<f64> = l.iter().flat_map(|(p, n)| p.iter().chain(n).copied().collect::<Vec<_>>()).collect();
        out.append(Array2::from_shape_vec((l.len(), 6), flat).expect("форма").into_pyarray(py))?;
    }
    Ok(out)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyFlesh>()?;
    m.add_function(wrap_pyfunction!(mesh_contours, m)?)?;
    Ok(())
}
