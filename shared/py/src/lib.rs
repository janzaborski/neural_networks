mod convert;
mod kinds;
mod mlp;

use numpy::{PyArray2, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use linalg::matrix::ops::gemm;

use crate::convert::{input, output};

#[pyfunction]
fn matmul<'py>(
    py: Python<'py>,
    a: PyReadonlyArray2<'py, f64>,
    b: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (a, b) = (input(&a)?, input(&b)?);
    if a.cols() != b.rows() {
        return Err(PyValueError::new_err(format!(
            "shape mismatch: ({}, {}) @ ({}, {})",
            a.rows(),
            a.cols(),
            b.rows(),
            b.cols()
        )));
    }
    output(py, a.rows(), b.cols(), |c| {
        gemm(1.0, a.mat(), b.mat(), 0.0, c)
    })
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(matmul, m)?)?;
    m.add_class::<mlp::Mlp>()?;
    Ok(())
}
