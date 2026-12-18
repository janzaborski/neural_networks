use numpy::ndarray::Array2;
use numpy::{Element, IntoPyArray, PyArray2, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use linalg::Scalar;
use linalg::matrix::layout::{Layout, Shape};
use linalg::matrix::{Mat, MatRef, MatRefMut};

pub enum Input<'a, T> {
    View(MatRef<'a, T>),
    Owned(Mat<T>),
}

impl<T> Input<'_, T> {
    pub fn mat(&self) -> MatRef<'_, T> {
        match self {
            Self::View(m) => *m,
            Self::Owned(m) => m.to_ref(),
        }
    }

    pub fn rows(&self) -> usize {
        self.mat().shape().rows()
    }

    pub fn cols(&self) -> usize {
        self.mat().shape().cols()
    }
}

pub fn input<'a, T: Scalar + Element>(a: &'a PyReadonlyArray2<'_, T>) -> PyResult<Input<'a, T>> {
    let view = a.as_array();
    let (rows, cols) = view.dim();
    if rows == 0 || cols == 0 {
        return Err(PyValueError::new_err(format!(
            "expected a non-empty 2-D array, got shape ({rows}, {cols})"
        )));
    }

    let (row_stride, col_stride) = (view.strides()[0], view.strides()[1]);
    let inner_ok = cols == 1 || col_stride == 1;
    let outer = if rows == 1 {
        Some(cols)
    } else {
        usize::try_from(row_stride).ok()
    };

    match outer.filter(|&s| inner_ok && s >= cols) {
        Some(stride) => {
            let layout = Layout::new(Shape::new(rows, cols), stride);
            let data = unsafe { std::slice::from_raw_parts(view.as_ptr(), layout.required_len()) };
            Ok(Input::View(MatRef::from_slice(data, layout)))
        }
        None => {
            let data: Vec<T> = view.iter().copied().collect();
            Ok(Input::Owned(Mat::from_vec(data, Shape::new(rows, cols))))
        }
    }
}

pub fn output<'py, T: Scalar + Element>(
    py: Python<'py>,
    rows: usize,
    cols: usize,
    f: impl FnOnce(MatRefMut<'_, T>),
) -> PyResult<Bound<'py, PyArray2<T>>> {
    let shape = Shape::new(rows, cols);
    let mut data = vec![T::ZERO; shape.logical_count()];
    f(MatRefMut::from_slice_mut(
        &mut data,
        Layout::contiguous(shape),
    ));
    let arr = Array2::from_shape_vec((rows, cols), data)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

pub fn copy_out<'py, T: Scalar + Element>(
    py: Python<'py>,
    m: MatRef<'_, T>,
) -> PyResult<Bound<'py, PyArray2<T>>> {
    let shape = m.shape();
    output(py, shape.rows(), shape.cols(), |dst| m.copy_into(dst))
}
