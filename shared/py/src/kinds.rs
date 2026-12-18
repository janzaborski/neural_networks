use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use linalg::Real;
use linalg::matrix::{MatRef, MatRefMut};
use neural_network::activation::{self as act, Activation, ElementWise};
use neural_network::cost::{Mae, Mse};
use neural_network::head::{Composed, Head, SoftmaxCrossEntropy};

#[derive(Clone, Copy, Debug)]
pub enum Hidden {
    Sigmoid,
    Tanh,
    Relu,
    Identity,
}

impl Hidden {
    pub fn parse(s: &str) -> PyResult<Self> {
        Ok(match s {
            "sigmoid" => Self::Sigmoid,
            "tanh" => Self::Tanh,
            "relu" => Self::Relu,
            "identity" => Self::Identity,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unknown activation {s:?}; expected sigmoid, tanh, relu, identity"
                )));
            }
        })
    }

    fn with<T: Real, R>(self, f: impl FnOnce(&dyn Activation<T>) -> R) -> R {
        match self {
            Self::Sigmoid => f(&ElementWise(act::Sigmoid)),
            Self::Tanh => f(&ElementWise(act::Tanh)),
            Self::Relu => f(&ElementWise(act::ReLU)),
            Self::Identity => f(&act::Identity),
        }
    }
}

impl<T: Real> Activation<T> for Hidden {
    fn forward(&self, z: MatRef<'_, T>, a: MatRefMut<'_, T>) {
        self.with(|h| h.forward(z, a))
    }

    fn backward(&self, z: MatRef<'_, T>, a: MatRef<'_, T>, grad: MatRefMut<'_, T>) {
        self.with(|h| h.backward(z, a, grad))
    }

    fn init_std(&self, fan_in: usize, fan_out: usize) -> f64 {
        self.with::<T, _>(|h| h.init_std(fan_in, fan_out))
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Output {
    IdentityMse,
    IdentityMae,
    SoftmaxCrossEntropy,
    SoftmaxMse,
}

impl Output {
    pub fn parse(s: &str) -> PyResult<Self> {
        Ok(match s {
            "identity_mse" => Self::IdentityMse,
            "identity_mae" => Self::IdentityMae,
            "softmax_cross_entropy" => Self::SoftmaxCrossEntropy,
            "softmax_mse" => Self::SoftmaxMse,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unknown head {s:?}; expected identity_mse, identity_mae, \
                     softmax_cross_entropy, softmax_mse"
                )));
            }
        })
    }

    fn with<T: Real, R>(self, f: impl FnOnce(&dyn Head<T>) -> R) -> R {
        match self {
            Self::IdentityMse => f(&Composed::new(act::Identity, Mse)),
            Self::IdentityMae => f(&Composed::new(act::Identity, Mae)),
            Self::SoftmaxCrossEntropy => f(&SoftmaxCrossEntropy),
            Self::SoftmaxMse => f(&Composed::new(act::Softmax, Mse)),
        }
    }
}

impl<T: Real> Head<T> for Output {
    fn forward(&self, z: MatRef<'_, T>, a: MatRefMut<'_, T>) {
        self.with(|h| h.forward(z, a))
    }

    fn cost(&self, a: MatRef<'_, T>, y: MatRef<'_, T>) -> f64 {
        self.with(|h| h.cost(a, y))
    }

    fn delta(&self, z: MatRef<'_, T>, a: MatRef<'_, T>, y: MatRef<'_, T>, d: MatRefMut<'_, T>) {
        self.with(|h| h.delta(z, a, y, d))
    }

    fn init_std(&self, fan_in: usize, fan_out: usize) -> f64 {
        self.with::<T, _>(|h| h.init_std(fan_in, fan_out))
    }
}
