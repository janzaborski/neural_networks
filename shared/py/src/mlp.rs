use numpy::{PyArray2, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use neural_network::gradient::Gradient;
use neural_network::{NeuralNetwork, Workspace};

use crate::convert::{Input, copy_out, input};
use crate::kinds::{Hidden, Output};

type Net = NeuralNetwork<f64, Hidden, Output>;

#[pyclass(module = "nnpy")]
pub struct Mlp {
    net: Net,
    sizes: Vec<usize>,
    grads: Vec<Gradient<f64>>,
    ws: Option<Workspace<f64>>,
}

fn workspace<'a>(
    slot: &'a mut Option<Workspace<f64>>,
    net: &Net,
    rows: usize,
) -> &'a mut Workspace<f64> {
    if slot.as_ref().is_none_or(|ws| ws.capacity() < rows) {
        *slot = Some(net.workspace(rows));
    }
    slot.as_mut().unwrap()
}

impl Mlp {
    fn check_x(&self, x: &Input<'_, f64>) -> PyResult<()> {
        if x.cols() != self.sizes[0] {
            return Err(PyValueError::new_err(format!(
                "x has {} columns, network expects {}",
                x.cols(),
                self.sizes[0]
            )));
        }
        Ok(())
    }

    fn check_xy(&self, x: &Input<'_, f64>, y: &Input<'_, f64>) -> PyResult<()> {
        self.check_x(x)?;
        let outputs = *self.sizes.last().unwrap();
        if y.cols() != outputs {
            return Err(PyValueError::new_err(format!(
                "y has {} columns, network expects {outputs}",
                y.cols()
            )));
        }
        if x.rows() != y.rows() {
            return Err(PyValueError::new_err(format!(
                "x has {} rows but y has {}",
                x.rows(),
                y.rows()
            )));
        }
        Ok(())
    }
}

#[pymethods]
impl Mlp {
    #[new]
    #[pyo3(signature = (sizes, activation = "tanh", head = "identity_mse", bias = true, seed = 0, batch = None))]
    fn new(
        sizes: Vec<usize>,
        activation: &str,
        head: &str,
        bias: bool,
        seed: u64,
        batch: Option<usize>,
    ) -> PyResult<Self> {
        if sizes.len() < 2 || sizes.contains(&0) {
            return Err(PyValueError::new_err(
                "sizes must have at least 2 entries (inputs, outputs), all > 0",
            ));
        }
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let net = Net::new(
            &sizes,
            bias,
            Hidden::parse(activation)?,
            Output::parse(head)?,
            &mut rng,
        );
        let grads = net.zero_grads();
        let ws = batch.filter(|&b| b > 0).map(|b| net.workspace(b));
        Ok(Self {
            net,
            sizes,
            grads,
            ws,
        })
    }

    #[getter]
    fn sizes(&self) -> Vec<usize> {
        self.sizes.clone()
    }

    #[getter]
    fn capacity(&self) -> usize {
        self.ws.as_ref().map_or(0, Workspace::capacity)
    }

    fn forward<'py>(
        &mut self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let x = input(&x)?;
        self.check_x(&x)?;
        let ws = workspace(&mut self.ws, &self.net, x.rows());
        self.net.forward(x.mat(), ws);
        copy_out(py, self.net.output(ws))
    }

    fn cost(
        &mut self,
        x: PyReadonlyArray2<'_, f64>,
        y: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<f64> {
        let (x, y) = (input(&x)?, input(&y)?);
        self.check_xy(&x, &y)?;
        let ws = workspace(&mut self.ws, &self.net, x.rows());
        self.net.forward(x.mat(), ws);
        Ok(self.net.cost(ws, y.mat()))
    }

    fn train_step(
        &mut self,
        x: PyReadonlyArray2<'_, f64>,
        y: PyReadonlyArray2<'_, f64>,
        lr: f64,
    ) -> PyResult<f64> {
        let (x, y) = (input(&x)?, input(&y)?);
        self.check_xy(&x, &y)?;
        let Self { net, grads, ws, .. } = self;
        let ws = workspace(ws, net, x.rows());
        net.forward(x.mat(), ws);
        let cost = net.cost(ws, y.mat());
        net.backward(x.mat(), y.mat(), ws, grads);
        net.sgd_step(grads, lr);
        Ok(cost)
    }

    #[allow(clippy::type_complexity)]
    fn weights<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Vec<(Bound<'py, PyArray2<f64>>, Option<Bound<'py, PyArray2<f64>>>)>> {
        self.net
            .layers()
            .iter()
            .map(|l| {
                let p = l.params();
                let w = copy_out(py, p.w())?;
                let b = p.b().map(|b| copy_out(py, b)).transpose()?;
                Ok((w, b))
            })
            .collect()
    }

    fn __repr__(&self) -> String {
        format!("Mlp(sizes={:?})", self.sizes)
    }
}
