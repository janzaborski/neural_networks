use rand::{Rng, RngExt};
use rand_distr::Normal;

use linalg::{
    Scalar,
    matrix::{Mat, MatRef, MatRefMut, layout::Shape},
};

use crate::{activation::Activation, gradient::Gradient, head::Head, layer::Layer};

pub mod activation;
pub mod cost;
pub mod gradient;
pub mod head;
pub mod layer;
pub mod params;

pub struct NeuralNetwork<T, H, O> {
    layers: Vec<Layer<T>>,
    hidden: H,
    head: O,
}

pub struct Workspace<T> {
    capacity: usize,
    rows: usize,
    z: Vec<Mat<T>>,
    a: Vec<Mat<T>>,
    delta: Vec<Mat<T>>,
}

fn top<T>(m: &Mat<T>, rows: usize) -> MatRef<'_, T> {
    m.to_ref().subrows(0..rows)
}

fn top_mut<T>(m: &mut Mat<T>, rows: usize) -> MatRefMut<'_, T> {
    m.to_ref_mut().split_at_row_mut(rows).0
}

impl<T> Workspace<T> {
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn delta(&self, layer: usize) -> MatRef<'_, T> {
        top(&self.delta[layer], self.rows)
    }
}

impl<T: Scalar, H: Activation<T>, O: Head<T>> NeuralNetwork<T, H, O> {
    pub fn new(sizes: &[usize], bias: bool, hidden: H, head: O, rng: &mut impl Rng) -> Self {
        let n_layers = sizes.len() - 1;
        let layers = sizes
            .windows(2)
            .enumerate()
            .map(|(l, w)| {
                let (fan_in, fan_out) = (w[0], w[1]);
                let std = if l == n_layers - 1 {
                    head.init_std(fan_in, fan_out)
                } else {
                    hidden.init_std(fan_in, fan_out)
                };
                let dist = Normal::new(0f64, std).unwrap();
                Layer::new(fan_in, fan_out, bias, (&mut *rng).sample_iter(dist))
            })
            .collect();

        Self {
            layers,
            hidden,
            head,
        }
    }

    pub fn workspace(&self, batch: usize) -> Workspace<T> {
        let alloc = || {
            self.layers
                .iter()
                .map(|l| Mat::<T>::zeros(Shape::new(batch, l.params().fan_out())))
                .collect::<Vec<_>>()
        };

        Workspace {
            capacity: batch,
            rows: batch,
            z: alloc(),
            a: alloc(),
            delta: alloc(),
        }
    }

    pub fn zero_grads(&self) -> Vec<Gradient<T>> {
        self.layers.iter().map(Layer::zero_grad).collect()
    }

    pub fn forward(&self, x: MatRef<'_, T>, ws: &mut Workspace<T>) {
        let n_layers = self.layers.len();
        let n = x.shape().rows();
        assert!(
            n <= ws.capacity,
            "batch of {n} rows exceeds workspace capacity {}",
            ws.capacity
        );
        ws.rows = n;

        for l in 0..n_layers {
            let input = if l == 0 { x } else { top(&ws.a[l - 1], n) };

            self.layers[l].forward(input, top_mut(&mut ws.z[l], n));

            let z = top(&ws.z[l], n);
            let a = top_mut(&mut ws.a[l], n);
            if l < n_layers - 1 {
                self.hidden.forward(z, a);
            } else {
                self.head.forward(z, a);
            }
        }
    }

    pub fn backward(
        &self,
        x: MatRef<'_, T>,
        y: MatRef<'_, T>,
        ws: &mut Workspace<T>,
        grads: &mut [Gradient<T>],
    ) {
        let n_layers = self.layers.len();
        let n = ws.rows;
        assert!(
            x.shape().rows() == n && y.shape().rows() == n,
            "backward on {}/{} rows (x/y) after forward on {n}",
            x.shape().rows(),
            y.shape().rows()
        );

        self.head.delta(
            top(&ws.z[n_layers - 1], n),
            top(&ws.a[n_layers - 1], n),
            y,
            top_mut(&mut ws.delta[n_layers - 1], n),
        );

        for l in (0..n_layers).rev() {
            if l == 0 {
                self.layers[0].backward(x, top(&ws.delta[0], n), &mut grads[0], None);
            } else {
                let (lower, upper) = ws.delta.split_at_mut(l);

                self.layers[l].backward(
                    top(&ws.a[l - 1], n),
                    top(&upper[0], n),
                    &mut grads[l],
                    Some(top_mut(&mut lower[l - 1], n)),
                );

                self.hidden.backward(
                    top(&ws.z[l - 1], n),
                    top(&ws.a[l - 1], n),
                    top_mut(&mut lower[l - 1], n),
                );
            }
        }
    }

    pub fn output<'a>(&self, ws: &'a Workspace<T>) -> MatRef<'a, T> {
        top(ws.a.last().unwrap(), ws.rows)
    }

    pub fn cost(&self, ws: &Workspace<T>, y: MatRef<'_, T>) -> f64 {
        self.head.cost(self.output(ws), y)
    }

    pub fn sgd_step(&mut self, grads: &[Gradient<T>], lr: T) {
        self.layers
            .iter_mut()
            .zip(grads.iter())
            .for_each(|(l, g)| l.sgd_step(g, lr));
    }

    pub fn layers(&self) -> &[Layer<T>] {
        &self.layers
    }
}
