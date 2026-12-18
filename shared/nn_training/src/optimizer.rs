use linalg::Scalar;
use neural_network::gradient::Gradient;
use neural_network::layer::Layer;

pub trait Optimizer<T: Scalar> {
    fn step(&mut self, layers: &mut [Layer<T>], grads: &[Gradient<T>]);
}
