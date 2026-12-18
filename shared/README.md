# shared — reusable Rust crates for the course projects

Library code that started in P1, moved here so P1, P3 and later projects can link
to it and so it can grow independently of any one project.

| crate | path | what it holds |
|---|---|---|
| `linalg` | [linalg/](linalg) | `Scalar`/`Real` traits (f32, f64), strided row-major `Mat`/`MatRef`/`MatRefMut`, element-wise ops, `gemm`/`gemm_at`/`gemm_bt`. Feature `asm-probe`: non-inlined f64 GEMM entry points for reading assembly. |
| `neural_network` | [neural_network/](neural_network) | `Layer`, `Params`, `Gradient`, activations, costs, heads, `NeuralNetwork` (forward, backprop, SGD step). |
| `nn_training` | [nn_training/](nn_training) | Optimizers (`Optimizer` trait) and training loop. Skeleton. |
| `nn-py` | [py/](py) | PyO3 + numpy bindings (Python module `nnpy`). Adapters only: no math of its own. |

## Using from a project

```toml
[dependencies]
linalg = { path = "../../shared/linalg" }
neural_network = { path = "../../shared/neural_network" }
```

The path is relative to the project's `Cargo.toml` (above: `P1/source/Cargo.toml`).
P1 re-exports the crates as `neural_net::math_utils` and `neural_net::neural_network`,
so its code kept its original module paths.

## Build and test

```bash
cargo build --release          # linalg + neural_network + nn_training (default members)
cargo build --release -p nn-py # bindings, as a plain cdylib
```

`.cargo/config.toml` sets `-C target-cpu=native`; like any cargo config it applies
only when cargo runs from inside this directory.

## Python bindings

```bash
python -m venv .venv && . .venv/bin/activate
pip install maturin numpy
cd py && maturin develop --release   # builds and installs `nnpy` into the venv
```

```python
import numpy as np, nnpy

net = nnpy.Mlp([2, 16, 1], activation="tanh", head="identity_mse", seed=0)
for _ in range(500):
    cost = net.train_step(x, y, lr=0.1)   # forward + backward + SGD on one batch
pred = net.forward(x)
(w0, b0), (w1, b1) = net.weights()       # copies of the parameters
nnpy.matmul(a, b)                        # linalg::gemm
```

How the adapters are put together (`py/src`):

- `convert.rs` borrows numpy arrays in place as `linalg::MatRef` (via
  `MatRef::from_slice`) whenever the layout fits `linalg`'s model: rows with any
  stride, elements contiguous within a row. That covers C-contiguous arrays and
  row/column slices like `x[::2]` or `x[:, :k]`. Fortran order, `x[:, ::2]` and
  negative strides are copied once. Results (`matmul`) are written straight into
  the buffer that becomes the returned numpy array. What gets copied out on purpose:
  `forward`'s output (n × outputs, it lives in the workspace and the next call
  overwrites it) and `weights()`.
- The GIL stays held during computation: the borrowed numpy buffers must not be
  written by another Python thread while Rust reads them.
- `kinds.rs`: `NeuralNetwork<T, H, O>` is generic and a `#[pyclass]` has to be a
  concrete type, so the enums `Hidden` and `Output` pick the activation/head at run time
  (the same approach as P1's `HiddenKind`/`HeadKind`).
- `mlp.rs`: `Mlp` wraps `NeuralNetwork<f64, Hidden, Output>` and keeps the gradient
  buffers and one workspace. `Workspace` has a capacity, and any batch up to it uses
  the first rows, so a smaller final batch costs nothing. The workspace is reallocated
  only to grow (`Mlp(..., batch=B)` preallocates).

To expose new library features (Adam, new costs, two heads), implement them in
`neural_network` first, then add a method or enum variant in `py/src`.
