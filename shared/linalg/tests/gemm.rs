use linalg::Scalar;
use linalg::matrix::layout::{Layout, Shape};
use linalg::matrix::ops::{gemm, gemm_at, gemm_bt};
use linalg::matrix::{MatRef, MatRefMut};

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }
}

struct Buf<T> {
    data: Vec<T>,
    layout: Layout,
}

impl<T: Scalar> Buf<T> {
    fn random(rows: usize, cols: usize, pad: usize, rng: &mut Lcg) -> Self {
        let layout = Layout::new(Shape::new(rows, cols), cols + pad);
        let data = (0..layout.required_len().max(1))
            .map(|_| T::from_f64(rng.next()))
            .collect();
        Self { data, layout }
    }

    fn view(&self) -> MatRef<'_, T> {
        MatRef::from_slice(&self.data, self.layout)
    }

    fn view_mut(&mut self) -> MatRefMut<'_, T> {
        MatRefMut::from_slice_mut(&mut self.data, self.layout)
    }

    fn get(&self, i: usize, j: usize) -> f64 {
        self.data[i * self.layout.stride() + j].to_f64()
    }
}

#[derive(Clone, Copy, Debug)]
enum Op {
    Nn,
    Tn,
    Nt,
}

#[allow(clippy::too_many_arguments)]
fn check<T: Scalar>(
    op: Op,
    m: usize,
    k: usize,
    n: usize,
    alpha: f64,
    beta: f64,
    pad: usize,
    eps: f64,
) {
    let mut rng = Lcg((m * 1_000_003 + k * 1009 + n) as u64);
    let (ar, ac) = match op {
        Op::Tn => (k, m),
        _ => (m, k),
    };
    let (br, bc) = match op {
        Op::Nt => (n, k),
        _ => (k, n),
    };
    let a = Buf::<T>::random(ar, ac, pad, &mut rng);
    let b = Buf::<T>::random(br, bc, pad, &mut rng);
    let mut c = Buf::<T>::random(m, n, pad, &mut rng);
    if beta == 0.0 {
        c.data.iter_mut().for_each(|x| *x = T::from_f64(f64::NAN));
    }
    let c0: Vec<f64> = (0..m * n).map(|t| c.get(t / n, t % n)).collect();

    let aa = |i: usize, p: usize| match op {
        Op::Tn => a.get(p, i),
        _ => a.get(i, p),
    };
    let bb = |p: usize, j: usize| match op {
        Op::Nt => b.get(j, p),
        _ => b.get(p, j),
    };

    let (al, be) = (T::from_f64(alpha), T::from_f64(beta));
    match op {
        Op::Nn => gemm(al, a.view(), b.view(), be, c.view_mut()),
        Op::Tn => gemm_at(al, a.view(), b.view(), be, c.view_mut()),
        Op::Nt => gemm_bt(al, a.view(), b.view(), be, c.view_mut()),
    }

    for i in 0..m {
        for j in 0..n {
            let (mut s, mut mag) = (0.0, 0.0);
            for p in 0..k {
                let t = aa(i, p) * bb(p, j);
                s += t;
                mag += t.abs();
            }
            let base = if beta == 0.0 {
                0.0
            } else {
                beta * c0[i * n + j]
            };
            let expected = alpha * s + base;
            let tol = eps * (k as f64 + 4.0) * (alpha.abs() * mag + base.abs() + 1e-30);
            let got = c.get(i, j);
            assert!(
                (got - expected).abs() <= tol,
                "{op:?} {m}x{k}x{n} alpha={alpha} beta={beta} pad={pad} at ({i},{j}): {got} vs {expected}"
            );
        }
    }
}

const SIZES: [usize; 11] = [1, 2, 3, 5, 6, 7, 8, 9, 16, 17, 33];

fn sweep<T: Scalar>(eps: f64) {
    for op in [Op::Nn, Op::Tn, Op::Nt] {
        for &m in &SIZES {
            for &k in &SIZES {
                for &n in &SIZES {
                    check::<T>(op, m, k, n, 1.0, 0.0, 0, eps);
                }
            }
        }
        for (m, k, n) in [(13, 7, 29), (40, 3, 70), (64, 100, 64), (128, 64, 10)] {
            check::<T>(op, m, k, n, 1.5, 0.5, 3, eps);
            check::<T>(op, m, k, n, -0.7, 1.0, 1, eps);
            check::<T>(op, m, k, n, 2.0, 0.0, 5, eps);
        }
    }
}

#[test]
fn f64_small_and_edges() {
    sweep::<f64>(f64::EPSILON);
}

#[test]
fn f32_small_and_edges() {
    sweep::<f32>(f32::EPSILON as f64);
}

#[test]
fn f64_multiple_blocks() {
    for op in [Op::Nn, Op::Tn, Op::Nt] {
        check::<f64>(op, 350, 400, 37, 1.0, 0.5, 2, f64::EPSILON);
        check::<f64>(op, 3, 5, 4100, 1.0, 1.0, 0, f64::EPSILON);
    }
}

#[test]
fn f32_multiple_blocks() {
    for op in [Op::Nn, Op::Tn, Op::Nt] {
        check::<f32>(op, 700, 400, 41, 1.0, 0.5, 2, f32::EPSILON as f64);
        check::<f32>(op, 3, 5, 4100, 1.0, 1.0, 0, f32::EPSILON as f64);
    }
}

#[test]
fn zero_alpha_and_empty_k() {
    check::<f64>(Op::Nn, 5, 4, 6, 0.0, 0.5, 1, f64::EPSILON);
    check::<f64>(Op::Tn, 5, 0, 6, 1.0, 0.5, 1, f64::EPSILON);
    check::<f64>(Op::Nn, 0, 4, 6, 1.0, 0.5, 0, f64::EPSILON);
}
