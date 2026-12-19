use std::hint::black_box;
use std::time::{Duration, Instant};

use linalg::Scalar;
use linalg::matrix::Mat;
use linalg::matrix::layout::Shape;
use linalg::matrix::ops::gemm::backend;
use linalg::matrix::ops::{gemm, gemm_at, gemm_bt};
use linalg::matrix::{MatRef, MatRefMut};

fn old_gemm<T: Scalar>(
    alpha: T,
    a: MatRef<'_, T>,
    b: MatRef<'_, T>,
    beta: T,
    mut c: MatRefMut<'_, T>,
) {
    c.scale_by(beta);
    a.into_row_iterator()
        .zip(c.row_iterator_mut())
        .for_each(|(r_a, r_c)| {
            b.into_row_iterator()
                .zip(r_a.iter())
                .for_each(|(r_b, &e_a)| {
                    let x = alpha * e_a;
                    r_b.iter()
                        .zip(r_c.iter_mut())
                        .for_each(|(&e_b, e_c)| *e_c = e_b.mul_add(x, *e_c));
                });
        });
}

fn filled<T: Scalar>(rows: usize, cols: usize, seed: usize) -> Mat<T> {
    let data = (0..rows * cols)
        .map(|i| T::from_f64(((i * 7919 + seed * 104729) % 1000) as f64 / 500.0 - 1.0))
        .collect();
    Mat::from_vec(data, Shape::new(rows, cols))
}

fn time(mut f: impl FnMut()) -> Duration {
    f();
    let mut reps = 1u32;
    loop {
        let t = Instant::now();
        for _ in 0..reps {
            f();
        }
        let dt = t.elapsed();
        if dt > Duration::from_millis(300) {
            return dt / reps;
        }
        reps *= 2;
    }
}

fn gflops(m: usize, k: usize, n: usize, dt: Duration) -> f64 {
    2.0 * (m * k * n) as f64 / dt.as_secs_f64() / 1e9
}

fn bench<T: Scalar>(name: &str, m: usize, k: usize, n: usize) {
    let a = filled::<T>(m, k, 1);
    let b = filled::<T>(k, n, 2);
    let at = filled::<T>(k, m, 3);
    let bt = filled::<T>(n, k, 4);
    let mut c = Mat::<T>::zeros(Shape::new(m, n));

    let old = time(|| {
        old_gemm(
            T::ONE,
            a.to_ref(),
            b.to_ref(),
            T::ZERO,
            black_box(c.to_ref_mut()),
        )
    });
    let nn = time(|| {
        gemm(
            T::ONE,
            a.to_ref(),
            b.to_ref(),
            T::ZERO,
            black_box(c.to_ref_mut()),
        )
    });
    let tn = time(|| {
        gemm_at(
            T::ONE,
            at.to_ref(),
            b.to_ref(),
            T::ZERO,
            black_box(c.to_ref_mut()),
        )
    });
    let nt = time(|| {
        gemm_bt(
            T::ONE,
            a.to_ref(),
            bt.to_ref(),
            T::ZERO,
            black_box(c.to_ref_mut()),
        )
    });

    println!(
        "{name:>4} {m:>5}x{k:<5}x{n:<5} old {:>7.1}  gemm {:>7.1}  gemm_at {:>7.1}  gemm_bt {:>7.1}  GFLOPS",
        gflops(m, k, n, old),
        gflops(m, k, n, nn),
        gflops(m, k, n, tn),
        gflops(m, k, n, nt),
    );
}

fn main() {
    println!("backend: {}", backend());
    let shapes = [
        (256, 100, 64),
        (256, 64, 64),
        (256, 64, 2),
        (100, 256, 64),
        (64, 64, 64),
        (512, 512, 512),
        (1024, 1024, 1024),
    ];
    for (m, k, n) in shapes {
        bench::<f64>("f64", m, k, n);
    }
    for (m, k, n) in shapes {
        bench::<f32>("f32", m, k, n);
    }
}
