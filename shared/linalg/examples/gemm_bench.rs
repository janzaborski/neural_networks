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

fn old_gemm_at<T: Scalar>(
    alpha: T,
    a: MatRef<'_, T>,
    b: MatRef<'_, T>,
    beta: T,
    mut c: MatRefMut<'_, T>,
) {
    c.scale_by(beta);
    a.into_row_iterator()
        .zip(b.into_row_iterator())
        .for_each(|(r_a, r_b)| {
            r_a.iter()
                .zip(c.row_iterator_mut())
                .for_each(|(&e_a, r_c)| {
                    let x = alpha * e_a;
                    r_b.iter()
                        .zip(r_c.iter_mut())
                        .for_each(|(&e_b, e_c)| *e_c = e_b.mul_add(x, *e_c));
                });
        });
}

const DOT_LANES: usize = 16;

fn dot_slices<T: Scalar>(x: &[T], y: &[T]) -> T {
    let cx = x.chunks_exact(DOT_LANES);
    let cy = y.chunks_exact(DOT_LANES);
    let (rx, ry) = (cx.remainder(), cy.remainder());

    let mut acc = [T::ZERO; DOT_LANES];
    cx.zip(cy).for_each(|(bx, by)| {
        for k in 0..DOT_LANES {
            acc[k] = bx[k].mul_add(by[k], acc[k]);
        }
    });

    let s = acc.iter().fold(T::ZERO, |s, &v| s + v);
    rx.iter().zip(ry).fold(s, |s, (&a, &b)| a.mul_add(b, s))
}

fn old_gemm_bt<T: Scalar>(
    alpha: T,
    a: MatRef<'_, T>,
    b: MatRef<'_, T>,
    beta: T,
    mut c: MatRefMut<'_, T>,
) {
    c.scale_by(beta);
    a.into_row_iterator()
        .zip(c.into_row_iterator_mut())
        .for_each(|(r_a, r_c)| {
            r_c.iter_mut()
                .zip(b.into_row_iterator())
                .for_each(|(e_c, r_b)| {
                    *e_c = alpha.mul_add(dot_slices(r_a, r_b), *e_c);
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

type GemmFn<T> = fn(T, MatRef<'_, T>, MatRef<'_, T>, T, MatRefMut<'_, T>);

fn bench<T: Scalar>(name: &str, m: usize, k: usize, n: usize) {
    let a = filled::<T>(m, k, 1);
    let b = filled::<T>(k, n, 2);
    let at = filled::<T>(k, m, 3);
    let bt = filled::<T>(n, k, 4);
    let mut c = Mat::<T>::zeros(Shape::new(m, n));

    let mut run = |f: GemmFn<T>, x: &Mat<T>, y: &Mat<T>| {
        let dt = time(|| {
            f(
                T::ONE,
                x.to_ref(),
                y.to_ref(),
                T::ZERO,
                black_box(c.to_ref_mut()),
            )
        });
        gflops(m, k, n, dt)
    };

    let nn = (run(old_gemm::<T>, &a, &b), run(gemm::<T>, &a, &b));
    let tn = (run(old_gemm_at::<T>, &at, &b), run(gemm_at::<T>, &at, &b));
    let nt = (run(old_gemm_bt::<T>, &a, &bt), run(gemm_bt::<T>, &a, &bt));

    println!(
        "{name:>4} {m:>5}x{k:<5}x{n:<5} gemm {:>6.1} -> {:>6.1}   gemm_at {:>6.1} -> {:>6.1}   gemm_bt {:>6.1} -> {:>6.1}   GFLOPS",
        nn.0, nn.1, tn.0, tn.1, nt.0, nt.1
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
