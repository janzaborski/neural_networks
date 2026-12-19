mod kernel;
mod pack;
#[cfg(all(
    target_arch = "x86_64",
    any(
        target_feature = "avx512f",
        all(target_feature = "avx2", target_feature = "fma")
    )
))]
mod x86;

pub use kernel::{GemmKernel, backend, generic_microkernel};

use crate::Scalar;
use crate::matrix::{MatRef, MatRefMut};
use pack::{View, pack_a, pack_b};

fn gemm_views<T: Scalar>(
    alpha: T,
    a: View<'_, T>,
    b: View<'_, T>,
    beta: T,
    mut c: MatRefMut<'_, T>,
) {
    let (m, k, n) = (a.rows, a.cols, b.cols);
    assert!(
        b.rows == k && c.layout.rows() == m && c.layout.cols() == n,
        "gemm: {}x{} * {}x{} -> {}x{}",
        m,
        k,
        b.rows,
        n,
        c.layout.rows(),
        c.layout.cols()
    );

    if m == 0 {
        return;
    }
    if alpha == T::ZERO || k == 0 {
        c.scale_by(beta);
        return;
    }

    let (mr, nr) = (T::MR, T::NR);
    let kc_max = T::KC.min(k);
    let mc_max = T::MC.min(m).next_multiple_of(mr);
    let nc_max = T::NC.min(n).next_multiple_of(nr);

    let mut pa = vec![T::ZERO; mc_max * kc_max];
    let mut pb = vec![T::ZERO; nc_max * kc_max];
    let mut tile = vec![T::ZERO; mr * nr];

    let ldc = c.layout.stride();
    let c_len = c.data.len();
    let c_ptr = c.data.as_mut_ptr();

    for jc in (0..n).step_by(T::NC) {
        let nc = T::NC.min(n - jc);
        for pc in (0..k).step_by(T::KC) {
            let kc = T::KC.min(k - pc);
            let beta = if pc == 0 { beta } else { T::ONE };
            pack_b(b, pc, jc, kc, nc, &mut pb);

            for ic in (0..m).step_by(T::MC) {
                let mc = T::MC.min(m - ic);
                pack_a(a, ic, pc, mc, kc, &mut pa);

                for jr in (0..nc).step_by(nr) {
                    let nr_eff = nr.min(nc - jr);
                    let bp = pb[jr * kc..].as_ptr();

                    for ir in (0..mc).step_by(mr) {
                        let mr_eff = mr.min(mc - ir);
                        let ap = pa[ir * kc..].as_ptr();
                        let offset = (ic + ir) * ldc + jc + jr;
                        debug_assert!(offset + (mr_eff - 1) * ldc + nr_eff <= c_len);

                        unsafe {
                            let cp = c_ptr.add(offset);
                            if mr_eff == mr && nr_eff == nr {
                                T::microkernel(kc, alpha, ap, bp, beta, cp, ldc);
                            } else {
                                T::microkernel(kc, alpha, ap, bp, T::ZERO, tile.as_mut_ptr(), nr);
                                for i in 0..mr_eff {
                                    for j in 0..nr_eff {
                                        let cij = cp.add(i * ldc + j);
                                        let t = tile[i * nr + j];
                                        *cij = if beta == T::ZERO {
                                            t
                                        } else {
                                            beta.mul_add(*cij, t)
                                        };
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

pub fn gemm<T: Scalar>(alpha: T, a: MatRef<'_, T>, b: MatRef<'_, T>, beta: T, c: MatRefMut<'_, T>) {
    gemm_views(alpha, View::normal(a), View::normal(b), beta, c);
}

pub fn gemm_at<T: Scalar>(
    alpha: T,
    a: MatRef<'_, T>,
    b: MatRef<'_, T>,
    beta: T,
    c: MatRefMut<'_, T>,
) {
    gemm_views(alpha, View::transposed(a), View::normal(b), beta, c);
}

pub fn gemm_bt<T: Scalar>(
    alpha: T,
    a: MatRef<'_, T>,
    b: MatRef<'_, T>,
    beta: T,
    c: MatRefMut<'_, T>,
) {
    gemm_views(alpha, View::normal(a), View::transposed(b), beta, c);
}
