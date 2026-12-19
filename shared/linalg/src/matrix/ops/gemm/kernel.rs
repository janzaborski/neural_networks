use crate::Scalar;

pub trait GemmKernel: Copy {
    const MR: usize;
    const NR: usize;
    const KC: usize = 256;
    const MC: usize = 128;
    const NC: usize = 4096;

    #[allow(clippy::missing_safety_doc)]
    unsafe fn microkernel(
        kc: usize,
        alpha: Self,
        a: *const Self,
        b: *const Self,
        beta: Self,
        c: *mut Self,
        ldc: usize,
    );
}

#[inline(always)]
#[allow(clippy::missing_safety_doc)]
pub unsafe fn generic_microkernel<T: Scalar, const MR: usize, const NR: usize>(
    kc: usize,
    alpha: T,
    a: *const T,
    b: *const T,
    beta: T,
    c: *mut T,
    ldc: usize,
) {
    let mut acc = [[T::ZERO; NR]; MR];
    unsafe {
        for p in 0..kc {
            let ap = a.add(p * MR);
            let bp = b.add(p * NR);
            for (i, row) in acc.iter_mut().enumerate() {
                let ai = *ap.add(i);
                for (j, x) in row.iter_mut().enumerate() {
                    *x = ai.mul_add(*bp.add(j), *x);
                }
            }
        }
        for (i, row) in acc.iter().enumerate() {
            for (j, &x) in row.iter().enumerate() {
                let cij = c.add(i * ldc + j);
                *cij = if beta == T::ZERO {
                    alpha * x
                } else {
                    beta.mul_add(*cij, alpha * x)
                };
            }
        }
    }
}

#[macro_export]
macro_rules! impl_generic_kernel {
    ($t:ty, $mr:literal, $nr:literal) => {
        impl $crate::matrix::ops::gemm::GemmKernel for $t {
            const MR: usize = $mr;
            const NR: usize = $nr;

            #[inline]
            unsafe fn microkernel(
                kc: usize,
                alpha: Self,
                a: *const Self,
                b: *const Self,
                beta: Self,
                c: *mut Self,
                ldc: usize,
            ) {
                unsafe {
                    $crate::matrix::ops::gemm::generic_microkernel::<$t, $mr, $nr>(
                        kc, alpha, a, b, beta, c, ldc,
                    )
                }
            }
        }
    };
}

#[allow(unused_macros)]
macro_rules! impl_native_kernel {
    ($t:ty, $kernel:path, $mr:expr, $nr:expr, $kc:expr, $mc:expr) => {
        impl GemmKernel for $t {
            const MR: usize = $mr;
            const NR: usize = $nr;
            const KC: usize = $kc;
            const MC: usize = $mc;

            #[inline]
            unsafe fn microkernel(
                kc: usize,
                alpha: Self,
                a: *const Self,
                b: *const Self,
                beta: Self,
                c: *mut Self,
                ldc: usize,
            ) {
                unsafe { $kernel(kc, alpha, a, b, beta, c, ldc) }
            }
        }
    };
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
mod native {
    use super::GemmKernel;
    use crate::matrix::ops::gemm::x86;

    impl_native_kernel!(f64, x86::dgemm_8x16_avx512, 8, 16, 192, 336);
    impl_native_kernel!(f32, x86::sgemm_8x32_avx512, 8, 32, 192, 672);
}

#[cfg(all(
    target_arch = "x86_64",
    not(target_feature = "avx512f"),
    target_feature = "avx2",
    target_feature = "fma"
))]
mod native {
    use super::GemmKernel;
    use crate::matrix::ops::gemm::x86;

    impl_native_kernel!(f64, x86::dgemm_6x8_avx2, 6, 8, 192, 336);
    impl_native_kernel!(f32, x86::sgemm_6x16_avx2, 6, 16, 192, 672);
}

#[cfg(not(all(
    target_arch = "x86_64",
    any(
        target_feature = "avx512f",
        all(target_feature = "avx2", target_feature = "fma")
    )
)))]
mod native {
    impl_generic_kernel!(f64, 4, 8);
    impl_generic_kernel!(f32, 4, 16);
}

pub const fn backend() -> &'static str {
    if cfg!(all(target_arch = "x86_64", target_feature = "avx512f")) {
        "avx512"
    } else if cfg!(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    )) {
        "avx2"
    } else {
        "generic"
    }
}
