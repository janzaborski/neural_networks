use core::arch::x86_64::*;

macro_rules! simd_kernel {
    (
        $name:ident, $feature:literal, $t:ty, $mr:literal, $nv:literal, $lanes:literal,
        $zero:ident, $load:ident, $store:ident, $set1:ident, $fmadd:ident, $mul:ident
    ) => {
        #[target_feature(enable = $feature)]
        #[allow(clippy::missing_safety_doc, clippy::needless_range_loop)]
        pub unsafe fn $name(
            kc: usize,
            alpha: $t,
            a: *const $t,
            b: *const $t,
            beta: $t,
            c: *mut $t,
            ldc: usize,
        ) {
            const NR: usize = $nv * $lanes;
            unsafe {
                let mut acc = [[$zero(); $nv]; $mr];
                for p in 0..kc {
                    let bp = b.add(p * NR);
                    let mut bv = [$zero(); $nv];
                    for v in 0..$nv {
                        bv[v] = $load(bp.add(v * $lanes));
                    }
                    let ap = a.add(p * $mr);
                    for i in 0..$mr {
                        let ai = $set1(*ap.add(i));
                        for v in 0..$nv {
                            acc[i][v] = $fmadd(ai, bv[v], acc[i][v]);
                        }
                    }
                }

                let va = $set1(alpha);
                if beta == 0.0 {
                    for i in 0..$mr {
                        for v in 0..$nv {
                            $store(c.add(i * ldc + v * $lanes), $mul(va, acc[i][v]));
                        }
                    }
                } else {
                    let vb = $set1(beta);
                    for i in 0..$mr {
                        for v in 0..$nv {
                            let cp = c.add(i * ldc + v * $lanes);
                            $store(cp, $fmadd(vb, $load(cp), $mul(va, acc[i][v])));
                        }
                    }
                }
            }
        }
    };
}

#[cfg(target_feature = "avx512f")]
simd_kernel!(
    dgemm_8x16_avx512,
    "avx512f",
    f64,
    8,
    2,
    8,
    _mm512_setzero_pd,
    _mm512_loadu_pd,
    _mm512_storeu_pd,
    _mm512_set1_pd,
    _mm512_fmadd_pd,
    _mm512_mul_pd
);

#[cfg(target_feature = "avx512f")]
simd_kernel!(
    sgemm_8x32_avx512,
    "avx512f",
    f32,
    8,
    2,
    16,
    _mm512_setzero_ps,
    _mm512_loadu_ps,
    _mm512_storeu_ps,
    _mm512_set1_ps,
    _mm512_fmadd_ps,
    _mm512_mul_ps
);

#[cfg(all(
    not(target_feature = "avx512f"),
    target_feature = "avx2",
    target_feature = "fma"
))]
simd_kernel!(
    dgemm_6x8_avx2,
    "avx2,fma",
    f64,
    6,
    2,
    4,
    _mm256_setzero_pd,
    _mm256_loadu_pd,
    _mm256_storeu_pd,
    _mm256_set1_pd,
    _mm256_fmadd_pd,
    _mm256_mul_pd
);

#[cfg(all(
    not(target_feature = "avx512f"),
    target_feature = "avx2",
    target_feature = "fma"
))]
simd_kernel!(
    sgemm_6x16_avx2,
    "avx2,fma",
    f32,
    6,
    2,
    8,
    _mm256_setzero_ps,
    _mm256_loadu_ps,
    _mm256_storeu_ps,
    _mm256_set1_ps,
    _mm256_fmadd_ps,
    _mm256_mul_ps
);
