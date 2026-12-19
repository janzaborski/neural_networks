use crate::Scalar;
use crate::matrix::MatRef;

#[derive(Clone, Copy)]
pub struct View<'a, T> {
    data: &'a [T],
    pub rows: usize,
    pub cols: usize,
    rs: usize,
    cs: usize,
}

impl<'a, T: Copy> View<'a, T> {
    pub fn normal(m: MatRef<'a, T>) -> Self {
        Self {
            data: m.data,
            rows: m.layout.rows(),
            cols: m.layout.cols(),
            rs: m.layout.stride(),
            cs: 1,
        }
    }

    pub fn transposed(m: MatRef<'a, T>) -> Self {
        Self {
            data: m.data,
            rows: m.layout.cols(),
            cols: m.layout.rows(),
            rs: 1,
            cs: m.layout.stride(),
        }
    }
}

pub fn pack_a<T: Scalar>(
    a: View<'_, T>,
    i0: usize,
    p0: usize,
    mc: usize,
    kc: usize,
    buf: &mut [T],
) {
    let mr = T::MR;
    for (s, strip) in buf
        .chunks_exact_mut(kc * mr)
        .take(mc.div_ceil(mr))
        .enumerate()
    {
        let r0 = i0 + s * mr;
        let rows = mr.min(mc - s * mr);
        if a.rs == 1 {
            for (p, col) in strip.chunks_exact_mut(mr).enumerate() {
                let start = (p0 + p) * a.cs + r0;
                col[..rows].copy_from_slice(&a.data[start..start + rows]);
                col[rows..].fill(T::ZERO);
            }
        } else {
            debug_assert!(a.cs == 1);
            for i in 0..rows {
                let start = (r0 + i) * a.rs + p0;
                let src = &a.data[start..start + kc];
                for (col, &x) in strip.chunks_exact_mut(mr).zip(src) {
                    col[i] = x;
                }
            }
            if rows < mr {
                for col in strip.chunks_exact_mut(mr) {
                    col[rows..].fill(T::ZERO);
                }
            }
        }
    }
}

pub fn pack_b<T: Scalar>(
    b: View<'_, T>,
    p0: usize,
    j0: usize,
    kc: usize,
    nc: usize,
    buf: &mut [T],
) {
    let nr = T::NR;
    for (s, strip) in buf
        .chunks_exact_mut(kc * nr)
        .take(nc.div_ceil(nr))
        .enumerate()
    {
        let c0 = j0 + s * nr;
        let cols = nr.min(nc - s * nr);
        if b.cs == 1 {
            for (p, row) in strip.chunks_exact_mut(nr).enumerate() {
                let start = (p0 + p) * b.rs + c0;
                row[..cols].copy_from_slice(&b.data[start..start + cols]);
                row[cols..].fill(T::ZERO);
            }
        } else {
            debug_assert!(b.rs == 1);
            for j in 0..cols {
                let start = (c0 + j) * b.cs + p0;
                let src = &b.data[start..start + kc];
                for (row, &x) in strip.chunks_exact_mut(nr).zip(src) {
                    row[j] = x;
                }
            }
            if cols < nr {
                for row in strip.chunks_exact_mut(nr) {
                    row[cols..].fill(T::ZERO);
                }
            }
        }
    }
}
