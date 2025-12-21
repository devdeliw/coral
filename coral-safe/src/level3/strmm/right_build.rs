use crate::level3::packers::NR;
use crate::types::CoralDiagonal;

#[inline(always)]
pub(crate) fn pack_b_block_diag_lower(
    kc: usize,
    nc: usize,
    a: &[f32],
    lda: usize,
    a_offs: usize, 
    diag: CoralDiagonal,
    dst: &mut [f32],
) {
    debug_assert!(nc > 0 && nc <= NR);
    debug_assert!(dst.len() >= kc * NR);

    let unit = diag.is_unit();

    for i in 0..kc {
        let row_base = a_offs + i;
        let dst_row = &mut dst[i * NR..i * NR + NR];

        for j in 0..nc {
            let val = if i < nc {
                if i < j {
                    0.0
                } else if unit && i == j {
                    1.0
                } else {
                    a[row_base + j * lda]
                }
            } else {
                a[row_base + j * lda]
            };

            dst_row[j] = val;
        }

        for x in &mut dst_row[nc..NR] {
            *x = 0.0;
        }
    }
}

#[inline(always)]
pub(crate) fn pack_b_block_diag_lower_t(
    kc: usize,
    nc: usize,
    a: &[f32],
    lda: usize,
    a_offs: usize, 
    diag: CoralDiagonal,
    dst: &mut [f32],
) {
    debug_assert!(nc > 0 && nc <= NR);
    debug_assert!(dst.len() >= kc * NR);

    let unit = diag.is_unit();

    for i in 0..kc {
        let row_base = a_offs + i * lda;
        let dst_row = &mut dst[i * NR..i * NR + NR];

        for j in 0..nc {
            let val = if i < nc {
                if i < j {
                    0.0
                } else if unit && i == j {
                    1.0
                } else {
                    a[row_base + j]
                }
            } else {
                a[row_base + j]
            };

            dst_row[j] = val;
        }

        for x in &mut dst_row[nc..NR] {
            *x = 0.0;
        }
    }
}

#[inline(always)]
pub(crate) fn pack_b_block_diag_upper(
    kc: usize,
    nc: usize,
    a: &[f32],
    lda: usize,
    a_offs: usize,    
    diag: CoralDiagonal,
    diag_shift: usize, 
    dst: &mut [f32],
) {
    debug_assert!(nc > 0 && nc <= NR);
    debug_assert!(dst.len() >= kc * NR);

    let unit = diag.is_unit();

    for i in 0..kc {
        let row_base = a_offs + i;
        let dst_row = &mut dst[i * NR..i * NR + NR];

        for j in 0..nc {
            let d = diag_shift + j;
            let val = if i > d {
                0.0
            } else if unit && i == d {
                1.0
            } else {
                a[row_base + j * lda]
            };

            dst_row[j] = val;
        }

        for x in &mut dst_row[nc..NR] {
            *x = 0.0;
        }
    }
}

#[inline(always)]
pub(crate) fn pack_b_block_diag_upper_t(
    kc: usize,
    nc: usize,
    a: &[f32],
    lda: usize,
    a_offs: usize,     
    diag: CoralDiagonal,
    diag_shift: usize, 
    dst: &mut [f32],
) {
    debug_assert!(nc > 0 && nc <= NR);
    debug_assert!(dst.len() >= kc * NR);

    let unit = diag.is_unit();

    for i in 0..kc {
        let row_base = a_offs + i * lda;
        let dst_row = &mut dst[i * NR..i * NR + NR];

        for j in 0..nc {
            let d = diag_shift + j;
            let val = if i > d {
                0.0
            } else if unit && i == d {
                1.0
            } else {
                a[row_base + j]
            };

            dst_row[j] = val;
        }

        for x in &mut dst_row[nc..NR] {
            *x = 0.0;
        }
    }
}

