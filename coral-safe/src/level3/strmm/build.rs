use crate::types::CoralDiagonal; 


/// Build dense lower-triangular diag block 
/// A_ii into `dst` 
#[inline(always)] 
pub(crate) fn build_lower_diag_block ( 
    mc: usize, 
    a: &[f32], 
    lda: usize, 
    a_diag_offs: usize, 
    diag: CoralDiagonal, 
    dst: &mut [f32], 
    ld_dst: usize, 
) { 
    debug_assert!(ld_dst >= mc); 
    debug_assert!(dst.len() >= ld_dst * mc);

    for col in 0..mc { 
        let a_col_base = a_diag_offs + col * lda; 
        let dst_col_base = col * ld_dst; 

        // rows < col are zero 
        for row in 0..col { 
            dst[dst_col_base + row] = 0.0; 
        }

        for row in col..mc { 
            if row == col && diag.is_unit() { 
                dst[dst_col_base + row] = 1.0; 
            } else { 
                dst[dst_col_base + row] = a[a_col_base + row]; 
            }   
        }
    }
}


/// Build dense lower-triangular diag block 
/// transpose A_ii into `dst` 
#[inline(always)]
pub(crate) fn build_lower_diag_block_trans (
    mc: usize,
    a: &[f32],
    lda: usize,
    a_diag_offs: usize,
    diag: CoralDiagonal,
    dst: &mut [f32],
    ld_dst: usize,
) {
    debug_assert!(ld_dst >= mc);
    debug_assert!(dst.len() >= ld_dst * mc);

    for col in 0..mc {
        let dst_col_base = col * ld_dst;

        for row in 0..mc {
            if row < col {
                dst[dst_col_base + row] = 0.0;
            } else if row == col && diag.is_unit() {
                dst[dst_col_base + row] = 1.0;
            } else {
                // transpose 
                dst[dst_col_base + row] = a[a_diag_offs + col + row * lda];
            }
        }
    }
}


/// Build dense upper-triangular diag block 
/// A_ii into `dst` 
#[inline(always)]
pub(crate) fn build_upper_diag_block(
    mc: usize,
    a: &[f32],
    lda: usize,
    a_diag_offs: usize,
    diag: CoralDiagonal,
    dst: &mut [f32],
    ld_dst: usize,
) {
    debug_assert!(ld_dst >= mc);
    debug_assert!(dst.len() >= ld_dst * mc);

    for col in 0..mc {
        let a_col_base = a_diag_offs + col * lda;
        let dst_col_base = col * ld_dst;

        for row in 0..mc {
            if row > col {
                dst[dst_col_base + row] = 0.0;
            } else if row == col && diag.is_unit() {
                dst[dst_col_base + row] = 1.0;
            } else {
                dst[dst_col_base + row] = a[a_col_base + row];
            }
        }
    }
}


/// Build dense upper-triangular diag block 
/// transpose A_ii into `dst` 
#[inline(always)]
pub(crate) fn build_upper_diag_block_trans (
    mc: usize,
    a: &[f32],
    lda: usize,
    a_diag_offs: usize,
    diag: CoralDiagonal,
    dst: &mut [f32],
    ld_dst: usize,
) {
    debug_assert!(ld_dst >= mc);
    debug_assert!(dst.len() >= ld_dst * mc);

    for col in 0..mc {
        let dst_col_base = col * ld_dst;

        for row in 0..mc {
            if row > col {
                dst[dst_col_base + row] = 0.0;
            } else if row == col && diag.is_unit() {
                dst[dst_col_base + row] = 1.0;
            } else {
                // transpose 
                dst[dst_col_base + row] = a[a_diag_offs + col + row * lda];
            }
        }
    }
}

