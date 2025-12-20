use std::cmp::min; 
use crate::level3::{ 
    sgemm::{MC, NC, KC}, 
    macrokernel::macrokernel, 
    packers::{
        pack_a_block, 
        pack_b_block,
        a_buf_len,
        b_buf_len
    }, 
}; 
use crate::types::CoralDiagonal; 
use super::build::build_lower_diag_block; 


/// Left, Lower, NoTranspose TRMM kernel 
pub(crate) fn strmm_lln ( 
    m: usize, 
    n: usize, 
    alpha: f32, 
    a: &[f32], 
    lda: usize, 
    diag: CoralDiagonal, 
    b: &mut [f32], 
    ldb: usize, 
) {
    debug_assert!(lda >= m && ldb >= m, "invalid lda/ldb for TRMM"); 

    // quick return 
    if m == 0 || n == 0 { 
        return; 
    }; 

    debug_assert!(b.len() >= (n - 1) * ldb + m);
    debug_assert!(a.len() >= (m - 1) * lda + m);

    if alpha == 0.0 { 
        for j in 0..n { 
            let col = &mut b[j * ldb .. j * ldb + m]; 
            col.fill(0.0); 
        }

        return; 
    }   

    let mut a_buf = vec![0.0; a_buf_len(MC, KC)]; 
    let mut b_buf = vec![0.0; b_buf_len(KC, NC)]; 

    let mut a_diag_dense = vec![0.0; MC * MC]; 
    let ld_diag = MC; 

    // process blocks from bottom to top 
    let mut i_end = m; 
    while i_end > 0 { 
        let mc = min(MC, i_end); 
        let i0 = i_end - mc; 

        // diagonal block B_i := alpha * A_ii * B_i 
        let a_diag_offs = i0 + i0 * lda; 
        build_lower_diag_block ( 
            mc, 
            a, 
            lda, 
            a_diag_offs, 
            diag, 
            &mut a_diag_dense, 
            ld_diag, 
        ); 

        // pack A_ii 
        pack_a_block(mc, mc, &a_diag_dense, ld_diag, 0, &mut a_buf); 

        let mut j0 = 0; 
        while j0 < n { 
            let nc = min(NC, n - j0);
            let b_panel_offset = i0 + j0 * ldb; 

            let b_ro: &[f32] = &*b;
            pack_b_block(mc, nc, b_ro, ldb, b_panel_offset, &mut b_buf);

            let c_block = &mut b[b_panel_offset..];
            macrokernel(
                mc,
                nc,
                mc,
                alpha,
                0.0,          
                &a_buf,
                &b_buf,
                c_block,
                ldb,
            );

            j0 += nc;
        }

        // off-diagonal update B_i += alpha * A_i0 * B_0
        if i0 > 0 {
            let mut j0 = 0;
            while j0 < n {
                let nc = min(NC, n - j0);

                let mut l0 = 0;
                while l0 < i0 {
                    let kcblk = min(KC, i0 - l0);

                    // pack B_0 block; kcblk x nc
                    let b_top_offset = l0 + j0 * ldb;
                    let b_ro: &[f32] = &*b;
                    pack_b_block(kcblk, nc, b_ro, ldb, b_top_offset, &mut b_buf);

                    // pack A_i0 block;  mc x kcblk
                    let a_off_offset = i0 + l0 * lda;
                    pack_a_block(mc, kcblk, a, lda, a_off_offset, &mut a_buf);

                    // update B_i panel
                    let c_offset = i0 + j0 * ldb;
                    let c_block = &mut b[c_offset..];
                    macrokernel(
                        mc,
                        nc,
                        kcblk,
                        alpha,
                        1.0, 
                        &a_buf,
                        &b_buf,
                        c_block,
                        ldb,
                    );

                    l0 += kcblk;
                }

                j0 += nc;
            }
        }

        i_end = i0;
    }
}
