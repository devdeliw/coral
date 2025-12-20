use std::cmp::min;
use crate::level3::{
    sgemm::{MC, NC, KC},
    macrokernel::macrokernel,
    packers::{
        pack_a_block,
        pack_a_block_t, 
        pack_b_block, 
        a_buf_len, 
        b_buf_len
    },
};
use crate::types::CoralDiagonal;
use super::build::build_upper_diag_block_trans; 


/// Left, Lower, Transpose TRMM kernel 
pub(crate) fn strmm_llt(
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

    if m == 0 || n == 0 {
        return;
    }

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

    let mut i0 = 0;
    while i0 < m {
        let mc = min(MC, m - i0);
        let i1 = i0 + mc;

        let a_diag_offs = i0 + i0 * lda;
        build_upper_diag_block_trans(
            mc, 
            a, 
            lda, 
            a_diag_offs,
            diag,
            &mut a_diag_dense, 
            ld_diag
        );
        pack_a_block(mc, mc, &a_diag_dense, ld_diag, 0, &mut a_buf);

        let mut j0 = 0;
        while j0 < n {
            let nc = min(NC, n - j0);
            let b_panel_offs = i0 + j0 * ldb;

            let b_ro: &[f32] = &*b;
            pack_b_block(mc, nc, b_ro, ldb, b_panel_offs, &mut b_buf);

            let c_block = &mut b[b_panel_offs..];
            macrokernel(
                mc, 
                nc,
                mc,
                alpha, 
                0.0,
                &a_buf,
                &b_buf, 
                c_block,
                ldb
            );

            j0 += nc;
        }

        if i1 < m {
            let mut j0 = 0;
            while j0 < n {
                let nc = min(NC, n - j0);

                let mut l0 = i1;
                while l0 < m {
                    let kcblk = min(KC, m - l0);

                    let b_rhs_offs = l0 + j0 * ldb;
                    let b_ro: &[f32] = &*b;
                    pack_b_block(kcblk, nc, b_ro, ldb, b_rhs_offs, &mut b_buf);

                    let a_offs = l0 + i0 * lda;
                    pack_a_block_t(mc, kcblk, a, lda, a_offs, &mut a_buf);

                    let c_offs = i0 + j0 * ldb;
                    let c_block = &mut b[c_offs..];
                    macrokernel(
                        mc, 
                        nc, 
                        kcblk,
                        alpha,
                        1.0, 
                        &a_buf,
                        &b_buf,
                        c_block, 
                        ldb
                    );

                    l0 += kcblk;
                }

                j0 += nc;
            }
        }

        i0 = i1;
    }
}

