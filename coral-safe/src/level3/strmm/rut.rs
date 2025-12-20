use std::cmp::min;
use crate::level3::{
    sgemm::{MC, NC, KC},
    macrokernel::macrokernel,
    packers::{
        pack_a_block,
        pack_b_block, 
        pack_b_block_t, 
        a_buf_len, 
        b_buf_len
    },
};
use crate::types::CoralDiagonal;
use super::build::build_lower_diag_block_trans;


/// Right, Upper, Transpose TRMM kernel 
pub(crate) fn strmm_rut(
    m: usize,
    n: usize,
    alpha: f32,
    a: &[f32],
    lda: usize,
    diag: CoralDiagonal,
    b: &mut [f32],
    ldb: usize,
) {
    debug_assert!(lda >= n && ldb >= m, "invalid lda/ldb for TRMM");

    if m == 0 || n == 0 {
        return;
    }

    debug_assert!(b.len() >= (n - 1) * ldb + m);
    debug_assert!(a.len() >= (n - 1) * lda + n);

    if alpha == 0.0 {
        for j in 0..n {
            let col = &mut b[j * ldb .. j * ldb + m];
            col.fill(0.0);
        }
        return;
    }

    let mut a_buf = vec![0.0; a_buf_len(MC, KC)];
    let mut b_buf = vec![0.0; b_buf_len(KC, NC)];

    let nb_max = min(NC, KC);
    let mut a_diag_dense = vec![0.0; nb_max * nb_max];
    let ld_diag = nb_max;

    let mut j0 = 0;
    while j0 < n {
        let nb = min(nb_max, n - j0);
        let j1 = j0 + nb;

        let a_diag_offs = j0 + j0 * lda;
        build_lower_diag_block_trans(
            nb, 
            a,
            lda,
            a_diag_offs,
            diag, 
            &mut a_diag_dense,
            ld_diag
        );
        pack_b_block(nb, nb, &a_diag_dense, ld_diag, 0, &mut b_buf);

        let mut i0 = 0;
        while i0 < m {
            let mc = min(MC, m - i0);

            let b_block_offs = i0 + j0 * ldb;
            pack_a_block(mc, nb, &*b, ldb, b_block_offs, &mut a_buf);

            let c_block = &mut b[b_block_offs..];
            macrokernel(
                mc,
                nb,
                nb,
                alpha,
                0.0,
                &a_buf, 
                &b_buf,
                c_block, 
                ldb
            );

            i0 += mc;
        }

        if j1 < n {
            let mut i0 = 0;
            while i0 < m {
                let mc = min(MC, m - i0);
                let c_offs = i0 + j0 * ldb;

                let mut l0 = j1;
                while l0 < n {
                    let kcblk = min(KC, n - l0);

                    let b_rhs_offs = i0 + l0 * ldb;
                    pack_a_block(mc, kcblk, &*b, ldb, b_rhs_offs, &mut a_buf);

                    let a_offs = j0 + l0 * lda;
                    pack_b_block_t(kcblk, nb, a, lda, a_offs, &mut b_buf);

                    let c_block = &mut b[c_offs..];
                    macrokernel(
                        mc,
                        nb,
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

                i0 += mc;
            }
        }

        j0 = j1;
    }
}

