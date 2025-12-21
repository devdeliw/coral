use std::cmp::min;
use crate::level3::{
    sgemm::{MC, NC, KC},
    macrokernel::macrokernel,
    packers::{
        pack_a_block,
        pack_b_block_t,
        a_buf_len,
        b_buf_len,
        NR
    },
};
use crate::types::CoralDiagonal;
use super::right_build::pack_b_block_diag_lower_t;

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
            let col = &mut b[j * ldb..j * ldb + m];
            col.fill(0.0);
        }
        return;
    }

    let mut a_buf = vec![0.0; a_buf_len(MC, KC)];
    let mut b_buf = vec![0.0; b_buf_len(KC, NC)];

    let nb_max = min(NC, KC);

    let mut j0 = 0;
    while j0 < n {
        let nb = min(nb_max, n - j0);
        let j1 = j0 + nb;

        let mut jp = 0;
        while jp < nb {
            let nr = min(NR, nb - jp);
            let kc = nb - jp;

            let a_panel_offs = (j0 + jp) + (j0 + jp) * lda;
            pack_b_block_diag_lower_t(kc, nr, a, lda, a_panel_offs, diag, &mut b_buf);

            let mut i0 = 0;
            while i0 < m {
                let mc = min(MC, m - i0);

                let b_in_offs = i0 + (j0 + jp) * ldb;
                pack_a_block(mc, kc, &*b, ldb, b_in_offs, &mut a_buf);

                let c_offs = i0 + (j0 + jp) * ldb;
                let c_block = &mut b[c_offs..];
                macrokernel(
                    mc,
                    nr,
                    kc,
                    alpha,
                    0.0,
                    &a_buf,
                    &b_buf,
                    c_block,
                    ldb,
                );

                i0 += mc;
            }

            jp += NR;
        }

        if j1 < n {
            let mut l0 = j1;
            while l0 < n {
                let kcblk = min(KC, n - l0);

                let a_offs = j0 + l0 * lda;
                pack_b_block_t(kcblk, nb, a, lda, a_offs, &mut b_buf);

                let mut i0 = 0;
                while i0 < m {
                    let mc = min(MC, m - i0);

                    let b_rhs_offs = i0 + l0 * ldb;
                    pack_a_block(mc, kcblk, &*b, ldb, b_rhs_offs, &mut a_buf);

                    let c_offs = i0 + j0 * ldb;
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
                        ldb,
                    );

                    i0 += mc;
                }

                l0 += kcblk;
            }
        }

        j0 = j1;
    }
}

