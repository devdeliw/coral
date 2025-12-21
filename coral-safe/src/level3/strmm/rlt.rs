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
use super::right_build::pack_b_block_diag_upper_t;

pub(crate) fn strmm_rlt(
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

    let mut j_end = n;
    while j_end > 0 {
        let nb = min(nb_max, j_end);
        let j0 = j_end - nb;

        let mut jp_end = nb;
        while jp_end > 0 {
            let nr = min(NR, jp_end);
            let jp = jp_end - nr;
            let kc = jp + nr;

            let a_panel_offs = (j0 + jp) + j0 * lda;
            pack_b_block_diag_upper_t(
                kc,
                nr,
                a,
                lda,
                a_panel_offs,
                diag,
                jp,
                &mut b_buf,
            );

            let mut i0 = 0;
            while i0 < m {
                let mc = min(MC, m - i0);

                let b_in_offs = i0 + j0 * ldb;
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

            jp_end = jp;
        }

        if j0 > 0 {
            let mut l0 = 0;
            while l0 < j0 {
                let kcblk = min(KC, j0 - l0);

                let a_offs = j0 + l0 * lda;
                pack_b_block_t(kcblk, nb, a, lda, a_offs, &mut b_buf);

                let mut i0 = 0;
                while i0 < m {
                    let mc = min(MC, m - i0);

                    let b_lhs_offs = i0 + l0 * ldb;
                    pack_a_block(mc, kcblk, &*b, ldb, b_lhs_offs, &mut a_buf);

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

        j_end = j0;
    }
}

