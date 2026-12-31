//! Compares the wrappers with the interface of the legacy BLAS with `cblas`.

#[path = "common.rs"]
mod common;

use blas_src as _;
use cblas_sys::{cblas_sdot, cblas_sgemm, cblas_sgemv, CBLAS_LAYOUT, CBLAS_TRANSPOSE};
use common::{assert_close, make_strided_mat, make_strided_vec, CoralResult, ATOL, RTOL};
use coral::fortran::{sdot_ilp64, sdot_lp64, sgemm_lp64, sgemv_ilp64, sgemv_lp64, sger_lp64};
use coral::types::CoralTranspose;

const OPS: [(CoralTranspose, CBLAS_TRANSPOSE); 2] = [
    (CoralTranspose::NoTrans, CBLAS_TRANSPOSE::CblasNoTrans),
    (CoralTranspose::Trans, CBLAS_TRANSPOSE::CblasTrans),
];

#[test]
fn both_integer_sizes() -> CoralResult {
    let n = 40;
    let (incx, incy) = (2, 3);

    let xbuf = make_strided_vec(n, incx);
    let ybuf = make_strided_vec(n, incy);
    let (x, y) = (xbuf.as_ptr(), ybuf.as_ptr());

    let (lp64, ilp64, cblas) = unsafe {
        (
            sdot_lp64(n as i32, x, incx as i32, y, incy as i32),
            sdot_ilp64(n as i64, x, incx as i64, y, incy as i64),
            cblas_sdot(n as i32, x, incx as i32, y, incy as i32),
        )
    };

    assert_close(&[lp64, ilp64], &[cblas, cblas], RTOL, ATOL);
    Ok(())
}

#[test]
fn sgemv_all_ops() -> CoralResult {
    let (alpha, beta) = (1.5, -0.75);
    let (incx, incy) = (2, 3);

    for (m, n) in [(40, 9), (9, 40)] {
        for (op, cblas_op) in OPS {
            let (n_x, n_y) = if op.is_transpose() { (m, n) } else { (n, m) };
            let lda = m + 3;

            let abuf = make_strided_mat(m, n, lda);
            let xbuf = make_strided_vec(n_x, incx);
            let ybuf = make_strided_vec(n_y, incy);

            let mut y_lp64 = ybuf.clone();
            let mut y_ilp64 = ybuf.clone();
            let mut y_cblas = ybuf.clone();

            let (a, x) = (abuf.as_ptr(), xbuf.as_ptr());
            unsafe {
                sgemv_lp64(
                    op, m as i32, n as i32, alpha, a, lda as i32,
                    x, incx as i32, beta, y_lp64.as_mut_ptr(), incy as i32,
                );
                sgemv_ilp64(
                    op, m as i64, n as i64, alpha, a, lda as i64,
                    x, incx as i64, beta, y_ilp64.as_mut_ptr(), incy as i64,
                );
                cblas_sgemv(
                    CBLAS_LAYOUT::CblasColMajor, cblas_op, m as i32, n as i32, alpha, a, lda as i32,
                    x, incx as i32, beta, y_cblas.as_mut_ptr(), incy as i32,
                );
            }

            assert_close(&y_lp64, &y_cblas, RTOL, ATOL);
            assert_close(&y_ilp64, &y_cblas, RTOL, ATOL);
        }
    }

    Ok(())
}

/// one of the dimensions is zero
#[test]
fn sgemm_empty() -> CoralResult {
    let (alpha, beta) = (1.5, -0.75);

    for (m, n, k) in [(0, 5, 4), (7, 0, 4), (7, 5, 0)] {
        for (op_a, cblas_op_a) in OPS {
            for (op_b, cblas_op_b) in OPS {
                let ld = 8;

                let abuf = make_strided_mat(ld, ld, ld);
                let bbuf = make_strided_mat(ld, ld, ld);
                let cbuf = make_strided_mat(ld, ld, ld);

                let mut c_coral = cbuf.clone();
                let mut c_cblas = cbuf.clone();

                let (a, b) = (abuf.as_ptr(), bbuf.as_ptr());
                unsafe {
                    sgemm_lp64(
                        op_a, op_b, m, n, k, alpha, a, ld as i32,
                        b, ld as i32, beta, c_coral.as_mut_ptr(), ld as i32,
                    );
                    cblas_sgemm(
                        CBLAS_LAYOUT::CblasColMajor, cblas_op_a, cblas_op_b, m, n, k, alpha, a, ld as i32,
                        b, ld as i32, beta, c_cblas.as_mut_ptr(), ld as i32,
                    );
                }

                assert_close(&c_coral, &c_cblas, RTOL, ATOL);
            }
        }
    }

    Ok(())
}

/// nothing is written, but the lengths of x and y do not have to be zero
#[test]
fn level2_empty() -> CoralResult {
    let ld = 8;
    let xbuf = make_strided_vec(ld, 1);
    let abuf = make_strided_mat(ld, ld, ld);
    let x = xbuf.as_ptr();

    for (m, n) in [(0, 5), (5, 0)] {
        let mut a = abuf.clone();
        let mut y = xbuf.clone();

        unsafe {
            sger_lp64(m, n, 1.5, x, 1, x, 1, a.as_mut_ptr(), ld as i32);
            for (op, _) in OPS {
                sgemv_lp64(op, m, n, 1.5, abuf.as_ptr(), ld as i32, x, 1, 0.5, y.as_mut_ptr(), 1);
            }
        }

        assert_eq!(a, abuf);
        assert_eq!(y, xbuf);
    }

    Ok(())
}
