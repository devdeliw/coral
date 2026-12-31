//! Compares the wrappers with the interface of the legacy BLAS with `cblas`.

#[path = "common.rs"]
mod common;

use blas_src as _;
use cblas_sys::cblas_sdot;
use common::{assert_close, make_strided_vec, CoralResult, ATOL, RTOL};
use coral::fortran::{sdot_ilp64, sdot_lp64};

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
