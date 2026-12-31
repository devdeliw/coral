use super::common::{
    make_strided_mat, 
    make_strided_vec, 
    assert_close, 
    CoralResult, 
    ATOL, 
    RTOL, 
}; 

use blas_src as _; 
use cblas_sys::{cblas_sgemv, CBLAS_LAYOUT, CBLAS_TRANSPOSE}; 
use coral::fused::saxpyf; 
use coral::types::{VectorMut, VectorRef, MatrixRef}; 

/// AXPYF equivalent to GEMV with alpha, beta = 1.0 
#[test]
fn unit_stride() -> CoralResult { 
    let n = 1024; 
    let incx = 1;
    let incy = 1; 
    let lda = n; 

    let alpha = 1.0;
    let beta  = 1.0; 

    let xbuf = make_strided_vec(n, incx); 
    let abuf = make_strided_mat(n, n, lda); 

    let mut ybuf = make_strided_vec(n, incy);
    let mut ycblas = ybuf.clone(); 

    let xcoral = VectorRef::new(&xbuf, n, incx, 0)?; 
    let acoral = MatrixRef::new(&abuf, n, n, lda, 0)?;
    let ycoral = VectorMut::new(&mut ybuf, n, incy, 0)?; 

    saxpyf(acoral, xcoral, ycoral); 
    unsafe { 
        cblas_sgemv ( 
            CBLAS_LAYOUT::CblasColMajor, 
            CBLAS_TRANSPOSE::CblasNoTrans, 
            n as i32, 
            n as i32, 
            alpha, 
            abuf.as_ptr(), 
            lda as i32, 
            xbuf.as_ptr(), 
            incx as i32, 
            beta, 
            ycblas.as_mut_ptr(), 
            incy as i32, 
        );
    };

    assert_close(&ybuf, &ycblas, RTOL, ATOL);

    Ok(())
}  

#[test]
fn strided() -> CoralResult { 
    let n = 1024; 
    let incx = 2;
    let incy = 3; 
    let lda = n; 

    let alpha = 1.0;
    let beta  = 1.0; 

    let xbuf = make_strided_vec(n, incx); 
    let abuf = make_strided_mat(n, n, lda); 

    let mut ybuf = make_strided_vec(n, incy);
    let mut ycblas = ybuf.clone(); 

    let xcoral = VectorRef::new(&xbuf, n, incx, 0)?; 
    let acoral = MatrixRef::new(&abuf, n, n, lda, 0)?;
    let ycoral = VectorMut::new(&mut ybuf, n, incy, 0)?; 

    saxpyf(acoral, xcoral, ycoral); 
    unsafe { 
        cblas_sgemv ( 
            CBLAS_LAYOUT::CblasColMajor, 
            CBLAS_TRANSPOSE::CblasNoTrans, 
            n as i32, 
            n as i32, 
            alpha, 
            abuf.as_ptr(), 
            lda as i32, 
            xbuf.as_ptr(), 
            incx as i32, 
            beta, 
            ycblas.as_mut_ptr(), 
            incy as i32, 
        )
    };

    assert_close(&ybuf, &ycblas, RTOL, ATOL);

    Ok(())
}

/// a zero coefficient in every position, also in the last `n % 4` columns
#[test]
fn zero_coefficient() -> CoralResult {
    let m = 64;
    let n = 7;
    let lda = m;

    let abuf = make_strided_mat(m, n, lda);

    for zero in 0..n {
        let mut xbuf = make_strided_vec(n, 1);
        xbuf[zero] = 0.0;

        let mut ybuf = make_strided_vec(m, 1);
        let mut ycblas = ybuf.clone();

        let xcoral = VectorRef::new(&xbuf, n, 1, 0)?;
        let acoral = MatrixRef::new(&abuf, m, n, lda, 0)?;
        let ycoral = VectorMut::new(&mut ybuf, m, 1, 0)?;

        saxpyf(acoral, xcoral, ycoral);
        unsafe {
            cblas_sgemv (
                CBLAS_LAYOUT::CblasColMajor,
                CBLAS_TRANSPOSE::CblasNoTrans,
                m as i32,
                n as i32,
                1.0,
                abuf.as_ptr(),
                lda as i32,
                xbuf.as_ptr(),
                1,
                1.0,
                ycblas.as_mut_ptr(),
                1,
            );
        };

        assert_close(&ybuf, &ycblas, RTOL, ATOL);
    }

    Ok(())
}
