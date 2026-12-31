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
use coral::types::{VectorMut, VectorRef, MatrixRef, CoralTranspose}; 
use coral::level2::sgemv; 

#[test]
fn unit_stride_n() -> CoralResult { 
    let m = 1024;
    let n = 512; 
    let incx = 1;
    let incy = 1; 
    let lda = m; 

    let alpha = 3.14159265;
    let beta  = 2.71828182; 

    let xbuf = make_strided_vec(n, incx); 
    let abuf = make_strided_mat(m, n, lda); 

    let mut ybuf = make_strided_vec(m, incy);
    let mut ycblas = ybuf.clone(); 

    let xcoral = VectorRef::new(&xbuf, n, incx, 0)?; 
    let acoral = MatrixRef::new(&abuf, m, n, lda, 0)?;
    let ycoral = VectorMut::new(&mut ybuf, m, incy, 0)?; 

    sgemv(CoralTranspose::NoTrans, alpha, beta, acoral, xcoral, ycoral); 

    unsafe { 
        cblas_sgemv ( 
            CBLAS_LAYOUT::CblasColMajor, 
            CBLAS_TRANSPOSE::CblasNoTrans, 
            m as i32, 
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
fn strided_n() -> CoralResult { 
    let m = 1024;
    let n = 512;

    let incx = 2;
    let incy = 3; 
    let lda = m + 32; 

    let alpha = 3.14159265;
    let beta  = 2.71828182; 

    let xbuf = make_strided_vec(n, incx); 
    let abuf = make_strided_mat(m, n, lda); 

    let mut ybuf = make_strided_vec(m, incy);
    let mut ycblas = ybuf.clone(); 

    let xcoral = VectorRef::new(&xbuf, n, incx, 0)?; 
    let acoral = MatrixRef::new(&abuf, m, n, lda, 0)?;
    let ycoral = VectorMut::new(&mut ybuf, m, incy, 0)?; 

    sgemv(CoralTranspose::NoTrans, alpha, beta, acoral, xcoral, ycoral); 
    unsafe { 
        cblas_sgemv ( 
            CBLAS_LAYOUT::CblasColMajor, 
            CBLAS_TRANSPOSE::CblasNoTrans, 
            m as i32, 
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

#[test]
fn unit_stride_t() -> CoralResult { 
    let m = 1024;
    let n = 512; 
    let incx = 1;
    let incy = 1; 
    let lda = m; 

    let alpha = 3.14159265;
    let beta  = 2.71828182; 

    let xbuf = make_strided_vec(m, incx); 
    let abuf = make_strided_mat(m, n, lda); 

    let mut ybuf = make_strided_vec(n, incy);
    let mut ycblas = ybuf.clone(); 

    let xcoral = VectorRef::new(&xbuf, m, incx, 0)?; 
    let acoral = MatrixRef::new(&abuf, m, n, lda, 0)?;
    let ycoral = VectorMut::new(&mut ybuf, n, incy, 0)?; 

    sgemv(CoralTranspose::Trans, alpha, beta, acoral, xcoral, ycoral); 

    unsafe { 
        cblas_sgemv ( 
            CBLAS_LAYOUT::CblasColMajor, 
            CBLAS_TRANSPOSE::CblasTrans, 
            m as i32, 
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
fn strided_t() -> CoralResult { 
    let m = 1024; 
    let n = 512;
    let incx = 2;
    let incy = 3; 
    let lda = m + 32; 

    let alpha = 3.14159265;
    let beta  = 2.71828182; 

    let xbuf = make_strided_vec(m, incx); 
    let abuf = make_strided_mat(m, n, lda); 

    let mut ybuf = make_strided_vec(n, incy);
    let mut ycblas = ybuf.clone(); 

    let xcoral = VectorRef::new(&xbuf, m, incx, 0)?; 
    let acoral = MatrixRef::new(&abuf, m, n, lda, 0)?;
    let ycoral = VectorMut::new(&mut ybuf, n, incy, 0)?; 

    sgemv(CoralTranspose::Trans, alpha, beta, acoral, xcoral, ycoral); 
    unsafe { 
        cblas_sgemv ( 
            CBLAS_LAYOUT::CblasColMajor, 
            CBLAS_TRANSPOSE::CblasTrans, 
            m as i32, 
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

/// y may be unset when beta is zero
#[test]
fn beta_zero() -> CoralResult {
    let m = 40;
    let n = 9;
    let alpha = 1.5;

    let abuf = make_strided_mat(m, n, m);

    for (op, cblas_op, n_x, n_y) in [
        (CoralTranspose::NoTrans, CBLAS_TRANSPOSE::CblasNoTrans, n, m),
        (CoralTranspose::Trans, CBLAS_TRANSPOSE::CblasTrans, m, n),
    ] {
        let xbuf = make_strided_vec(n_x, 1);
        let mut ybuf = vec![f32::NAN; n_y];
        let mut ycblas = vec![0.0; n_y];

        let xcoral = VectorRef::new(&xbuf, n_x, 1, 0)?;
        let acoral = MatrixRef::new(&abuf, m, n, m, 0)?;
        let ycoral = VectorMut::new(&mut ybuf, n_y, 1, 0)?;

        sgemv(op, alpha, 0.0, acoral, xcoral, ycoral);
        unsafe {
            cblas_sgemv (
                CBLAS_LAYOUT::CblasColMajor,
                cblas_op,
                m as i32,
                n as i32,
                alpha,
                abuf.as_ptr(),
                m as i32,
                xbuf.as_ptr(),
                1,
                0.0,
                ycblas.as_mut_ptr(),
                1,
            )
        };

        assert_close(&ybuf, &ycblas, RTOL, ATOL);
    }

    Ok(())
}

/// a and x may be unset when alpha is zero
#[test]
fn alpha_zero() -> CoralResult {
    let n = 40;
    let beta = 2.5;

    let abuf = vec![f32::NAN; n * n];
    let xbuf = vec![f32::NAN; n];

    for op in [CoralTranspose::NoTrans, CoralTranspose::Trans] {
        let mut ybuf = make_strided_vec(n, 1);
        let expected: Vec<f32> = ybuf.iter().map(|y| beta * y).collect();

        let xcoral = VectorRef::new(&xbuf, n, 1, 0)?;
        let acoral = MatrixRef::new(&abuf, n, n, n, 0)?;
        let ycoral = VectorMut::new(&mut ybuf, n, 1, 0)?;

        sgemv(op, 0.0, beta, acoral, xcoral, ycoral);

        assert_close(&ybuf, &expected, RTOL, ATOL);
    }

    Ok(())
}
