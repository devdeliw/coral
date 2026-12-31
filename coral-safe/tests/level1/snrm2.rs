use super::common::{
    make_strided_vec, 
    assert_close, 
    CoralResult,
    RTOL, 
    ATOL, 
}; 

use blas_src as _; 
use cblas_sys::cblas_snrm2; 
use coral::level1::snrm2; 
use coral::types::VectorRef; 

#[test]
fn unit_stride() -> CoralResult { 
    let n = 1024; 
    let xbuf = make_strided_vec(n, 1);
    let xvec = VectorRef::new ( 
        &xbuf, 
        n, 
        1, 
        0
    )?; 

    let coral_val = snrm2(xvec); 
    let cblas_val = unsafe { 
        cblas_snrm2 ( 
            n as i32, 
            xbuf.as_ptr(), 
            1,
        )
    };

    assert_close(&[coral_val], &[cblas_val], RTOL, ATOL);
    Ok(()) 
}

#[test]
fn strided() -> CoralResult { 
    let n = 1024; 
    let incx = 3; 
    let xbuf = make_strided_vec(n, incx); 
    let xvec = VectorRef::new ( 
        &xbuf, 
        n, 
        incx, 
        0, 
    )?; 

    let coral_val = snrm2(xvec); 
    let cblas_val = unsafe { 
        cblas_snrm2 ( 
            n as i32, 
            xbuf.as_ptr(), 
            incx as i32, 
        )
    };

    assert_close(&[coral_val], &[cblas_val], RTOL, ATOL); 
    Ok(())
}

#[test]
fn n_zero() -> CoralResult { 
    let n = 0; 
    let incx = 1; 
    let xbuf = make_strided_vec(n, incx); 
    let xvec = VectorRef::new ( 
        &xbuf, 
        n, 
        incx, 
        0, 
    )?; 

    let coral_val = snrm2(xvec); 
    let cblas_val = unsafe { 
        cblas_snrm2 ( 
            n as i32, 
            xbuf.as_ptr(), 
            incx as i32, 
        )
    };

    assert_close(&[coral_val], &[cblas_val], RTOL, ATOL); 
    Ok(())
}

/// the squares of the elements overflow or underflow
#[test]
fn extreme_values() -> CoralResult {
    for scale in [1e-40, 1e-30, 1e-21, 1e19, 1e30] {
        for (n, incx) in [(1, 1), (40, 1), (40, 3)] {
            let mut xbuf = make_strided_vec(n, incx);
            xbuf.iter_mut().for_each(|x| *x *= scale);
            let xvec = VectorRef::new(&xbuf, n, incx, 0)?;

            let coral_val = snrm2(xvec);
            let cblas_val = unsafe {
                cblas_snrm2 (
                    n as i32,
                    xbuf.as_ptr(),
                    incx as i32,
                )
            };

            // the relative tolerance of an infinite value is infinite
            assert!(coral_val.is_finite());
            // no absolute tolerance, some of the norms are tiny
            assert_close(&[coral_val / scale], &[cblas_val / scale], RTOL, 0.0);
        }
    }

    Ok(())
}
