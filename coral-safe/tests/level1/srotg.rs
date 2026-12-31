use super::common::{
    assert_close, 
    CoralResult,
    RTOL, 
    ATOL, 
}; 

use blas_src as _; 
use cblas_sys::cblas_srotg; 
use coral::level1::srotg; 

#[test]
fn matches() -> CoralResult { 
    let mut a_coral = 0.5; 
    let mut b_coral = -1.25; 
    let mut c_coral = 0.0; 
    let mut s_coral = 0.0; 

    let mut a_cblas = a_coral; 
    let mut b_cblas = b_coral; 
    let mut c_cblas = c_coral; 
    let mut s_cblas = s_coral; 

    srotg(&mut a_coral, &mut b_coral, &mut c_coral, &mut s_coral); 
    unsafe { 
        cblas_srotg ( 
            &mut a_cblas as *mut f32, 
            &mut b_cblas as *mut f32, 
            &mut c_cblas as *mut f32, 
            &mut s_cblas as *mut f32, 
        );
    }

    assert_close(&[a_coral], &[a_cblas], RTOL, ATOL);
    assert_close(&[b_coral], &[b_cblas], RTOL, ATOL);
    assert_close(&[c_coral], &[c_cblas], RTOL, ATOL);
    assert_close(&[s_coral], &[s_cblas], RTOL, ATOL);

    Ok(())
}

/// `r` is finite, but `|a| + |b|` is not
#[test]
fn large_values() -> CoralResult {
    let mut a = 1.25e38;
    let mut b = -3e38;
    let mut c = 0.0;
    let mut s = 0.0;

    srotg(&mut a, &mut b, &mut c, &mut s);

    // 5, 12, 13 triangle, and z = 1 / c
    assert_close(&[a / 1e38], &[-3.25], RTOL, ATOL);
    assert_close(&[c, s], &[-5.0 / 13.0, 12.0 / 13.0], RTOL, ATOL);
    assert_close(&[b], &[-13.0 / 5.0], RTOL, ATOL);

    Ok(())
}
