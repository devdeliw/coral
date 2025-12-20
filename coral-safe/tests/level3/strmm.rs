use super::common::{
    make_strided_mat,
    assert_close,
    CoralResult,
    RTOL,
    ATOL,
};

use blas_src as _;
use cblas_sys::{
    cblas_strmm,
    CBLAS_LAYOUT,
    CBLAS_SIDE,
    CBLAS_UPLO,
    CBLAS_TRANSPOSE,
    CBLAS_DIAG,
};

use coral::types::{
    MatrixRef,
    MatrixMut,
    CoralSide,
    CoralTriangular,
    CoralTranspose,
    CoralDiagonal,
};
use coral::level3::strmm;

#[inline(always)]
fn to_cblas_side(side: CoralSide) -> CBLAS_SIDE {
    match side {
        CoralSide::Left  => CBLAS_SIDE::CblasLeft,
        CoralSide::Right => CBLAS_SIDE::CblasRight,
    }
}

#[inline(always)]
fn to_cblas_trans(op: CoralTranspose) -> CBLAS_TRANSPOSE {
    match op {
        CoralTranspose::NoTrans => CBLAS_TRANSPOSE::CblasNoTrans,
        CoralTranspose::Trans   => CBLAS_TRANSPOSE::CblasTrans,
    }
}

#[inline(always)]
fn to_cblas_uplo(uplo: CoralTriangular) -> CBLAS_UPLO {
    match uplo {
        CoralTriangular::Upper => CBLAS_UPLO::CblasUpper,
        CoralTriangular::Lower => CBLAS_UPLO::CblasLower,
    }
}

#[inline(always)]
fn to_cblas_diag(diag: CoralDiagonal) -> CBLAS_DIAG {
    match diag {
        CoralDiagonal::Unit    => CBLAS_DIAG::CblasUnit,
        CoralDiagonal::NonUnit => CBLAS_DIAG::CblasNonUnit,
    }
}

#[inline(always)]
fn cblas_strmm_ref (
    side: CoralSide,
    uplo: CoralTriangular,
    op_a: CoralTranspose,
    diag: CoralDiagonal,
    m: i32,
    n: i32,
    alpha: f32,
    a: *const f32,
    lda: i32,
    b: *mut f32,
    ldb: i32,
) {
    unsafe {
        cblas_strmm(
            CBLAS_LAYOUT::CblasColMajor,
            to_cblas_side(side),
            to_cblas_uplo(uplo),
            to_cblas_trans(op_a),
            to_cblas_diag(diag),
            m,
            n,
            alpha,
            a,
            lda,
            b,
            ldb,
        );
    }
}


/// Not using [super::common::make_triangular_mat] as its for 
/// making well-conditioned matrices for solves 
#[inline(always)]
fn make_triangular (
    a: &mut [f32],
    dim: usize,
    lda: usize,
    uplo: CoralTriangular,
    diag: CoralDiagonal,
) {
    for j in 0..dim {
        for i in 0..dim {
            let idx = i + j * lda;

            match uplo {
                CoralTriangular::Lower => {
                    if i < j {
                        a[idx] = 0.0;
                    }
                }
                CoralTriangular::Upper => {
                    if i > j {
                        a[idx] = 0.0;
                    }
                }
            }

            if diag.is_unit() && i == j {
                a[idx] = 1.0;
            }
        }
    }
}

fn run_case (
    side: CoralSide,
    uplo: CoralTriangular,
    op_a: CoralTranspose,
    diag: CoralDiagonal,
    m: usize,
    n: usize,
    lda: usize,
    ldb: usize,
    alpha: f32,
) -> CoralResult {
    let dim = match side {
        CoralSide::Left  => m,
        CoralSide::Right => n,
    };

    assert!(ldb >= m);
    assert!(lda >= dim);

    let mut abuf = make_strided_mat(dim, dim, lda);
    make_triangular(&mut abuf, dim, lda, uplo, diag);

    let b_init = make_strided_mat(m, n, ldb);

    let mut b_coral = b_init.clone();
    let a_coral = MatrixRef::new(&abuf, dim, dim, lda, 0)?;
    let b_coral_mat = MatrixMut::new(&mut b_coral, m, n, ldb, 0)?;

    strmm (
        side,
        uplo,
        op_a,
        diag,
        alpha,
        a_coral,
        b_coral_mat,
    );

    let mut b_ref = b_init.clone();
    cblas_strmm_ref (
        side,
        uplo,
        op_a,
        diag,
        m as i32,
        n as i32,
        alpha,
        abuf.as_ptr(),
        lda as i32,
        b_ref.as_mut_ptr(),
        ldb as i32,
    );

    assert_close(&b_coral, &b_ref, RTOL, ATOL);
    Ok(())
}

fn run_all_cases (
    m: usize,
    n: usize,
    lda_left: usize,
    lda_right: usize,
    ldb: usize,
) -> CoralResult {
    let alphas = &[
        1.0,
        0.5,
        -0.75,
        0.0,
    ];

    let sides = &[
        (CoralSide::Left,  lda_left),
        (CoralSide::Right, lda_right),
    ];

    let uplos = &[
        CoralTriangular::Lower,
        CoralTriangular::Upper,
    ];

    let ops = &[
        CoralTranspose::NoTrans,
        CoralTranspose::Trans,
    ];

    let diags = &[
        CoralDiagonal::NonUnit,
        CoralDiagonal::Unit,
    ];

    for &alpha in alphas {
        for &(side, lda) in sides {
            for &uplo in uplos {
                for &op_a in ops {
                    for &diag in diags {
                        run_case (
                            side,
                            uplo,
                            op_a,
                            diag,
                            m,
                            n,
                            lda,
                            ldb,
                            alpha,
                        )?;
                    }
                }
            }
        }
    }

    Ok(())
}

#[test]
fn small_all_cases() -> CoralResult {
    let (m, n) = (5, 7);
    let lda_left  = m;
    let lda_right = n;
    let ldb = m;
    run_all_cases(m, n, lda_left, lda_right, ldb)
}

#[test]
fn not_block_multiple_all_cases() -> CoralResult {
    let (m, n) = (13, 14);
    let lda_left  = m;
    let lda_right = n;
    let ldb = m;
    run_all_cases(m, n, lda_left, lda_right, ldb)
}

#[test]
fn padded_lds_all_cases() -> CoralResult {
    let (m, n) = (17, 19);
    let lda_left  = m + 3;
    let lda_right = n + 5;
    let ldb = m + 7;
    run_all_cases(m, n, lda_left, lda_right, ldb)
}

#[test]
fn medium_square_all_cases() -> CoralResult {
    let (m, n) = (128, 128);
    let lda_left  = m;
    let lda_right = n;
    let ldb = m;
    run_all_cases(m, n, lda_left, lda_right, ldb)
}

#[test]
fn rectangular_all_cases() -> CoralResult {
    run_all_cases(64, 192, 64, 192, 64)?;
    run_all_cases(192, 64, 192, 64, 192)?;
    Ok(())
}

