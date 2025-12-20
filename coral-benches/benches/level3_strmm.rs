mod common;
use common::{
    make_strided_mat,
    make_matview_ref,
    make_matview_mut,
};

use criterion::{
    criterion_main,
    criterion_group,
    Criterion,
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

use coral::level3::strmm as strmm_coral;
use coral::types::{
    CoralSide,
    CoralTriangular,
    CoralTranspose,
    CoralDiagonal,
};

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
fn cblas_strmm_ref(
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

#[inline(always)]
fn make_triangular(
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

#[inline(always)]
fn bench_case(
    c: &mut Criterion,
    name: &'static str,
    side: CoralSide,
    uplo: CoralTriangular,
    op_a: CoralTranspose,
    diag: CoralDiagonal,
) {
    let m = 1024;
    let n = 1024;

    let alpha = 3.1415926;

    let dim = match side {
        CoralSide::Left  => m,
        CoralSide::Right => n,
    };

    let lda = dim;
    let ldb = m;

    let mut abuf = make_strided_mat(dim, dim, lda);
    make_triangular(&mut abuf, dim, lda, uplo, diag);

    let b_init = make_strided_mat(m, n, ldb);
    let mut b_coral = b_init.clone();
    let mut b_cblas = b_init.clone();

    let a_coral = make_matview_ref(&abuf, dim, dim, lda);

    let mut group = c.benchmark_group(name);
    group.throughput(criterion::Throughput::Elements((m as u64) * (n as u64)));

    group.bench_function("coral", |bch| {
        bch.iter(|| {
            let b_view = make_matview_mut(&mut b_coral, m, n, ldb);
            strmm_coral(side, uplo, op_a, diag, alpha, a_coral, b_view);
        })
    });

    group.bench_function("cblas", |bch| {
        bch.iter(|| {
            cblas_strmm_ref(
                side,
                uplo,
                op_a,
                diag,
                m as i32,
                n as i32,
                alpha,
                abuf.as_ptr(),
                lda as i32,
                b_cblas.as_mut_ptr(),
                ldb as i32,
            );
        })
    });
}

pub fn strmm_lln(c: &mut Criterion) {
    bench_case(
        c,
        "strmm_lln",
        CoralSide::Left,
        CoralTriangular::Lower,
        CoralTranspose::NoTrans,
        CoralDiagonal::NonUnit,
    );
}

pub fn strmm_lun(c: &mut Criterion) {
    bench_case(
        c,
        "strmm_lun",
        CoralSide::Left,
        CoralTriangular::Upper,
        CoralTranspose::NoTrans,
        CoralDiagonal::NonUnit,
    );
}

pub fn strmm_llt(c: &mut Criterion) {
    bench_case(
        c,
        "strmm_llt",
        CoralSide::Left,
        CoralTriangular::Lower,
        CoralTranspose::Trans,
        CoralDiagonal::NonUnit,
    );
}

pub fn strmm_lut(c: &mut Criterion) {
    bench_case(
        c,
        "strmm_lut",
        CoralSide::Left,
        CoralTriangular::Upper,
        CoralTranspose::Trans,
        CoralDiagonal::NonUnit,
    );
}

pub fn strmm_rln(c: &mut Criterion) {
    bench_case(
        c,
        "strmm_rln",
        CoralSide::Right,
        CoralTriangular::Lower,
        CoralTranspose::NoTrans,
        CoralDiagonal::NonUnit,
    );
}

pub fn strmm_run(c: &mut Criterion) {
    bench_case(
        c,
        "strmm_run",
        CoralSide::Right,
        CoralTriangular::Upper,
        CoralTranspose::NoTrans,
        CoralDiagonal::NonUnit,
    );
}

pub fn strmm_rlt(c: &mut Criterion) {
    bench_case(
        c,
        "strmm_rlt",
        CoralSide::Right,
        CoralTriangular::Lower,
        CoralTranspose::Trans,
        CoralDiagonal::NonUnit,
    );
}

pub fn strmm_rut(c: &mut Criterion) {
    bench_case(
        c,
        "strmm_rut",
        CoralSide::Right,
        CoralTriangular::Upper,
        CoralTranspose::Trans,
        CoralDiagonal::NonUnit,
    );
}

criterion_group!(
    benches,
    strmm_lln,
    strmm_lun,
    strmm_llt,
    strmm_lut,
    strmm_rln,
    strmm_run,
    strmm_rlt,
    strmm_rut,
);
criterion_main!(benches);

