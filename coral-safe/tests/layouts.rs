//! Compares the routines with `cblas` for different positions of the
//! logical elements inside their slices.

#[path = "common.rs"]
mod common;

use blas_src as _;
use cblas_sys::*;
use common::{assert_close, CoralResult, ATOL, RTOL};
use coral::errors::BufferError;
use coral::fused::{saxpyf, sdotf, sscalf};
use coral::level2::{sgemv, sger, ssymv, ssyr, ssyr2, strmv, strsv};
use coral::level3::{sgemm, strmm};
use coral::types::*;
use rand::Rng;

const ALPHA: f32 = 1.5;
const BETA: f32 = -0.75;

/// Position of the logical elements inside a slice.
#[derive(Debug, Clone, Copy)]
struct Layout {
    /// unused elements before the first logical element
    offset: usize,
    /// unused elements after the last logical element
    extra: usize,
    /// stride of the vectors
    inc: usize,
    /// `lda - n_rows` of the matrices
    gap: usize,
}

const LAYOUTS: &[Layout] = &[
    Layout { offset: 0, extra: 0, inc: 1, gap: 0 },
    Layout { offset: 0, extra: 5, inc: 1, gap: 0 },
    Layout { offset: 0, extra: 0, inc: 1, gap: 2 },
    Layout { offset: 0, extra: 0, inc: 2, gap: 2 },
    Layout { offset: 3, extra: 0, inc: 1, gap: 0 },
    Layout { offset: 3, extra: 5, inc: 2, gap: 2 },
];

const SIZES: &[(usize, usize)] = &[(1, 1), (5, 3), (8, 40), (35, 7), (40, 8), (67, 33), (130, 129)];

/// All unused elements are NaN, to show up in the result if they are read.
struct Vector {
    buf: Vec<f32>,
    n: usize,
    layout: Layout,
}

impl Vector {
    fn random(n: usize, layout: Layout) -> Self {
        let Layout { offset, extra, inc, .. } = layout;

        let mut buf = vec![f32::NAN; offset + (n - 1) * inc + 1 + extra];
        for x in buf[offset..].iter_mut().step_by(inc).take(n) {
            *x = rand::thread_rng().gen_range(-1.0..1.0);
        }

        Self { buf, n, layout }
    }

    fn view(&self) -> Result<VectorRef<'_, f32>, BufferError> {
        VectorRef::new(&self.buf, self.n, self.layout.inc, self.layout.offset)
    }

    fn view_mut(&mut self) -> Result<VectorMut<'_, f32>, BufferError> {
        VectorMut::new(&mut self.buf, self.n, self.layout.inc, self.layout.offset)
    }

    /// Calls a `cblas` routine with a pointer to a copy of the vector, and returns the copy.
    fn cblas(&self, call: impl FnOnce(*mut f32)) -> Vec<f32> {
        let mut buf = self.buf.clone();
        call(buf[self.layout.offset..].as_mut_ptr());
        buf
    }

    fn ptr(&self) -> *const f32 {
        self.buf[self.layout.offset..].as_ptr()
    }

    fn inc(&self) -> i32 {
        self.layout.inc as i32
    }
}

/// All unused elements are NaN, to show up in the result if they are read.
struct Matrix {
    buf: Vec<f32>,
    m: usize,
    n: usize,
    layout: Layout,
}

impl Matrix {
    /// Diagonally dominant, for the triangular solves.
    fn random(m: usize, n: usize, layout: Layout) -> Self {
        let Layout { offset, extra, gap, .. } = layout;
        let lda = m + gap;
        let small = 1.0 / m.max(n) as f32;

        let mut buf = vec![f32::NAN; offset + (n - 1) * lda + m + extra];
        for j in 0..n {
            for i in 0..m {
                buf[offset + j * lda + i] = if i == j {
                    rand::thread_rng().gen_range(1.0..2.0)
                } else {
                    rand::thread_rng().gen_range(-small..small)
                };
            }
        }

        Self { buf, m, n, layout }
    }

    fn view(&self) -> Result<MatrixRef<'_, f32>, BufferError> {
        let lda = self.m + self.layout.gap;
        MatrixRef::new(&self.buf, self.m, self.n, lda, self.layout.offset)
    }

    fn view_mut(&mut self) -> Result<MatrixMut<'_, f32>, BufferError> {
        let lda = self.m + self.layout.gap;
        MatrixMut::new(&mut self.buf, self.m, self.n, lda, self.layout.offset)
    }

    /// Calls a `cblas` routine with a pointer to a copy of the matrix, and returns the copy.
    fn cblas(&self, call: impl FnOnce(*mut f32)) -> Vec<f32> {
        let mut buf = self.buf.clone();
        call(buf[self.layout.offset..].as_mut_ptr());
        buf
    }

    fn ptr(&self) -> *const f32 {
        self.buf[self.layout.offset..].as_ptr()
    }

    fn lda(&self) -> i32 {
        (self.m + self.layout.gap) as i32
    }
}

/// The unused elements have to stay NaN.
fn assert_same(coral: &[f32], cblas: &[f32]) {
    let mark = |x: &f32| if x.is_nan() { 1e6 } else { *x };

    let coral: Vec<f32> = coral.iter().map(mark).collect();
    let cblas: Vec<f32> = cblas.iter().map(mark).collect();
    assert_close(&coral, &cblas, RTOL, ATOL);
}

fn cases() -> impl Iterator<Item = (Layout, usize, usize)> {
    let sizes = |&layout| SIZES.iter().map(move |&(m, n)| (layout, m, n));
    LAYOUTS.iter().flat_map(sizes)
}

const LAYOUT: CBLAS_LAYOUT = CBLAS_LAYOUT::CblasColMajor;

const UPLOS: [(CoralTriangular, CBLAS_UPLO); 2] = [
    (CoralTriangular::Upper, CBLAS_UPLO::CblasUpper),
    (CoralTriangular::Lower, CBLAS_UPLO::CblasLower),
];

const OPS: [(CoralTranspose, CBLAS_TRANSPOSE); 2] = [
    (CoralTranspose::NoTrans, CBLAS_TRANSPOSE::CblasNoTrans),
    (CoralTranspose::Trans, CBLAS_TRANSPOSE::CblasTrans),
];

const DIAGS: [(CoralDiagonal, CBLAS_DIAG); 2] = [
    (CoralDiagonal::Unit, CBLAS_DIAG::CblasUnit),
    (CoralDiagonal::NonUnit, CBLAS_DIAG::CblasNonUnit),
];

const SIDES: [(CoralSide, CBLAS_SIDE); 2] = [
    (CoralSide::Left, CBLAS_SIDE::CblasLeft),
    (CoralSide::Right, CBLAS_SIDE::CblasRight),
];

#[test]
fn fused() -> CoralResult {
    for (layout, m, n) in cases() {
        let (rows, cols) = (m as i32, n as i32);
        let mut a = Matrix::random(m, n, layout);

        // saxpyf
        let x = Vector::random(n, layout);
        let mut y = Vector::random(m, layout);
        let expected = y.cblas(|y_ptr| unsafe {
            let op = CBLAS_TRANSPOSE::CblasNoTrans;
            cblas_sgemv(LAYOUT, op, rows, cols, 1.0, a.ptr(), a.lda(), x.ptr(), x.inc(), 1.0, y_ptr, x.inc())
        });
        saxpyf(a.view()?, x.view()?, y.view_mut()?);
        assert_same(&y.buf, &expected);

        // sdotf
        let x = Vector::random(m, layout);
        let mut y = Vector::random(n, layout);
        let expected = y.cblas(|y_ptr| unsafe {
            let op = CBLAS_TRANSPOSE::CblasTrans;
            cblas_sgemv(LAYOUT, op, rows, cols, 1.0, a.ptr(), a.lda(), x.ptr(), x.inc(), 1.0, y_ptr, x.inc())
        });
        sdotf(a.view()?, x.view()?, y.view_mut()?);
        assert_same(&y.buf, &expected);

        // sscalf
        let lda = a.lda();
        let expected = a.cblas(|a_ptr| unsafe {
            for j in 0..cols {
                cblas_sscal(rows, ALPHA, a_ptr.offset((j * lda) as isize), 1);
            }
        });
        sscalf(ALPHA, a.view_mut()?);
        assert_same(&a.buf, &expected);
    }

    Ok(())
}

#[test]
fn general() -> CoralResult {
    for (layout, m, n) in cases() {
        let (rows, cols) = (m as i32, n as i32);
        let mut a = Matrix::random(m, n, layout);

        // sgemv
        for (op, cblas_op) in OPS {
            let (n_x, n_y) = if op.is_transpose() { (m, n) } else { (n, m) };
            let x = Vector::random(n_x, layout);
            let mut y = Vector::random(n_y, layout);

            let expected = y.cblas(|y_ptr| unsafe {
                cblas_sgemv(LAYOUT, cblas_op, rows, cols, ALPHA, a.ptr(), a.lda(), x.ptr(), x.inc(), BETA, y_ptr, x.inc())
            });
            sgemv(op, ALPHA, BETA, a.view()?, x.view()?, y.view_mut()?);
            assert_same(&y.buf, &expected);
        }

        // sger
        let x = Vector::random(m, layout);
        let y = Vector::random(n, layout);
        let lda = a.lda();
        let expected = a.cblas(|a_ptr| unsafe {
            cblas_sger(LAYOUT, rows, cols, ALPHA, x.ptr(), x.inc(), y.ptr(), y.inc(), a_ptr, lda)
        });
        sger(ALPHA, a.view_mut()?, x.view()?, y.view()?);
        assert_same(&a.buf, &expected);
    }

    Ok(())
}

#[test]
fn symmetric() -> CoralResult {
    for (layout, n, _) in cases() {
        for (uplo, cblas_uplo) in UPLOS {
            let order = n as i32;
            let x = Vector::random(n, layout);

            // ssymv
            for alpha in [ALPHA, 0.0] {
                let a = Matrix::random(n, n, layout);
                let mut y = Vector::random(n, layout);
                let expected = y.cblas(|y_ptr| unsafe {
                    cblas_ssymv(LAYOUT, cblas_uplo, order, alpha, a.ptr(), a.lda(), x.ptr(), x.inc(), BETA, y_ptr, x.inc())
                });
                ssymv(uplo, alpha, BETA, a.view()?, x.view()?, y.view_mut()?);
                assert_same(&y.buf, &expected);
            }

            // ssyr
            let mut a = Matrix::random(n, n, layout);
            let lda = a.lda();
            let expected = a.cblas(|a_ptr| unsafe {
                cblas_ssyr(LAYOUT, cblas_uplo, order, ALPHA, x.ptr(), x.inc(), a_ptr, lda)
            });
            ssyr(uplo, ALPHA, a.view_mut()?, x.view()?);
            assert_same(&a.buf, &expected);

            // ssyr2
            let y = Vector::random(n, layout);
            let mut a = Matrix::random(n, n, layout);
            let expected = a.cblas(|a_ptr| unsafe {
                cblas_ssyr2(LAYOUT, cblas_uplo, order, ALPHA, x.ptr(), x.inc(), y.ptr(), y.inc(), a_ptr, lda)
            });
            ssyr2(uplo, ALPHA, a.view_mut()?, x.view()?, y.view()?);
            assert_same(&a.buf, &expected);
        }
    }

    Ok(())
}

#[test]
fn triangular() -> CoralResult {
    for (layout, m, n) in cases() {
        for (uplo, cblas_uplo) in UPLOS {
            for (op, cblas_op) in OPS {
                for (diag, cblas_diag) in DIAGS {
                    let a = Matrix::random(n, n, layout);
                    let order = n as i32;

                    // strmv
                    let mut x = Vector::random(n, layout);
                    let expected = x.cblas(|x_ptr| unsafe {
                        cblas_strmv(LAYOUT, cblas_uplo, cblas_op, cblas_diag, order, a.ptr(), a.lda(), x_ptr, x.inc())
                    });
                    strmv(uplo, op, diag, a.view()?, x.view_mut()?);
                    assert_same(&x.buf, &expected);

                    // strsv
                    let mut x = Vector::random(n, layout);
                    let expected = x.cblas(|x_ptr| unsafe {
                        cblas_strsv(LAYOUT, cblas_uplo, cblas_op, cblas_diag, order, a.ptr(), a.lda(), x_ptr, x.inc())
                    });
                    strsv(uplo, op, diag, a.view()?, x.view_mut()?);
                    assert_same(&x.buf, &expected);

                    // strmm
                    for (side, cblas_side) in SIDES {
                        let dim = if matches!(side, CoralSide::Left) { m } else { n };
                        let a = Matrix::random(dim, dim, layout);
                        let mut b = Matrix::random(m, n, layout);
                        let ldb = b.lda();

                        let expected = b.cblas(|b_ptr| unsafe {
                            cblas_strmm(LAYOUT, cblas_side, cblas_uplo, cblas_op, cblas_diag, m as i32, n as i32, ALPHA, a.ptr(), a.lda(), b_ptr, ldb)
                        });
                        strmm(side, uplo, op, diag, ALPHA, a.view()?, b.view_mut()?);
                        assert_same(&b.buf, &expected);
                    }
                }
            }
        }
    }

    Ok(())
}

#[test]
fn matrix_multiply() -> CoralResult {
    for (layout, m, n) in cases() {
        for k in [1, 9, 40] {
            for (op_a, cblas_op_a) in OPS {
                for (op_b, cblas_op_b) in OPS {
                    let (a_rows, a_cols) = if op_a.is_transpose() { (k, m) } else { (m, k) };
                    let (b_rows, b_cols) = if op_b.is_transpose() { (n, k) } else { (k, n) };
                    let a = Matrix::random(a_rows, a_cols, layout);
                    let b = Matrix::random(b_rows, b_cols, layout);
                    let mut c = Matrix::random(m, n, layout);
                    let ldc = c.lda();

                    let expected = c.cblas(|c_ptr| unsafe {
                        cblas_sgemm(
                            LAYOUT, cblas_op_a, cblas_op_b, m as i32, n as i32, k as i32,
                            ALPHA, a.ptr(), a.lda(), b.ptr(), b.lda(), BETA, c_ptr, ldc,
                        )
                    });
                    sgemm(op_a, op_b, ALPHA, BETA, a.view()?, b.view()?, c.view_mut()?);
                    assert_same(&c.buf, &expected);
                }
            }
        }
    }

    Ok(())
}
