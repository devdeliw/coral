//! Level 3 [`?TRMM`](https://www.netlib.org/lapack/explore-html/dd/dab/group__trmm.html) 
//! routine in single precision. 
//!
//! \\[ 
//! B \leftarrow \alpha \operatorname{op}(A)B \quad \text{or} \quad B \leftarrow \alpha B
//! \operatorname{op}(A), \quad \operatorname{op}(A) \in \{A, A^{T}\}. 
//! \\] 
//!
//! A, B are stored in column-major order. 
//!
//! # Author 
//! Deval Deliwala


use crate::types::{
    CoralDiagonal,
    CoralTranspose,
    CoralTriangular, 
    CoralSide, 
    MatrixMut, 
    MatrixRef
};
use crate::level3::strmm::{
    lln::strmm_lln,
    lun::strmm_lun,
    llt::strmm_llt,
    lut::strmm_lut,
    rln::strmm_rln, 
    run::strmm_run, 
    rlt::strmm_rlt, 
    rut::strmm_rut, 
};


/// General triangular matrix-matrix multiply
/// `B := alpha AB` or `B := alpha BA` 
///
/// # Arguments 
/// * `side`: [CoralSide] - whether to multiply `AB` ([CoralSide::Left]) or `BA` ([CoralSide::Right]).
/// * `uplo`: [CoralTriangular] - whether `A` is upper or lower triangular.
/// * `op_a`: [CoralTranspose] - whether `A` is transpose. 
/// * `diag`: [CoralDiagonal] - whether `A` is unit-diagonal. 
/// * `alpha`: [f32] - scalar for `AB`/`BA`. 
/// * `a`: [MatrixRef] - triangular over [f32]; 
/// * `b`: [MatrixMut] - over [f32]. 
#[inline(always)]
pub fn strmm (
    side: CoralSide,
    uplo: CoralTriangular,
    op_a: CoralTranspose,
    diag: CoralDiagonal,
    alpha: f32,
    a: MatrixRef<'_, f32>,
    mut b: MatrixMut<'_, f32>,
) {
    let a_t = op_a.is_transpose();

    let (m, n) = (b.n_rows(), b.n_cols());
    let dim = match side {
        CoralSide::Left  => m,
        CoralSide::Right => n,
    };

    debug_assert_eq!(
        a.n_rows(),
        dim,
        "strmm: A must be {} x {}; rows mismatch",
        dim,
        dim
    );
    debug_assert_eq!(
        a.n_cols(),
        dim,
        "strmm: A must be {} x {}; cols mismatch",
        dim,
        dim
    );

    let lda = a.lda();
    let ldb = b.lda();

    if m == 0 || n == 0 {
        return;
    }

    let boff = b.offset();
    let a_data = &a.as_slice()[a.offset()..];
    let b_data = &mut b.as_slice_mut()[boff..];

    match side { 
        CoralSide::Left => {
            match (uplo, a_t) {
                (CoralTriangular::Lower, false) => {
                    strmm_lln(m, n, alpha, a_data, lda, diag, b_data, ldb);
                }
                (CoralTriangular::Upper, false) => {
                    strmm_lun(m, n, alpha, a_data, lda, diag, b_data, ldb);
                }
                (CoralTriangular::Lower, true) => {
                    strmm_llt(m, n, alpha, a_data, lda, diag, b_data, ldb);
                }
                (CoralTriangular::Upper, true) => {
                    strmm_lut(m, n, alpha, a_data, lda, diag, b_data, ldb);
                }
            }
        }, 
        CoralSide::Right => {
            match (uplo, a_t) {
                (CoralTriangular::Lower, false) => {
                    strmm_rln(m, n, alpha, a_data, lda, diag, b_data, ldb);
                }
                (CoralTriangular::Upper, false) => {
                    strmm_run(m, n, alpha, a_data, lda, diag, b_data, ldb);
                }
                (CoralTriangular::Lower, true) => {
                    strmm_rlt(m, n, alpha, a_data, lda, diag, b_data, ldb);
                }
                (CoralTriangular::Upper, true) => {
                    strmm_rut(m, n, alpha, a_data, lda, diag, b_data, ldb);
                }
            }
        }
    }
}

