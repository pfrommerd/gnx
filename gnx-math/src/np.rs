//! NumPy-style functions on lazy GNX arrays. Arithmetic uses the same broadcasting
//! and matching-dtype rules as the Rust array operators.
//!
//! ```
//! use gnx_math::{Array, ArrayInfoBuilder, DType, ShapeBuilder, np};
//! let arg = |shape| Array::placeholder(ArrayInfoBuilder::new(shape, DType::F32));
//! let x = arg(ShapeBuilder::fixed([2, 3]));
//! let bias = arg(ShapeBuilder::fixed([3]));
//! let score = np::sum(&np::tanh(&np::add(&x, &bias)), -1);
//! assert_eq!(score.shape(), &ShapeBuilder::fixed([2]));
//! ```

use crate::{Array, lax};
use gnx_base::AsShape;
use gnx_base::ops::signature;
use gnx_expr::LoweringError;

pub use lax::{
    abs, concatenate, convert_element_type as astype, cos, exp, log1p, neg as negative, scalar,
    sin, tanh, try_abs, try_concatenate, try_cos, try_exp, try_log1p, try_neg as try_negative,
    try_sin, try_tanh, zeros,
};

/// Add with right-aligned broadcasting; no implicit dtype promotion.
pub fn try_add(x: &Array, y: &Array) -> Result<Array, LoweringError> {
    x.try_add(y)
}

/// Add with right-aligned broadcasting; panics on incompatible operands.
#[track_caller]
pub fn add(x: &Array, y: &Array) -> Array {
    x + y
}

/// NumPy-style dot product. Scalars multiply; otherwise contract the last
/// axis of `x` with the second-to-last axis of `y` (its only axis for vectors).
/// Other axes are retained independently, not treated as batch dimensions.
pub fn try_dot(x: &Array, y: &Array) -> Result<Array, LoweringError> {
    let lhs_rank = x.shape().rank();
    let rhs_rank = y.shape().rank();
    if lhs_rank == 0 || rhs_rank == 0 {
        return x.try_mul(y);
    }
    lax::try_dot_general(
        x,
        y,
        lax::DotDimensions {
            lhs_contracting: vec![lhs_rank - 1],
            rhs_contracting: vec![rhs_rank.saturating_sub(2)],
            lhs_batch: vec![],
            rhs_batch: vec![],
        },
    )
}

/// See [`try_dot`]. Panics on incompatible operands.
#[track_caller]
pub fn dot(x: &Array, y: &Array) -> Array {
    try_dot(x, y).expect("np::dot")
}

/// Reduction axes. Negative indices count from the end; an empty list is an identity.
pub enum Axes {
    All,
    List(Vec<isize>),
}
/// Reduce every axis, including for rank-zero arrays.
pub const ALL: Axes = Axes::All;
impl From<isize> for Axes {
    fn from(axis: isize) -> Self {
        Self::List(vec![axis])
    }
}
impl<const N: usize> From<[isize; N]> for Axes {
    fn from(axes: [isize; N]) -> Self {
        Self::List(axes.into())
    }
}
impl From<&[isize]> for Axes {
    fn from(axes: &[isize]) -> Self {
        Self::List(axes.into())
    }
}
impl<const N: usize> From<&[isize; N]> for Axes {
    fn from(axes: &[isize; N]) -> Self {
        Self::from(axes.as_slice())
    }
}
impl From<Vec<isize>> for Axes {
    fn from(axes: Vec<isize>) -> Self {
        Self::List(axes)
    }
}

/// Sum over a signed axis, a list of axes, or [`ALL`]. Keeps the input dtype;
/// for boolean arrays this computes logical OR. Duplicate axes are invalid.
pub fn try_sum(x: &Array, axes: impl Into<Axes>) -> Result<Array, LoweringError> {
    let rank = x.shape().rank();
    let axes = match axes.into() {
        Axes::All => (0..rank).collect(),
        Axes::List(list) => {
            let mut axes = Vec::with_capacity(list.len());
            for axis in list {
                let i = if axis < 0 {
                    rank.checked_sub(axis.unsigned_abs())
                } else {
                    Some(axis as usize)
                };
                axes.push(
                    i.filter(|&i| i < rank)
                        .ok_or_else(|| signature("sum axis out of range"))?,
                );
            }
            axes.sort_unstable();
            axes
        }
    };
    lax::try_reduce_sum(x, &axes)
}

/// See [`try_sum`]. Panics on invalid axes or unsupported input.
#[track_caller]
pub fn sum(x: &Array, axes: impl Into<Axes>) -> Array {
    try_sum(x, axes).expect("np::sum")
}

// Subtract the last-axis maximum before exponentiating. Its shape also gives
// the singleton axis needed to broadcast the normalization sum back over x.
fn centered(x: &Array) -> (Array, crate::ShapeBuilder) {
    use crate::DType::*;
    let work = match x.dtype() {
        BF16 | F16 | F32 => F32,
        F64 => F64,
        _ => panic!("softmax requires floating-point input"),
    };
    let x = x.astype(work);
    let (max, _) = lax::top_k(&x, 1);
    let shape = max.shape().to_builder();
    (x - max, shape)
}

/// Numerically stable softmax along the last axis. Half-precision inputs
/// accumulate in F32 and the result has the input dtype.
pub fn softmax(x: &Array) -> Array {
    let (z, shape) = centered(x);
    let e = exp(&z);
    (&e / sum(&e, -1).reshape(shape)).astype(x.dtype())
}

/// Log probabilities along the last axis, computed without taking the log of
/// potentially underflowed softmax probabilities. Returns the input dtype.
pub fn log_softmax(x: &Array) -> Array {
    let (z, shape) = centered(x);
    let s = sum(&exp(&z), -1).reshape(shape);
    let log_sum = gnx_base::invoke_array(
        crate::ops::elementwise::log(),
        &[&s],
        &crate::ArrayInfoBuilder::new(s.shape(), s.dtype()),
    );
    (z - log_sum).astype(x.dtype())
}
