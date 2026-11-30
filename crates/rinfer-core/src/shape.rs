use crate::error::{Result, RinferError};
use serde::{Deserialize, Serialize};
use std::fmt;

pub const MAX_DIMS: usize = 6;

/// Zero-heap-allocation tensor shape supporting up to 6 dimensions.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Shape {
    dims: [usize; MAX_DIMS],
    ndim: u8,
}

impl Shape {
    pub fn new(dims_slice: &[usize]) -> Result<Self> {
        if dims_slice.len() > MAX_DIMS {
            return Err(RinferError::ShapeMismatch(format!(
                "rank {} exceeds MAX_DIMS {}",
                dims_slice.len(),
                MAX_DIMS
            )));
        }
        let mut dims = [1usize; MAX_DIMS];
        for (i, &d) in dims_slice.iter().enumerate() {
            dims[i] = d;
        }
        Ok(Self {
            dims,
            ndim: dims_slice.len() as u8,
        })
    }

    /// Panicking convenience constructor for known small static shapes.
    pub fn from_dims(dims_slice: &[usize]) -> Self {
        Self::new(dims_slice).expect("rank exceeds MAX_DIMS")
    }

    #[inline]
    pub fn scalar() -> Self {
        Self {
            dims: [1; MAX_DIMS],
            ndim: 0,
        }
    }

    #[inline]
    pub fn rank(&self) -> usize {
        self.ndim as usize
    }

    #[inline]
    pub fn as_slice(&self) -> &[usize] {
        &self.dims[..self.ndim as usize]
    }

    #[inline]
    pub fn dim(&self, idx: usize) -> Result<usize> {
        if idx >= self.rank() {
            return Err(RinferError::ShapeMismatch(format!(
                "dimension index {idx} out of bounds for rank {}",
                self.rank()
            )));
        }
        Ok(self.dims[idx])
    }

    #[inline]
    pub fn numel(&self) -> usize {
        if self.ndim == 0 {
            1
        } else {
            self.dims[..self.ndim as usize].iter().product()
        }
    }

    /// Computes standard row-major C-contiguous strides in element units.
    pub fn contiguous_strides(&self) -> Strides {
        let r = self.rank();
        let mut s = [0usize; MAX_DIMS];
        let mut acc = 1usize;
        for i in (0..r).rev() {
            s[i] = acc;
            acc = acc.saturating_mul(self.dims[i]);
        }
        Strides {
            strides: s,
            ndim: self.ndim,
        }
    }

    pub fn broadcast(&self, other: &Shape) -> Result<Shape> {
        let r = self.rank().max(other.rank());
        let mut out = [1usize; MAX_DIMS];
        for i in 0..r {
            let da = if i < self.rank() {
                self.dims[self.rank() - 1 - i]
            } else {
                1
            };
            let db = if i < other.rank() {
                other.dims[other.rank() - 1 - i]
            } else {
                1
            };
            if da != db && da != 1 && db != 1 {
                return Err(RinferError::ShapeMismatch(format!(
                    "cannot broadcast {self} and {other}"
                )));
            }
            out[r - 1 - i] = da.max(db);
        }
        Ok(Shape {
            dims: out,
            ndim: r as u8,
        })
    }
}

impl fmt::Debug for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self.as_slice())
    }
}

impl fmt::Display for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self.as_slice())
    }
}

/// Zero-heap-allocation tensor strides (in element units).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Strides {
    strides: [usize; MAX_DIMS],
    ndim: u8,
}

impl Strides {
    pub fn new(strides_slice: &[usize]) -> Result<Self> {
        if strides_slice.len() > MAX_DIMS {
            return Err(RinferError::ShapeMismatch(format!(
                "strides rank {} exceeds MAX_DIMS {}",
                strides_slice.len(),
                MAX_DIMS
            )));
        }
        let mut strides = [0usize; MAX_DIMS];
        for (i, &s) in strides_slice.iter().enumerate() {
            strides[i] = s;
        }
        Ok(Self {
            strides,
            ndim: strides_slice.len() as u8,
        })
    }

    #[inline]
    pub fn as_slice(&self) -> &[usize] {
        &self.strides[..self.ndim as usize]
    }

    /// Returns true if the strides match standard C-contiguous layout for `shape`.
    pub fn is_contiguous(&self, shape: &Shape) -> bool {
        if self.ndim != shape.ndim {
            return false;
        }
        let expected = shape.contiguous_strides();
        let mut expected_acc = 1usize;
        for i in (0..shape.rank()).rev() {
            let d = shape.dims[i];
            if d > 1 && self.strides[i] != expected.strides[i] {
                return false;
            }
            expected_acc = expected_acc.saturating_mul(d);
        }
        let _ = expected_acc;
        true
    }
}

impl fmt::Debug for Strides {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self.as_slice())
    }
}
