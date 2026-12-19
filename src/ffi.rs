//! Deprecated compatibility re-export shim.
//!
//! Raw-pointer FFI helpers were removed in `0.6.0`. Prefer the top-level
//! modules (`model`, `batch`, `types`, `options`, `error`, `pool`, `cache`).

#![allow(non_snake_case)]

pub use crate::mlbatchmodel::MLBatchModelOutput;
pub use crate::mlmodel::MLModelOutput;
pub use crate::options::ComputePlatform;
