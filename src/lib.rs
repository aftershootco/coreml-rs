// `CoreMLError` intentionally carries the model state so a failed load can be
// inspected or retried; boxing that would change the public API, so the
// large-error lint does not apply here.
#![allow(clippy::result_large_err)]

#[cfg(not(target_os = "macos"))]
compile_error!("coreml-rs only supports macOS");

pub mod error;
pub mod ffi;
pub mod mlarray;
pub mod mlbatchmodel;
pub mod mlmodel;
pub mod options;

// re-exports
pub use options::{
    BatchErrorPolicy, CacheConfig, ComputePlatform, FallbackPolicy, ModelOptions, PredictOptions,
    ReshapeFrequency, SpecializationStrategy,
};
pub use mlmodel::{CoreMLModelOptions, CoreMLModelWithState};
