// `CoreMLError` intentionally carries the model state so a failed load can be
// inspected or retried; boxing that would change the public API, so the
// large-error lint does not apply here.
#![allow(clippy::result_large_err)]

#[cfg(not(target_os = "macos"))]
compile_error!("coreml-rs only supports macOS");

#[allow(dead_code)] // Consumed incrementally by Commits 3-5; removed in Commit 5.
pub(crate) mod sys;

#[cfg(feature = "cache")]
pub mod cache;
pub mod error;
pub mod ffi;
pub mod mlarray;
pub mod mlbatchmodel;
pub mod mlmodel;
pub mod options;
pub mod types;

// re-exports
#[cfg(feature = "cache")]
pub use cache::{CompiledCache, CACHE_SCHEMA_VERSION};
pub use mlarray::{MLArray, MLArrayTypeError, MLDataType};
pub use mlmodel::{CoreMLModelOptions, CoreMLModelWithState};
pub use options::{
    BatchErrorPolicy, CacheConfig, ComputePlatform, FallbackPolicy, ModelOptions, PredictOptions,
    ReshapeFrequency, SpecializationStrategy,
};
pub use sys::compute::{
    ComputeDeviceInfo, ComputeDeviceKind, ComputePlanSummary, ModelStructureSummary,
};
pub use types::{
    ClassLabel, DictionaryConstraint, FeatureDict, FeatureKind, FeatureMap, FeatureSequence,
    FeatureSpec, FeatureType, FeatureValue, ImageConstraint, ModelDescription, PixelBuffer,
    PixelFormat, SequenceConstraint, ShapeConstraint, StateConstraint, StateSpec, SurfaceBuffer,
    TensorInfo,
};
