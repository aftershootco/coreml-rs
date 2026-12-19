#[cfg(not(target_os = "macos"))]
compile_error!("coreml-rs only supports macOS");

pub(crate) mod sys;

pub mod batch;
#[cfg(feature = "cache")]
pub mod cache;
pub mod error;
#[deprecated(
    note = "raw-pointer FFI helpers were removed in 0.6.0; use top-level modules (`model`, `batch`, `types`, `options`, `error`, `pool`, `cache`)"
)]
pub mod ffi;
pub mod mlarray;
pub mod mlbatchmodel;
pub mod mlmodel;
pub mod model;
pub mod options;
pub mod pool;
pub mod types;

// re-exports
pub use batch::BatchDataSource;
#[cfg(feature = "cache")]
pub use cache::{CompiledCache, CACHE_SCHEMA_VERSION};
pub use error::{
    CoreMLError, CoreMLLoadError, LoadFailure, LoadSource, MLModelErrorCode, NativeCoreMLError,
    TimeoutError,
};
pub use mlarray::{MLArray, MLArrayTypeError, MLDataType};
pub use mlmodel::{CoreMLModelOptions, CoreMLModelWithState};
pub use model::{BackedPredictOutput, CoreMLModel, ModelState};
pub use options::{
    BatchErrorPolicy, CacheConfig, CacheKeyMode, ComputePlatform, FallbackPolicy, ModelOptions,
    PredictOptions, ReshapeFrequency, SpecializationStrategy,
};
pub use pool::{BufferPool, ModelLease, ModelPool, OutputBuffers, PageAlignedBuffer};
pub use sys::compute::{
    ComputeDeviceInfo, ComputeDeviceKind, ComputePlanSummary, ModelStructureSummary,
};
pub use types::{
    ClassLabel, DictionaryConstraint, FeatureDict, FeatureKind, FeatureMap, FeatureSequence,
    FeatureSpec, FeatureType, FeatureValue, ImageConstraint, ModelDescription, PixelBuffer,
    PixelFormat, SequenceConstraint, ShapeConstraint, StateConstraint, StateSpec, SurfaceBuffer,
    TensorInfo,
};
