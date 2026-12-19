## coreml-rs

`coreml-rs` provides Rust bindings for Apple's Core ML framework directly over Objective-C via [`objc2`](https://crates.io/crates/objc2) and [`objc2-core-ml`](https://crates.io/crates/objc2-core-ml). There is **no Swift runtime dependency and no Swift toolchain requirement**.

### Requirements

- macOS 13+ for standard loading and async compilation (`compileModelAtURL:completionHandler:`).
- macOS 14+ for async predictions with timeout (`predict_with_timeout`) and compute-device probing (`all_compute_devices` / `available_compute_devices`).
- macOS 14.4+ for `MLOptimizationHints` (`reshape_frequency`), `MLComputePlan`, and `MLModelStructure`.
- macOS 15+ for in-memory `.mlpackage` loading (`load_package` / `load_package_dir`), multi-function selection (`function_name`, `inspect_asset`), `specialization_strategy`, and stateful inference (`MLState` via `ModelState`).
- macOS 26+ for native `i8` `MLMultiArray` tensors and `SurfaceBuffer::new_i8`.

### Features in `0.6.0`

- **Immutable, thread-safe `CoreMLModel` (`Send + Sync`)**: Predictions take `&self`, enabling concurrent inference over a shared `Arc<CoreMLModel>` or bounded `ModelPool`.
- **Full Core ML types**: `MLArray` supports `f64`, `f32`, `f16` (`half::f16`), `i32`, and `i8` (macOS 26+), with explicit `to_f32_array()` / `into_f32_widening()` helpers and zero `transmute`. `FeatureValue` also covers `PixelBuffer` (BGRA/ARGB/Gray8), `SurfaceBuffer` (IOSurface-backed `MLMultiArray`), `Int64`, `Double`, `String`, `Dictionary`, and `Sequence`.
- **Dynamic batching & resilience**: Custom Objective-C `MLBatchProvider`, empty/sparse validation, optional dynamic-batch stacking (`prefer_stacked_batch`) for `Ranges`/`Enumerated` axis 0, and `BatchErrorPolicy` (`FailFast`, `RetryIndividually`, `ChunkAndRetry`).
- **Zero-copy reusable buffers**: `PageAlignedBuffer`, `BufferPool`, and `OutputBuffers` with `verify_backing` inside `getBytesWithHandler:`.
- **Persistent compiled cache (`cache` feature, default)**: Atomic, `flock`-locked `CompiledCache` keyed by schema version, model SHA-256, architecture, OS build version, and compile options. Caller-owned `.mlmodelc` bundles passed to `load_compiled` are never copied, modified, or cached.
- **Compute units & fallback**: `ComputePlatform::{Cpu, CpuAndGpu, CpuAndANE, All}` and `FallbackPolicy::Ordered`.
- **Rich diagnostics**: Full `NSError` chain (`domain`, `code`, `MLModelErrorCode`, `failure_reason`, `recovery_suggestion`, `debug_description`, recursive `underlying_errors`).
- **Optional Cargo features**: `cache` (default), `metal` (`preferred_metal_device`), `tracing` (downgrade/fallback warnings).

### Usage

#### Single Inference

```rust
use coreml_rs::{
    ComputePlatform, CoreMLModel, FeatureMap, FeatureValue, ModelOptions, PredictOptions,
};
use ndarray::Array4;

pub fn main() {
    let bytes = std::fs::read("./demo/model_3.mlmodel").unwrap();
    let opts = ModelOptions {
        compute_platform: ComputePlatform::All,
        ..Default::default()
    };
    let model = CoreMLModel::load_bytes(bytes, &opts).unwrap();

    let mut inputs = FeatureMap::new();
    inputs.insert(
        "image".into(),
        FeatureValue::MultiArray(Array4::<f32>::ones((1, 3, 512, 512)).into_dyn().into()),
    );

    let outputs = model.predict(&inputs, &PredictOptions::default()).unwrap();
    let _ = outputs;
}
```

#### Loading Apple-Encrypted Compiled Models

Pass the encrypted `.mlmodelc` directory to `CoreMLModel::load_compiled` (or compat `CoreMLModelWithState::new_compiled` / `CoreMLBatchModelWithState::new_compiled`). Core ML handles decryption and key retrieval for the authorized host app; the directory stays caller-owned and unmodified across reload.

#### Batch Inference & Dynamic Stacking

See [examples/batch.rs](examples/batch.rs) and [examples/zip.rs](examples/zip.rs).

#### Stateful & Multi-Function Models (macOS 15+)

- Select a function with `ModelOptions { function_name: Some("triple".into()), ..Default::default() }` or inspect available names via `CoreMLModel::inspect_asset(path)`.
- Allocate a `ModelState` (`Send`, `!Sync`) with `model.new_state()` and pass `&mut state` to `model.predict_stateful(&inputs, &mut state, &opts)`.

### Compatibility Wrappers

`CoreMLModelWithState` and `CoreMLBatchModelWithState` remain available as thin wrappers over `CoreMLModel`. `load()` now returns `CoreMLLoadError<Self>` with a boxed model handle so `CoreMLError` stays small. Raw-pointer helpers under `coreml_rs::ffi` were removed in `0.6.0` (the module remains as a deprecated re-export shim).

### Testing Encrypted Model Loading

Set `COREML_ENCRYPTED_MODEL`, `COREML_INPUT_DIR`, and `COREML_BASELINE_DIR`, build `cargo test --test load --no-run`, sign the binary with the required entitlements, and run:

```sh
"$TEST_EXECUTABLE" --ignored --exact encrypted_model_matches_external_baselines_after_reload
```
