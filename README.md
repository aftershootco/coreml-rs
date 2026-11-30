## coreml-rs

`coreml-rs` is an experimental Rust library providing bindings for Apple's Core ML framework.
Core ML is Apple's machine learning framework for integrating machine learning models into macOS applications.

The crate talks to the Objective-C framework directly through [`objc2`](https://crates.io/crates/objc2) and
[`objc2-core-ml`](https://crates.io/crates/objc2-core-ml). There is **no Swift runtime dependency and no Swift
toolchain requirement**: building needs only a Rust toolchain and the macOS SDK, and the resulting binary links
only system frameworks.

### Requirements

- macOS 13 or newer for standard loading and async compilation (`compileModelAtURL:completionHandler:`).
- macOS 15 or newer for in-memory `.mlpackage` loading (`from_package` / `from_package_dir`).
- The macOS SDK with the CoreML framework.

> Earlier versions linked a Swift static library and required `libswift_Concurrency.dylib` (and, on Intel, a
> correctly deployed Swift runtime). That is no longer the case.

## Status

This project is currently work in progress.
The primary goal is to enable Rust developers to utilize Core ML models within their applications, leveraging Rust's performance and safety features for the rest of the ML infrastructure.

## Roadmap

- Cleanup & fix bugs with the types and allow more input formats.
- Build zerocopy types for more efficiently passing inputs and outputs.
- Provide more configuration options for models.

## Features

- **Model Loading**: Load Core ML models into Rust applications, either from disk or from an in-memory buffer.
- **Inference**: Perform inference using loaded models, with caller-owned output buffers (zero copy).
- **Data Handling**: Single-prediction `f32`, `f16` (via `half::f16`), and `i32` tensor inputs with `f32` and `f16` outputs. Batch prediction is currently `f32`-only.
- **Compute Units**: `Cpu`, `CpuAndGpu` (default), `CpuAndANE`, and `All`.

## Installation

To include `coreml-rs` in your project, add the following to your `Cargo.toml` dependencies:
```toml
[dependencies]
coreml-rs = { git = "https://github.com/aftershootco/coreml-rs" }
```

## Usage

### Simple Inference

Load a Core ML model from a `.mlmodel` file and perform a single inference:

```rust
use coreml_rs::{ComputePlatform, CoreMLModelOptions, CoreMLModelWithState};
use ndarray::{Array, Array4};

pub fn main() {
    let file = std::fs::read("./demo/model_3.mlmodel").unwrap();

    let model_options = CoreMLModelOptions {
        compute_platform: ComputePlatform::CpuAndANE,
    };

    let mut model = CoreMLModelWithState::from_buf(file, model_options)
        .load()
        .unwrap();

    let mut input = Array4::<f32>::zeros((1, 3, 512, 512));
    input.fill(1.0f32);

    model
        .add_input("image", input.into_dyn())
        .expect("failed to add input feature `image` to the model");

    let output = model.predict().unwrap();
    for (_name, value) in output.outputs {
        let _output: Array<f32, _> = value.try_extract_to_tensor().unwrap();
    }

    // Use output as needed
}
```

`CoreMLModelWithState::new` accepts a `.mlmodel`/`.mlpackage` that is compiled on load, and
`CoreMLModelWithState::new_compiled` accepts an already compiled `.mlmodelc`. Use
`CoreMLModelWithState::compile_to(package, dest)` to export an unencrypted compiled artifact for
development. Use an Xcode-encrypted artifact when shipping a confidential model.

### Loading Apple-encrypted models

Pass the encrypted `.mlmodelc` directory to `CoreMLModelWithState::new_compiled`
or `CoreMLBatchModelWithState::new_compiled`, then call `load()`. Core ML handles
decryption and any key retrieval for the authorized host app. The crate passes the
compiled URL directly to Core ML and waits for the result. The directory stays caller-owned
through unload and reload. An unsuccessful load returns the Core ML error domain,
code, and description along with the unloaded model so the caller can retry.

Use Xcode to produce the encrypted compiled model. Use a host app signed and
provisioned for that model's key.
[Apple's Core ML model encryption documentation](https://developer.apple.com/documentation/coreml/encrypting-a-model-in-your-app?language=objc)

### Batch Inference

Batch prediction uses `CoreMLBatchModelWithState`:

```rust
use coreml_rs::{mlbatchmodel::CoreMLBatchModelWithState, ComputePlatform, CoreMLModelOptions};
use ndarray::{Array, Array4};

pub fn main() {
    let file = std::fs::read("./demo/model_3.mlmodel").unwrap();

    let model_options = CoreMLModelOptions {
        compute_platform: ComputePlatform::CpuAndANE,
    };

    let mut model = CoreMLBatchModelWithState::from_buf(file, model_options)
        .load()
        .unwrap();

    let mut input = Array4::<f32>::zeros((1, 3, 512, 512));
    input.fill(1.0f32);

    // Add one input per batch element.
    for index in 0..10 {
        model
            .add_input("image", input.clone().into_dyn(), index)
            .unwrap();
    }

    let output = model.predict().unwrap();
    for element in output.outputs {
        for (_name, value) in element {
            let _output: Array<f32, _> = value.try_extract_to_tensor().unwrap();
        }
    }
}
```

### Loading from a ZIP archive

The [ZIP example](examples/zip.rs) reads the model specification and weight blobs
from the archive in memory and passes them to `CoreMLModelWithState::from_package`.
It expects a standard `model.mlpackage` layout and requires macOS 15 or newer.

### Memory Management

Unload and reload models to manage memory usage. For models loaded from a buffer,
`unload()` releases the native model and keeps its original source bytes in memory.
Replace calls to the removed `unload_to_disk()` with `unload()` and omit
`cache_dir` from `CoreMLModelOptions`.

```rust
use coreml_rs::{ComputePlatform, CoreMLModelOptions, CoreMLModelWithState};
use ndarray::Array4;

pub fn main() {
    let file = std::fs::read("./demo/model_3.mlmodel").unwrap();

    let model_options = CoreMLModelOptions {
        compute_platform: ComputePlatform::CpuAndANE,
    };

    let mut model = CoreMLModelWithState::from_buf(file, model_options)
        .load()
        .unwrap();

    let mut input = Array4::<f32>::zeros((1, 3, 512, 512));
    input.fill(1.0f32);

    model
        .add_input("image", input.clone().into_dyn())
        .expect("failed to add input feature `image` to the model");

    let _ = model.predict().unwrap();

    // Unload model to free memory
    let unloaded_model = model.unload().unwrap();

    // Later, reload the model (recreates the asset and recompiles from the retained specification bytes)
    let mut model = unloaded_model.load().unwrap();

    // Add input again and predict
    model
        .add_input("image", input.into_dyn())
        .expect("failed to add input feature `image` to the model");

    let _ = model.predict().unwrap();

    // Use output as needed
}
```

**Note**: These examples assume specific model inputs/outputs. Adjust based on your model's specifications.

## Testing encrypted model loading

The opt-in regression test compares f32 predictions before and after a reload and
checks that the compiled model directory and its file contents stay intact.
Set the following environment variables with your model and known-good test data.

- `COREML_ENCRYPTED_MODEL` points to the encrypted `.mlmodelc` directory.
- `COREML_INPUT_DIR` contains one little-endian f32 file per input tensor.
- `COREML_BASELINE_DIR` contains one little-endian f32 file per expected output tensor.

Name each tensor file `<feature-name>.f32` and replace any `/` in the feature name
with `_`. The test uses a per-value tolerance of `0.001 + 0.001 * abs(expected)`.

Build the test with `cargo test --test load --no-run`. Sign the emitted executable
with the identity and any entitlements or provisioning required for the model.
Then run the signed executable directly.

```sh
"$TEST_EXECUTABLE" --ignored --exact encrypted_model_matches_external_baselines_after_reload
```

## Contributing

Contributions are welcome!
If you have experience with Core ML and Rust, consider helping to advance this project.
