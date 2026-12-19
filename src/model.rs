use std::cell::Cell;
use std::fmt;
use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::time::Duration;

use objc2::rc::Retained;
use objc2_core_ml::{MLModel, MLState};
use objc2_foundation::NSData;

use crate::batch::{run_batch_partial, run_batch_with_policy};
use crate::error::{CoreMLError, LoadSource};
use crate::options::{ComputePlatform, FallbackPolicy, ModelOptions, PredictOptions};
use crate::pool::OutputBuffers;
use crate::sys::availability::with_pool;
use crate::sys::compile::{compile_and_persist, compile_model};
use crate::sys::compute::{
    all_compute_devices as sys_all_compute_devices,
    available_compute_devices as sys_available_compute_devices, load_compute_plan,
    load_model_structure, ComputeDeviceInfo, ComputePlanSummary, ModelStructureSummary,
};
use crate::sys::model::{
    asset_from_package, asset_from_spec_bytes, build_model_configuration, compiled_url,
    describe_model, inspect_asset_functions, load_model_from_asset, load_model_from_url,
    new_state as sys_new_state, predict_sync, predict_with_timeout as sys_predict_with_timeout,
    read_package_dir, validate_compiled_dir,
};
use crate::sys::url::path_to_file_url;
use crate::types::{FeatureMap, ModelDescription};

/// Mutable inference state for stateful Core ML models (macOS 15+).
///
/// `MLState` is `Send` but intentionally `!Sync`: Apple's `MLState.h` forbids
/// concurrent prediction calls sharing the same `MLState` instance.
pub struct ModelState {
    inner: Retained<MLState>,
    _not_sync: PhantomData<Cell<()>>,
}

// SAFETY: ownership may move between threads, while `!Sync` prevents concurrent
// shared access.
unsafe impl Send for ModelState {}

impl fmt::Debug for ModelState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ModelState").finish()
    }
}

/// Immutable, thread-safe Core ML model handle (`Send + Sync`).
///
/// Predictions take `&self`, so a single `Arc<CoreMLModel>` can serve multiple
/// threads concurrently without locking.
pub struct CoreMLModel {
    model: Retained<MLModel>,
    /// Retained source `NSData` for in-memory specifications/packages so lazy
    /// asset loading stays valid for the lifetime of the model.
    _asset_data: Vec<Retained<NSData>>,
    compiled_path: Option<PathBuf>,
    description: ModelDescription,
    active_platform: ComputePlatform,
    fallback_order: Vec<ComputePlatform>,
    retry_on_predict: bool,
}

// SAFETY: Apple documents `MLModel` as safe for concurrent `predictionFromFeatures:`
// calls, and all metadata fields stored on `CoreMLModel` are immutable after init.
unsafe impl Send for CoreMLModel {}
unsafe impl Sync for CoreMLModel {}

impl fmt::Debug for CoreMLModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CoreMLModel")
            .field("active_platform", &self.active_platform)
            .field("compiled_path", &self.compiled_path)
            .field("inputs", &self.description.inputs.keys().collect::<Vec<_>>())
            .field(
                "outputs",
                &self.description.outputs.keys().collect::<Vec<_>>(),
            )
            .finish()
    }
}

impl CoreMLModel {
    /// Loads a caller-owned `.mlmodelc` directory directly without modifying,
    /// copying, or caching it. Supports Apple-encrypted models when the host app
    /// is authorized.
    pub fn load_compiled(path: impl AsRef<Path>, opts: &ModelOptions) -> Result<Self, CoreMLError> {
        let path = path.as_ref();
        validate_compiled_dir(path)?;
        let source_info = LoadSource::CompiledPath(path.to_path_buf());
        let (model, active_platform) = load_with_fallback(opts, |platform| {
            with_pool(|| {
                let url = path_to_file_url(path, true)?;
                let config = build_model_configuration(opts, platform)?;
                load_model_from_url(&url, &config, opts.load_timeout, source_info.clone())
            })
        })?;
        let description = describe_model(&model, Some(path));
        Ok(Self::finish(
            model,
            Vec::new(),
            Some(path.to_path_buf()),
            description,
            active_platform,
            opts,
        ))
    }

    /// Loads a caller-owned `.mlmodelc` from an explicit `file://` URL.
    pub fn load_compiled_url(url_str: &str, opts: &ModelOptions) -> Result<Self, CoreMLError> {
        let ns_url = compiled_url(url_str)?;
        let path_buf = crate::sys::url::url_to_pathbuf(&ns_url);
        let source_info = LoadSource::CompiledPath(path_buf.clone());
        let (model, active_platform) = load_with_fallback(opts, |platform| {
            with_pool(|| {
                let config = build_model_configuration(opts, platform)?;
                load_model_from_url(&ns_url, &config, opts.load_timeout, source_info.clone())
            })
        })?;
        let description = describe_model(&model, path_buf.is_dir().then_some(path_buf.as_path()));
        Ok(Self::finish(
            model,
            Vec::new(),
            path_buf.is_dir().then_some(path_buf),
            description,
            active_platform,
            opts,
        ))
    }

    /// Compiles and loads a `.mlmodel` or `.mlpackage` from disk, consulting
    /// `opts.cache` when configured.
    pub fn load_path(path: impl AsRef<Path>, opts: &ModelOptions) -> Result<Self, CoreMLError> {
        let path = path.as_ref();
        if path.extension().and_then(|e| e.to_str()) == Some("mlmodelc") {
            return Self::load_compiled(path, opts);
        }
        let compiled_path = resolve_or_compile_path(path, opts)?;
        let source_info = LoadSource::ModelPath(path.to_path_buf());
        let (model, active_platform) = load_with_fallback(opts, |platform| {
            with_pool(|| {
                let url = path_to_file_url(&compiled_path, true)?;
                let config = build_model_configuration(opts, platform)?;
                load_model_from_url(&url, &config, opts.load_timeout, source_info.clone())
            })
        })?;
        let description = describe_model(&model, Some(&compiled_path));
        Ok(Self::finish(
            model,
            Vec::new(),
            Some(compiled_path),
            description,
            active_platform,
            opts,
        ))
    }

    /// Loads a model from in-memory `.mlmodel` specification bytes.
    pub fn load_bytes(bytes: Vec<u8>, opts: &ModelOptions) -> Result<Self, CoreMLError> {
        let source_info = LoadSource::Buffer { len: bytes.len() };
        let (asset, keep_alive) = with_pool(|| {
            asset_from_spec_bytes(bytes).map_err(|error| {
                CoreMLError::Load(Box::new(crate::error::LoadFailure {
                    error: *error,
                    source_info: source_info.clone(),
                }))
            })
        })?;
        let (model, active_platform) = load_with_fallback(opts, |platform| {
            with_pool(|| {
                let config = build_model_configuration(opts, platform)?;
                load_model_from_asset(&asset, &config, opts.load_timeout, source_info.clone())
            })
        })?;
        let description = describe_model(&model, None);
        Ok(Self::finish(
            model,
            keep_alive,
            None,
            description,
            active_platform,
            opts,
        ))
    }

    /// Loads an in-memory `.mlpackage` (macOS 15+).
    pub fn load_package(
        spec: Vec<u8>,
        blobs: Vec<(String, Vec<u8>)>,
        opts: &ModelOptions,
    ) -> Result<Self, CoreMLError> {
        let source_info = LoadSource::Package {
            spec_len: spec.len(),
            blob_count: blobs.len(),
        };
        let (asset, keep_alive) = with_pool(|| asset_from_package(spec, blobs))?;
        let (model, active_platform) = load_with_fallback(opts, |platform| {
            with_pool(|| {
                let config = build_model_configuration(opts, platform)?;
                load_model_from_asset(&asset, &config, opts.load_timeout, source_info.clone())
            })
        })?;
        let description = describe_model(&model, None);
        Ok(Self::finish(
            model,
            keep_alive,
            None,
            description,
            active_platform,
            opts,
        ))
    }

    /// Reads a `.mlpackage` directory into memory and loads it (macOS 15+).
    pub fn load_package_dir(
        package: impl AsRef<Path>,
        opts: &ModelOptions,
    ) -> Result<Self, CoreMLError> {
        let (spec, blobs) = read_package_dir(package.as_ref())?;
        Self::load_package(spec, blobs, opts)
    }

    /// Compiles a `.mlmodel` or `.mlpackage` to an unencrypted `.mlmodelc` at
    /// `dest`.
    pub fn compile_to(package: impl AsRef<Path>, dest: impl AsRef<Path>) -> Result<(), CoreMLError> {
        compile_and_persist(package.as_ref(), dest.as_ref(), None).map_err(CoreMLError::Native)
    }

    /// Lists function names exposed by a compiled `.mlmodelc` asset (macOS 15+).
    pub fn inspect_asset(compiled_path: impl AsRef<Path>) -> Result<Vec<String>, CoreMLError> {
        inspect_asset_functions(compiled_path.as_ref(), Some(Duration::from_secs(10)))
    }

    pub fn description(&self) -> &ModelDescription {
        &self.description
    }

    pub fn active_compute_units(&self) -> ComputePlatform {
        self.active_platform
    }

    pub fn compiled_path(&self) -> Option<&Path> {
        self.compiled_path.as_deref()
    }

    pub fn predict(
        &self,
        inputs: &FeatureMap,
        opts: &PredictOptions,
    ) -> Result<FeatureMap, CoreMLError> {
        if let Some(timeout) = opts.timeout {
            return self.predict_with_timeout(inputs, timeout, opts);
        }
        predict_sync(&self.model, &self.description, inputs, None, None, opts)
    }

    pub fn predict_with_buffers(
        &self,
        inputs: &FeatureMap,
        buffers: &mut OutputBuffers,
        opts: &PredictOptions,
    ) -> Result<FeatureMap, CoreMLError> {
        predict_sync(
            &self.model,
            &self.description,
            inputs,
            Some(buffers),
            None,
            opts,
        )
    }

    /// Runs an async prediction bounded by `timeout` (macOS 14+).
    ///
    /// Note: Core ML cannot forcibly abort an already-running prediction; on
    /// timeout this returns `Err(CoreMLError::Timeout(_))` while keeping input
    /// buffers alive in the completion handler so no use-after-free occurs.
    pub fn predict_with_timeout(
        &self,
        inputs: &FeatureMap,
        timeout: Duration,
        _opts: &PredictOptions,
    ) -> Result<FeatureMap, CoreMLError> {
        sys_predict_with_timeout(&self.model, inputs, timeout)
    }

    pub fn predict_batch(
        &self,
        items: &[FeatureMap],
        opts: &PredictOptions,
    ) -> Result<Vec<FeatureMap>, CoreMLError> {
        run_batch_with_policy(&self.model, &self.description, items, opts)
    }

    pub fn predict_batch_partial(
        &self,
        items: &[FeatureMap],
        opts: &PredictOptions,
    ) -> Vec<Result<FeatureMap, CoreMLError>> {
        run_batch_partial(&self.model, items, opts)
    }

    /// Allocates a new mutable state buffer for stateful models (macOS 15+).
    pub fn new_state(&self) -> Result<ModelState, CoreMLError> {
        let inner = sys_new_state(&self.model)?;
        Ok(ModelState {
            inner,
            _not_sync: PhantomData,
        })
    }

    /// Runs a stateful prediction, updating `state` exclusively (macOS 15+).
    pub fn predict_stateful(
        &self,
        inputs: &FeatureMap,
        state: &mut ModelState,
        opts: &PredictOptions,
    ) -> Result<FeatureMap, CoreMLError> {
        predict_sync(
            &self.model,
            &self.description,
            inputs,
            None,
            Some(&state.inner),
            opts,
        )
    }

    /// Loads `MLModelStructure` for this model's compiled bundle (macOS 14.4+).
    pub fn model_structure(&self) -> Result<ModelStructureSummary, CoreMLError> {
        let path = self.compiled_path.as_deref().ok_or_else(|| {
            CoreMLError::UnsupportedFeature(
                "model_structure requires a compiled .mlmodelc path".into(),
            )
        })?;
        load_model_structure(path, Some(Duration::from_secs(10))).map_err(CoreMLError::Native)
    }

    /// Loads `MLComputePlan` for this model's compiled bundle (macOS 14.4+).
    pub fn compute_plan(&self, opts: &ModelOptions) -> Result<ComputePlanSummary, CoreMLError> {
        let path = self.compiled_path.as_deref().ok_or_else(|| {
            CoreMLError::UnsupportedFeature(
                "compute_plan requires a compiled .mlmodelc path".into(),
            )
        })?;
        let config = build_model_configuration(opts, self.active_platform)?;
        load_compute_plan(path, &config, Some(Duration::from_secs(10))).map_err(CoreMLError::Native)
    }

    /// Returns all compute devices reported by Core ML (macOS 14+).
    pub fn all_compute_devices() -> Result<Vec<ComputeDeviceInfo>, CoreMLError> {
        sys_all_compute_devices().map_err(CoreMLError::UnsupportedFeature)
    }

    /// Returns compute devices available to `MLModel` instances (macOS 14+).
    pub fn available_compute_devices() -> Result<Vec<ComputeDeviceInfo>, CoreMLError> {
        sys_available_compute_devices().map_err(CoreMLError::UnsupportedFeature)
    }

    #[allow(dead_code)] // Reserved for predict fallback policy extensions.
    pub fn fallback_order(&self) -> &[ComputePlatform] {
        &self.fallback_order
    }

    #[allow(dead_code)]
    pub fn retries_on_predict(&self) -> bool {
        self.retry_on_predict
    }

    fn finish(
        model: Retained<MLModel>,
        asset_data: Vec<Retained<NSData>>,
        compiled_path: Option<PathBuf>,
        description: ModelDescription,
        active_platform: ComputePlatform,
        opts: &ModelOptions,
    ) -> Self {
        let (fallback_order, retry_on_predict) = match &opts.fallback_policy {
            FallbackPolicy::None => (Vec::new(), false),
            FallbackPolicy::Ordered {
                order,
                retry_on_predict,
            } => (order.clone(), *retry_on_predict),
        };
        Self {
            model,
            _asset_data: asset_data,
            compiled_path,
            description,
            active_platform,
            fallback_order,
            retry_on_predict,
        }
    }
}

fn load_with_fallback(
    opts: &ModelOptions,
    mut loader: impl FnMut(ComputePlatform) -> Result<Retained<MLModel>, CoreMLError>,
) -> Result<(Retained<MLModel>, ComputePlatform), CoreMLError> {
    let platforms: Vec<ComputePlatform> = match &opts.fallback_policy {
        FallbackPolicy::None => vec![opts.compute_platform],
        FallbackPolicy::Ordered { order, .. } if order.is_empty() => vec![opts.compute_platform],
        FallbackPolicy::Ordered { order, .. } => order.clone(),
    };
    let mut last_err = None;
    for (index, &platform) in platforms.iter().enumerate() {
        match loader(platform) {
            Ok(model) => {
                if index > 0 {
                    #[cfg(feature = "tracing")]
                    tracing::warn!(
                        preferred = ?platforms[0],
                        active = ?platform,
                        "Core ML model load downgraded compute platform"
                    );
                }
                return Ok((model, platform));
            }
            Err(err) => {
                last_err = Some(err);
            }
        }
    }
    Err(last_err.expect("platforms is non-empty"))
}

fn resolve_or_compile_path(path: &Path, opts: &ModelOptions) -> Result<PathBuf, CoreMLError> {
    #[cfg(feature = "cache")]
    if let Some(cache_cfg) = &opts.cache {
        let cache = crate::cache::CompiledCache::new(cache_cfg);
        let model_hash = crate::cache::CompiledCache::hash_path(path)?;
        return cache
            .get_or_compile(&model_hash, opts, |dest| {
                compile_and_persist(path, dest, opts.load_timeout)?;
                Ok::<PathBuf, CoreMLError>(dest.to_path_buf())
            })
            .map_err(|err| match err {
                crate::cache::CacheError::Io(io_err) => CoreMLError::Io(io_err),
                crate::cache::CacheError::Compile(compile_err) => compile_err,
            });
    }
    compile_model(path, opts.load_timeout).map_err(CoreMLError::Native)
}
