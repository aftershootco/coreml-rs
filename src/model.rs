use std::cell::Cell;
use std::fmt;
use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::Duration;

use objc2::rc::Retained;
use objc2_core_ml::{MLModel, MLModelAsset, MLState};
use objc2_foundation::NSData;

use crate::batch::{run_batch_partial, run_batch_with_policy, BatchDataSource};
use crate::error::{CoreMLError, LoadSource, MLModelErrorCode};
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
    asset_from_package, asset_from_spec_bytes, build_model_configuration, build_output_meta,
    compiled_url, describe_model, inspect_asset_functions, load_model_from_asset,
    load_model_from_url, new_state as sys_new_state, next_model_id, predict_batch_native,
    predict_into_buffers_sync, predict_sync, predict_with_timeout as sys_predict_with_timeout,
    predict_with_timeout_owned as sys_predict_with_timeout_owned, read_package_dir,
    validate_compiled_dir, OutputMeta,
};
use crate::sys::url::path_to_file_url;
use crate::types::{FeatureMap, ModelDescription};

/// Result of [`CoreMLModel::predict_into_buffers`].
#[derive(Debug)]
pub enum BackedPredictOutput {
    /// Core ML wrote every output directly into the caller's [`OutputBuffers`]
    /// with zero copy-out.
    InBuffers,
    /// Core ML rejected `outputBackings` or allocated its own output buffer(s);
    /// the owned results are returned here so no data is lost.
    Owned(FeatureMap),
}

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

struct SendSyncAsset(Retained<MLModelAsset>);

// SAFETY: `MLModelAsset` is used strictly for read-only lazy reloads via
// `MLModel::loadModelAsset:configuration:completionHandler:` under the write
// lock in `CoreMLModel::try_advance_fallback`, while `_asset_data` keeps any
// backing `NSData` alive for the lifetime of `CoreMLModel`.
unsafe impl Send for SendSyncAsset {}
unsafe impl Sync for SendSyncAsset {}

enum FallbackSource {
    CompiledPath(PathBuf),
    CompiledUrl(String),
    Asset {
        asset: SendSyncAsset,
        source_info: LoadSource,
    },
}

struct ActiveModel {
    id: u64,
    platform: ComputePlatform,
    model: Retained<MLModel>,
    output_meta: Arc<OutputMeta>,
}

/// Immutable, thread-safe Core ML model handle (`Send + Sync`).
///
/// Predictions take `&self`, so a single `Arc<CoreMLModel>` can serve multiple
/// threads concurrently. The active `MLModel` handle is cloned out of a short
/// read lock so inference itself executes without holding any lock.
///
/// When [`FallbackPolicy::Ordered`] is configured with
/// `retry_on_predict: true`, non-timeout [`Self::predict`],
/// [`Self::predict_with_buffers`], [`Self::predict_into_buffers`], and
/// [`Self::predict_batch`] lazily reload the model on the next compute platform
/// after a `com.apple.CoreML` [`MLModelErrorCode::Generic`] failure. When
/// [`FallbackPolicy::None`] is used, no reload source or options copy is
/// retained.
///
/// Temporary `.mlmodelc` directories created by uncached [`Self::load_path`]
/// calls are removed on [`Drop`]; caller-owned (`.mlmodelc`) and cached
/// directories are never deleted.
pub struct CoreMLModel {
    active: RwLock<ActiveModel>,
    reload_lock: Mutex<()>,
    /// Retained source `NSData` for in-memory specifications/packages so lazy
    /// asset loading stays valid for the lifetime of the model.
    _asset_data: Vec<Retained<NSData>>,
    compiled_path: Option<PathBuf>,
    owns_compiled_dir: bool,
    load_timeout: Option<Duration>,
    function_names_cache: OnceLock<Vec<String>>,
    description: ModelDescription,
    fallback_order: Vec<ComputePlatform>,
    retry_on_predict: bool,
    fallback_source: Option<FallbackSource>,
    model_opts: Option<ModelOptions>,
}

// SAFETY: Apple documents `MLModel` as safe for concurrent `predictionFromFeatures:`
// calls. `active` synchronizes short swaps, `reload_lock` serializes lazy
// fallback reloads without blocking healthy readers during `load_model_for_source`,
// `fallback_source` is only read under `reload_lock` (with `_asset_data` kept
// alive for the full lifetime of `CoreMLModel`), `model_opts` (including any
// `MTLDevice` under `feature = "metal"`) is immutable and only accessed during
// reload, and all metadata fields are immutable after init.
unsafe impl Send for CoreMLModel {}
unsafe impl Sync for CoreMLModel {}

impl Drop for CoreMLModel {
    fn drop(&mut self) {
        if self.owns_compiled_dir {
            if let Some(path) = self.compiled_path.as_deref() {
                let _ = crate::sys::compile::remove_path(path);
            }
        }
    }
}

impl fmt::Debug for CoreMLModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CoreMLModel")
            .field("active_platform", &self.active_compute_units())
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
        let description = describe_model(&model);
        let fallback_source = should_retain_fallback_source(opts)
            .then(|| FallbackSource::CompiledPath(path.to_path_buf()));
        Ok(Self::finish(
            model,
            Vec::new(),
            Some(path.to_path_buf()),
            false,
            description,
            active_platform,
            opts,
            fallback_source,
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
        let description = describe_model(&model);
        let fallback_source = should_retain_fallback_source(opts)
            .then(|| FallbackSource::CompiledUrl(url_str.to_string()));
        Ok(Self::finish(
            model,
            Vec::new(),
            path_buf.is_dir().then_some(path_buf),
            false,
            description,
            active_platform,
            opts,
            fallback_source,
        ))
    }

    /// Compiles and loads a `.mlmodel` or `.mlpackage` from disk, consulting
    /// `opts.cache` when configured.
    ///
    /// When `opts.cache` is `None`, the temporary compiled `.mlmodelc` is
    /// deleted when the returned `CoreMLModel` is dropped.
    pub fn load_path(path: impl AsRef<Path>, opts: &ModelOptions) -> Result<Self, CoreMLError> {
        let path = path.as_ref();
        if path.extension().and_then(|e| e.to_str()) == Some("mlmodelc") {
            return Self::load_compiled(path, opts);
        }
        let resolved = resolve_or_compile_path(path, opts)?;
        let source_info = LoadSource::ModelPath(path.to_path_buf());
        let load_for_compiled = |compiled: &Path| {
            load_with_fallback(opts, |platform| {
                with_pool(|| {
                    let url = path_to_file_url(compiled, true)?;
                    let config = build_model_configuration(opts, platform)?;
                    load_model_from_url(&url, &config, opts.load_timeout, source_info.clone())
                })
            })
        };
        let compiled_path = resolved.path;
        let owns_compiled_dir = resolved.owns_compiled_dir;
        let ((model, active_platform), compiled_path) = match load_for_compiled(&compiled_path) {
            Ok(pair) => (pair, compiled_path),
            Err(err) => {
                #[cfg(feature = "cache")]
                if let Some((cache, model_hash)) = resolved.cache_hit {
                    #[cfg(feature = "tracing")]
                    tracing::warn!(
                        path = %compiled_path.display(),
                        error = %err,
                        "failed to load cached Core ML model; invalidating cache entry and recompiling"
                    );
                    let _ = cache.invalidate(&model_hash, opts);
                    let rebuilt_path = compile_into_cache(&cache, &model_hash, path, opts)?;
                    (load_for_compiled(&rebuilt_path)?, rebuilt_path)
                } else {
                    if owns_compiled_dir {
                        let _ = crate::sys::compile::remove_path(&compiled_path);
                    }
                    return Err(err);
                }
                #[cfg(not(feature = "cache"))]
                {
                    if owns_compiled_dir {
                        let _ = crate::sys::compile::remove_path(&compiled_path);
                    }
                    return Err(err);
                }
            }
        };
        let description = describe_model(&model);
        let fallback_source = should_retain_fallback_source(opts)
            .then(|| FallbackSource::CompiledPath(compiled_path.clone()));
        Ok(Self::finish(
            model,
            Vec::new(),
            Some(compiled_path),
            owns_compiled_dir,
            description,
            active_platform,
            opts,
            fallback_source,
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
        let description = describe_model(&model);
        let fallback_source = should_retain_fallback_source(opts).then(|| FallbackSource::Asset {
            asset: SendSyncAsset(asset),
            source_info,
        });
        Ok(Self::finish(
            model,
            keep_alive,
            None,
            false,
            description,
            active_platform,
            opts,
            fallback_source,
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
        let description = describe_model(&model);
        let fallback_source = should_retain_fallback_source(opts).then(|| FallbackSource::Asset {
            asset: SendSyncAsset(asset),
            source_info,
        });
        Ok(Self::finish(
            model,
            keep_alive,
            None,
            false,
            description,
            active_platform,
            opts,
            fallback_source,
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
        self.active.read().unwrap_or_else(|e| e.into_inner()).platform
    }

    pub fn compiled_path(&self) -> Option<&Path> {
        self.compiled_path.as_deref()
    }

    /// Returns function names exposed by this model's compiled `.mlmodelc`
    /// bundle (macOS 15+), querying `MLModelAsset` lazily on first call and
    /// caching the result in a `OnceLock` so model load never opens a second
    /// `MLModelAsset`. Honors `opts.load_timeout` (defaulting to 5s if unset).
    pub fn function_names(&self) -> &[String] {
        self.function_names_cache.get_or_init(|| {
            if !crate::sys::availability::macos_15() {
                return Vec::new();
            }
            let Some(path) = self.compiled_path.as_deref() else {
                return Vec::new();
            };
            let timeout = self.load_timeout.unwrap_or_else(|| Duration::from_secs(5));
            inspect_asset_functions(path, Some(timeout)).unwrap_or_default()
        })
    }

    /// Transfers ownership of a compiled `.mlmodelc` path out of `Drop`
    /// cleanup (used by legacy stateful wrappers when `unload()` saves a
    /// `CompiledPath` loader for reload).
    pub(crate) fn detach_compiled_path(&mut self) -> Option<PathBuf> {
        self.owns_compiled_dir = false;
        self.compiled_path.clone()
    }

    /// Runs synchronous inference (or async bounded by `opts.timeout` when set).
    ///
    /// Non-timeout predictions honor [`FallbackPolicy::Ordered`] when
    /// `retry_on_predict` is `true`, lazily reloading the model on the next
    /// compute platform after a `com.apple.CoreML`
    /// [`MLModelErrorCode::Generic`] failure.
    pub fn predict(
        &self,
        inputs: &FeatureMap,
        opts: &PredictOptions,
    ) -> Result<FeatureMap, CoreMLError> {
        if let Some(timeout) = opts.timeout {
            return self.predict_with_timeout(inputs, timeout, opts);
        }
        let (mut platform, mut model, mut model_id, mut output_meta) = self.current_active();
        loop {
            match predict_sync(&model, model_id, &output_meta, inputs, None, None, opts) {
                Ok(out) => return Ok(out),
                Err(err) if should_retry_predict_on_fallback(&err) => {
                    match self.try_advance_fallback(platform) {
                        Some((next_platform, next_model, next_id, next_meta)) => {
                            platform = next_platform;
                            model = next_model;
                            model_id = next_id;
                            output_meta = next_meta;
                        }
                        None => return Err(err),
                    }
                }
                Err(err) => return Err(err),
            }
        }
    }

    /// Runs synchronous inference writing directly into caller-owned
    /// `OutputBuffers` when output shapes are statically fixed, returning
    /// owned `MLArray`s. Prefer [`Self::predict_into_buffers`] to avoid the
    /// final copy into `FeatureMap`.
    ///
    /// Cannot be combined with `opts.timeout`: Core ML cannot cancel an
    /// in-flight prediction, so caller-borrowed buffers cannot be safely
    /// returned or reused after a timeout. Returns
    /// [`CoreMLError::UnsupportedFeature`] when `opts.timeout` is `Some`.
    pub fn predict_with_buffers(
        &self,
        inputs: &FeatureMap,
        buffers: &mut OutputBuffers,
        opts: &PredictOptions,
    ) -> Result<FeatureMap, CoreMLError> {
        if opts.timeout.is_some() {
            return Err(CoreMLError::UnsupportedFeature(
                "predict_with_buffers cannot combine caller-borrowed OutputBuffers with opts.timeout; use predict() or predict_with_timeout()".into(),
            ));
        }
        let (mut platform, mut model, mut model_id, mut output_meta) = self.current_active();
        loop {
            match predict_sync(
                &model,
                model_id,
                &output_meta,
                inputs,
                Some(buffers),
                None,
                opts,
            ) {
                Ok(out) => return Ok(out),
                Err(err) if should_retry_predict_on_fallback(&err) => {
                    match self.try_advance_fallback(platform) {
                        Some((next_platform, next_model, next_id, next_meta)) => {
                            platform = next_platform;
                            model = next_model;
                            model_id = next_id;
                            output_meta = next_meta;
                        }
                        None => return Err(err),
                    }
                }
                Err(err) => return Err(err),
            }
        }
    }

    /// Runs synchronous inference writing directly into caller-owned
    /// [`OutputBuffers`] with **zero** copy-out when Core ML honors
    /// `outputBackings`.
    ///
    /// Returns [`BackedPredictOutput::InBuffers`] when every output was
    /// verified written directly into `buffers`, or
    /// [`BackedPredictOutput::Owned`] if Core ML allocated its own output(s)
    /// or rejected `outputBackings`.
    ///
    /// Cannot be combined with `opts.timeout`; returns
    /// [`CoreMLError::UnsupportedFeature`] when `opts.timeout` is `Some`.
    pub fn predict_into_buffers(
        &self,
        inputs: &FeatureMap,
        buffers: &mut OutputBuffers,
        opts: &PredictOptions,
    ) -> Result<BackedPredictOutput, CoreMLError> {
        if opts.timeout.is_some() {
            return Err(CoreMLError::UnsupportedFeature(
                "predict_into_buffers cannot combine caller-borrowed OutputBuffers with opts.timeout; use predict() or predict_with_timeout()".into(),
            ));
        }
        let (mut platform, mut model, mut model_id, mut output_meta) = self.current_active();
        loop {
            match predict_into_buffers_sync(&model, model_id, &output_meta, inputs, buffers, opts) {
                Ok(out) => return Ok(out),
                Err(err) if should_retry_predict_on_fallback(&err) => {
                    match self.try_advance_fallback(platform) {
                        Some((next_platform, next_model, next_id, next_meta)) => {
                            platform = next_platform;
                            model = next_model;
                            model_id = next_id;
                            output_meta = next_meta;
                        }
                        None => return Err(err),
                    }
                }
                Err(err) => return Err(err),
            }
        }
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
        let (_, model, _, _) = self.current_active();
        sys_predict_with_timeout(&model, inputs, timeout)
    }

    /// Consumes `inputs` and runs an async prediction bounded by `timeout`
    /// (macOS 14+), moving standard-layout tensor buffers without cloning.
    pub fn predict_with_timeout_owned(
        &self,
        inputs: FeatureMap,
        timeout: Duration,
        _opts: &PredictOptions,
    ) -> Result<FeatureMap, CoreMLError> {
        let (_, model, _, _) = self.current_active();
        sys_predict_with_timeout_owned(&model, inputs, timeout)
    }

    pub fn predict_batch(
        &self,
        items: &[FeatureMap],
        opts: &PredictOptions,
    ) -> Result<Vec<FeatureMap>, CoreMLError> {
        let (mut platform, mut model, mut model_id, mut output_meta) = self.current_active();
        loop {
            match run_batch_with_policy(
                &model,
                model_id,
                &output_meta,
                &self.description,
                items,
                opts,
            ) {
                Ok(out) => return Ok(out),
                Err(err) if should_retry_predict_on_fallback(&err) => {
                    match self.try_advance_fallback(platform) {
                        Some((next_platform, next_model, next_id, next_meta)) => {
                            platform = next_platform;
                            model = next_model;
                            model_id = next_id;
                            output_meta = next_meta;
                        }
                        None => return Err(err),
                    }
                }
                Err(err) => return Err(err),
            }
        }
    }

    /// Executes a batch supplied lazily through a custom [`BatchDataSource`].
    pub fn predict_batch_source(
        &self,
        source: Box<dyn BatchDataSource>,
    ) -> Result<Vec<FeatureMap>, CoreMLError> {
        let (_, model, _, _) = self.current_active();
        predict_batch_native(&model, source)
    }

    pub fn predict_batch_partial(
        &self,
        items: &[FeatureMap],
        opts: &PredictOptions,
    ) -> Vec<Result<FeatureMap, CoreMLError>> {
        let (_, model, model_id, output_meta) = self.current_active();
        run_batch_partial(&model, model_id, &output_meta, &self.description, items, opts)
    }

    /// Allocates a new mutable state buffer for stateful models (macOS 15+).
    pub fn new_state(&self) -> Result<ModelState, CoreMLError> {
        let (_, model, _, _) = self.current_active();
        let inner = sys_new_state(&model)?;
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
        let (_, model, model_id, output_meta) = self.current_active();
        predict_sync(
            &model,
            model_id,
            &output_meta,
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
        let config = build_model_configuration(opts, self.active_compute_units())?;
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

    pub fn fallback_order(&self) -> &[ComputePlatform] {
        &self.fallback_order
    }

    pub fn retries_on_predict(&self) -> bool {
        self.retry_on_predict
    }

    fn current_active(&self) -> (ComputePlatform, Retained<MLModel>, u64, Arc<OutputMeta>) {
        let guard = self.active.read().unwrap_or_else(|e| e.into_inner());
        (
            guard.platform,
            guard.model.clone(),
            guard.id,
            Arc::clone(&guard.output_meta),
        )
    }

    fn try_advance_fallback(
        &self,
        failed_platform: ComputePlatform,
    ) -> Option<(ComputePlatform, Retained<MLModel>, u64, Arc<OutputMeta>)> {
        if !self.retry_on_predict || self.fallback_order.is_empty() {
            return None;
        }
        let source = self.fallback_source.as_ref()?;
        let opts = self.model_opts.as_ref()?;
        let failed_pos = self
            .fallback_order
            .iter()
            .position(|&p| p == failed_platform)?;

        // Serialize reloads via `reload_lock` instead of holding `active.write()`
        // so healthy threads keep predicting concurrently during a rare reload.
        let _reload_guard = self.reload_lock.lock().unwrap_or_else(|e| e.into_inner());
        let current_platform = {
            let guard = self.active.read().unwrap_or_else(|e| e.into_inner());
            if let Some(current_pos) = self
                .fallback_order
                .iter()
                .position(|&p| p == guard.platform)
            {
                if current_pos > failed_pos {
                    return Some((
                        guard.platform,
                        guard.model.clone(),
                        guard.id,
                        Arc::clone(&guard.output_meta),
                    ));
                }
            }
            guard.platform
        };
        let candidates = remaining_fallback_platforms(&self.fallback_order, current_platform);
        for candidate in candidates {
            match load_model_for_source(source, opts, candidate) {
                Ok(new_model) => {
                    #[cfg(feature = "tracing")]
                    tracing::warn!(
                        from = ?current_platform,
                        to = ?candidate,
                        "Core ML prediction failed with generic error; downgraded compute platform"
                    );
                    let id = next_model_id();
                    let output_meta = Arc::new(build_output_meta(&new_model, &self.description));
                    let mut guard = self.active.write().unwrap_or_else(|e| e.into_inner());
                    guard.id = id;
                    guard.platform = candidate;
                    guard.model = new_model.clone();
                    guard.output_meta = Arc::clone(&output_meta);
                    return Some((candidate, new_model, id, output_meta));
                }
                Err(_reload_err) => {
                    #[cfg(feature = "tracing")]
                    tracing::warn!(
                        platform = ?candidate,
                        error = %_reload_err,
                        "Core ML fallback reload failed; trying next compute platform"
                    );
                }
            }
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    fn finish(
        model: Retained<MLModel>,
        asset_data: Vec<Retained<NSData>>,
        compiled_path: Option<PathBuf>,
        owns_compiled_dir: bool,
        description: ModelDescription,
        active_platform: ComputePlatform,
        opts: &ModelOptions,
        fallback_source: Option<FallbackSource>,
    ) -> Self {
        let (fallback_order, retry_on_predict) = match &opts.fallback_policy {
            FallbackPolicy::None => (Vec::new(), false),
            FallbackPolicy::Ordered {
                order,
                retry_on_predict,
            } => (order.clone(), *retry_on_predict),
        };
        let keep_fallback =
            retry_on_predict && !fallback_order.is_empty() && fallback_source.is_some();
        let id = next_model_id();
        let output_meta = Arc::new(build_output_meta(&model, &description));
        Self {
            active: RwLock::new(ActiveModel {
                id,
                platform: active_platform,
                model,
                output_meta,
            }),
            reload_lock: Mutex::new(()),
            _asset_data: asset_data,
            compiled_path,
            owns_compiled_dir,
            load_timeout: opts.load_timeout,
            function_names_cache: OnceLock::new(),
            description,
            fallback_order,
            retry_on_predict,
            fallback_source: if keep_fallback { fallback_source } else { None },
            model_opts: keep_fallback.then(|| opts.clone()),
        }
    }
}

fn should_retain_fallback_source(opts: &ModelOptions) -> bool {
    matches!(
        &opts.fallback_policy,
        FallbackPolicy::Ordered {
            order,
            retry_on_predict: true,
        } if !order.is_empty()
    )
}

/// Returns `true` only for `com.apple.CoreML` `MLModelErrorCode::Generic`
/// failures, never for caller input, shape, I/O, decryption, cancellation, or
/// timeout errors.
pub(crate) fn should_retry_predict_on_fallback(err: &CoreMLError) -> bool {
    matches!(
        err,
        CoreMLError::Native(native)
            if native.domain == "com.apple.CoreML"
                && native.ml_code == Some(MLModelErrorCode::Generic)
    )
}

fn remaining_fallback_platforms(
    order: &[ComputePlatform],
    current: ComputePlatform,
) -> Vec<ComputePlatform> {
    let Some(pos) = order.iter().position(|&p| p == current) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for &candidate in &order[pos + 1..] {
        if !order[..=pos].contains(&candidate) && !out.contains(&candidate) {
            out.push(candidate);
        }
    }
    out
}

fn load_model_for_source(
    source: &FallbackSource,
    opts: &ModelOptions,
    platform: ComputePlatform,
) -> Result<Retained<MLModel>, CoreMLError> {
    with_pool(|| {
        let config = build_model_configuration(opts, platform)?;
        match source {
            FallbackSource::CompiledPath(path) => {
                let url = path_to_file_url(path, true)?;
                load_model_from_url(
                    &url,
                    &config,
                    opts.load_timeout,
                    LoadSource::CompiledPath(path.clone()),
                )
            }
            FallbackSource::CompiledUrl(url_str) => {
                let ns_url = compiled_url(url_str)?;
                let source_info = LoadSource::CompiledPath(crate::sys::url::url_to_pathbuf(&ns_url));
                load_model_from_url(&ns_url, &config, opts.load_timeout, source_info)
            }
            FallbackSource::Asset { asset, source_info } => {
                load_model_from_asset(&asset.0, &config, opts.load_timeout, source_info.clone())
            }
        }
    })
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

struct ResolvedCompiledPath {
    path: PathBuf,
    owns_compiled_dir: bool,
    #[cfg(feature = "cache")]
    cache_hit: Option<(crate::cache::CompiledCache, String)>,
}

#[cfg(feature = "cache")]
fn compile_into_cache(
    cache: &crate::cache::CompiledCache,
    model_hash: &str,
    path: &Path,
    opts: &ModelOptions,
) -> Result<PathBuf, CoreMLError> {
    cache
        .get_or_compile(model_hash, opts, |dest| {
            compile_and_persist(path, dest, opts.load_timeout)?;
            Ok::<PathBuf, CoreMLError>(dest.to_path_buf())
        })
        .map_err(|err| match err {
            crate::cache::CacheError::Io(io_err) => CoreMLError::Io(io_err),
            crate::cache::CacheError::Compile(compile_err) => compile_err,
        })
}

fn resolve_or_compile_path(
    path: &Path,
    opts: &ModelOptions,
) -> Result<ResolvedCompiledPath, CoreMLError> {
    #[cfg(feature = "cache")]
    if let Some(cache_cfg) = &opts.cache {
        let cache = crate::cache::CompiledCache::new(cache_cfg);
        let model_hash = crate::cache::CompiledCache::hash_path_with_mode(path, cache_cfg.key_mode)?;
        let (compiled_path, was_hit) = cache
            .get_or_compile_with_status(&model_hash, opts, |dest| {
                compile_and_persist(path, dest, opts.load_timeout)?;
                Ok::<PathBuf, CoreMLError>(dest.to_path_buf())
            })
            .map_err(|err| match err {
                crate::cache::CacheError::Io(io_err) => CoreMLError::Io(io_err),
                crate::cache::CacheError::Compile(compile_err) => compile_err,
            })?;
        return Ok(ResolvedCompiledPath {
            path: compiled_path,
            owns_compiled_dir: false,
            cache_hit: was_hit.then_some((cache, model_hash)),
        });
    }
    compile_model(path, opts.load_timeout)
        .map(|temp| ResolvedCompiledPath {
            path: temp,
            owns_compiled_dir: true,
            #[cfg(feature = "cache")]
            cache_hit: None,
        })
        .map_err(CoreMLError::Native)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::NativeCoreMLError;

    fn native_error(domain: &str, code: i64) -> CoreMLError {
        let ml_code = (domain == "com.apple.CoreML").then(|| MLModelErrorCode::from_raw(code));
        CoreMLError::Native(Box::new(NativeCoreMLError {
            domain: domain.to_string(),
            code,
            ml_code,
            description: "synthetic error".to_string(),
            failure_reason: None,
            recovery_suggestion: None,
            debug_description: None,
            underlying_errors: Vec::new(),
        }))
    }

    #[test]
    fn retry_predict_only_on_coreml_generic_errors() {
        assert!(should_retry_predict_on_fallback(&native_error(
            "com.apple.CoreML",
            0
        )));

        for code in [1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 99] {
            assert!(
                !should_retry_predict_on_fallback(&native_error("com.apple.CoreML", code)),
                "code {code} must not trigger fallback retry"
            );
        }
        assert!(!should_retry_predict_on_fallback(&native_error(
            "NSPOSIXErrorDomain",
            0
        )));
        assert!(!should_retry_predict_on_fallback(
            &CoreMLError::BadInputShape("x: expected [1], got [2]".into())
        ));
        assert!(!should_retry_predict_on_fallback(&CoreMLError::Timeout(
            Duration::from_secs(1)
        )));
        assert!(!should_retry_predict_on_fallback(&CoreMLError::InvalidInput(
            "bad input".into()
        )));
    }

    #[test]
    fn remaining_fallback_platforms_advances_without_duplicates() {
        let order = [
            ComputePlatform::CpuAndANE,
            ComputePlatform::CpuAndGpu,
            ComputePlatform::Cpu,
        ];
        assert_eq!(
            remaining_fallback_platforms(&order, ComputePlatform::CpuAndANE),
            vec![ComputePlatform::CpuAndGpu, ComputePlatform::Cpu]
        );
        assert_eq!(
            remaining_fallback_platforms(&order, ComputePlatform::CpuAndGpu),
            vec![ComputePlatform::Cpu]
        );
        assert_eq!(
            remaining_fallback_platforms(&order, ComputePlatform::Cpu),
            Vec::<ComputePlatform>::new()
        );
        assert_eq!(
            remaining_fallback_platforms(&order, ComputePlatform::All),
            Vec::<ComputePlatform>::new()
        );

        let with_dups = [
            ComputePlatform::CpuAndANE,
            ComputePlatform::CpuAndGpu,
            ComputePlatform::CpuAndANE,
            ComputePlatform::Cpu,
            ComputePlatform::Cpu,
        ];
        assert_eq!(
            remaining_fallback_platforms(&with_dups, ComputePlatform::CpuAndANE),
            vec![ComputePlatform::CpuAndGpu, ComputePlatform::Cpu]
        );
    }
}
