use std::collections::HashMap;
use std::path::{Component, Path};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use block2::RcBlock;
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2::sel;
use objc2_core_ml::{
    MLBatchProvider, MLComputeUnits, MLFeatureProvider, MLModel, MLModelAsset,
    MLModelConfiguration, MLMultiArray, MLOptimizationHints, MLPredictionOptions,
    MLReshapeFrequencyHint, MLSpecializationStrategy, MLState,
};
use objc2_foundation::{NSArray, NSData, NSDictionary, NSError, NSObjectProtocol, NSString, NSURL};

use crate::error::{CoreMLError, LoadFailure, LoadSource, NativeCoreMLError};
use crate::mlarray::{MLArray, MLDataType};
use crate::options::{
    ComputePlatform, ModelOptions, PredictOptions, ReshapeFrequency, SpecializationStrategy,
};
use crate::pool::{OutputBuffers, PageAlignedBuffer};
use crate::sys::availability::{macos_14, macos_14_4, macos_15, with_pool};
use crate::sys::batch::RustBatchProvider;
use crate::sys::error::error_from_nserror;
use crate::sys::feature::{build_feature_provider, extract_feature_map, parse_model_description};
use crate::sys::multi_array::{copy_ml_array, multi_array_borrowed, verify_backing};
use crate::sys::url::{parse_file_url, path_to_file_url};
use crate::types::{FeatureKind, FeatureMap, FeatureValue, ModelDescription};

pub(crate) fn to_ml_compute_units(platform: ComputePlatform) -> MLComputeUnits {
    match platform {
        ComputePlatform::Cpu => MLComputeUnits::CPUOnly,
        ComputePlatform::CpuAndANE => MLComputeUnits::CPUAndNeuralEngine,
        ComputePlatform::CpuAndGpu => MLComputeUnits::CPUAndGPU,
        ComputePlatform::All => MLComputeUnits::All,
    }
}

pub(crate) fn build_model_configuration(
    opts: &ModelOptions,
    platform: ComputePlatform,
) -> Result<Retained<MLModelConfiguration>, CoreMLError> {
    let config = unsafe { MLModelConfiguration::new() };
    unsafe { config.setComputeUnits(to_ml_compute_units(platform)) };
    unsafe {
        config.setAllowLowPrecisionAccumulationOnGPU(opts.allow_low_precision_accumulation_on_gpu)
    };
    if let Some(name) = &opts.model_display_name {
        unsafe { config.setModelDisplayName(Some(&NSString::from_str(name))) };
    }
    if let Some(function_name) = &opts.function_name {
        if !macos_15() || !config.respondsToSelector(sel!(setFunctionName:)) {
            return Err(CoreMLError::UnsupportedOs {
                api: "ModelOptions::function_name",
                required: "15.0",
            });
        }
        unsafe { config.setFunctionName(Some(&NSString::from_str(function_name))) };
    }
    if opts.reshape_frequency.is_some() || opts.specialization_strategy.is_some() {
        if !macos_14_4() {
            return Err(CoreMLError::UnsupportedOs {
                api: "MLOptimizationHints",
                required: "14.4",
            });
        }
        let hints = unsafe { MLOptimizationHints::new() };
        if let Some(freq) = opts.reshape_frequency {
            let ns_freq = match freq {
                ReshapeFrequency::Frequent => MLReshapeFrequencyHint::Frequent,
                ReshapeFrequency::Infrequent => MLReshapeFrequencyHint::Infrequent,
            };
            unsafe { hints.setReshapeFrequency(ns_freq) };
        }
        if let Some(strategy) = opts.specialization_strategy {
            if !macos_15() {
                return Err(CoreMLError::UnsupportedOs {
                    api: "ModelOptions::specialization_strategy",
                    required: "15.0",
                });
            }
            let ns_strategy = match strategy {
                SpecializationStrategy::Default => MLSpecializationStrategy::Default,
                SpecializationStrategy::FastPrediction => MLSpecializationStrategy::FastPrediction,
            };
            unsafe { hints.setSpecializationStrategy(ns_strategy) };
        }
        unsafe { config.setOptimizationHints(&hints) };
    }
    #[cfg(feature = "metal")]
    if let Some(device) = &opts.preferred_metal_device {
        unsafe { config.setPreferredMetalDevice(Some(device)) };
    }
    #[cfg(all(feature = "metal", not(target_os = "watchos")))]
    if opts.preferred_metal_device.is_none() {
        if let Some(target_name) = &opts.preferred_metal_device_name {
            use objc2_metal::MTLDevice;
            let all = objc2_metal::MTLCopyAllDevices();
            for index in 0..all.len() {
                let dev = all.objectAtIndex(index);
                if dev.name().to_string() == *target_name {
                    unsafe { config.setPreferredMetalDevice(Some(&dev)) };
                    break;
                }
            }
        }
    }
    #[cfg(not(feature = "metal"))]
    if opts.preferred_metal_device_name.is_some() {
        #[cfg(feature = "tracing")]
        tracing::warn!(
            device_name = ?opts.preferred_metal_device_name,
            "preferred_metal_device_name requires the `metal` Cargo feature and is ignored"
        );
    }
    Ok(config)
}

pub(crate) fn load_model_from_url(
    url: &NSURL,
    config: &MLModelConfiguration,
    timeout: Option<Duration>,
    source_info: LoadSource,
) -> Result<Retained<MLModel>, CoreMLError> {
    struct SendModel(Retained<MLModel>);
    unsafe impl Send for SendModel {}

    let state: ModelWaitSlot<SendModel> = Arc::new((Mutex::new(None), Condvar::new()));
    let cb_state = Arc::clone(&state);
    let handler = RcBlock::new(move |model: *mut MLModel, error: *mut NSError| {
        let result = if let Some(error) = unsafe { error.as_ref() } {
            Err(Box::new(error_from_nserror(error)))
        } else if let Some(model) = unsafe { Retained::retain(model) } {
            Ok(SendModel(model))
        } else {
            Err(Box::new(NativeCoreMLError::bridge(
                "Core ML returned neither a model nor an error",
            )))
        };
        let (lock, cvar) = &*cb_state;
        if let Ok(mut guard) = lock.lock() {
            *guard = Some(result);
            cvar.notify_one();
        }
    });
    unsafe { MLModel::loadContentsOfURL_configuration_completionHandler(url, config, &handler) };
    let SendModel(model) = wait_for_model(&state, timeout).map_err(|error| {
        CoreMLError::Load(Box::new(LoadFailure {
            error: *error,
            source_info,
        }))
    })?;
    Ok(model)
}

pub(crate) fn load_model_from_asset(
    asset: &MLModelAsset,
    config: &MLModelConfiguration,
    timeout: Option<Duration>,
    source_info: LoadSource,
) -> Result<Retained<MLModel>, CoreMLError> {
    struct SendModel(Retained<MLModel>);
    unsafe impl Send for SendModel {}

    let state: ModelWaitSlot<SendModel> = Arc::new((Mutex::new(None), Condvar::new()));
    let cb_state = Arc::clone(&state);
    let handler = RcBlock::new(move |model: *mut MLModel, error: *mut NSError| {
        let result = if let Some(error) = unsafe { error.as_ref() } {
            Err(Box::new(error_from_nserror(error)))
        } else if let Some(model) = unsafe { Retained::retain(model) } {
            Ok(SendModel(model))
        } else {
            Err(Box::new(NativeCoreMLError::bridge(
                "Core ML returned neither a model nor an error",
            )))
        };
        let (lock, cvar) = &*cb_state;
        if let Ok(mut guard) = lock.lock() {
            *guard = Some(result);
            cvar.notify_one();
        }
    });
    unsafe { MLModel::loadModelAsset_configuration_completionHandler(asset, config, &handler) };
    let SendModel(model) = wait_for_model(&state, timeout).map_err(|error| {
        CoreMLError::Load(Box::new(LoadFailure {
            error: *error,
            source_info,
        }))
    })?;
    Ok(model)
}

type ModelWaitSlot<T> = Arc<(Mutex<Option<Result<T, Box<NativeCoreMLError>>>>, Condvar)>;

fn wait_for_model<T>(
    state: &ModelWaitSlot<T>,
    timeout: Option<Duration>,
) -> Result<T, Box<NativeCoreMLError>> {
    let (lock, cvar) = &**state;
    let mut guard = lock
        .lock()
        .map_err(|_| Box::new(NativeCoreMLError::bridge("model load lock poisoned")))?;
    match timeout {
        Some(limit) => {
            let deadline = Instant::now() + limit;
            loop {
                if let Some(res) = guard.take() {
                    return res;
                }
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    return Err(Box::new(NativeCoreMLError::bridge(&format!(
                        "Core ML model load timed out after {limit:?}"
                    ))));
                }
                let (next_guard, wait_res) = cvar.wait_timeout(guard, remaining).map_err(|_| {
                    Box::new(NativeCoreMLError::bridge("model load lock poisoned"))
                })?;
                guard = next_guard;
                if let Some(res) = guard.take() {
                    return res;
                }
                if wait_res.timed_out() {
                    return Err(Box::new(NativeCoreMLError::bridge(&format!(
                        "Core ML model load timed out after {limit:?}"
                    ))));
                }
            }
        }
        None => loop {
            if let Some(res) = guard.take() {
                return res;
            }
            guard = cvar
                .wait(guard)
                .map_err(|_| Box::new(NativeCoreMLError::bridge("model load lock poisoned")))?;
        },
    }
}

type AssetParts = (Retained<MLModelAsset>, Vec<Retained<NSData>>);

pub(crate) fn asset_from_spec_bytes(
    spec: Vec<u8>,
) -> Result<AssetParts, Box<NativeCoreMLError>> {
    let data = NSData::from_vec(spec);
    let asset = unsafe { MLModelAsset::modelAssetWithSpecificationData_error(&data) }
        .map_err(|err| Box::new(error_from_nserror(&err)))?;
    Ok((asset, vec![data]))
}

pub(crate) fn asset_from_package(
    spec: Vec<u8>,
    blobs: Vec<(String, Vec<u8>)>,
) -> Result<(Retained<MLModelAsset>, Vec<Retained<NSData>>), CoreMLError> {
    if !macos_15() {
        return Err(CoreMLError::UnsupportedOs {
            api: "in-memory .mlpackage loading",
            required: "15.0",
        });
    }
    let spec_len = spec.len();
    let blob_count = blobs.len();
    let specification = NSData::from_vec(spec);
    if blobs.is_empty() {
        let asset = unsafe { MLModelAsset::modelAssetWithSpecificationData_error(&specification) }
            .map_err(|err| {
                CoreMLError::Load(Box::new(LoadFailure {
                    error: error_from_nserror(&err),
                    source_info: LoadSource::Package {
                        spec_len,
                        blob_count,
                    },
                }))
            })?;
        return Ok((asset, vec![specification]));
    }
    let keys: Vec<Retained<NSURL>> = blobs
        .iter()
        .map(|(path, _)| NSURL::fileURLWithPath(&NSString::from_str(normalize_blob_key(path))))
        .collect();
    let values: Vec<Retained<NSData>> = blobs
        .into_iter()
        .map(|(_, data)| NSData::from_vec(data))
        .collect();
    let key_refs: Vec<&NSURL> = keys.iter().map(|key| &**key).collect();
    let value_refs: Vec<&NSData> = values.iter().map(|value| &**value).collect();
    let mapping: Retained<NSDictionary<NSURL, NSData>> =
        NSDictionary::from_slices(&key_refs, &value_refs);
    let asset = unsafe {
        MLModelAsset::modelAssetWithSpecificationData_blobMapping_error(&specification, &mapping)
    }
    .map_err(|err| {
        CoreMLError::Load(Box::new(LoadFailure {
            error: error_from_nserror(&err),
            source_info: LoadSource::Package {
                spec_len,
                blob_count,
            },
        }))
    })?;
    let mut keep_alive = values;
    keep_alive.push(specification);
    Ok((asset, keep_alive))
}

pub(crate) fn normalize_blob_key(path: &str) -> &str {
    let path = path.strip_prefix("@model_path/").unwrap_or(path);
    path.strip_prefix("Data/com.apple.CoreML/").unwrap_or(path)
}

pub(crate) type PackageParts = (Vec<u8>, Vec<(String, Vec<u8>)>);

pub(crate) fn read_package_dir(package: &Path) -> Result<PackageParts, CoreMLError> {
    let root = package.join("Data/com.apple.CoreML");
    let spec = std::fs::read(root.join("model.mlmodel"))?;
    let mut blobs = Vec::new();
    for reference in model_path_references(&spec) {
        if !is_safe_relative_reference(&reference) {
            return Err(CoreMLError::InvalidPath(format!(
                "unsafe @model_path reference: {reference}"
            )));
        }
        let data = std::fs::read(root.join(&reference))?;
        blobs.push((reference, data));
    }
    Ok((spec, blobs))
}

pub(crate) fn is_safe_relative_reference(reference: &str) -> bool {
    if reference.is_empty() {
        return false;
    }
    let path = Path::new(reference);
    if path.is_absolute() {
        return false;
    }
    let mut has_normal = false;
    for component in path.components() {
        match component {
            Component::Normal(_) => has_normal = true,
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => return false,
        }
    }
    has_normal
}

pub(crate) fn model_path_references(spec: &[u8]) -> Vec<String> {
    const PREFIX: &[u8] = b"@model_path/";
    let mut references = Vec::new();
    let mut search_from = 0;
    while let Some(offset) = spec[search_from..]
        .windows(PREFIX.len())
        .position(|window| window == PREFIX)
    {
        let start = search_from + offset + PREFIX.len();
        let mut end = start;
        while end < spec.len() && is_reference_byte(spec[end]) {
            end += 1;
        }
        if end > start {
            references.push(String::from_utf8_lossy(&spec[start..end]).into_owned());
        }
        search_from = end.max(start + 1);
    }
    references.sort();
    references.dedup();
    references
}

fn is_reference_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'/' | b'.' | b'_' | b'-' | b'+' | b'@')
}

pub(crate) fn inspect_asset_functions(
    compiled_path: &Path,
    timeout: Option<Duration>,
) -> Result<Vec<String>, CoreMLError> {
    if !macos_15() {
        return Err(CoreMLError::UnsupportedOs {
            api: "MLModelAsset::functionNames",
            required: "15.0",
        });
    }
    with_pool(|| {
        let url = path_to_file_url(compiled_path, true)?;
        let asset = unsafe { MLModelAsset::modelAssetWithURL_error(&url) }
            .map_err(|err| CoreMLError::Native(Box::new(error_from_nserror(&err))))?;
        let state: ModelWaitSlot<Vec<String>> = Arc::new((Mutex::new(None), Condvar::new()));
        let cb_state = Arc::clone(&state);
        let handler = RcBlock::new(
            move |names: *mut NSArray<NSString>, error: *mut NSError| {
                let result = if let Some(error) = unsafe { error.as_ref() } {
                    Err(Box::new(error_from_nserror(error)))
                } else if let Some(names) = unsafe { Retained::retain(names) } {
                    Ok((0..names.len())
                        .map(|i| names.objectAtIndex(i).to_string())
                        .collect())
                } else {
                    Ok(Vec::new())
                };
                let (lock, cvar) = &*cb_state;
                if let Ok(mut guard) = lock.lock() {
                    *guard = Some(result);
                    cvar.notify_one();
                }
            },
        );
        unsafe { asset.functionNamesWithCompletionHandler(&handler) };
        wait_for_model(&state, timeout).map_err(CoreMLError::Native)
    })
}

pub(crate) fn describe_model(model: &MLModel, compiled_path: Option<&Path>) -> ModelDescription {
    let function_names = compiled_path
        .filter(|_| macos_15())
        .and_then(|path| inspect_asset_functions(path, Some(Duration::from_secs(5))).ok())
        .unwrap_or_default();
    with_pool(|| {
        // `-[MLModel modelDescription]` can return nil on `MLIdentity` models
        // despite its nonnull annotation in CoreML headers.
        let desc: Option<Retained<objc2_core_ml::MLModelDescription>> =
            unsafe { objc2::msg_send![model, modelDescription] };
        match desc {
            Some(desc) => parse_model_description(&desc, function_names),
            None => ModelDescription {
                function_names,
                ..Default::default()
            },
        }
    })
}

pub(crate) fn validate_compiled_dir(path: &Path) -> Result<(), CoreMLError> {
    if path.extension().and_then(|ext| ext.to_str()) != Some("mlmodelc") {
        return Err(CoreMLError::InvalidPath(format!(
            "expected a .mlmodelc directory, got {}",
            path.display()
        )));
    }
    let meta = std::fs::metadata(path).map_err(|err| {
        CoreMLError::InvalidPath(format!("cannot access {}: {err}", path.display()))
    })?;
    if !meta.is_dir() {
        return Err(CoreMLError::InvalidPath(format!(
            "expected a directory at {}",
            path.display()
        )));
    }
    Ok(())
}

pub(crate) fn compiled_url(url_str: &str) -> Result<Retained<NSURL>, CoreMLError> {
    parse_file_url(url_str).map_err(CoreMLError::Native)
}

/// Holds a borrowed `MLMultiArray` together with its `PageAlignedBuffer`.
/// `array` is declared before `buffer` so Rust drops the native wrapper before
/// freeing the backing memory.
struct BackedSlot {
    array: Retained<MLMultiArray>,
    buffer: PageAlignedBuffer,
    shape: Vec<usize>,
    dtype: MLDataType,
}

pub(crate) fn predict_sync(
    model: &MLModel,
    description: &ModelDescription,
    inputs: &FeatureMap,
    mut buffers: Option<&mut OutputBuffers>,
    state: Option<&MLState>,
    opts: &PredictOptions,
) -> Result<FeatureMap, CoreMLError> {
    with_pool(|| {
        let provider = build_feature_provider(inputs, None)?;
        let provider_ref = ProtocolObject::from_ref(&*provider);

        let wants_backings = opts.use_output_backings
            && !description.outputs.is_empty()
            && description.outputs.values().all(|spec| match &spec.kind {
                FeatureKind::MultiArray(info) => info.constraint.allows_static_backing(&info.shape),
                _ => false,
            });

        let mut backed_slots: HashMap<String, BackedSlot> = HashMap::new();
        if wants_backings {
            if let Some(pool_buffers) = buffers.as_deref_mut() {
                let mut all_ok = true;
                let model_desc = unsafe { model.modelDescription() };
                let out_descs = unsafe { model_desc.outputDescriptionsByName() };
                for (name, spec) in &description.outputs {
                    let FeatureKind::MultiArray(info) = &spec.kind else {
                        all_ok = false;
                        break;
                    };
                    let Some(mut buf) = pool_buffers.remove(name) else {
                        all_ok = false;
                        break;
                    };
                    let expected_bytes = info
                        .shape
                        .iter()
                        .try_fold(1usize, |a, &d| a.checked_mul(d))
                        .and_then(|c| c.checked_mul(info.dtype.byte_size()));
                    if buf.dtype() != info.dtype
                        || match expected_bytes {
                            None => true,
                            Some(b) => buf.byte_len() < b,
                        }
                    {
                        pool_buffers.insert(name.clone(), buf);
                        all_ok = false;
                        break;
                    }
                    let ns_arr = match unsafe {
                        multi_array_borrowed(buf.non_null_void(), &info.shape, info.dtype)
                    } {
                        Ok(arr) => arr,
                        Err(_) => {
                            pool_buffers.insert(name.clone(), buf);
                            all_ok = false;
                            break;
                        }
                    };
                    if let Some(desc) = out_descs.objectForKey(&NSString::from_str(name)) {
                        let fv = unsafe { objc2_core_ml::MLFeatureValue::featureValueWithMultiArray(&ns_arr) };
                        if !unsafe { desc.isAllowedValue(&fv) } {
                            drop(ns_arr);
                            pool_buffers.insert(name.clone(), buf);
                            all_ok = false;
                            break;
                        }
                    }
                    backed_slots.insert(
                        name.clone(),
                        BackedSlot {
                            array: ns_arr,
                            buffer: buf,
                            shape: info.shape.clone(),
                            dtype: info.dtype,
                        },
                    );
                }
                if !all_ok {
                    for (name, slot) in backed_slots.drain() {
                        drop(slot.array);
                        pool_buffers.insert(name, slot.buffer);
                    }
                }
            }
        }

        let options = unsafe { MLPredictionOptions::new() };
        if !backed_slots.is_empty() {
            let keys: Vec<Retained<NSString>> = backed_slots
                .keys()
                .map(|k| NSString::from_str(k))
                .collect();
            let key_refs: Vec<&NSString> = keys.iter().map(|k| &**k).collect();
            let val_refs: Vec<&MLMultiArray> =
                backed_slots.values().map(|s| &*s.array).collect();
            let dict: Retained<NSDictionary<NSString, MLMultiArray>> =
                NSDictionary::from_slices(&key_refs, &val_refs);
            let any_dict: Retained<NSDictionary<NSString, AnyObject>> =
                unsafe { Retained::cast_unchecked(dict) };
            unsafe { options.setOutputBackings(&any_dict) };
        }

        let call_res = run_prediction(model, provider_ref, state, &options);
        match call_res {
            Ok(output_provider) => {
                let mut result = FeatureMap::new();
                if backed_slots.is_empty() {
                    result = extract_feature_map(&output_provider)
                        .map_err(CoreMLError::InvalidOutput)?;
                } else {
                    let mut extract_err: Option<CoreMLError> = None;
                    for (name, slot) in backed_slots {
                        if extract_err.is_none() {
                            let verified = unsafe {
                                output_provider.featureValueForName(&NSString::from_str(&name))
                            }
                            .and_then(|fv| unsafe { fv.multiArrayValue() });
                            match verified {
                                Some(returned) => {
                                    let is_same = verify_backing(
                                        &returned,
                                        slot.buffer.as_ptr().cast(),
                                        &slot.shape,
                                        slot.dtype,
                                    );
                                    let arr_res = if is_same {
                                        ml_array_from_dense_buffer(&slot.buffer, &slot.shape)
                                    } else {
                                        copy_ml_array(&returned)
                                    };
                                    match arr_res {
                                        Ok(arr) => {
                                            result.insert(name.clone(), FeatureValue::MultiArray(arr));
                                        }
                                        Err(msg) => {
                                            extract_err = Some(CoreMLError::InvalidOutput(msg));
                                        }
                                    }
                                }
                                None => {
                                    extract_err = Some(CoreMLError::InvalidOutput(format!(
                                        "prediction missing output '{name}'"
                                    )));
                                }
                            }
                        }
                        // Always drop the native wrapper before returning the buffer to the pool.
                        drop(slot.array);
                        if let Some(pool_buffers) = buffers.as_deref_mut() {
                            pool_buffers.insert(name, slot.buffer);
                        }
                    }
                    if let Some(err) = extract_err {
                        return Err(err);
                    }
                }
                Ok(result)
            }
            Err(orig_err) => {
                let native = error_from_nserror(&orig_err);
                let had_backings = !backed_slots.is_empty();
                for (name, slot) in backed_slots.drain() {
                    drop(slot.array);
                    if let Some(pool_buffers) = buffers.as_deref_mut() {
                        pool_buffers.insert(name, slot.buffer);
                    }
                }
                if had_backings && native.is_backing_retryable() {
                    let fallback_opts = unsafe { MLPredictionOptions::new() };
                    match run_prediction(model, provider_ref, state, &fallback_opts) {
                        Ok(output_provider) => {
                            #[cfg(feature = "tracing")]
                            tracing::warn!(
                                error = %native,
                                "Core ML rejected output backings; fell back to copy-out prediction"
                            );
                            return extract_feature_map(&output_provider)
                                .map_err(CoreMLError::InvalidOutput);
                        }
                        Err(_) => return Err(CoreMLError::Native(Box::new(native))),
                    }
                }
                Err(CoreMLError::Native(Box::new(native)))
            }
        }
    })
}

type PredictWaitSlot<T> = Arc<(Mutex<Option<Result<T, CoreMLError>>>, Condvar)>;

fn ml_array_from_dense_buffer(
    buffer: &PageAlignedBuffer,
    shape: &[usize],
) -> Result<MLArray, String> {
    let bytes = buffer.as_bytes();
    let count = shape
        .iter()
        .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
        .ok_or_else(|| format!("backed output shape {shape:?} overflows usize"))?;
    let expected_bytes = count
        .checked_mul(buffer.dtype().byte_size())
        .ok_or_else(|| "backed output byte size overflows usize".to_string())?;
    if bytes.len() < expected_bytes {
        return Err(format!(
            "backed output buffer too small: need {expected_bytes} bytes, got {}",
            bytes.len()
        ));
    }
    let slice = &bytes[..expected_bytes];
    match buffer.dtype() {
        MLDataType::F64 => {
            let data = read_dense_vec::<f64>(slice, count);
            ndarray::Array::from_shape_vec(shape.to_vec(), data)
                .map(MLArray::Float64Array)
                .map_err(|e| e.to_string())
        }
        MLDataType::F32 => {
            let data = read_dense_vec::<f32>(slice, count);
            ndarray::Array::from_shape_vec(shape.to_vec(), data)
                .map(MLArray::Float32Array)
                .map_err(|e| e.to_string())
        }
        MLDataType::F16 => {
            let data = read_dense_vec::<half::f16>(slice, count);
            ndarray::Array::from_shape_vec(shape.to_vec(), data)
                .map(MLArray::Float16Array)
                .map_err(|e| e.to_string())
        }
        MLDataType::I32 => {
            let data = read_dense_vec::<i32>(slice, count);
            ndarray::Array::from_shape_vec(shape.to_vec(), data)
                .map(MLArray::Int32Array)
                .map_err(|e| e.to_string())
        }
        MLDataType::I8 => {
            let data = read_dense_vec::<i8>(slice, count);
            ndarray::Array::from_shape_vec(shape.to_vec(), data)
                .map(MLArray::Int8Array)
                .map_err(|e| e.to_string())
        }
    }
}

fn read_dense_vec<T: Copy>(bytes: &[u8], count: usize) -> Vec<T> {
    let ptr = bytes.as_ptr().cast::<T>();
    if (ptr as usize) % std::mem::align_of::<T>() == 0 {
        unsafe { std::slice::from_raw_parts(ptr, count) }.to_vec()
    } else {
        let mut out = Vec::with_capacity(count);
        for index in 0..count {
            out.push(unsafe { std::ptr::read_unaligned(ptr.add(index)) });
        }
        out
    }
}

fn run_prediction(
    model: &MLModel,
    provider: &ProtocolObject<dyn MLFeatureProvider>,
    state: Option<&MLState>,
    options: &MLPredictionOptions,
) -> Result<Retained<ProtocolObject<dyn MLFeatureProvider>>, Retained<NSError>> {
    if let Some(state) = state {
        unsafe {
            model.predictionFromFeatures_usingState_options_error(provider, state, options)
        }
    } else {
        unsafe { model.predictionFromFeatures_options_error(provider, options) }
    }
}

/// Asynchronous prediction with timeout (macOS 14+).
///
/// The input provider is kept alive inside the completion block `Arc` so timing
/// out cannot cause a use-after-free. Note that Core ML cannot forcibly abort
/// an already-executing prediction.
pub(crate) fn predict_with_timeout(
    model: &MLModel,
    inputs: &FeatureMap,
    timeout: Duration,
) -> Result<FeatureMap, CoreMLError> {
    if !macos_14() {
        return Err(CoreMLError::UnsupportedOs {
            api: "predictionFromFeatures:options:completionHandler:",
            required: "14.0",
        });
    }
    struct SendMap(FeatureMap);
    unsafe impl Send for SendMap {}

    struct SendProvider(Retained<objc2_core_ml::MLDictionaryFeatureProvider>);
    unsafe impl Send for SendProvider {}
    unsafe impl Sync for SendProvider {}

    with_pool(|| {
        let provider = Arc::new(SendProvider(build_feature_provider(inputs, None)?));
        let options = unsafe { MLPredictionOptions::new() };
        let slot: PredictWaitSlot<SendMap> = Arc::new((Mutex::new(None), Condvar::new()));
        let cb_slot = Arc::clone(&slot);
        let cb_provider = Arc::clone(&provider);

        let handler = RcBlock::new(
            move |output: *mut ProtocolObject<dyn MLFeatureProvider>, error: *mut NSError| {
                // Keep input provider alive until Core ML invokes this callback.
                let _keep_input_alive = &cb_provider;
                let res = with_pool(|| {
                    if let Some(error) = unsafe { error.as_ref() } {
                        Err(CoreMLError::Native(Box::new(error_from_nserror(error))))
                    } else if let Some(output) = unsafe { Retained::retain(output) } {
                        extract_feature_map(&output)
                            .map(SendMap)
                            .map_err(CoreMLError::InvalidOutput)
                    } else {
                        Err(CoreMLError::Native(Box::new(NativeCoreMLError::bridge(
                            "Core ML returned neither an output nor an error",
                        ))))
                    }
                });
                let (lock, cvar) = &*cb_slot;
                if let Ok(mut guard) = lock.lock() {
                    *guard = Some(res);
                    cvar.notify_one();
                }
            },
        );
        unsafe {
            model.predictionFromFeatures_options_completionHandler(
                ProtocolObject::from_ref(&*provider.0),
                &options,
                &handler,
            )
        };

        let (lock, cvar) = &*slot;
        let deadline = Instant::now() + timeout;
        let mut guard = lock
            .lock()
            .map_err(|_| CoreMLError::InvalidInput("predict timeout lock poisoned".into()))?;
        loop {
            if let Some(res) = guard.take() {
                return res.map(|s| s.0);
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(CoreMLError::Timeout(timeout));
            }
            let (next_guard, wait_res) = cvar
                .wait_timeout(guard, remaining)
                .map_err(|_| CoreMLError::InvalidInput("predict timeout lock poisoned".into()))?;
            guard = next_guard;
            if let Some(res) = guard.take() {
                return res.map(|s| s.0);
            }
            if wait_res.timed_out() {
                return Err(CoreMLError::Timeout(timeout));
            }
        }
    })
}

pub(crate) fn predict_batch_native(
    model: &MLModel,
    source: Box<dyn crate::batch::BatchDataSource>,
) -> Result<Vec<FeatureMap>, CoreMLError> {
    with_pool(|| {
        let count = source.len();
        if count == 0 {
            return Ok(Vec::new());
        }
        let batch_provider = RustBatchProvider::new(source);
        // Never attach `outputBackings` to `predictionsFromBatch:` per MLPredictionOptions.h.
        let options = unsafe { MLPredictionOptions::new() };
        let result = unsafe {
            model.predictionsFromBatch_options_error(
                ProtocolObject::from_ref(&*batch_provider),
                &options,
            )
        };
        if let Some(source_err) = batch_provider.take_error() {
            return Err(source_err);
        }
        let output_batch = result.map_err(|err| CoreMLError::Native(Box::new(error_from_nserror(&err))))?;
        let out_count = unsafe { output_batch.count() };
        if out_count < 0 {
            return Err(CoreMLError::InvalidOutput(format!(
                "Core ML returned negative batch output count: {out_count}"
            )));
        }
        let mut results = Vec::with_capacity(out_count as usize);
        for index in 0..out_count {
            let item = unsafe { output_batch.featuresAtIndex(index) };
            results.push(extract_feature_map(&item).map_err(CoreMLError::InvalidOutput)?);
        }
        Ok(results)
    })
}

pub(crate) fn new_state(model: &MLModel) -> Result<Retained<MLState>, CoreMLError> {
    if !macos_15() {
        return Err(CoreMLError::UnsupportedOs {
            api: "MLModel::newState",
            required: "15.0",
        });
    }
    Ok(with_pool(|| unsafe { model.newState() }))
}
