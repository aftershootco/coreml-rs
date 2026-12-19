//! CoreML inference layer implemented directly on top of Apple's Objective-C
//! CoreML framework through `objc2`.
//!
//! All CoreML framework classes and methods used here are provided directly by
//! `objc2-core-ml`, including asynchronous compilation via
//! `+[MLModel compileModelAtURL:completionHandler:]`.

#![allow(non_snake_case)]

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::{mpsc, Arc, Mutex};
use std::time::Instant;

use block2::{DynBlock, RcBlock};
use half::f16;
use objc2::rc::{autoreleasepool, Retained};
use objc2::runtime::{AnyObject, NSObjectProtocol, ProtocolObject};
use objc2::{msg_send, sel, AnyThread};
use objc2_core_ml::{
    MLArrayBatchProvider, MLBatchProvider, MLComputeUnits, MLDictionaryFeatureProvider,
    MLFeatureDescription, MLFeatureProvider, MLFeatureValue, MLModel, MLModelAsset,
    MLModelConfiguration, MLModelCreatorDefinedKey, MLModelDescription, MLMultiArray,
    MLMultiArrayConstraint, MLMultiArrayDataType, MLMultiArrayShapeConstraintType,
    MLPredictionOptions,
};
use objc2_foundation::{
    NSArray, NSData, NSDebugDescriptionErrorKey, NSDictionary, NSError,
    NSMultipleUnderlyingErrorsKey, NSNumber, NSString, NSUnderlyingErrorKey, NSURL,
};

use crate::error::{MLModelErrorCode, NativeCoreMLError};
use crate::mlarray::MLArray;
pub use crate::options::ComputePlatform;

const MAX_ERROR_DEPTH: usize = 8;

/// Compiles a `.mlmodel` or `.mlpackage` via `objc2-core-ml`.
fn compile_model_at_url(model_url: &NSURL) -> Result<Retained<NSURL>, NativeCoreMLError> {
    if !objc2::available!(macos = 13.0) {
        #[allow(deprecated)]
        return unsafe { MLModel::compileModelAtURL_error(model_url) }
            .map_err(|err| error_from_nserror(&err));
    }
    struct SendUrl(Retained<NSURL>);
    // SAFETY: `NSURL` is immutable and ownership moves from Core ML's callback
    // thread to the waiting caller.
    unsafe impl Send for SendUrl {}

    let (sender, receiver) = mpsc::sync_channel(1);
    let handler = RcBlock::new(move |compiled: *mut NSURL, error: *mut NSError| {
        let result = if let Some(error) = unsafe { error.as_ref() } {
            Err(error_from_nserror(error))
        } else if let Some(url) = unsafe { Retained::retain(compiled) } {
            Ok(SendUrl(url))
        } else {
            Err(NativeCoreMLError::bridge(
                "MLModel.compileModelAtURL failed without reporting an error",
            ))
        };
        let _ = sender.send(result);
    });
    // SAFETY: `model_url` is a valid `NSURL` and `handler` stays valid until
    // Core ML retains/invokes it.
    unsafe { MLModel::compileModelAtURL_completionHandler(model_url, &handler) };
    let SendUrl(url) = receiver.recv().map_err(|_| {
        NativeCoreMLError::bridge("Core ML dropped the compile completion handler")
    })??;
    Ok(url)
}

fn compute_units_for(platform: ComputePlatform) -> MLComputeUnits {
    match platform {
        ComputePlatform::Cpu => MLComputeUnits::CPUOnly,
        ComputePlatform::CpuAndANE => MLComputeUnits::CPUAndNeuralEngine,
        ComputePlatform::CpuAndGpu => MLComputeUnits::CPUAndGPU,
        ComputePlatform::All => MLComputeUnits::All,
    }
}

/// Parsed shape constraint for a model input feature.
#[derive(Clone, Debug)]
pub(crate) enum ShapeConstraintSpec {
    Exact(Vec<usize>),
    Enumerated(Vec<Vec<usize>>),
    /// Per-dimension `(location, length)` from `NSRange`; valid when
    /// `dim >= location && (dim - location) < length`.
    Range(Vec<(usize, usize)>),
    Any,
}

impl ShapeConstraintSpec {
    pub(crate) fn matches(&self, shape: &[usize]) -> bool {
        match self {
            Self::Exact(expected) => expected == shape,
            Self::Enumerated(allowed) => allowed.iter().any(|candidate| candidate == shape),
            Self::Range(ranges) => {
                ranges.len() == shape.len()
                    && shape
                        .iter()
                        .zip(ranges)
                        .all(|(&dim, &(loc, len))| dim >= loc && (dim - loc) < len)
            }
            Self::Any => true,
        }
    }

    pub(crate) fn describe(&self) -> String {
        match self {
            Self::Exact(expected) => format!("{expected:?}"),
            Self::Enumerated(allowed) => format!("one of {allowed:?}"),
            Self::Range(ranges) => {
                let formatted: Vec<String> = ranges
                    .iter()
                    .map(|&(loc, len)| {
                        if len == 0 {
                            format!("{loc}..<empty>")
                        } else {
                            let max = loc.saturating_add(len - 1);
                            format!("{loc}..={max}")
                        }
                    })
                    .collect();
                format!("[{}]", formatted.join(", "))
            }
            Self::Any => "any shape".to_string(),
        }
    }
}

/// An allocation handed to CoreML by the caller.
///
/// The caller `mem::forget`s its `Vec` once the backing is installed, so this
/// owns the allocation and frees it either when the prediction extracts the
/// data (`into_vec`) or when the backing is dropped without being read.
struct RawBuffer<T> {
    ptr: NonNull<T>,
    len: usize,
    cap: usize,
}

impl<T> RawBuffer<T> {
    fn new(ptr: *mut T, len: usize, cap: usize) -> Option<Self> {
        NonNull::new(ptr).map(|ptr| Self { ptr, len, cap })
    }

    fn from_vec(vec: Vec<T>) -> Option<Self> {
        let mut vec = std::mem::ManuallyDrop::new(vec);
        let ptr = vec.as_mut_ptr();
        let len = vec.len();
        let cap = vec.capacity();
        NonNull::new(ptr).map(|ptr| Self { ptr, len, cap })
    }

    fn len(&self) -> usize {
        self.len
    }

    fn into_vec(self) -> Vec<T> {
        let this = std::mem::ManuallyDrop::new(self);
        // SAFETY: `this` owns the allocation and is not dropped afterwards.
        unsafe { Vec::from_raw_parts(this.ptr.as_ptr(), this.len, this.cap) }
    }
}

impl<T> Drop for RawBuffer<T> {
    fn drop(&mut self) {
        // SAFETY: `self` owns the allocation and this runs exactly once.
        unsafe {
            drop(Vec::from_raw_parts(self.ptr.as_ptr(), self.len, self.cap));
        }
    }
}

struct SendRawBuffer<T>(#[allow(dead_code)] RawBuffer<T>);
// SAFETY: ownership is transferred exclusively to the CoreML deallocator block.
unsafe impl<T: Send> Send for SendRawBuffer<T> {}

/// A caller-owned output buffer of one of the supported element types.
enum BackingBuffer {
    F32(RawBuffer<f32>),
    F16(RawBuffer<u16>),
    F16Half(RawBuffer<f16>),
}

impl BackingBuffer {
    fn len(&self) -> usize {
        match self {
            Self::F32(buf) => buf.len(),
            Self::F16(buf) => buf.len(),
            Self::F16Half(buf) => buf.len(),
        }
    }
}

enum OutputEntry {
    Backed {
        shape: Vec<usize>,
        buffer: BackingBuffer,
    },
    Array(Retained<MLMultiArray>),
    Missing(String),
}

/// A single prediction's outputs.
///
/// `Entries` outputs point straight at caller-provided buffers when CoreML
/// accepted the backing (verified by object identity) or hold the framework's
/// returned `MLMultiArray` when CoreML allocated its own array; `Provider`
/// outputs come from copy-out or batch predictions.
pub struct ModelOutput {
    inner: OutputInner,
    error: Option<NativeCoreMLError>,
}

enum OutputInner {
    Entries(HashMap<String, OutputEntry>),
    Provider(Retained<ProtocolObject<dyn MLFeatureProvider>>),
    Empty,
}

impl ModelOutput {
    fn failed(error: NativeCoreMLError) -> Self {
        Self {
            inner: OutputInner::Empty,
            error: Some(error),
        }
    }

    pub fn getError(&self) -> Option<String> {
        self.error.as_ref().map(ToString::to_string)
    }

    pub fn native_error(&self) -> Option<&NativeCoreMLError> {
        self.error.as_ref()
    }

    pub(crate) fn take_output_f32(&mut self, name: &str) -> Result<(Vec<usize>, Vec<f32>), String> {
        with_pool(|| match &mut self.inner {
            OutputInner::Entries(entries) => match entries.remove(name) {
                Some(OutputEntry::Backed {
                    shape,
                    buffer: BackingBuffer::F32(buffer),
                }) => Ok((shape, buffer.into_vec())),
                Some(OutputEntry::Backed { buffer, .. }) => {
                    drop(buffer);
                    Err(format!("output '{name}' backing type mismatch (expected f32)"))
                }
                Some(OutputEntry::Array(array)) => {
                    copy_typed::<f32>(&array, MLMultiArrayDataType::Float32)
                }
                Some(OutputEntry::Missing(message)) => Err(message),
                None => Err(format!("missing output '{name}'")),
            },
            OutputInner::Provider(provider) => multi_array_value(provider, name)
                .ok_or_else(|| format!("missing output '{name}'"))
                .and_then(|array| copy_typed::<f32>(&array, MLMultiArrayDataType::Float32)),
            OutputInner::Empty => Err(self
                .getError()
                .unwrap_or_else(|| format!("missing output '{name}'"))),
        })
    }

    pub(crate) fn take_output_f16(&mut self, name: &str) -> Result<(Vec<usize>, Vec<f16>), String> {
        with_pool(|| match &mut self.inner {
            OutputInner::Entries(entries) => match entries.remove(name) {
                Some(OutputEntry::Backed {
                    shape,
                    buffer: BackingBuffer::F16Half(buffer),
                }) => Ok((shape, buffer.into_vec())),
                Some(OutputEntry::Backed {
                    shape,
                    buffer: BackingBuffer::F16(buffer),
                }) => Ok((
                    shape,
                    buffer.into_vec().into_iter().map(f16::from_bits).collect(),
                )),
                Some(OutputEntry::Backed { buffer, .. }) => {
                    drop(buffer);
                    Err(format!("output '{name}' backing type mismatch (expected f16)"))
                }
                Some(OutputEntry::Array(array)) => {
                    copy_typed::<f16>(&array, MLMultiArrayDataType::Float16)
                }
                Some(OutputEntry::Missing(message)) => Err(message),
                None => Err(format!("missing output '{name}'")),
            },
            OutputInner::Provider(provider) => multi_array_value(provider, name)
                .ok_or_else(|| format!("missing output '{name}'"))
                .and_then(|array| copy_typed::<f16>(&array, MLMultiArrayDataType::Float16)),
            OutputInner::Empty => Err(self
                .getError()
                .unwrap_or_else(|| format!("missing output '{name}'"))),
        })
    }

    /// Moves the f32 backing buffer or copies the f32 output array for `name`.
    pub fn outputF32(&mut self, name: String) -> Vec<f32> {
        match self.take_output_f32(&name) {
            Ok((_, data)) => data,
            Err(err) => {
                log(&format!("failed to read f32 output `{name}`: {err}"));
                Vec::new()
            }
        }
    }

    /// Moves the f16 backing buffer or copies the f16 output array for `name`.
    pub fn outputU16(&mut self, name: String) -> Vec<u16> {
        with_pool(|| match &mut self.inner {
            OutputInner::Entries(entries) => match entries.remove(&name) {
                Some(OutputEntry::Backed {
                    buffer: BackingBuffer::F16(buffer),
                    ..
                }) => buffer.into_vec(),
                Some(OutputEntry::Backed {
                    buffer: BackingBuffer::F16Half(buffer),
                    ..
                }) => buffer.into_vec().into_iter().map(f16::to_bits).collect(),
                Some(OutputEntry::Backed { buffer, .. }) => {
                    drop(buffer);
                    Vec::new()
                }
                Some(OutputEntry::Array(array)) => {
                    copy_typed::<u16>(&array, MLMultiArrayDataType::Float16)
                        .map(|(_, data)| data)
                        .unwrap_or_else(|err| {
                            log(&format!("failed to read f16 output `{name}`: {err}"));
                            Vec::new()
                        })
                }
                Some(OutputEntry::Missing(_)) | None => Vec::new(),
            },
            OutputInner::Provider(provider) => multi_array_value(provider, &name)
                .map_or_else(Vec::new, |array| {
                    copy_typed::<u16>(&array, MLMultiArrayDataType::Float16)
                        .map(|(_, data)| data)
                        .unwrap_or_else(|err| {
                            log(&format!("failed to read f16 output `{name}`: {err}"));
                            Vec::new()
                        })
                }),
            OutputInner::Empty => Vec::new(),
        })
    }

    pub fn outputI32(&mut self, name: String) -> Vec<i32> {
        with_pool(|| match &mut self.inner {
            OutputInner::Entries(entries) => match entries.remove(&name) {
                Some(OutputEntry::Array(array)) => {
                    copy_typed::<i32>(&array, MLMultiArrayDataType::Int32)
                        .map(|(_, data)| data)
                        .unwrap_or_else(|err| {
                            log(&format!("failed to read i32 output `{name}`: {err}"));
                            Vec::new()
                        })
                }
                Some(OutputEntry::Backed { buffer, .. }) => {
                    drop(buffer);
                    Vec::new()
                }
                Some(OutputEntry::Missing(_)) | None => Vec::new(),
            },
            OutputInner::Provider(provider) => multi_array_value(provider, &name)
                .map_or_else(Vec::new, |array| {
                    copy_typed::<i32>(&array, MLMultiArrayDataType::Int32)
                        .map(|(_, data)| data)
                        .unwrap_or_else(|err| {
                            log(&format!("failed to read i32 output `{name}`: {err}"));
                            Vec::new()
                        })
                }),
            OutputInner::Empty => Vec::new(),
        })
    }

    /// Returns the runtime shape of the multi-array output `name`, if present.
    pub fn output_shape(&self, name: &str) -> Option<Vec<usize>> {
        with_pool(|| match &self.inner {
            OutputInner::Entries(entries) => match entries.get(name) {
                Some(OutputEntry::Backed { shape, .. }) => Some(shape.clone()),
                Some(OutputEntry::Array(array)) => {
                    let shape = unsafe { array.shape() };
                    array_to_shape_checked(&shape).ok()
                }
                Some(OutputEntry::Missing(_)) | None => None,
            },
            OutputInner::Provider(provider) => {
                multi_array_value(provider, name).and_then(|array| {
                    let shape = unsafe { array.shape() };
                    array_to_shape_checked(&shape).ok()
                })
            }
            OutputInner::Empty => None,
        })
    }

    pub fn outputDescription(&self) -> Vec<String> {
        with_pool(|| match &self.inner {
            OutputInner::Entries(entries) => entries
                .iter()
                .map(|(name, entry)| match entry {
                    OutputEntry::Backed { shape, .. } => format!("{name}:backed{shape:?}"),
                    OutputEntry::Array(array) => format!("{name}:{}", description_of(&**array)),
                    OutputEntry::Missing(msg) => format!("{name}:missing({msg})"),
                })
                .collect(),
            OutputInner::Provider(provider) => {
                let names = unsafe { provider.featureNames() }.allObjects();
                (0..names.len())
                    .filter_map(|index| {
                        let name = names.objectAtIndex(index);
                        let array = multi_array_value(provider, &name.to_string())?;
                        Some(format!("{}:{}", name, description_of(&*array)))
                    })
                    .collect()
            }
            OutputInner::Empty => Vec::new(),
        })
    }
}

/// The results of a batch prediction.
pub struct BatchOutput {
    provider: Option<Retained<ProtocolObject<dyn MLBatchProvider>>>,
    error: Option<NativeCoreMLError>,
}

impl BatchOutput {
    fn failed(error: NativeCoreMLError) -> Self {
        Self {
            provider: None,
            error: Some(error),
        }
    }

    pub fn getError(&self) -> Option<String> {
        self.error.as_ref().map(ToString::to_string)
    }

    pub fn native_error(&self) -> Option<&NativeCoreMLError> {
        self.error.as_ref()
    }

    pub fn count(&self) -> isize {
        self.provider
            .as_ref()
            .map_or(0, |provider| unsafe { provider.count() })
    }

    pub fn for_idx(&self, at: isize) -> ModelOutput {
        with_pool(|| {
            let Some(provider) = &self.provider else {
                return ModelOutput {
                    inner: OutputInner::Empty,
                    error: self.error.clone(),
                };
            };
            let count = unsafe { provider.count() };
            if at < 0 || at >= count {
                return ModelOutput::failed(NativeCoreMLError::bridge(&format!(
                    "batch output index {at} out of bounds for count {count}"
                )));
            }
            ModelOutput {
                inner: OutputInner::Provider(unsafe { provider.featuresAtIndex(at) }),
                error: None,
            }
        })
    }
}

/// Model input/output descriptions, rendered the way CoreML renders them.
pub struct ModelDescription {
    description: Option<Retained<MLModelDescription>>,
}

impl ModelDescription {
    fn new(description: Option<Retained<MLModelDescription>>) -> Self {
        Self { description }
    }

    fn inputs_by_name(&self) -> Option<Retained<NSDictionary<NSString, MLFeatureDescription>>> {
        self.description
            .as_ref()
            .map(|description| unsafe { description.inputDescriptionsByName() })
    }

    fn outputs_by_name(&self) -> Option<Retained<NSDictionary<NSString, MLFeatureDescription>>> {
        self.description
            .as_ref()
            .map(|description| unsafe { description.outputDescriptionsByName() })
    }

    pub fn creator_metadata(&self) -> HashMap<String, String> {
        let (Some(description), Some(key)) =
            (self.description.as_ref(), unsafe { MLModelCreatorDefinedKey })
        else {
            return HashMap::new();
        };
        let metadata = unsafe { description.metadata() };
        let Some(entries) = metadata
            .objectForKey(key)
            .and_then(|entries| entries.downcast::<NSDictionary>().ok())
        else {
            return HashMap::new();
        };
        let (keys, values) = entries.to_vecs();
        keys.into_iter()
            .zip(values)
            .filter_map(|(key, value)| {
                let key = key.downcast::<NSString>().ok()?.to_string();
                let value = value.downcast::<NSString>().ok()?.to_string();
                Some((key, value))
            })
            .collect()
    }

    pub fn inputs(&self) -> Vec<String> {
        with_pool(|| {
            self.inputs_by_name()
                .map(|descriptions| {
                    descriptions
                        .to_vecs()
                        .1
                        .iter()
                        .map(|description| description_of(&**description))
                        .collect()
                })
                .unwrap_or_default()
        })
    }

    pub fn outputs(&self) -> Vec<String> {
        with_pool(|| {
            self.outputs_by_name()
                .map(|descriptions| {
                    descriptions
                        .to_vecs()
                        .1
                        .iter()
                        .map(|description| description_of(&**description))
                        .collect()
                })
                .unwrap_or_default()
        })
    }

    pub fn input_names(&self) -> Vec<String> {
        with_pool(|| {
            self.inputs_by_name()
                .map(|descriptions| {
                    descriptions
                        .to_vecs()
                        .0
                        .iter()
                        .map(|name| name.to_string())
                        .collect()
                })
                .unwrap_or_default()
        })
    }

    pub(crate) fn inputs_info(&self) -> Vec<(String, Vec<usize>, String)> {
        with_pool(|| {
            let Some(descriptions) = self.inputs_by_name() else {
                return Vec::new();
            };
            let (names, features) = descriptions.to_vecs();
            let mut inputs: Vec<_> = names
                .iter()
                .zip(features)
                .map(|(name, feature)| {
                    let (shape, dtype) = match unsafe { feature.multiArrayConstraint() } {
                        Some(constraint) => {
                            let shape = unsafe { constraint.shape() };
                            let dtype = data_type_name(unsafe { constraint.dataType() });
                            (array_to_shape_lossy(&shape), dtype)
                        }
                        None => (Vec::new(), "unsupported"),
                    };
                    (name.to_string(), shape, dtype.to_string())
                })
                .collect();
            inputs.sort_unstable_by(|left, right| left.0.cmp(&right.0));
            inputs
        })
    }

    pub(crate) fn input_shape_constraints(&self) -> HashMap<String, ShapeConstraintSpec> {
        with_pool(|| {
            let Some(descriptions) = self.inputs_by_name() else {
                return HashMap::new();
            };
            let (names, features) = descriptions.to_vecs();
            names
                .iter()
                .zip(features)
                .map(|(name, feature)| {
                    let spec = match unsafe { feature.multiArrayConstraint() } {
                        Some(constraint) => shape_constraint_spec(&constraint),
                        None => ShapeConstraintSpec::Exact(Vec::new()),
                    };
                    (name.to_string(), spec)
                })
                .collect()
        })
    }

    pub(crate) fn output_allows_backing(&self, name: &str) -> bool {
        with_pool(|| {
            let Some(description) = self
                .outputs_by_name()
                .and_then(|descriptions| descriptions.objectForKey(&NSString::from_str(name)))
            else {
                return false;
            };
            let Some(constraint) = (unsafe { description.multiArrayConstraint() }) else {
                return false;
            };
            let shape = unsafe { constraint.shape() };
            let Ok(shape) = array_to_shape_checked(&shape) else {
                return false;
            };
            allows_static_backing(&constraint, &shape)
        })
    }

    pub fn output_names(&self) -> Vec<String> {
        with_pool(|| {
            self.outputs_by_name()
                .map(|descriptions| {
                    descriptions
                        .to_vecs()
                        .0
                        .iter()
                        .map(|name| name.to_string())
                        .collect()
                })
                .unwrap_or_default()
        })
    }

    pub fn output_type(&self, name: String) -> String {
        with_pool(|| {
            let Some(description) = self
                .outputs_by_name()
                .and_then(|descriptions| descriptions.objectForKey(&NSString::from_str(&name)))
            else {
                return String::new();
            };
            let Some(constraint) = (unsafe { description.multiArrayConstraint() }) else {
                return String::new();
            };
            match unsafe { constraint.dataType() } {
                MLMultiArrayDataType::Float32 => "f32".to_string(),
                MLMultiArrayDataType::Float16 => "f16".to_string(),
                MLMultiArrayDataType::Float64 => "f64".to_string(),
                MLMultiArrayDataType::Int32 => "i32".to_string(),
                MLMultiArrayDataType::Int8 => "i8".to_string(),
                _ => String::new(),
            }
        })
    }

    pub fn output_shape(&self, name: String) -> Vec<usize> {
        with_pool(|| {
            self.outputs_by_name()
                .and_then(|descriptions| descriptions.objectForKey(&NSString::from_str(&name)))
                .map(|description| feature_shape(&description))
                .unwrap_or_default()
        })
    }

    pub fn input_shape(&self, name: String) -> Vec<usize> {
        with_pool(|| {
            self.inputs_by_name()
                .and_then(|descriptions| descriptions.objectForKey(&NSString::from_str(&name)))
                .map(|description| feature_shape(&description))
                .unwrap_or_default()
        })
    }
}

fn data_type_name(dtype: MLMultiArrayDataType) -> &'static str {
    match dtype {
        MLMultiArrayDataType::Float32 => "f32",
        MLMultiArrayDataType::Float16 => "f16",
        MLMultiArrayDataType::Float64 => "f64",
        MLMultiArrayDataType::Int32 => "i32",
        MLMultiArrayDataType::Int8 => "i8",
        _ => "unsupported",
    }
}

fn allows_static_backing(constraint: &MLMultiArrayConstraint, shape: &[usize]) -> bool {
    if shape.is_empty() || shape.contains(&0) {
        return false;
    }
    let shape_constraint = unsafe { constraint.shapeConstraint() };
    let constraint_type = unsafe { shape_constraint.r#type() };
    constraint_type == MLMultiArrayShapeConstraintType::Unspecified
}

fn shape_constraint_spec(constraint: &MLMultiArrayConstraint) -> ShapeConstraintSpec {
    let shape_constraint = unsafe { constraint.shapeConstraint() };
    match unsafe { shape_constraint.r#type() } {
        MLMultiArrayShapeConstraintType::Enumerated => {
            let shapes = unsafe { shape_constraint.enumeratedShapes() };
            let mut allowed = Vec::with_capacity(shapes.len());
            for index in 0..shapes.len() {
                if let Ok(dims) = array_to_shape_checked(&shapes.objectAtIndex(index)) {
                    allowed.push(dims);
                }
            }
            if allowed.is_empty() {
                ShapeConstraintSpec::Any
            } else {
                ShapeConstraintSpec::Enumerated(allowed)
            }
        }
        MLMultiArrayShapeConstraintType::Range => {
            let ranges = unsafe { shape_constraint.sizeRangeForDimension() };
            let dims = (0..ranges.len())
                .map(|index| {
                    let range = unsafe { ranges.objectAtIndex(index).rangeValue() };
                    (range.location, range.length)
                })
                .collect();
            ShapeConstraintSpec::Range(dims)
        }
        _ => {
            let shape = unsafe { constraint.shape() };
            match array_to_shape_checked(&shape) {
                Ok(dims) if !dims.is_empty() => ShapeConstraintSpec::Exact(dims),
                _ => ShapeConstraintSpec::Any,
            }
        }
    }
}

/// A loaded (or loadable) single-prediction CoreML model.
pub struct Model {
    compiled_path: Option<PathBuf>,
    model_asset: Option<Retained<MLModelAsset>>,
    /// The specification and blob `NSData` of an in-memory package. CoreML
    /// resolves blob references lazily during the async asset load, so the
    /// backing data must outlive this model.
    package_data: Vec<Retained<NSData>>,
    model: Option<Retained<MLModel>>,
    inputs: HashMap<String, Retained<MLFeatureValue>>,
    outputs: HashMap<String, (Retained<MLMultiArray>, BackingBuffer)>,
    compute_units: MLComputeUnits,
    function_name: Option<String>,
    /// Set when CoreML rejects output backings (dynamically-shaped outputs)
    /// or when output backings are explicitly disabled via options, after which
    /// predictions copy their outputs out instead.
    backings_unsupported: bool,
    load_error: Option<NativeCoreMLError>,
}

// SAFETY: `MLModel` is documented as safe for concurrent predictions, and every
// mutable field is only touched through `&mut self` (enforced by the wrappers in
// `mlmodel`).
unsafe impl Send for Model {}

impl Model {
    pub fn with_function_name(mut self, function_name: Option<String>) -> Self {
        self.function_name = function_name;
        self
    }

    /// Disables caller-provided zero-copy output backings, copying outputs out
    /// of CoreML's own buffers instead. Use for models with dynamic or
    /// data-dependent output shapes where CoreML rejects output backings.
    pub fn with_disable_output_backing(mut self, disable: bool) -> Self {
        if disable {
            self.backings_unsupported = true;
        }
        self
    }

    fn empty(compute: ComputePlatform) -> Self {
        Self {
            compiled_path: None,
            model_asset: None,
            package_data: Vec::new(),
            model: None,
            inputs: HashMap::new(),
            outputs: HashMap::new(),
            compute_units: compute_units_for(compute),
            function_name: None,
            backings_unsupported: false,
            load_error: None,
        }
    }

    /// Loads a model from a path, compiling `.mlpackage`/`.mlmodel` sources when
    /// `compiled` is false.
    fn from_path(path: &Path, compute: ComputePlatform, compiled: bool) -> Self {
        with_pool(|| {
            let mut model = Self::empty(compute);
            if compiled {
                model.compiled_path = Some(path.to_path_buf());
                return model;
            }
            match compile_model(path) {
                Ok(compiled_path) => model.compiled_path = Some(compiled_path),
                Err(err) => {
                    log(&format!("failed to compile {}: {err}", path.display()));
                    model.load_error = Some(err);
                }
            }
            model
        })
    }

    /// Builds a model from an in-memory specification (`.mlmodel` bytes).
    ///
    /// # Safety
    ///
    /// `ptr` must come from a `Vec<u8>` whose length and capacity both equal
    /// `len` (or `len == 0`), forgotten by the caller.
    unsafe fn from_asset(ptr: *mut u8, len: isize, compute: ComputePlatform) -> Self {
        with_pool(|| {
            let mut model = Self::empty(compute);
            if len < 0 {
                model.load_error = Some(NativeCoreMLError::bridge("negative asset buffer length"));
                return model;
            }
            let len = len as usize;
            let buffer = if len == 0 {
                Vec::new()
            } else if ptr.is_null() {
                model.load_error = Some(NativeCoreMLError::bridge("null asset buffer pointer"));
                return model;
            } else {
                // SAFETY: caller contract guarantees ownership of `ptr..ptr+len`.
                Vec::from_raw_parts(ptr, len, len)
            };
            let data = NSData::from_vec(buffer);
            match MLModelAsset::modelAssetWithSpecificationData_error(&data) {
                Ok(asset) => {
                    model.model_asset = Some(asset);
                    model.package_data.push(data);
                }
                Err(err) => {
                    let native = error_from_nserror(&err);
                    log(&format!("failed to read model specification: {native}"));
                    model.load_error = Some(native);
                }
            }
            model
        })
    }

    pub fn load(&mut self) -> bool {
        if let Err(error) = self.try_load() {
            log(&error.to_string());
            return false;
        }
        true
    }

    pub(crate) fn try_load(&mut self) -> Result<(), NativeCoreMLError> {
        if let Some(err) = &self.load_error {
            return Err(err.clone());
        }
        if self.model.is_none() {
            self.model = Some(load_model(
                self.compiled_path.as_deref(),
                self.model_asset.as_deref(),
                self.compute_units,
                self.function_name.as_deref(),
            )?);
        }
        Ok(())
    }

    pub fn unload(&mut self) -> bool {
        if self.load_error.is_some() {
            return false;
        }
        self.model = None;
        true
    }

    /// Whether construction failed.
    pub fn failed(&self) -> bool {
        self.load_error.is_some()
    }

    pub(crate) fn compiled_path_buf(&self) -> Option<&Path> {
        self.compiled_path.as_deref()
    }

    pub fn compiled_path(&self) -> Option<String> {
        with_pool(|| {
            self.compiled_path.as_ref().map(|path| {
                file_url(path)
                    .ok()
                    .and_then(|url| url.absoluteString().map(|url| url.to_string()))
                    .unwrap_or_else(|| path.to_string_lossy().into_owned())
            })
        })
    }

    pub fn description(&self) -> ModelDescription {
        with_pool(|| {
            ModelDescription::new(
                self.model
                    .as_ref()
                    .map(|model| unsafe { model.modelDescription() }),
            )
        })
    }

    pub(crate) fn clear_inputs(&mut self) {
        self.inputs.clear();
    }

    pub(crate) fn clear_outputs(&mut self) {
        self.outputs.clear();
    }

    fn output_description(&self, name: &str) -> Option<Retained<MLFeatureDescription>> {
        let model = self.model.as_ref()?;
        let desc = unsafe { model.modelDescription() };
        let outputs = unsafe { desc.outputDescriptionsByName() };
        outputs.objectForKey(&NSString::from_str(name))
    }

    /// # Safety
    ///
    /// `data` must be a valid pointer to a `Vec<f32>` allocation with length and
    /// capacity `len` (forgotten by the caller), containing at least the product
    /// of `shape` elements.
    pub unsafe fn bindInputF32(
        &mut self,
        shape: Vec<usize>,
        feature_name: String,
        data: *mut f32,
        len: usize,
    ) -> bool {
        self.bind_input_raw::<f32>(
            shape,
            feature_name,
            data,
            len,
            MLMultiArrayDataType::Float32,
        )
    }

    /// Whether this model still uses zero-copy output backings. False when
    /// disabled via options or once CoreML has rejected them for a
    /// dynamically-shaped output.
    pub fn backings_supported(&self) -> bool {
        !self.backings_unsupported
    }

    /// # Safety
    ///
    /// `data` must be a valid pointer to a `Vec<u16>` allocation with length and
    /// capacity `len` (forgotten by the caller), containing at least the product
    /// of `shape` elements.
    pub unsafe fn bindInputU16(
        &mut self,
        shape: Vec<usize>,
        feature_name: String,
        data: *mut u16,
        len: usize,
    ) -> bool {
        self.bind_input_raw::<u16>(
            shape,
            feature_name,
            data,
            len,
            MLMultiArrayDataType::Float16,
        )
    }

    /// # Safety
    ///
    /// `data` must be a valid pointer to a `Vec<i32>` allocation with length and
    /// capacity `len` (forgotten by the caller), containing at least the product
    /// of `shape` elements.
    pub unsafe fn bindInputI32(
        &mut self,
        shape: Vec<usize>,
        feature_name: String,
        data: *mut i32,
        len: usize,
    ) -> bool {
        self.bind_input_raw::<i32>(shape, feature_name, data, len, MLMultiArrayDataType::Int32)
    }

    pub(crate) fn bind_input_vec<T: Send + 'static>(
        &mut self,
        shape: Vec<usize>,
        feature_name: String,
        data: Vec<T>,
        data_type: MLMultiArrayDataType,
    ) -> Result<(), String> {
        with_pool(|| {
            let value = build_input_feature_vec(shape, &feature_name, data, data_type)?;
            self.inputs.insert(feature_name, value);
            Ok(())
        })
    }

    /// Creates an `MLMultiArray` over the caller's raw buffer. Ownership moves
    /// into a mutex-guarded `RawBuffer` so the allocation is freed exactly once
    /// whether or not `initWithDataPointer` invokes its deallocator on error.
    unsafe fn bind_input_raw<T: Send + 'static>(
        &mut self,
        shape: Vec<usize>,
        feature_name: String,
        data: *mut T,
        len: usize,
        data_type: MLMultiArrayDataType,
    ) -> bool {
        with_pool(|| {
            let count = match checked_product(&shape) {
                Ok(count) => count,
                Err(err) => {
                    log(&format!("input `{feature_name}` invalid shape: {err}"));
                    return false;
                }
            };
            if count > len {
                log(&format!(
                    "input `{feature_name}` needs {count} elements but only {len} were provided"
                ));
                return false;
            }
            let Some(buffer) = RawBuffer::new(data, count, len) else {
                log(&format!("input `{feature_name}` has a null buffer pointer"));
                return false;
            };
            let holder = Arc::new(Mutex::new(Some(SendRawBuffer(buffer))));
            let dealloc_holder = Arc::clone(&holder);
            let deallocator = RcBlock::new(move |_ptr: NonNull<std::ffi::c_void>| {
                if let Ok(mut guard) = dealloc_holder.lock() {
                    guard.take();
                }
            });
            match multi_array(data.cast(), &shape, data_type, Some(&deallocator)) {
                Ok(array) => {
                    let value = MLFeatureValue::featureValueWithMultiArray(&array);
                    self.inputs.insert(feature_name, value);
                    true
                }
                Err(err) => {
                    if let Ok(mut guard) = holder.lock() {
                        guard.take();
                    }
                    log(&format!("failed to bind input `{feature_name}`: {err}"));
                    false
                }
            }
        })
    }

    /// Registers a caller-owned f32 buffer as the backing store for an output.
    ///
    /// # Safety
    ///
    /// `data` must be a valid pointer to a `Vec<f32>` allocation with length and
    /// capacity `len` (forgotten by the caller on `true`; caller retains ownership
    /// on `false`).
    pub unsafe fn bindOutputF32(
        &mut self,
        shape: Vec<i32>,
        feature_name: String,
        data: *mut f32,
        len: usize,
    ) -> bool {
        with_pool(|| {
            let Some((shape, count)) = backing_shape(&shape, &feature_name) else {
                return false;
            };
            if count > len {
                log(&format!(
                    "output `{feature_name}` needs {count} elements but only {len} were provided"
                ));
                return false;
            }
            let Some(buffer) = RawBuffer::new(data, count, len) else {
                return false;
            };
            self.bind_output(
                feature_name,
                shape,
                data.cast(),
                MLMultiArrayDataType::Float32,
                BackingBuffer::F32(buffer),
            )
        })
    }

    /// Registers a caller-owned f16 buffer as the backing store for an output.
    ///
    /// # Safety
    ///
    /// `data` must be a valid pointer to a `Vec<u16>` allocation with length and
    /// capacity `len` (forgotten by the caller on `true`; caller retains ownership
    /// on `false`).
    pub unsafe fn bindOutputF16(
        &mut self,
        shape: Vec<i32>,
        feature_name: String,
        data: *mut u16,
        len: usize,
    ) -> bool {
        with_pool(|| {
            let Some((shape, count)) = backing_shape(&shape, &feature_name) else {
                return false;
            };
            if count > len {
                log(&format!(
                    "output `{feature_name}` needs {count} elements but only {len} were provided"
                ));
                return false;
            }
            let Some(buffer) = RawBuffer::new(data, count, len) else {
                return false;
            };
            self.bind_output(
                feature_name,
                shape,
                data.cast(),
                MLMultiArrayDataType::Float16,
                BackingBuffer::F16(buffer),
            )
        })
    }

    pub(crate) fn bind_output_f32_vec(
        &mut self,
        feature_name: String,
        shape: Vec<usize>,
        mut data: Vec<f32>,
    ) -> bool {
        with_pool(|| {
            let Ok(count) = checked_product(&shape) else {
                return false;
            };
            if count == 0 || count > data.len() {
                return false;
            }
            let ptr = data.as_mut_ptr().cast();
            let Some(buffer) = RawBuffer::from_vec(data) else {
                return false;
            };
            self.bind_output_owned(
                feature_name,
                shape,
                ptr,
                MLMultiArrayDataType::Float32,
                BackingBuffer::F32(buffer),
            )
        })
    }

    pub(crate) fn bind_output_f16_vec(
        &mut self,
        feature_name: String,
        shape: Vec<usize>,
        mut data: Vec<f16>,
    ) -> bool {
        with_pool(|| {
            let Ok(count) = checked_product(&shape) else {
                return false;
            };
            if count == 0 || count > data.len() {
                return false;
            }
            let ptr = data.as_mut_ptr().cast();
            let Some(buffer) = RawBuffer::from_vec(data) else {
                return false;
            };
            self.bind_output_owned(
                feature_name,
                shape,
                ptr,
                MLMultiArrayDataType::Float16,
                BackingBuffer::F16Half(buffer),
            )
        })
    }

    fn bind_output(
        &mut self,
        feature_name: String,
        shape: Vec<usize>,
        data: *mut std::ffi::c_void,
        data_type: MLMultiArrayDataType,
        buffer: BackingBuffer,
    ) -> bool {
        let noop = RcBlock::new(|_ptr: NonNull<std::ffi::c_void>| {});
        match multi_array(data, &shape, data_type, Some(&noop)) {
            Ok(array) => {
                if !self.check_output_allowed(&feature_name, &array) {
                    std::mem::forget(buffer);
                    return false;
                }
                self.outputs.insert(feature_name, (array, buffer));
                true
            }
            Err(err) => {
                log(&format!("failed to bind output `{feature_name}`: {err}"));
                // The caller still owns the buffer when we return false.
                std::mem::forget(buffer);
                false
            }
        }
    }

    fn bind_output_owned(
        &mut self,
        feature_name: String,
        shape: Vec<usize>,
        data: *mut std::ffi::c_void,
        data_type: MLMultiArrayDataType,
        buffer: BackingBuffer,
    ) -> bool {
        let noop = RcBlock::new(|_ptr: NonNull<std::ffi::c_void>| {});
        match multi_array(data, &shape, data_type, Some(&noop)) {
            Ok(array) => {
                if !self.check_output_allowed(&feature_name, &array) {
                    drop(buffer);
                    return false;
                }
                self.outputs.insert(feature_name, (array, buffer));
                true
            }
            Err(err) => {
                log(&format!("failed to bind output `{feature_name}`: {err}"));
                drop(buffer);
                false
            }
        }
    }

    fn check_output_allowed(&self, feature_name: &str, array: &MLMultiArray) -> bool {
        let Some(desc) = self.output_description(feature_name) else {
            return true;
        };
        let value = unsafe { MLFeatureValue::featureValueWithMultiArray(array) };
        let allowed = unsafe { desc.isAllowedValue(&value) };
        if !allowed {
            log(&format!(
                "output backing for `{feature_name}` is not allowed by model description"
            ));
        }
        allowed
    }

    pub fn predict(&mut self) -> ModelOutput {
        with_pool(|| self.predict_inner())
    }

    fn predict_inner(&mut self) -> ModelOutput {
        let pending_inputs = std::mem::take(&mut self.inputs);
        let pending_outputs = std::mem::take(&mut self.outputs);

        if let Some(err) = &self.load_error {
            return ModelOutput::failed(err.clone());
        }
        let Some(model) = &self.model else {
            return ModelOutput::failed(NativeCoreMLError::bridge(
                "ran predict without a model loaded into memory",
            ));
        };
        let inputs = feature_dictionary(&pending_inputs);
        let provider = match unsafe {
            MLDictionaryFeatureProvider::initWithDictionary_error(
                MLDictionaryFeatureProvider::alloc(),
                &inputs,
            )
        } {
            Ok(provider) => provider,
            Err(err) => return ModelOutput::failed(error_from_nserror(&err)),
        };

        // Prefer zero-copy output backings when allowed by the model description.
        // If CoreML rejects them (regardless of error wording or locale), retry
        // once without backings and remember the fallback only if that succeeds.
        if !self.backings_unsupported && !pending_outputs.is_empty() {
            let options = unsafe { MLPredictionOptions::new() };
            let backings = backing_dictionary(&pending_outputs);
            unsafe { options.setOutputBackings(&backings) };
            match unsafe {
                model.predictionFromFeatures_options_error(
                    ProtocolObject::from_ref(&*provider),
                    &options,
                )
            } {
                Ok(prediction) => {
                    let entries = reconcile_backed_outputs(&prediction, pending_outputs);
                    return ModelOutput {
                        inner: OutputInner::Entries(entries),
                        error: None,
                    };
                }
                Err(orig_err) => {
                    drop(pending_outputs);
                    let native_orig = error_from_nserror(&orig_err);
                    if !native_orig.is_backing_retryable() {
                        return ModelOutput::failed(native_orig);
                    }
                    let fallback_options = unsafe { MLPredictionOptions::new() };
                    match unsafe {
                        model.predictionFromFeatures_options_error(
                            ProtocolObject::from_ref(&*provider),
                            &fallback_options,
                        )
                    } {
                        Ok(output) => {
                            log("CoreML rejected output backings; \
                                 falling back to copy-out prediction");
                            self.backings_unsupported = true;
                            return ModelOutput {
                                inner: OutputInner::Provider(output),
                                error: None,
                            };
                        }
                        Err(_) => return ModelOutput::failed(native_orig),
                    }
                }
            }
        }

        drop(pending_outputs);
        let options = unsafe { MLPredictionOptions::new() };
        match unsafe {
            model.predictionFromFeatures_options_error(
                ProtocolObject::from_ref(&*provider),
                &options,
            )
        } {
            Ok(output) => ModelOutput {
                inner: OutputInner::Provider(output),
                error: None,
            },
            Err(err) => ModelOutput::failed(error_from_nserror(&err)),
        }
    }
}

/// Checks object identity for each backed output per `MLPredictionOptions.h`:
/// when CoreML allocates its own `MLMultiArray` instead of writing into the
/// caller's backing, discard the stale backing and read from the returned array.
fn reconcile_backed_outputs(
    prediction: &ProtocolObject<dyn MLFeatureProvider>,
    pending: HashMap<String, (Retained<MLMultiArray>, BackingBuffer)>,
) -> HashMap<String, OutputEntry> {
    let mut entries = HashMap::with_capacity(pending.len());
    for (name, (backing_arr, buffer)) in pending {
        let Some(returned) = multi_array_value(prediction, &name) else {
            drop(buffer);
            entries.insert(
                name.clone(),
                OutputEntry::Missing(format!("prediction missing output feature '{name}'")),
            );
            continue;
        };
        if Retained::as_ptr(&returned) == Retained::as_ptr(&backing_arr) {
            let returned_shape = unsafe { returned.shape() };
            let shape = array_to_shape_checked(&returned_shape);
            match shape.and_then(|dims| {
                let count = checked_product(&dims)?;
                if count == buffer.len() {
                    Ok(dims)
                } else {
                    Err(format!(
                        "backed output element count mismatch: runtime {count}, buffer {}",
                        buffer.len()
                    ))
                }
            }) {
                Ok(shape) => {
                    entries.insert(name, OutputEntry::Backed { shape, buffer });
                }
                Err(_) => {
                    drop(buffer);
                    entries.insert(name, OutputEntry::Array(returned));
                }
            }
        } else {
            drop(buffer);
            entries.insert(name, OutputEntry::Array(returned));
        }
    }
    entries
}

/// A batch (multi-instance) variant of [`Model`].
pub struct BatchModel {
    compiled_path: Option<PathBuf>,
    model_asset: Option<Retained<MLModelAsset>>,
    /// See `Model::package_data`.
    package_data: Vec<Retained<NSData>>,
    model: Option<Retained<MLModel>>,
    inputs: Vec<HashMap<String, Retained<MLFeatureValue>>>,
    compute_units: MLComputeUnits,
    function_name: Option<String>,
    load_error: Option<NativeCoreMLError>,
}

// SAFETY: see `Model`; batch inputs are only mutated through `&mut self`.
unsafe impl Send for BatchModel {}

impl BatchModel {
    pub fn with_function_name(mut self, function_name: Option<String>) -> Self {
        self.function_name = function_name;
        self
    }

    fn empty(compute: ComputePlatform) -> Self {
        Self {
            compiled_path: None,
            model_asset: None,
            package_data: Vec::new(),
            model: None,
            inputs: Vec::new(),
            compute_units: compute_units_for(compute),
            function_name: None,
            load_error: None,
        }
    }

    fn from_path(path: &Path, compute: ComputePlatform, compiled: bool) -> Self {
        with_pool(|| {
            let mut model = Self::empty(compute);
            if compiled {
                model.compiled_path = Some(path.to_path_buf());
                return model;
            }
            match compile_model(path) {
                Ok(compiled_path) => model.compiled_path = Some(compiled_path),
                Err(err) => {
                    log(&format!("failed to compile {}: {err}", path.display()));
                    model.load_error = Some(err);
                }
            }
            model
        })
    }

    /// # Safety
    ///
    /// `ptr` must come from a `Vec<u8>` whose length and capacity both equal
    /// `len` (or `len == 0`), forgotten by the caller.
    unsafe fn from_asset(ptr: *mut u8, len: isize, compute: ComputePlatform) -> Self {
        with_pool(|| {
            let mut model = Self::empty(compute);
            if len < 0 {
                model.load_error = Some(NativeCoreMLError::bridge("negative asset buffer length"));
                return model;
            }
            let len = len as usize;
            let buffer = if len == 0 {
                Vec::new()
            } else if ptr.is_null() {
                model.load_error = Some(NativeCoreMLError::bridge("null asset buffer pointer"));
                return model;
            } else {
                Vec::from_raw_parts(ptr, len, len)
            };
            let data = NSData::from_vec(buffer);
            match MLModelAsset::modelAssetWithSpecificationData_error(&data) {
                Ok(asset) => {
                    model.model_asset = Some(asset);
                    model.package_data.push(data);
                }
                Err(err) => {
                    let native = error_from_nserror(&err);
                    log(&format!("failed to read model specification: {native}"));
                    model.load_error = Some(native);
                }
            }
            model
        })
    }

    pub fn load(&mut self) -> bool {
        if let Err(error) = self.try_load() {
            log(&error.to_string());
            return false;
        }
        true
    }

    pub(crate) fn try_load(&mut self) -> Result<(), NativeCoreMLError> {
        if let Some(err) = &self.load_error {
            return Err(err.clone());
        }
        if self.model.is_none() {
            self.model = Some(load_model(
                self.compiled_path.as_deref(),
                self.model_asset.as_deref(),
                self.compute_units,
                self.function_name.as_deref(),
            )?);
        }
        Ok(())
    }

    pub fn unload(&mut self) -> bool {
        if self.load_error.is_some() {
            return false;
        }
        self.model = None;
        true
    }

    pub fn failed(&self) -> bool {
        self.load_error.is_some()
    }

    pub(crate) fn compiled_path_buf(&self) -> Option<&Path> {
        self.compiled_path.as_deref()
    }

    pub fn compiled_path(&self) -> Option<String> {
        with_pool(|| {
            self.compiled_path.as_ref().map(|path| {
                file_url(path)
                    .ok()
                    .and_then(|url| url.absoluteString().map(|url| url.to_string()))
                    .unwrap_or_else(|| path.to_string_lossy().into_owned())
            })
        })
    }

    pub fn description(&self) -> ModelDescription {
        with_pool(|| {
            ModelDescription::new(
                self.model
                    .as_ref()
                    .map(|model| unsafe { model.modelDescription() }),
            )
        })
    }

    pub(crate) fn clear_inputs(&mut self) {
        self.inputs.clear();
    }

    pub(crate) fn bind_input_vec<T: Send + 'static>(
        &mut self,
        shape: Vec<usize>,
        feature_name: String,
        data: Vec<T>,
        data_type: MLMultiArrayDataType,
        idx: isize,
    ) -> Result<(), String> {
        if idx < 0 {
            return Err(format!("batch input index {idx} must be non-negative"));
        }
        let idx = idx as usize;
        with_pool(|| {
            let value = build_input_feature_vec(shape, &feature_name, data, data_type)?;
            if idx >= self.inputs.len() {
                self.inputs.resize_with(idx + 1, HashMap::new);
            }
            self.inputs[idx].insert(feature_name, value);
            Ok(())
        })
    }

    /// # Safety
    ///
    /// `data` must be a valid pointer to a `Vec<f32>` allocation with length and
    /// capacity `len` (forgotten by the caller), containing at least the product
    /// of `shape` elements.
    pub unsafe fn bindInputF32(
        &mut self,
        shape: Vec<usize>,
        feature_name: String,
        data: *mut f32,
        len: usize,
        idx: isize,
    ) -> bool {
        with_pool(|| {
            if idx < 0 {
                log(&format!(
                    "batch input `{feature_name}` has negative index {idx}"
                ));
                return false;
            }
            let count = match checked_product(&shape) {
                Ok(count) => count,
                Err(err) => {
                    log(&format!(
                        "batch input `{feature_name}` invalid shape: {err}"
                    ));
                    return false;
                }
            };
            if count > len {
                log(&format!(
                    "batch input `{feature_name}` needs {count} elements but only {len} were provided"
                ));
                return false;
            }
            let Some(buffer) = RawBuffer::new(data, count, len) else {
                log(&format!(
                    "batch input `{feature_name}` has a null buffer pointer"
                ));
                return false;
            };
            let holder = Arc::new(Mutex::new(Some(SendRawBuffer(buffer))));
            let dealloc_holder = Arc::clone(&holder);
            let deallocator = RcBlock::new(move |_ptr: NonNull<std::ffi::c_void>| {
                if let Ok(mut guard) = dealloc_holder.lock() {
                    guard.take();
                }
            });
            match multi_array(
                data.cast(),
                &shape,
                MLMultiArrayDataType::Float32,
                Some(&deallocator),
            ) {
                Ok(array) => {
                    let value = MLFeatureValue::featureValueWithMultiArray(&array);
                    let idx = idx as usize;
                    if idx >= self.inputs.len() {
                        self.inputs.resize_with(idx + 1, HashMap::new);
                    }
                    self.inputs[idx].insert(feature_name, value);
                    true
                }
                Err(err) => {
                    if let Ok(mut guard) = holder.lock() {
                        guard.take();
                    }
                    log(&format!(
                        "failed to bind batch input `{feature_name}`: {err}"
                    ));
                    false
                }
            }
        })
    }

    pub fn predict(&mut self) -> BatchOutput {
        with_pool(|| self.predict_inner())
    }

    fn predict_inner(&mut self) -> BatchOutput {
        let batch_inputs = std::mem::take(&mut self.inputs);

        if let Some(err) = &self.load_error {
            return BatchOutput::failed(err.clone());
        }
        let Some(model) = &self.model else {
            return BatchOutput::failed(NativeCoreMLError::bridge(
                "ran predict without a model loaded into memory",
            ));
        };
        if batch_inputs.is_empty() {
            return BatchOutput {
                provider: None,
                error: None,
            };
        }
        let mut providers = Vec::with_capacity(batch_inputs.len());
        for (slot_idx, inputs) in batch_inputs.iter().enumerate() {
            if inputs.is_empty() {
                return BatchOutput::failed(NativeCoreMLError::bridge(&format!(
                    "missing batch input at index {slot_idx}"
                )));
            }
            let dictionary = feature_dictionary(inputs);
            match unsafe {
                MLDictionaryFeatureProvider::initWithDictionary_error(
                    MLDictionaryFeatureProvider::alloc(),
                    &dictionary,
                )
            } {
                Ok(provider) => providers.push(ProtocolObject::from_retained(provider)),
                Err(err) => return BatchOutput::failed(error_from_nserror(&err)),
            }
        }
        let provider_refs: Vec<&ProtocolObject<dyn MLFeatureProvider>> =
            providers.iter().map(|provider| &**provider).collect();
        let batch = unsafe {
            MLArrayBatchProvider::initWithFeatureProviderArray(
                MLArrayBatchProvider::alloc(),
                &NSArray::from_slice(&provider_refs),
            )
        };
        let options = unsafe { MLPredictionOptions::new() };
        match unsafe {
            model.predictionsFromBatch_options_error(ProtocolObject::from_ref(&*batch), &options)
        } {
            Ok(result) => BatchOutput {
                provider: Some(result),
                error: None,
            },
            Err(err) => BatchOutput::failed(error_from_nserror(&err)),
        }
    }
}

fn build_input_feature_vec<T: Send + 'static>(
    shape: Vec<usize>,
    feature_name: &str,
    mut data: Vec<T>,
    data_type: MLMultiArrayDataType,
) -> Result<Retained<MLFeatureValue>, String> {
    let count = checked_product(&shape)?;
    if count > data.len() {
        return Err(format!(
            "input `{feature_name}` needs {count} elements but only {} were provided",
            data.len()
        ));
    }
    let ptr = data.as_mut_ptr();
    let holder = Arc::new(Mutex::new(Some(data)));
    let dealloc_holder = Arc::clone(&holder);
    let deallocator = RcBlock::new(move |_ptr: NonNull<std::ffi::c_void>| {
        if let Ok(mut guard) = dealloc_holder.lock() {
            guard.take();
        }
    });
    match multi_array(ptr.cast(), &shape, data_type, Some(&deallocator)) {
        Ok(array) => Ok(unsafe { MLFeatureValue::featureValueWithMultiArray(&array) }),
        Err(err) => {
            if let Ok(mut guard) = holder.lock() {
                guard.take();
            }
            Err(format!("failed to bind input `{feature_name}`: {err}"))
        }
    }
}

/// Loads a model from a path. `compiled` skips compilation and treats the path
/// as an existing `.mlmodelc` (or a `file://` URL produced by [`Model::compiled_path`]).
pub fn modelWithPath(path: String, compute: ComputePlatform, compiled: bool) -> Model {
    Model::from_path(Path::new(&path), compute, compiled)
}

pub(crate) fn model_with_path(path: &Path, compute: ComputePlatform, compiled: bool) -> Model {
    Model::from_path(path, compute, compiled)
}

/// Loads a model from an in-memory specification.
///
/// # Safety
///
/// Takes ownership of `ptr..ptr + len`; `ptr` must come from a `Vec<u8>` with
/// matching length and capacity (forgotten by the caller).
pub unsafe fn modelWithAssets(ptr: *mut u8, len: isize, compute: ComputePlatform) -> Model {
    Model::from_asset(ptr, len, compute)
}

/// Batch equivalent of [`modelWithPath`].
pub fn modelWithPathBatch(path: String, compute: ComputePlatform, compiled: bool) -> BatchModel {
    BatchModel::from_path(Path::new(&path), compute, compiled)
}

pub(crate) fn model_with_path_batch(
    path: &Path,
    compute: ComputePlatform,
    compiled: bool,
) -> BatchModel {
    BatchModel::from_path(path, compute, compiled)
}

/// Batch equivalent of [`modelWithAssets`].
///
/// # Safety
///
/// Takes ownership of `ptr..ptr + len`; `ptr` must come from a `Vec<u8>` with
/// matching length and capacity (forgotten by the caller).
pub unsafe fn modelWithAssetsBatch(
    ptr: *mut u8,
    len: isize,
    compute: ComputePlatform,
) -> BatchModel {
    BatchModel::from_asset(ptr, len, compute)
}

/// Loads a model from an in-memory `.mlpackage`: the `model.mlmodel`
/// specification plus its weight blobs.
///
/// Requires macOS 15 or newer, where
/// `+[MLModelAsset modelAssetWithSpecificationData:blobMapping:error:]` exists.
pub fn modelWithPackage(
    spec: Vec<u8>,
    blobs: Vec<(String, Vec<u8>)>,
    compute: ComputePlatform,
) -> Model {
    with_pool(|| {
        let mut model = Model::empty(compute);
        if !supports_in_memory_packages() {
            let err = NativeCoreMLError::bridge(
                "in-memory `.mlpackage` loading requires macOS 15 or newer; \
                 load the package from its directory path instead",
            );
            log(&err.to_string());
            model.load_error = Some(err);
            return model;
        }
        match package_asset(spec, blobs) {
            Ok((asset, data)) => {
                model.model_asset = Some(asset);
                model.package_data = data;
            }
            Err(err) => {
                log(&format!("failed to read in-memory model package: {err}"));
                model.load_error = Some(err);
            }
        }
        model
    })
}

/// Batch equivalent of [`modelWithPackage`].
pub fn modelWithPackageBatch(
    spec: Vec<u8>,
    blobs: Vec<(String, Vec<u8>)>,
    compute: ComputePlatform,
) -> BatchModel {
    with_pool(|| {
        let mut model = BatchModel::empty(compute);
        if !supports_in_memory_packages() {
            let err = NativeCoreMLError::bridge(
                "in-memory `.mlpackage` loading requires macOS 15 or newer; \
                 load the package from its directory path instead",
            );
            log(&err.to_string());
            model.load_error = Some(err);
            return model;
        }
        match package_asset(spec, blobs) {
            Ok((asset, data)) => {
                model.model_asset = Some(asset);
                model.package_data = data;
            }
            Err(err) => {
                log(&format!("failed to read in-memory model package: {err}"));
                model.load_error = Some(err);
            }
        }
        model
    })
}

/// Builds an `MLModelAsset` from an in-memory specification and its blobs.
///
/// Returns the specification and blob `NSData` alongside the asset so the
/// caller can keep them alive until the model has finished loading.
fn package_asset(
    spec: Vec<u8>,
    blobs: Vec<(String, Vec<u8>)>,
) -> Result<(Retained<MLModelAsset>, Vec<Retained<NSData>>), NativeCoreMLError> {
    let specification = NSData::from_vec(spec);
    if blobs.is_empty() {
        let asset = unsafe { MLModelAsset::modelAssetWithSpecificationData_error(&specification) }
            .map_err(|err| error_from_nserror(&err))?;
        return Ok((asset, vec![specification]));
    }
    let keys: Vec<Retained<NSURL>> = blobs
        .iter()
        .map(|(path, _)| NSURL::fileURLWithPath(&NSString::from_str(normalize_blob_key(path))))
        .collect();
    // `NSData::from_vec` takes ownership of each blob, so no data is copied.
    let values: Vec<Retained<NSData>> = blobs
        .into_iter()
        .map(|(_, data)| NSData::from_vec(data))
        .collect();
    let key_refs: Vec<&NSURL> = keys.iter().map(|key| &**key).collect();
    let value_refs: Vec<&NSData> = values.iter().map(|value| &**value).collect();
    let mapping: Retained<NSDictionary<NSURL, NSData>> =
        NSDictionary::from_slices(&key_refs, &value_refs);
    // SAFETY: the specification and every referenced blob are valid NSData.
    let asset = unsafe {
        MLModelAsset::modelAssetWithSpecificationData_blobMapping_error(&specification, &mapping)
    }
    .map_err(|err| error_from_nserror(&err))?;
    let mut keep_alive = values;
    keep_alive.push(specification);
    Ok((asset, keep_alive))
}

/// Strips `@model_path/` and `Data/com.apple.CoreML/` prefixes at most once each.
fn normalize_blob_key(path: &str) -> &str {
    let path = path.strip_prefix("@model_path/").unwrap_or(path);
    path.strip_prefix("Data/com.apple.CoreML/").unwrap_or(path)
}

/// `modelAssetWithSpecificationData:blobMapping:error:` is macOS 15+.
fn supports_in_memory_packages() -> bool {
    objc2::available!(macos = 15.0)
}

/// Compiles a model package and atomically moves the result to `to`.
///
/// Returns `None` on success and the failure description otherwise.
pub fn compileModelTo(model: String, to: String) -> Option<String> {
    match compile_model_to_path(Path::new(&model), Path::new(&to)) {
        Ok(()) => None,
        Err(err) => {
            log(&format!("failed to compile {model} to {to}: {err}"));
            Some(err.to_string())
        }
    }
}

pub(crate) fn compile_model_to_path(
    package: &Path,
    destination: &Path,
) -> Result<(), NativeCoreMLError> {
    with_pool(|| {
        let start = Instant::now();
        let compiled = compile_model(package)?;
        log(&format!(
            "compiled {} in {}ms",
            package.display(),
            start.elapsed().as_millis()
        ));
        if let Err(err) = persist_compiled(&compiled, destination) {
            let _ = remove_path(&compiled);
            return Err(NativeCoreMLError::bridge(&err));
        }
        log(&format!(
            "persisted compiled model to {} in {}ms total",
            destination.display(),
            start.elapsed().as_millis()
        ));
        Ok(())
    })
}

fn compile_model(package: &Path) -> Result<PathBuf, NativeCoreMLError> {
    let url = file_url(package)?;
    let compiled = compile_model_at_url(&url)?;
    Ok(url_pathbuf(&compiled))
}

fn ensure_parent_dir(destination: &Path) -> Result<(), String> {
    if let Some(parent) = destination
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        std::fs::create_dir_all(parent).map_err(|err| err.to_string())?;
    }
    Ok(())
}

/// Moves `compiled` into place, never removing the existing model before its
/// replacement is available.
fn persist_compiled(compiled: &Path, destination: &Path) -> Result<(), String> {
    ensure_parent_dir(destination)?;
    if std::fs::symlink_metadata(destination).is_err() {
        return move_path(compiled, destination);
    }
    let backup = unique_sibling(destination, "backup");
    std::fs::rename(destination, &backup)
        .map_err(|err| format!("failed to move the existing model aside: {err}"))?;
    match move_path(compiled, destination) {
        Ok(()) => {
            let _ = remove_path(&backup);
            Ok(())
        }
        Err(err) => {
            let _ = std::fs::rename(&backup, destination);
            Err(err)
        }
    }
}

/// Prefers a rename, falling back to a recursive copy for cross-volume moves.
fn move_path(source: &Path, destination: &Path) -> Result<(), String> {
    match std::fs::rename(source, destination) {
        Ok(()) => Ok(()),
        Err(rename_err) => match copy_recursive(source, destination) {
            Ok(()) => {
                let _ = remove_path(source);
                Ok(())
            }
            Err(copy_err) => {
                let _ = remove_path(destination);
                Err(format!(
                    "failed to move {} to {}: rename failed ({rename_err}); copy failed ({copy_err})",
                    source.display(),
                    destination.display()
                ))
            }
        },
    }
}

fn copy_recursive(source: &Path, destination: &Path) -> std::io::Result<()> {
    let metadata = std::fs::symlink_metadata(source)?;
    if metadata.file_type().is_symlink() {
        std::os::unix::fs::symlink(std::fs::read_link(source)?, destination)?;
    } else if metadata.is_dir() {
        std::fs::create_dir_all(destination)?;
        for entry in std::fs::read_dir(source)? {
            let entry = entry?;
            copy_recursive(&entry.path(), &destination.join(entry.file_name()))?;
        }
    } else {
        if let Some(parent) = destination
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
        {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::copy(source, destination)?;
    }
    Ok(())
}

fn remove_path(path: &Path) -> std::io::Result<()> {
    let metadata = std::fs::symlink_metadata(path)?;
    if metadata.is_dir() && !metadata.file_type().is_symlink() {
        std::fs::remove_dir_all(path)
    } else {
        std::fs::remove_file(path)
    }
}

fn unique_sibling(path: &Path, tag: &str) -> PathBuf {
    let name = path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "model".to_string());
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.subsec_nanos())
        .unwrap_or_default();
    path.with_file_name(format!(".{name}.{tag}-{}-{nanos}", std::process::id()))
}

fn model_configuration(
    compute_units: MLComputeUnits,
    function_name: Option<&str>,
) -> Option<Retained<MLModelConfiguration>> {
    let config = unsafe { MLModelConfiguration::new() };
    unsafe { config.setComputeUnits(compute_units) };
    if let Some(name) = function_name {
        if !config.respondsToSelector(sel!(setFunctionName:)) {
            return None;
        }
        unsafe { config.setFunctionName(Some(&NSString::from_str(name))) };
    }
    Some(config)
}

/// Core ML may need to fetch a decryption key before loading a compiled model.
/// Wait for the asynchronous result to preserve the synchronous Rust API.
fn load_model(
    compiled_path: Option<&Path>,
    asset: Option<&MLModelAsset>,
    compute_units: MLComputeUnits,
    function_name: Option<&str>,
) -> Result<Retained<MLModel>, NativeCoreMLError> {
    struct SendModel(Retained<MLModel>);
    // SAFETY: transfer ownership of the initialized model from the Core ML
    // completion thread to the caller, as with Model and BatchModel.
    unsafe impl Send for SendModel {}

    let (sender, receiver) = mpsc::sync_channel(1);
    let completion = |sender: mpsc::SyncSender<_>| {
        RcBlock::new(move |model: *mut MLModel, error: *mut NSError| {
            let result = if let Some(error) = unsafe { error.as_ref() } {
                Err(error_from_nserror(error))
            } else if let Some(model) = unsafe { Retained::retain(model) } {
                Ok(SendModel(model))
            } else {
                Err(NativeCoreMLError::bridge(
                    "Core ML returned neither a model nor an error",
                ))
            };
            let _ = sender.send(result);
        })
    };
    let launcher = if let Some(path) = compiled_path {
        // Initiate the URL load off the caller's queue so a caller holding a
        // Core ML / main queue cannot deadlock, then join the launcher before
        // returning so no threads are leaked.
        let path = path.to_path_buf();
        let function_name = function_name.map(str::to_owned);
        let handle = std::thread::Builder::new()
            .spawn(move || {
                with_pool(|| {
                    let url = match file_url(&path) {
                        Ok(url) => url,
                        Err(err) => {
                            let _ = sender.send(Err(err));
                            return;
                        }
                    };
                    let Some(config) =
                        model_configuration(compute_units, function_name.as_deref())
                    else {
                        let _ = sender.send(Err(NativeCoreMLError::bridge(
                            "MLModelConfiguration.functionName needs macOS 15 or later",
                        )));
                        return;
                    };
                    let handler = completion(sender);
                    unsafe {
                        MLModel::loadContentsOfURL_configuration_completionHandler(
                            &url, &config, &handler,
                        )
                    };
                });
            })
            .map_err(|error| {
                NativeCoreMLError::bridge(&format!("Could not start Core ML model load: {error}"))
            })?;
        Some(handle)
    } else if let Some(asset) = asset {
        with_pool(|| {
            let Some(config) = model_configuration(compute_units, function_name) else {
                return Err(NativeCoreMLError::bridge(
                    "MLModelConfiguration.functionName needs macOS 15 or later",
                ));
            };
            let handler = completion(sender);
            unsafe {
                MLModel::loadModelAsset_configuration_completionHandler(asset, &config, &handler)
            };
            Ok(())
        })?;
        None
    } else {
        return Err(NativeCoreMLError::bridge("No model source"));
    };

    let recv_result = receiver.recv();
    if let Some(handle) = launcher {
        let _ = handle.join();
    }
    let SendModel(model) = recv_result
        .map_err(|_| NativeCoreMLError::bridge("Core ML dropped the load completion handler"))??;
    Ok(model)
}

fn error_from_nserror(error: &NSError) -> NativeCoreMLError {
    error_from_nserror_inner(error, 0)
}

fn error_from_nserror_inner(error: &NSError, depth: usize) -> NativeCoreMLError {
    let domain = error.domain().to_string();
    let code = error.code() as i64;
    let description = error.localizedDescription().to_string();
    let failure_reason = error.localizedFailureReason().map(|s| s.to_string());
    let recovery_suggestion = error.localizedRecoverySuggestion().map(|s| s.to_string());

    let mut debug_description = None;
    let mut underlying_errors = Vec::new();
    let user_info = error.userInfo();
    unsafe {
        if let Some(obj) = user_info.objectForKey(NSDebugDescriptionErrorKey) {
            debug_description = Some(
                obj.downcast_ref::<NSString>()
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| description_of(&*obj)),
            );
        }
        if depth < MAX_ERROR_DEPTH {
            if let Some(obj) = user_info.objectForKey(NSUnderlyingErrorKey) {
                if let Some(underlying) = obj.downcast_ref::<NSError>() {
                    underlying_errors.push(error_from_nserror_inner(underlying, depth + 1));
                }
            }
            if let Some(obj) = user_info.objectForKey(NSMultipleUnderlyingErrorsKey) {
                if let Some(array) = obj.downcast_ref::<NSArray<AnyObject>>() {
                    for index in 0..array.len() {
                        let item = array.objectAtIndex(index);
                        if let Some(underlying) = item.downcast_ref::<NSError>() {
                            underlying_errors.push(error_from_nserror_inner(underlying, depth + 1));
                        }
                    }
                }
            }
        }
    }

    let ml_code = (domain == "com.apple.CoreML").then(|| MLModelErrorCode::from_raw(code));

    NativeCoreMLError {
        domain,
        code,
        ml_code,
        description,
        failure_reason,
        recovery_suggestion,
        debug_description,
        underlying_errors,
    }
}

fn checked_product(dims: &[usize]) -> Result<usize, String> {
    dims.iter().try_fold(1usize, |acc, &dim| {
        acc.checked_mul(dim)
            .ok_or_else(|| format!("shape {dims:?} element count overflows usize"))
    })
}

/// Validates an output shape and returns it alongside its element count.
fn backing_shape(shape: &[i32], feature_name: &str) -> Option<(Vec<usize>, usize)> {
    if shape.iter().any(|&dim| dim < 0) {
        log(&format!("output `{feature_name}` has a negative dimension"));
        return None;
    }
    let shape: Vec<usize> = shape.iter().map(|&dim| dim as usize).collect();
    match checked_product(&shape) {
        Ok(count) => Some((shape, count)),
        Err(err) => {
            log(&format!("output `{feature_name}` invalid shape: {err}"));
            None
        }
    }
}

fn row_major_strides(shape: &[usize]) -> Result<Vec<usize>, String> {
    let mut strides = vec![1usize; shape.len()];
    for index in (0..shape.len().saturating_sub(1)).rev() {
        strides[index] = strides[index + 1]
            .checked_mul(shape[index + 1])
            .ok_or_else(|| format!("strides for shape {shape:?} overflow usize"))?;
    }
    Ok(strides)
}

type NsShapeAndStrides = (Retained<NSArray<NSNumber>>, Retained<NSArray<NSNumber>>);

/// Builds a shape and its row-major strides for `MLMultiArray`.
fn shape_and_strides(shape: &[usize]) -> Result<NsShapeAndStrides, String> {
    let strides = row_major_strides(shape)?;
    Ok((numbers_to_array(shape), numbers_to_array(&strides)))
}

fn numbers_to_array(values: &[usize]) -> Retained<NSArray<NSNumber>> {
    let numbers: Vec<Retained<NSNumber>> = values
        .iter()
        .map(|&value| NSNumber::new_usize(value))
        .collect();
    let refs: Vec<&NSNumber> = numbers.iter().map(|number| &**number).collect();
    NSArray::from_slice(&refs)
}

fn array_to_shape_checked(array: &NSArray<NSNumber>) -> Result<Vec<usize>, String> {
    let mut out = Vec::with_capacity(array.len());
    for index in 0..array.len() {
        let value = array.objectAtIndex(index).longLongValue();
        let dim = usize::try_from(value)
            .map_err(|_| format!("negative or out-of-range dimension {value} at axis {index}"))?;
        out.push(dim);
    }
    Ok(out)
}

fn array_to_shape_lossy(array: &NSArray<NSNumber>) -> Vec<usize> {
    array_to_shape_checked(array).unwrap_or_default()
}

fn feature_shape(description: &MLFeatureDescription) -> Vec<usize> {
    let Some(constraint) = (unsafe { description.multiArrayConstraint() }) else {
        return Vec::new();
    };
    let shape = unsafe { constraint.shape() };
    array_to_shape_lossy(&shape)
}

/// Creates an `MLMultiArray` that borrows the caller's buffer.
fn multi_array(
    data: *mut std::ffi::c_void,
    shape: &[usize],
    data_type: MLMultiArrayDataType,
    deallocator: Option<&DynBlock<dyn Fn(NonNull<std::ffi::c_void>)>>,
) -> Result<Retained<MLMultiArray>, String> {
    let data = NonNull::new(data).ok_or_else(|| "null buffer pointer".to_string())?;
    let (shape, strides) = shape_and_strides(shape)?;
    unsafe {
        MLMultiArray::initWithDataPointer_shape_dataType_strides_deallocator_error(
            MLMultiArray::alloc(),
            data,
            &shape,
            data_type,
            &strides,
            deallocator,
        )
    }
    .map_err(|err| error_from_nserror(&err).to_string())
}

fn feature_dictionary(
    features: &HashMap<String, Retained<MLFeatureValue>>,
) -> Retained<NSDictionary<NSString, AnyObject>> {
    let keys: Vec<Retained<NSString>> = features
        .keys()
        .map(|name| NSString::from_str(name))
        .collect();
    let key_refs: Vec<&NSString> = keys.iter().map(|key| &**key).collect();
    let value_refs: Vec<&MLFeatureValue> = features.values().map(|value| &**value).collect();
    let dictionary: Retained<NSDictionary<NSString, MLFeatureValue>> =
        NSDictionary::from_slices(&key_refs, &value_refs);
    // SAFETY: MLFeatureValue is an NSObject subclass, so the type parameter is
    // only a compile-time view of the same objects.
    unsafe { Retained::cast_unchecked(dictionary) }
}

fn backing_dictionary(
    outputs: &HashMap<String, (Retained<MLMultiArray>, BackingBuffer)>,
) -> Retained<NSDictionary<NSString, AnyObject>> {
    let keys: Vec<Retained<NSString>> = outputs
        .keys()
        .map(|name| NSString::from_str(name))
        .collect();
    let key_refs: Vec<&NSString> = keys.iter().map(|key| &**key).collect();
    let value_refs: Vec<&MLMultiArray> = outputs.values().map(|(array, _)| &**array).collect();
    let dictionary: Retained<NSDictionary<NSString, MLMultiArray>> =
        NSDictionary::from_slices(&key_refs, &value_refs);
    // SAFETY: MLMultiArray is an NSObject subclass.
    unsafe { Retained::cast_unchecked(dictionary) }
}

fn multi_array_value(
    provider: &ProtocolObject<dyn MLFeatureProvider>,
    name: &str,
) -> Option<Retained<MLMultiArray>> {
    let key = NSString::from_str(name);
    let value = unsafe { provider.featureValueForName(&key) }?;
    unsafe { value.multiArrayValue() }
}

fn description_of<T: objc2::Message>(object: &T) -> String {
    let description: Retained<NSString> = unsafe { msg_send![object, description] };
    description.to_string()
}

/// Checks whether `strides` matches contiguous row-major order for `shape`
/// (ignoring dimensions of size 1, whose stride is irrelevant).
fn is_contiguous_row_major(shape: &[usize], strides: &[usize]) -> Result<bool, String> {
    let expected = row_major_strides(shape)?;
    Ok(shape
        .iter()
        .zip(strides)
        .zip(expected)
        .all(|((&dim, &stride), expected)| dim <= 1 || stride == expected))
}

/// Copies elements out of a potentially strided buffer into contiguous row-major order.
///
/// # Safety
///
/// `base` must be valid to read up to `available_elems` elements of type `T`.
unsafe fn copy_strided_elements<T: Copy>(
    base: *const T,
    available_elems: usize,
    shape: &[usize],
    strides: &[usize],
    count: usize,
) -> Result<Vec<T>, String> {
    if count == 0 {
        return Ok(Vec::new());
    }
    let max_offset = shape
        .iter()
        .zip(strides)
        .try_fold(0usize, |acc, (&dim, &stride)| {
            let term = (dim - 1)
                .checked_mul(stride)
                .ok_or_else(|| "strided offset overflows usize".to_string())?;
            acc.checked_add(term)
                .ok_or_else(|| "strided offset overflows usize".to_string())
        })?;
    let required_elems = max_offset
        .checked_add(1)
        .ok_or_else(|| "required element count overflows usize".to_string())?;
    if available_elems < required_elems {
        return Err(format!(
            "output buffer too small: need {required_elems} elements, got {available_elems}"
        ));
    }

    let aligned = (base as usize) % std::mem::align_of::<T>() == 0;
    if is_contiguous_row_major(shape, strides)? {
        if aligned {
            return Ok(std::slice::from_raw_parts(base, count).to_vec());
        }
        let mut dst = Vec::with_capacity(count);
        for index in 0..count {
            dst.push(std::ptr::read_unaligned(base.add(index)));
        }
        return Ok(dst);
    }

    let mut dst = Vec::with_capacity(count);
    let rank = shape.len();
    let mut coord = vec![0usize; rank];
    for _ in 0..count {
        let mut offset = 0usize;
        for d in 0..rank {
            offset += coord[d] * strides[d];
        }
        let value = if aligned {
            *base.add(offset)
        } else {
            std::ptr::read_unaligned(base.add(offset))
        };
        dst.push(value);
        for d in (0..rank).rev() {
            coord[d] += 1;
            if coord[d] < shape[d] {
                break;
            }
            coord[d] = 0;
        }
    }
    Ok(dst)
}

/// Copies elements out of an `MLMultiArray` through `getBytesWithHandler:`,
/// validating runtime `dataType`, `shape`, `strides`, and buffer length so
/// padded `mlprogram` outputs are unpacked accurately into row-major order.
fn copy_typed<T: Copy + 'static>(
    array: &MLMultiArray,
    expected_type: MLMultiArrayDataType,
) -> Result<(Vec<usize>, Vec<T>), String> {
    let actual_type = unsafe { array.dataType() };
    if actual_type != expected_type {
        return Err(format!(
            "output dtype mismatch: expected {}, got {}",
            data_type_name(expected_type),
            data_type_name(actual_type)
        ));
    }
    let raw_shape = unsafe { array.shape() };
    let shape = array_to_shape_checked(&raw_shape)?;
    let raw_strides = unsafe { array.strides() };
    let strides = array_to_shape_checked(&raw_strides)?;
    if shape.len() != strides.len() {
        return Err(format!(
            "output rank mismatch: shape {shape:?} vs strides {strides:?}"
        ));
    }
    let count = checked_product(&shape)?;
    if count == 0 {
        return Ok((shape, Vec::new()));
    }
    let result: std::cell::RefCell<Option<Result<Vec<T>, String>>> = std::cell::RefCell::new(None);
    let shape_ref = &shape;
    let strides_ref = &strides;
    let block = RcBlock::new(|ptr: NonNull<std::ffi::c_void>, size: isize| {
        let parsed = usize::try_from(size)
            .map_err(|_| format!("negative output byte length {size}"))
            .and_then(|bytes| {
                let available_elems = bytes / std::mem::size_of::<T>();
                // SAFETY: CoreML owns a buffer valid for the duration of the handler.
                unsafe {
                    copy_strided_elements(
                        ptr.as_ptr().cast::<T>(),
                        available_elems,
                        shape_ref,
                        strides_ref,
                        count,
                    )
                }
            });
        *result.borrow_mut() = Some(parsed);
    });
    // SAFETY: the handler only reads the framework-owned buffer.
    unsafe { array.getBytesWithHandler(&block) };
    drop(block);
    let data = result
        .into_inner()
        .ok_or_else(|| "getBytesWithHandler did not invoke handler".to_string())??;
    Ok((shape, data))
}

/// Builds an `NSURL` from a filesystem path or an existing `file://` URL.
fn file_url(path: &Path) -> Result<Retained<NSURL>, NativeCoreMLError> {
    if let Some(raw) = path.to_str() {
        if raw.starts_with("file://") {
            return NSURL::URLWithString(&NSString::from_str(raw))
                .ok_or_else(|| NativeCoreMLError::bridge(&format!("invalid file URL: {raw}")));
        }
    }
    NSURL::from_file_path(path)
        .ok_or_else(|| NativeCoreMLError::bridge(&format!("invalid file path: {}", path.display())))
}

fn url_pathbuf(url: &NSURL) -> PathBuf {
    url.to_file_path().unwrap_or_else(|| {
        PathBuf::from(
            url.absoluteString()
                .map(|url| url.to_string())
                .unwrap_or_default(),
        )
    })
}

fn log(message: &str) {
    eprintln!("[coreml-rs] {message}");
}

/// Wraps a blocking CoreML call in an autorelease pool.
fn with_pool<T>(f: impl FnOnce() -> T) -> T {
    autoreleasepool(|_pool| f())
}

/// The ML array types this module can hand back.
pub struct MLModelOutput {
    pub outputs: HashMap<String, MLArray>,
}

/// One prediction's worth of batch outputs.
pub struct MLBatchModelOutput {
    pub outputs: Vec<HashMap<String, MLArray>>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shapes_use_row_major_strides() {
        let (shape, strides) = shape_and_strides(&[2, 3, 4]).unwrap();
        assert_eq!(array_to_shape_checked(&shape).unwrap(), vec![2, 3, 4]);
        assert_eq!(array_to_shape_checked(&strides).unwrap(), vec![12, 4, 1]);
    }

    #[test]
    fn checked_product_detects_overflow() {
        assert!(checked_product(&[usize::MAX, 2]).is_err());
        assert_eq!(checked_product(&[]).unwrap(), 1);
        assert_eq!(checked_product(&[2, 0, 5]).unwrap(), 0);
    }

    #[test]
    fn raw_buffer_preserves_length_and_capacity() {
        let mut data = Vec::with_capacity(8);
        data.extend_from_slice(&[1.0f32, 2.0, 3.0, 4.0]);
        let capacity = data.capacity();
        let pointer = data.as_mut_ptr();
        std::mem::forget(data);

        let buffer = RawBuffer::new(pointer, 4, capacity).expect("non-null buffer");
        let restored = buffer.into_vec();
        assert_eq!(restored, vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(restored.capacity(), capacity);
    }

    #[test]
    fn backing_shape_rejects_negative_and_overflow() {
        assert!(backing_shape(&[1, -4], "out").is_none());
        let (shape, count) = backing_shape(&[1, 4], "out").expect("valid shape");
        assert_eq!(shape, vec![1, 4]);
        assert_eq!(count, 4);
    }
    #[test]
    fn with_disable_output_backing_disables_backings() {
        assert!(Model::empty(ComputePlatform::Cpu).backings_supported());
        assert!(
            !Model::empty(ComputePlatform::Cpu)
                .with_disable_output_backing(true)
                .backings_supported()
        );
        assert!(
            Model::empty(ComputePlatform::Cpu)
                .with_disable_output_backing(false)
                .backings_supported()
        );
    }

    #[test]
    fn copy_strided_elements_unpacks_padded_rows_and_rejects_short_buffers() {
        // Logical shape [2, 3] stored with padded row stride [5, 1]
        let padded = [1.0_f32, 2.0, 3.0, 99.0, 99.0, 4.0, 5.0, 6.0];
        let unpacked =
            unsafe { copy_strided_elements(padded.as_ptr(), padded.len(), &[2, 3], &[5, 1], 6) }
                .unwrap();
        assert_eq!(unpacked, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);

        let short =
            unsafe { copy_strided_elements(padded.as_ptr(), 7, &[2, 3], &[5, 1], 6) };
        assert!(short.is_err());

        // Non-unit inner stride [4, 2] for shape [2, 2]
        let interleaved = [10_i32, 0, 20, 0, 30, 0, 40];
        let unpacked = unsafe {
            copy_strided_elements(interleaved.as_ptr(), interleaved.len(), &[2, 2], &[4, 2], 4)
        }
        .unwrap();
        assert_eq!(unpacked, vec![10, 20, 30, 40]);
    }

    #[test]
    fn normalize_blob_key_strips_each_prefix_once() {
        assert_eq!(
            normalize_blob_key("@model_path/Data/com.apple.CoreML/weights/w.bin"),
            "weights/w.bin"
        );
        assert_eq!(
            normalize_blob_key("@model_path/@model_path/w.bin"),
            "@model_path/w.bin"
        );
    }

    #[test]
    fn persist_compiled_handles_bare_filename_and_broken_symlink() {
        let dir = tempfile::tempdir().unwrap();
        let compiled = dir.path().join("src.mlmodelc");
        std::fs::create_dir_all(&compiled).unwrap();
        std::fs::write(compiled.join("weights.bin"), b"ok").unwrap();

        let dest = dir.path().join("dest.mlmodelc");
        std::os::unix::fs::symlink(dir.path().join("missing-target"), &dest).unwrap();
        assert!(std::fs::symlink_metadata(&dest).is_ok());
        persist_compiled(&compiled, &dest).unwrap();
        assert_eq!(std::fs::read(dest.join("weights.bin")).unwrap(), b"ok");

        // Bare relative filename has empty parent `""` and must not fail create_dir_all.
        ensure_parent_dir(Path::new("bare_test.mlmodelc")).unwrap();
    }

    #[test]
    fn batch_output_for_idx_bounds_checks_empty_and_out_of_range() {
        let empty = BatchOutput {
            provider: None,
            error: Some(NativeCoreMLError::bridge("boom")),
        };
        assert!(empty.for_idx(0).getError().unwrap().contains("boom"));
        assert!(empty.for_idx(-1).getError().is_some());
    }

    #[test]
    fn nserror_captures_debug_and_underlying_chain() {
        let inner = unsafe {
            NSError::errorWithDomain_code_userInfo(
                &NSString::from_str("inner.domain"),
                42,
                None,
            )
        };
        let debug_val = NSString::from_str("debug details");
        let keys: [&NSString; 2] = [unsafe { NSDebugDescriptionErrorKey }, unsafe {
            NSUnderlyingErrorKey
        }];
        let vals: [&AnyObject; 2] = [debug_val.as_ref(), inner.as_ref()];
        let user_info = NSDictionary::from_slices(&keys, &vals);
        let outer = unsafe {
            NSError::errorWithDomain_code_userInfo(
                &NSString::from_str("outer.domain"),
                7,
                Some(Retained::cast_unchecked::<NSDictionary<NSString, AnyObject>>(user_info).as_ref()),
            )
        };
        let parsed = error_from_nserror(&outer);
        assert_eq!(parsed.domain, "outer.domain");
        assert_eq!(parsed.code, 7);
        assert_eq!(parsed.debug_description.as_deref(), Some("debug details"));
        assert_eq!(parsed.underlying_errors.len(), 1);
        assert_eq!(parsed.underlying_errors[0].domain, "inner.domain");
        assert_eq!(parsed.underlying_errors[0].code, 42);
        let rendered = parsed.to_string();
        assert!(rendered.contains("debug details"));
        assert!(rendered.contains("inner.domain (42)"));
    }

    #[test]
    fn shape_constraint_spec_matches_exact_enumerated_and_range() {
        let exact = ShapeConstraintSpec::Exact(vec![1, 3, 4]);
        assert!(exact.matches(&[1, 3, 4]));
        assert!(!exact.matches(&[1, 3, 5]));

        let enumerated = ShapeConstraintSpec::Enumerated(vec![vec![1, 2], vec![1, 4]]);
        assert!(enumerated.matches(&[1, 2]));
        assert!(enumerated.matches(&[1, 4]));
        assert!(!enumerated.matches(&[1, 3]));

        // Inclusive range 16..=128 has location=16, length=113.
        let range = ShapeConstraintSpec::Range(vec![(1, 1), (3, 1), (16, 113), (16, 113)]);
        assert!(range.matches(&[1, 3, 16, 128]));
        assert!(range.matches(&[1, 3, 32, 64]));
        assert!(!range.matches(&[1, 3, 15, 64]));
        assert!(!range.matches(&[1, 3, 64, 129]));
    }
}
