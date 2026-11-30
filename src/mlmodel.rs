use crate::{
    ffi::{
        compile_model_to_path, modelWithAssets, modelWithPackage, model_with_path, ComputePlatform,
        Model, ShapeConstraintSpec,
    },
    mlarray::MLArray,
    mlbatchmodel::CoreMLBatchModelWithState,
};
use ndarray::{Array, Dim, IxDynImpl};
use objc2_core_ml::MLMultiArrayDataType;
use std::{
    collections::HashMap,
    fmt,
    path::{Component, Path, PathBuf},
};

pub use crate::ffi::MLModelOutput;

use thiserror::Error;

#[derive(Error, Debug)]
#[non_exhaustive]
pub enum CoreMLError {
    #[error("CoreML I/O error: {0}")]
    IoError(std::io::Error),
    #[error("BadInputShape: {0}")]
    BadInputShape(String),
    #[error("UnknownError: {0}")]
    UnknownError(String),
    #[error("UnknownError: {0}")]
    UnknownErrorStatic(&'static str),
    #[error("ModelNotLoaded: coreml model not loaded into session")]
    ModelNotLoaded,
    #[error("FailedToLoad: coreml model couldn't be loaded: {0}")]
    FailedToLoadStatic(&'static str, CoreMLModelWithState),
    #[error("FailedToLoad: coreml model couldn't be loaded: {0}")]
    FailedToLoad(String, CoreMLModelWithState),
    #[error("FailedToLoadBatch: coreml model couldn't be loaded: {0}")]
    FailedToLoadBatchStatic(&'static str, CoreMLBatchModelWithState),
    #[error("FailedToLoadBatch: coreml model couldn't be loaded: {0}")]
    FailedToBatchLoad(String, CoreMLBatchModelWithState),
    #[error("Failed to load Core ML model: {error}")]
    FailedToLoadNative {
        #[source]
        error: NativeCoreMLError,
        model: CoreMLModelWithState,
    },
    #[error("Failed to load Core ML batch model: {error}")]
    FailedToLoadBatchNative {
        #[source]
        error: NativeCoreMLError,
        model: CoreMLBatchModelWithState,
    },
}

/// Core ML diagnostics captured from `NSError`.
#[derive(Debug, Clone)]
pub struct NativeCoreMLError {
    pub domain: String,
    pub code: i64,
    pub description: String,
    pub failure_reason: Option<String>,
    pub recovery_suggestion: Option<String>,
    pub debug_description: Option<String>,
    pub underlying_errors: Vec<NativeCoreMLError>,
}

impl NativeCoreMLError {
    pub(crate) fn bridge(description: &str) -> Self {
        Self {
            domain: "coreml-rs".into(),
            code: -1,
            description: description.into(),
            failure_reason: None,
            recovery_suggestion: None,
            debug_description: None,
            underlying_errors: Vec::new(),
        }
    }

    fn fmt_with_chain(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} ({}): {}", self.domain, self.code, self.description)?;
        if let Some(reason) = &self.failure_reason {
            write!(f, " [reason: {reason}]")?;
        }
        if let Some(suggestion) = &self.recovery_suggestion {
            write!(f, " [recovery: {suggestion}]")?;
        }
        if let Some(debug) = &self.debug_description {
            write!(f, " [debug: {debug}]")?;
        }
        if !self.underlying_errors.is_empty() {
            write!(f, "; caused by: ")?;
            for (index, underlying) in self.underlying_errors.iter().enumerate() {
                if index > 0 {
                    write!(f, " | ")?;
                }
                underlying.fmt_with_chain(f)?;
            }
        }
        Ok(())
    }
}

impl fmt::Display for NativeCoreMLError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.fmt_with_chain(f)
    }
}

impl std::error::Error for NativeCoreMLError {}

#[derive(Default, Clone)]
pub struct CoreMLModelOptions {
    pub compute_platform: ComputePlatform,
    pub function_name: Option<String>,
    pub disable_output_backing: bool,
}

impl fmt::Debug for CoreMLModelOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CoreMLModelOptions")
            .field(
                "compute_platform",
                match self.compute_platform {
                    ComputePlatform::Cpu => &"CPU",
                    ComputePlatform::CpuAndANE => &"CpuAndAne",
                    ComputePlatform::CpuAndGpu => &"CpuAndGpu",
                    ComputePlatform::All => &"All",
                },
            )
            .field("function_name", &self.function_name)
            .field("disable_output_backing", &self.disable_output_backing)
            .finish()
    }
}

pub enum CoreMLModelLoader {
    /// Model to be loaded from the given path
    ModelPath(PathBuf),
    /// Model cache built and stored at path, to be used for faster reload
    CompiledPath(PathBuf),
    /// In-memory model specification retained for reload.
    Buffer(Vec<u8>),
    /// In-memory `.mlpackage`: the model specification plus its weight blobs,
    /// keyed by the file reference used in the spec (`weights/weight.bin`).
    Package {
        spec: Vec<u8>,
        blobs: Vec<(String, Vec<u8>)>,
    },
}

impl fmt::Debug for CoreMLModelLoader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ModelPath(path) => f.debug_tuple("ModelPath").field(path).finish(),
            Self::CompiledPath(path) => f.debug_tuple("CompiledPath").field(path).finish(),
            Self::Buffer(bytes) => f.debug_struct("Buffer").field("len", &bytes.len()).finish(),
            Self::Package { spec, blobs } => f
                .debug_struct("Package")
                .field("spec_len", &spec.len())
                .field("blob_count", &blobs.len())
                .finish(),
        }
    }
}

// The `Loaded` variant carries the whole live model; boxing it would change the
// public enum's shape, and callers match on it directly.
#[allow(clippy::large_enum_variant)]
#[derive(Debug)]
pub enum CoreMLModelWithState {
    Unloaded(CoreMLModelInfo, CoreMLModelLoader),
    Loaded(CoreMLModel, CoreMLModelInfo, CoreMLModelLoader),
}

impl CoreMLModelWithState {
    pub fn new(path: impl AsRef<Path>, opts: CoreMLModelOptions) -> Self {
        Self::Unloaded(
            CoreMLModelInfo { opts },
            CoreMLModelLoader::ModelPath(path.as_ref().to_path_buf()),
        )
    }

    /// Loads a caller-owned `.mlmodelc`, including an Apple-encrypted model
    /// when Core ML can obtain the decryption key for the host app.
    pub fn new_compiled(path: impl AsRef<Path>, opts: CoreMLModelOptions) -> Self {
        Self::Unloaded(
            CoreMLModelInfo { opts },
            CoreMLModelLoader::CompiledPath(stable_compiled_path(path.as_ref())),
        )
    }

    pub fn from_buf(buf: Vec<u8>, opts: CoreMLModelOptions) -> Self {
        Self::Unloaded(CoreMLModelInfo { opts }, CoreMLModelLoader::Buffer(buf))
    }

    /// Builds a model from an in-memory `.mlpackage`: the `model.mlmodel`
    /// specification plus its weight blobs.
    ///
    /// `blobs` maps the weight file reference used by the spec (usually
    /// `weights/weight.bin`, with or without the `@model_path/` prefix) to the
    /// file contents. This avoids materialising the package on disk.
    ///
    /// Requires macOS 15 or newer; on older systems loading fails and the
    /// package must be loaded from its directory with [`Self::new`].
    pub fn from_package(
        spec: Vec<u8>,
        blobs: Vec<(String, Vec<u8>)>,
        opts: CoreMLModelOptions,
    ) -> Self {
        Self::Unloaded(
            CoreMLModelInfo { opts },
            CoreMLModelLoader::Package { spec, blobs },
        )
    }

    /// Reads a `.mlpackage` directory into memory and loads it with
    /// [`Self::from_package`]. Requires macOS 15 or newer.
    pub fn from_package_dir(
        package: impl AsRef<Path>,
        opts: CoreMLModelOptions,
    ) -> Result<Self, CoreMLError> {
        let (spec, blobs) = read_package(package.as_ref())?;
        Ok(Self::from_package(spec, blobs, opts))
    }

    /// Exports an unencrypted `.mlmodelc` at `dest`, replacing any existing
    /// artifact. Callers can load the result with [`Self::new_compiled`].
    /// Use an Xcode-encrypted artifact when distributing a confidential model.
    pub fn compile_to(
        package: impl AsRef<Path>,
        dest: impl AsRef<Path>,
    ) -> Result<(), CoreMLError> {
        compile_model_to_path(package.as_ref(), dest.as_ref()).map_err(|err| {
            CoreMLError::UnknownError(format!(
                "failed to compile model to {}: {err}",
                dest.as_ref().display()
            ))
        })
    }

    pub fn load(self) -> Result<Self, CoreMLError> {
        let Self::Unloaded(info, loader) = self else {
            return Ok(self);
        };
        let mut coreml_model = match &loader {
            CoreMLModelLoader::ModelPath(path_buf) => {
                CoreMLModel::load_from_path_ref(path_buf, info.clone(), false)
            }
            CoreMLModelLoader::CompiledPath(path_buf) => {
                CoreMLModel::load_from_path_ref(path_buf, info.clone(), true)
            }
            CoreMLModelLoader::Buffer(vec) => CoreMLModel::load_buffer(vec.clone(), info.clone()),
            CoreMLModelLoader::Package { spec, blobs } => {
                CoreMLModel::load_package(spec.clone(), blobs.clone(), info.clone())
            }
        };
        if let Err(error) = coreml_model.model.try_load() {
            return Err(CoreMLError::FailedToLoadNative {
                error,
                model: Self::Unloaded(info, loader),
            });
        }
        Ok(Self::Loaded(coreml_model, info, loader))
    }

    /// Releases the native model and keeps source information for reload.
    pub fn unload(self) -> Result<Self, CoreMLError> {
        if let Self::Loaded(model, info, loader) = self {
            let next_loader = match loader {
                CoreMLModelLoader::ModelPath(path) => match model.model.compiled_path_buf() {
                    Some(compiled) if compiled.exists() => {
                        CoreMLModelLoader::CompiledPath(compiled.to_path_buf())
                    }
                    _ => CoreMLModelLoader::ModelPath(path),
                },
                other => other,
            };
            Ok(Self::Unloaded(info, next_loader))
        } else {
            Ok(self)
        }
    }

    pub fn description(&self) -> Result<HashMap<&str, Vec<String>>, CoreMLError> {
        match self {
            CoreMLModelWithState::Unloaded(_, _) => Err(CoreMLError::ModelNotLoaded),
            CoreMLModelWithState::Loaded(core_mlmodel, _, _) => Ok(core_mlmodel.description()),
        }
    }

    pub fn creator_metadata(&self) -> Result<HashMap<String, String>, CoreMLError> {
        match self {
            CoreMLModelWithState::Unloaded(_, _) => Err(CoreMLError::ModelNotLoaded),
            CoreMLModelWithState::Loaded(core_mlmodel, _, _) => {
                Ok(core_mlmodel.creator_metadata())
            }
        }
    }

    /// Returns the input names, shapes, and tensor type names in name order.
    pub fn inputs_info(&self) -> Result<Vec<(String, Vec<usize>, String)>, CoreMLError> {
        match self {
            Self::Unloaded(_, _) => Err(CoreMLError::ModelNotLoaded),
            Self::Loaded(model, _, _) => Ok(model.model.description().inputs_info()),
        }
    }

    /// Returns the output names in alphabetical order.
    pub fn output_names(&self) -> Result<Vec<String>, CoreMLError> {
        match self {
            Self::Unloaded(_, _) => Err(CoreMLError::ModelNotLoaded),
            Self::Loaded(model, _, _) => {
                let mut names = model.model.description().output_names();
                names.sort_unstable();
                Ok(names)
            }
        }
    }
    pub fn add_input(
        &mut self,
        tag: impl AsRef<str>,
        input: impl Into<MLArray>,
    ) -> Result<(), CoreMLError> {
        match self {
            CoreMLModelWithState::Unloaded(_, _) => Err(CoreMLError::ModelNotLoaded),
            CoreMLModelWithState::Loaded(core_mlmodel, _, _) => core_mlmodel.add_input(tag, input),
        }
    }

    pub fn predict(&mut self) -> Result<MLModelOutput, CoreMLError> {
        match self {
            CoreMLModelWithState::Unloaded(_, _) => Err(CoreMLError::ModelNotLoaded),
            CoreMLModelWithState::Loaded(core_mlmodel, _, _) => core_mlmodel.predict(),
        }
    }
}

// Info required to create a coreml model
#[derive(Debug, Clone)]
pub struct CoreMLModelInfo {
    pub opts: CoreMLModelOptions,
}

/// Everything the prediction path needs about one output. Read once from the
/// CoreML description instead of on every `predict`.
#[derive(Clone, Debug)]
pub(crate) struct OutputSpec {
    pub(crate) name: String,
    pub(crate) dtype: &'static str,
    pub(crate) shape: Vec<usize>,
    pub(crate) allows_backing: bool,
}

#[derive(Debug)]
pub struct CoreMLModel {
    model: Model,
    outputs: HashMap<String, (&'static str, Vec<usize>)>,
    input_constraints: HashMap<String, ShapeConstraintSpec>,
    output_specs: Vec<OutputSpec>,
    described: bool,
}

unsafe impl Send for CoreMLModel {}

impl fmt::Debug for Model {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Model").finish()
    }
}

impl CoreMLModel {
    pub fn load_from_path(path: String, info: CoreMLModelInfo, compiled: bool) -> Self {
        Self::load_from_path_ref(Path::new(&path), info, compiled)
    }

    pub(crate) fn load_from_path_ref(path: &Path, info: CoreMLModelInfo, compiled: bool) -> Self {
        Self {
            model: model_with_path(path, info.opts.compute_platform, compiled)
                .with_function_name(info.opts.function_name)
                .with_disable_output_backing(info.opts.disable_output_backing),
            outputs: Default::default(),
            input_constraints: Default::default(),
            output_specs: Default::default(),
            described: false,
        }
    }

    pub fn load_buffer(mut buf: Vec<u8>, info: CoreMLModelInfo) -> Self {
        // `modelWithAssets` reconstructs the `Vec` from the raw pointer, length
        // and capacity, so make sure the length *is* the capacity first.
        buf.shrink_to_fit();
        let len = isize::try_from(buf.len()).unwrap_or(-1);
        if len < 0 {
            return Self {
                model: unsafe { modelWithAssets(std::ptr::null_mut(), -1, info.opts.compute_platform) },
                outputs: Default::default(),
                input_constraints: Default::default(),
                output_specs: Default::default(),
                described: false,
            };
        }
        // SAFETY: `buf` was shrunk so capacity == length (if non-empty) and is
        // immediately forgotten so `modelWithAssets` takes exclusive ownership.
        let coreml_model = Self {
            model: unsafe { modelWithAssets(buf.as_mut_ptr(), len, info.opts.compute_platform) }
                .with_function_name(info.opts.function_name)
                .with_disable_output_backing(info.opts.disable_output_backing),
            outputs: Default::default(),
            input_constraints: Default::default(),
            output_specs: Default::default(),
            described: false,
        };
        std::mem::forget(buf);
        coreml_model
    }

    pub fn load_package(
        spec: Vec<u8>,
        blobs: Vec<(String, Vec<u8>)>,
        info: CoreMLModelInfo,
    ) -> Self {
        Self {
            model: modelWithPackage(spec, blobs, info.opts.compute_platform)
                .with_function_name(info.opts.function_name)
                .with_disable_output_backing(info.opts.disable_output_backing),
            outputs: Default::default(),
            input_constraints: Default::default(),
            output_specs: Default::default(),
            described: false,
        }
    }

    /// Reads the feature metadata once, after the model is loaded, so that
    /// neither `add_input` nor `predict` has to walk CoreML's description
    /// dictionaries on the hot path.
    fn ensure_described(&mut self) {
        if self.described {
            return;
        }
        let description = self.model.description();
        self.input_constraints = description.input_shape_constraints();
        self.output_specs = description
            .output_names()
            .into_iter()
            .map(|name| {
                let dtype = match description.output_type(name.clone()).as_str() {
                    "f32" => "f32",
                    "f16" => "f16",
                    "i32" => "i32",
                    "i8" => "i8",
                    "f64" => "f64",
                    _ => "",
                };
                let shape = description.output_shape(name.clone());
                let allows_backing = description.output_allows_backing(&name);
                OutputSpec {
                    name,
                    dtype,
                    shape,
                    allows_backing,
                }
            })
            .collect();
        self.described = true;
    }

    pub fn add_input(
        &mut self,
        tag: impl AsRef<str>,
        input: impl Into<MLArray>,
    ) -> Result<(), CoreMLError> {
        let input: MLArray = input.into();
        let name = tag.as_ref().to_string();
        let shape: Vec<usize> = input.shape().to_vec();
        self.ensure_described();
        validate_input_shape(&self.input_constraints, &name, &shape)?;
        let result = match input {
            MLArray::Float32Array(array_base) => {
                let data = into_contiguous_vec(array_base);
                self.model
                    .bind_input_vec(shape, name, data, MLMultiArrayDataType::Float32)
            }
            MLArray::Float16Array(array_base) => {
                let data = into_contiguous_vec(array_base);
                self.model
                    .bind_input_vec(shape, name, data, MLMultiArrayDataType::Float16)
            }
            MLArray::Int32Array(array_base) => {
                let data = into_contiguous_vec(array_base);
                self.model
                    .bind_input_vec(shape, name, data, MLMultiArrayDataType::Int32)
            }
            other => Err(format!(
                "unsupported input array type '{}' (expected f32, f16, or i32)",
                other.dtype_name()
            )),
        };
        result.map_err(CoreMLError::UnknownError)
    }

    pub fn add_output_f32(&mut self, tag: impl AsRef<str>, out: impl Into<MLArray>) -> bool {
        let arr: MLArray = out.into();
        let shape = arr.shape().to_vec();
        let Ok(array) = arr.try_extract_to_tensor::<f32>() else {
            return false;
        };
        let data = into_contiguous_vec(array);
        let name = tag.as_ref().to_string();
        if !self
            .model
            .bind_output_f32_vec(name.clone(), shape.clone(), data)
        {
            return false;
        }
        self.outputs.insert(name, ("f32", shape));
        true
    }

    /// Binds an f16 output buffer. Unlike `add_output_f32` the array is built
    /// here because `ndarray::zeros` needs `num-traits`, which `half::f16`
    /// only implements behind an off-by-default feature.
    pub fn add_output_f16(&mut self, tag: impl AsRef<str>, shape: Vec<usize>) -> bool {
        let Ok(count) = checked_element_count(&shape) else {
            return false;
        };
        let data = vec![half::f16::ZERO; count];
        let name = tag.as_ref().to_string();
        if !self
            .model
            .bind_output_f16_vec(name.clone(), shape.clone(), data)
        {
            return false;
        }
        self.outputs.insert(name, ("f16", shape));
        true
    }

    pub fn predict(&mut self) -> Result<MLModelOutput, CoreMLError> {
        self.ensure_described();
        self.outputs.clear();
        self.model.clear_outputs();

        for spec in &self.output_specs {
            if !matches!(spec.dtype, "f32" | "f16") {
                self.model.clear_inputs();
                self.outputs.clear();
                self.model.clear_outputs();
                return Err(CoreMLError::UnknownErrorStatic(
                    "non-f32/f16 output types are not supported (yet)!",
                ));
            }
        }

        // Only propose zero-copy output backings when enabled and every output
        // has a static, non-empty shape constraint; otherwise Core ML allocates
        // its own appropriately shaped arrays and we copy them out accurately.
        let use_backings = self.model.backings_supported()
            && !self.output_specs.is_empty()
            && self.output_specs.iter().all(|spec| spec.allows_backing);
        if use_backings {
            let mut all_bound = true;
            for index in 0..self.output_specs.len() {
                let (name, dtype, shape) = {
                    let spec = &self.output_specs[index];
                    (spec.name.clone(), spec.dtype, spec.shape.clone())
                };
                let bound = match dtype {
                    "f32" => self.add_output_f32(name, Array::<f32, _>::zeros(shape)),
                    "f16" => self.add_output_f16(name, shape),
                    _ => false,
                };
                if !bound {
                    all_bound = false;
                    break;
                }
            }
            if !all_bound {
                self.outputs.clear();
                self.model.clear_outputs();
            }
        }
        let mut output = self.model.predict();
        self.outputs.clear();
        self.model.clear_outputs();
        if let Some(err) = output.getError() {
            return Err(CoreMLError::UnknownError(err));
        }
        let mut outputs = HashMap::with_capacity(self.output_specs.len());
        for spec in &self.output_specs {
            let array: MLArray = match spec.dtype {
                "f32" => {
                    let (shape, data) = output
                        .take_output_f32(&spec.name)
                        .map_err(CoreMLError::UnknownError)?;
                    Array::from_shape_vec(shape, data)
                        .map_err(|err| {
                            CoreMLError::UnknownError(format!(
                                "output '{}' shape mismatch: {err}",
                                spec.name
                            ))
                        })?
                        .into()
                }
                "f16" => {
                    let (shape, data) = output
                        .take_output_f16(&spec.name)
                        .map_err(CoreMLError::UnknownError)?;
                    Array::from_shape_vec(shape, data)
                        .map_err(|err| {
                            CoreMLError::UnknownError(format!(
                                "output '{}' shape mismatch: {err}",
                                spec.name
                            ))
                        })?
                        .into()
                }
                _ => {
                    return Err(CoreMLError::UnknownErrorStatic(
                        "non-f32/f16 output types are not supported (yet)!",
                    ));
                }
            };
            outputs.insert(spec.name.clone(), array);
        }
        Ok(MLModelOutput { outputs })
    }

    pub fn creator_metadata(&self) -> HashMap<String, String> {
        self.model.description().creator_metadata()
    }

    pub fn description(&self) -> HashMap<&str, Vec<String>> {
        let desc = self.model.description();
        let mut map = HashMap::new();
        map.insert("input", desc.inputs());
        map.insert("output", desc.outputs());
        map
    }
}

pub(crate) fn checked_element_count(shape: &[usize]) -> Result<usize, CoreMLError> {
    shape.iter().try_fold(1usize, |acc, &dim| {
        acc.checked_mul(dim).ok_or_else(|| {
            CoreMLError::BadInputShape(format!("shape {shape:?} element count overflows usize"))
        })
    })
}

pub(crate) fn validate_input_shape(
    constraints: &HashMap<String, ShapeConstraintSpec>,
    name: &str,
    shape: &[usize],
) -> Result<(), CoreMLError> {
    let Some(constraint) = constraints.get(name) else {
        return Err(CoreMLError::BadInputShape(format!(
            "Input feature name '{name}' not expected!"
        )));
    };
    if !constraint.matches(shape) {
        return Err(CoreMLError::BadInputShape(format!(
            "expected shape {} found {shape:?}",
            constraint.describe()
        )));
    }
    Ok(())
}

/// Materializes an owned contiguous row-major `Vec<T>` with zero offset.
pub(crate) fn into_contiguous_vec<T: Clone>(array: Array<T, Dim<IxDynImpl>>) -> Vec<T> {
    let len = array.len();
    let array = if array.is_standard_layout() {
        array
    } else {
        array.as_standard_layout().into_owned()
    };
    let (mut data, offset) = array.into_raw_vec_and_offset();
    match offset {
        None | Some(0) => {
            data.truncate(len);
            data
        }
        Some(start) => data[start..start + len].to_vec(),
    }
}

/// Resolves relative paths once so a reload opens the same compiled model.
pub(crate) fn stable_compiled_path(path: &Path) -> PathBuf {
    if path.is_absolute()
        || path.as_os_str().is_empty()
        || path.to_str().is_some_and(|path| path.starts_with("file://"))
    {
        return path.to_path_buf();
    }
    std::env::current_dir().map_or_else(|_| path.to_path_buf(), |dir| dir.join(path))
}

/// The specification and weight blobs of an in-memory `.mlpackage`.
pub(crate) type PackageParts = (Vec<u8>, Vec<(String, Vec<u8>)>);

/// Reads `Data/com.apple.CoreML/model.mlmodel` and every `@model_path/...`
/// weight blob it references, resolved against the package's
/// `Data/com.apple.CoreML` directory.
pub(crate) fn read_package(package: &Path) -> Result<PackageParts, CoreMLError> {
    let root = package.join("Data/com.apple.CoreML");
    let spec = std::fs::read(root.join("model.mlmodel")).map_err(CoreMLError::IoError)?;
    let mut blobs = Vec::new();
    for reference in model_path_references(&spec) {
        if !is_safe_relative_reference(&reference) {
            return Err(CoreMLError::IoError(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("unsafe @model_path reference: {reference}"),
            )));
        }
        let data = std::fs::read(root.join(&reference)).map_err(CoreMLError::IoError)?;
        blobs.push((reference, data));
    }
    Ok((spec, blobs))
}

fn is_safe_relative_reference(reference: &str) -> bool {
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

/// Collects the `@model_path/...` file references embedded in a CoreML
/// specification. The protobuf stores them as plain strings.
fn model_path_references(spec: &[u8]) -> Vec<String> {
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

#[cfg(test)]
mod tests {
    use super::{
        into_contiguous_vec, is_safe_relative_reference, model_path_references, read_package,
        stable_compiled_path, CoreMLBatchModelWithState, CoreMLError, CoreMLModelOptions,
        CoreMLModelWithState, NativeCoreMLError,
    };
    use ndarray::{Array, ShapeBuilder};
    use std::path::Path;

    #[test]
    fn load_error_debug_redacts_model_bytes() {
        let spec = vec![243, 244, 245];
        let weights = vec![246, 247, 248];
        let single = CoreMLError::FailedToLoadNative {
            error: NativeCoreMLError::bridge("invalid specification"),
            model: CoreMLModelWithState::from_buf(spec.clone(), CoreMLModelOptions::default()),
        };
        let batch = CoreMLError::FailedToLoadBatchNative {
            error: NativeCoreMLError::bridge("invalid package"),
            model: CoreMLBatchModelWithState::from_package(
                spec.clone(),
                vec![("private-weights.bin".into(), weights.clone())],
                CoreMLModelOptions::default(),
            ),
        };
        let single_debug = format!("{single:?}");
        let batch_debug = format!("{batch:?}");
        assert!(!single_debug.contains(&format!("{spec:?}")));
        assert!(!batch_debug.contains(&format!("{spec:?}")));
        assert!(!batch_debug.contains(&format!("{weights:?}")));
        assert!(!batch_debug.contains("private-weights.bin"));
    }

    #[test]
    fn collects_unique_model_path_references() {
        let mut spec = Vec::new();
        // Two BlobFileValue entries for the same file plus unrelated bytes.
        spec.extend_from_slice(b"\x0a\x1e@model_path/weights/weight.bin\x10\x40");
        spec.extend_from_slice(b"\x0a\x1e@model_path/weights/weight.bin\x10\x80\x08");
        spec.extend_from_slice(b"not/a/reference\x00");
        assert_eq!(
            model_path_references(&spec),
            vec!["weights/weight.bin".to_string()]
        );
    }

    #[test]
    fn handles_specs_without_references() {
        assert!(model_path_references(b"\x08\x06").is_empty());
    }

    #[test]
    fn rejects_path_traversal_in_package_references() {
        assert!(is_safe_relative_reference("weights/weight.bin"));
        assert!(is_safe_relative_reference("./weights/weight.bin"));
        assert!(!is_safe_relative_reference(""));
        assert!(!is_safe_relative_reference("."));
        assert!(!is_safe_relative_reference("/etc/passwd"));
        assert!(!is_safe_relative_reference("../secret.bin"));
        assert!(!is_safe_relative_reference("weights/../../secret.bin"));

        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("Data/com.apple.CoreML");
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("model.mlmodel"), b"@model_path/../../secret.bin").unwrap();
        let err = read_package(dir.path()).unwrap_err();
        assert!(matches!(err, CoreMLError::IoError(_)));
    }

    #[test]
    fn into_contiguous_vec_fixes_fortran_order_and_nonzero_offset() {
        let fortran = Array::from_shape_vec((2, 3).f(), vec![1.0_f32, 4.0, 2.0, 5.0, 3.0, 6.0])
            .unwrap()
            .into_dyn();
        assert!(!fortran.is_standard_layout());
        assert_eq!(
            into_contiguous_vec(fortran),
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        );

        let mut shifted = Array::from_vec(vec![10.0_f32, 20.0, 30.0, 40.0]).into_dyn();
        shifted.slice_collapse(ndarray::s![1..]);
        assert_eq!(into_contiguous_vec(shifted), vec![20.0, 30.0, 40.0]);
    }

    #[test]
    fn stable_compiled_path_only_skips_file_scheme_urls() {
        let url = Path::new("file:///tmp/model.mlmodelc");
        assert_eq!(stable_compiled_path(url), url);

        let local = Path::new("file:model.mlmodelc");
        assert!(stable_compiled_path(local).is_absolute());
    }
}
