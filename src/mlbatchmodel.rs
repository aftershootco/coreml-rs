use crate::{
    ffi::{
        modelWithAssetsBatch, modelWithPackageBatch, model_with_path_batch, BatchModel,
        MLBatchModelOutput, ShapeConstraintSpec,
    },
    mlarray::MLArray,
    mlmodel::{
        into_contiguous_vec, read_package, stable_compiled_path, validate_input_shape, CoreMLError,
        CoreMLModelInfo, CoreMLModelLoader, OutputSpec,
    },
    CoreMLModelOptions,
};
use ndarray::Array;
use objc2_core_ml::MLMultiArrayDataType;
use std::{collections::HashMap, path::Path};

pub use crate::ffi::MLModelOutput;

// See `CoreMLModelWithState`; boxing `Loaded` would change the public shape.
#[allow(clippy::large_enum_variant)]
#[derive(Debug)]
pub enum CoreMLBatchModelWithState {
    Unloaded(CoreMLModelInfo, CoreMLModelLoader),
    Loaded(CoreMLBatchModel, CoreMLModelInfo, CoreMLModelLoader),
}

impl CoreMLBatchModelWithState {
    pub fn new(path: impl AsRef<Path>, opts: CoreMLModelOptions) -> Self {
        Self::Unloaded(
            CoreMLModelInfo { opts },
            CoreMLModelLoader::ModelPath(path.as_ref().to_path_buf()),
        )
    }

    /// Loads a caller-owned `.mlmodelc` for batch prediction. For encrypted
    /// models, Core ML obtains the decryption key as it does for single models.
    pub fn new_compiled(path: impl AsRef<Path>, opts: CoreMLModelOptions) -> Self {
        Self::Unloaded(
            CoreMLModelInfo { opts },
            CoreMLModelLoader::CompiledPath(stable_compiled_path(path.as_ref())),
        )
    }

    pub fn from_buf(buf: Vec<u8>, opts: CoreMLModelOptions) -> Self {
        Self::Unloaded(CoreMLModelInfo { opts }, CoreMLModelLoader::Buffer(buf))
    }

    /// Builds a batch model from an in-memory `.mlpackage` specification and
    /// its weight blobs. Requires macOS 15 or newer; see
    /// [`crate::mlmodel::CoreMLModelWithState::from_package`].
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

    /// Reads a `.mlpackage` directory into memory for batch prediction.
    /// Requires macOS 15 or newer.
    pub fn from_package_dir(
        package: impl AsRef<Path>,
        opts: CoreMLModelOptions,
    ) -> Result<Self, CoreMLError> {
        let (spec, blobs) = read_package(package.as_ref())?;
        Ok(Self::from_package(spec, blobs, opts))
    }

    pub fn load(self) -> Result<Self, CoreMLError> {
        let Self::Unloaded(info, loader) = self else {
            return Ok(self);
        };
        let mut coreml_model = match &loader {
            CoreMLModelLoader::ModelPath(path_buf) => {
                CoreMLBatchModel::load_from_path_ref(path_buf, info.clone(), false)
            }
            CoreMLModelLoader::CompiledPath(path_buf) => {
                CoreMLBatchModel::load_from_path_ref(path_buf, info.clone(), true)
            }
            CoreMLModelLoader::Buffer(vec) => {
                CoreMLBatchModel::load_buffer(vec.clone(), info.clone())
            }
            CoreMLModelLoader::Package { spec, blobs } => {
                CoreMLBatchModel::load_package(spec.clone(), blobs.clone(), info.clone())
            }
        };
        if let Err(error) = coreml_model.model.try_load() {
            return Err(CoreMLError::FailedToLoadBatchNative {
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
                // Mirror the single-model path: after a path load the model has
                // a compiled copy, so reloading can skip compilation when it is
                // still present on disk.
                CoreMLModelLoader::ModelPath(path) => match model.model.compiled_path_buf() {
                    Some(compiled) if compiled.exists() => {
                        CoreMLModelLoader::CompiledPath(compiled.to_path_buf())
                    }
                    _ => CoreMLModelLoader::ModelPath(path),
                },
                loader => loader,
            };
            Ok(Self::Unloaded(info, next_loader))
        } else {
            Ok(self)
        }
    }

    pub fn description(&self) -> Result<HashMap<&str, Vec<String>>, CoreMLError> {
        match self {
            CoreMLBatchModelWithState::Unloaded(_, _) => Err(CoreMLError::ModelNotLoaded),
            CoreMLBatchModelWithState::Loaded(core_mlmodel, _, _) => Ok(core_mlmodel.description()),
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
        idx: isize,
    ) -> Result<(), CoreMLError> {
        match self {
            CoreMLBatchModelWithState::Unloaded(_, _) => Err(CoreMLError::ModelNotLoaded),
            CoreMLBatchModelWithState::Loaded(core_mlmodel, _, _) => {
                core_mlmodel.add_input(tag, input, idx)
            }
        }
    }

    pub fn predict(&mut self) -> Result<MLBatchModelOutput, CoreMLError> {
        match self {
            CoreMLBatchModelWithState::Unloaded(_, _) => Err(CoreMLError::ModelNotLoaded),
            CoreMLBatchModelWithState::Loaded(core_mlmodel, _, _) => core_mlmodel.predict(),
        }
    }
}

#[derive(Debug)]
pub struct CoreMLBatchModel {
    model: BatchModel,
    outputs: HashMap<String, (&'static str, Vec<usize>)>,
    input_constraints: HashMap<String, ShapeConstraintSpec>,
    output_specs: Vec<OutputSpec>,
    described: bool,
}

unsafe impl Send for CoreMLBatchModel {}

impl std::fmt::Debug for BatchModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BatchModel").finish()
    }
}

impl CoreMLBatchModel {
    pub fn load_from_path(path: String, info: CoreMLModelInfo, compiled: bool) -> Self {
        Self::load_from_path_ref(Path::new(&path), info, compiled)
    }

    pub(crate) fn load_from_path_ref(path: &Path, info: CoreMLModelInfo, compiled: bool) -> Self {
        Self {
            model: model_with_path_batch(path, info.opts.compute_platform, compiled)
                .with_function_name(info.opts.function_name),
            outputs: Default::default(),
            input_constraints: Default::default(),
            output_specs: Default::default(),
            described: false,
        }
    }

    pub fn load_buffer(mut buf: Vec<u8>, info: CoreMLModelInfo) -> Self {
        // `modelWithAssetsBatch` reconstructs the `Vec` from pointer, length and
        // capacity, so ensure the length is the capacity first.
        buf.shrink_to_fit();
        let len = isize::try_from(buf.len()).unwrap_or(-1);
        if len < 0 {
            return Self {
                model: unsafe {
                    modelWithAssetsBatch(std::ptr::null_mut(), -1, info.opts.compute_platform)
                },
                outputs: Default::default(),
                input_constraints: Default::default(),
                output_specs: Default::default(),
                described: false,
            };
        }
        // SAFETY: `buf` was shrunk so capacity == length (if non-empty) and is
        // immediately forgotten so `modelWithAssetsBatch` takes exclusive ownership.
        let coreml_model = Self {
            model: unsafe { modelWithAssetsBatch(buf.as_mut_ptr(), len, info.opts.compute_platform) }
                .with_function_name(info.opts.function_name),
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
            model: modelWithPackageBatch(spec, blobs, info.opts.compute_platform)
                .with_function_name(info.opts.function_name),
            outputs: Default::default(),
            input_constraints: Default::default(),
            output_specs: Default::default(),
            described: false,
        }
    }

    /// Reads the feature metadata once, after the model is loaded, so the
    /// prediction path stays off CoreML's description dictionaries.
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
        idx: isize,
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
                    .bind_input_vec(shape, name, data, MLMultiArrayDataType::Float32, idx)
            }
            other => Err(format!(
                "unsupported batch input array type '{}' (expected f32)",
                other.dtype_name()
            )),
        };
        result.map_err(CoreMLError::UnknownError)
    }

    pub fn predict(&mut self) -> Result<MLBatchModelOutput, CoreMLError> {
        self.ensure_described();
        self.outputs.clear();
        for spec in &self.output_specs {
            match spec.dtype {
                "f32" => {
                    self.outputs
                        .insert(spec.name.clone(), ("f32", spec.shape.clone()));
                }
                _ => {
                    self.model.clear_inputs();
                    self.outputs.clear();
                    return Err(CoreMLError::UnknownErrorStatic(
                        "non-f32 output types are not supported (yet)!",
                    ));
                }
            }
        }

        let output = self.model.predict();
        self.outputs.clear();
        if let Some(err) = output.getError() {
            return Err(CoreMLError::UnknownError(err));
        }
        let count = output.count();
        if count < 0 {
            return Err(CoreMLError::UnknownError(format!(
                "Core ML returned negative batch output count: {count}"
            )));
        }
        let mut outputs = Vec::with_capacity(count as usize);
        for index in 0..count {
            let mut prediction = output.for_idx(index);
            if let Some(err) = prediction.getError() {
                return Err(CoreMLError::UnknownError(err));
            }
            let mut values = HashMap::with_capacity(self.output_specs.len());
            for spec in &self.output_specs {
                let (shape, out) = prediction
                    .take_output_f32(&spec.name)
                    .map_err(CoreMLError::UnknownError)?;
                let array = Array::from_shape_vec(shape, out).map_err(|err| {
                    CoreMLError::UnknownError(format!(
                        "batch output '{}' at index {index} shape mismatch: {err}",
                        spec.name
                    ))
                })?;
                values.insert(spec.name.clone(), array.into());
            }
            outputs.push(values);
        }
        Ok(MLBatchModelOutput { outputs })
    }

    pub fn description(&self) -> HashMap<&str, Vec<String>> {
        let desc = self.model.description();
        let mut map = HashMap::new();
        map.insert("input", desc.inputs());
        map.insert("output", desc.outputs());
        map
    }
}
