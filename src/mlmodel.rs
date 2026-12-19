use std::{
    collections::{BTreeMap, HashMap},
    fmt,
    path::{Path, PathBuf},
};

pub use crate::error::{CoreMLError, CoreMLLoadError, NativeCoreMLError};
use crate::{
    mlarray::MLArray,
    model::CoreMLModel as InnerModel,
    options::{ComputePlatform, ModelOptions, PredictOptions},
    sys::model::read_package_dir,
    types::{FeatureKind, FeatureMap, FeatureValue},
};

/// Single-prediction output container returned by [`CoreMLModelWithState`].
#[derive(Debug, Default)]
pub struct MLModelOutput {
    pub outputs: HashMap<String, MLArray>,
}

/// Options for the stateful compatibility wrappers.
#[derive(Default, Clone)]
pub struct CoreMLModelOptions {
    pub compute_platform: ComputePlatform,
    /// Optional function name for multi-function `.mlpackage` / `.mlmodelc` models (macOS 15+).
    pub function_name: Option<String>,
}

impl CoreMLModelOptions {
    pub fn with_function_name(mut self, function_name: Option<String>) -> Self {
        self.function_name = function_name;
        self
    }

    pub(crate) fn to_model_options(&self) -> ModelOptions {
        ModelOptions {
            compute_platform: self.compute_platform,
            function_name: self.function_name.clone(),
            ..Default::default()
        }
    }
}

impl fmt::Debug for CoreMLModelOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CoreMLModelOptions")
            .field("compute_platform", &self.compute_platform)
            .field("function_name", &self.function_name)
            .finish()
    }
}

pub enum CoreMLModelLoader {
    /// Model to be loaded from the given path (compiled on load unless `.mlmodelc`).
    ModelPath(PathBuf),
    /// Caller-owned or cached compiled `.mlmodelc` path (or explicit `file://` URL).
    CompiledPath(PathBuf),
    /// In-memory model specification retained for reload.
    Buffer(Vec<u8>),
    /// In-memory `.mlpackage`: the model specification plus its weight blobs.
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

#[derive(Debug, Clone)]
pub struct CoreMLModelInfo {
    pub opts: CoreMLModelOptions,
}

/// Stateful compatibility wrapper over [`crate::model::CoreMLModel`].
///
/// New code should prefer `CoreMLModel`, which is `Send + Sync` and takes `&self`
/// for predictions.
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

    /// Loads a caller-owned `.mlmodelc` (or an explicit `file://` URL).
    pub fn new_compiled(path: impl AsRef<Path>, opts: CoreMLModelOptions) -> Self {
        Self::Unloaded(
            CoreMLModelInfo { opts },
            CoreMLModelLoader::CompiledPath(stable_compiled_path(path.as_ref())),
        )
    }

    pub fn from_buf(buf: Vec<u8>, opts: CoreMLModelOptions) -> Self {
        Self::Unloaded(CoreMLModelInfo { opts }, CoreMLModelLoader::Buffer(buf))
    }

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

    pub fn from_package_dir(
        package: impl AsRef<Path>,
        opts: CoreMLModelOptions,
    ) -> Result<Self, CoreMLError> {
        let (spec, blobs) = read_package_dir(package.as_ref())?;
        Ok(Self::from_package(spec, blobs, opts))
    }

    pub fn compile_to(
        package: impl AsRef<Path>,
        dest: impl AsRef<Path>,
    ) -> Result<(), CoreMLError> {
        InnerModel::compile_to(package, dest)
    }

    pub fn load(self) -> Result<Self, CoreMLLoadError<Self>> {
        let Self::Unloaded(info, loader) = self else {
            return Ok(self);
        };
        let model_opts = info.opts.to_model_options();
        let loaded = load_inner_from_loader(&loader, &model_opts);
        match loaded {
            Ok(inner) => Ok(Self::Loaded(
                CoreMLModel {
                    inner,
                    pending_inputs: FeatureMap::new(),
                },
                info,
                loader,
            )),
            Err(error) => Err(CoreMLLoadError {
                error,
                model: Box::new(Self::Unloaded(info, loader)),
            }),
        }
    }

    pub fn unload(self) -> Result<Self, CoreMLError> {
        if let Self::Loaded(mut model, info, loader) = self {
            let next_loader = match loader {
                CoreMLModelLoader::ModelPath(path) => match model.inner.compiled_path() {
                    Some(compiled) if compiled.exists() => {
                        match model.inner.detach_compiled_path() {
                            Some(detached) => CoreMLModelLoader::CompiledPath(detached),
                            None => CoreMLModelLoader::ModelPath(path),
                        }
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
            Self::Unloaded(_, _) => Err(CoreMLError::ModelNotLoaded),
            Self::Loaded(model, _, _) => Ok(model.description()),
        }
    }

    pub fn creator_metadata(&self) -> Result<BTreeMap<String, String>, CoreMLError> {
        match self {
            Self::Unloaded(_, _) => Err(CoreMLError::ModelNotLoaded),
            Self::Loaded(model, _, _) => Ok(model.creator_metadata().clone()),
        }
    }
    pub fn inputs_info(&self) -> Result<Vec<(String, Vec<usize>, String)>, CoreMLError> {
        match self {
            Self::Unloaded(_, _) => Err(CoreMLError::ModelNotLoaded),
            Self::Loaded(model, _, _) => Ok(model.inputs_info()),
        }
    }

    pub fn output_names(&self) -> Result<Vec<String>, CoreMLError> {
        match self {
            Self::Unloaded(_, _) => Err(CoreMLError::ModelNotLoaded),
            Self::Loaded(model, _, _) => Ok(model.output_names()),
        }
    }

    pub fn clear_request(&mut self) {
        if let Self::Loaded(model, _, _) = self {
            model.clear_request();
        }
    }
    pub fn add_input(
        &mut self,
        tag: impl AsRef<str>,
        input: impl Into<MLArray>,
    ) -> Result<(), CoreMLError> {
        match self {
            Self::Unloaded(_, _) => Err(CoreMLError::ModelNotLoaded),
            Self::Loaded(model, _, _) => model.add_input(tag, input),
        }
    }

    pub fn predict(&mut self) -> Result<MLModelOutput, CoreMLError> {
        match self {
            Self::Unloaded(_, _) => Err(CoreMLError::ModelNotLoaded),
            Self::Loaded(model, _, _) => model.predict(),
        }
    }
}

/// Thin compatibility wrapper around [`crate::model::CoreMLModel`].
#[derive(Debug)]
pub struct CoreMLModel {
    inner: InnerModel,
    pending_inputs: FeatureMap,
}

impl CoreMLModel {
    pub fn description(&self) -> HashMap<&str, Vec<String>> {
        let desc = self.inner.description();
        let mut map = HashMap::new();
        map.insert(
            "input",
            desc.inputs.keys().cloned().collect::<Vec<String>>(),
        );
        map.insert(
            "output",
            desc.outputs.keys().cloned().collect::<Vec<String>>(),
        );
        map
    }

    pub fn creator_metadata(&self) -> &BTreeMap<String, String> {
        self.inner.description().creator_defined_metadata()
    }

    pub fn inputs_info(&self) -> Vec<(String, Vec<usize>, String)> {
        self.inner
            .description()
            .inputs
            .iter()
            .map(|(name, spec)| match &spec.kind {
                FeatureKind::MultiArray(info) => {
                    (name.clone(), info.shape.clone(), info.dtype.to_string())
                }
                _ => (name.clone(), Vec::new(), "unsupported".to_string()),
            })
            .collect()
    }

    pub fn output_names(&self) -> Vec<String> {
        self.inner.description().outputs.keys().cloned().collect()
    }

    pub fn clear_request(&mut self) {
        self.pending_inputs.clear();
    }

    pub fn add_input(
        &mut self,
        tag: impl AsRef<str>,
        input: impl Into<MLArray>,
    ) -> Result<(), CoreMLError> {
        let name = tag.as_ref();
        let array: MLArray = input.into();
        validate_tensor_input(&self.inner, name, array.shape())?;
        self.pending_inputs
            .insert(name.to_string(), FeatureValue::MultiArray(array));
        Ok(())
    }

    pub fn predict(&mut self) -> Result<MLModelOutput, CoreMLError> {
        let inputs = std::mem::take(&mut self.pending_inputs);
        let result = self.inner.predict(&inputs, &PredictOptions::default())?;
        let mut outputs = HashMap::with_capacity(result.len());
        for (name, value) in result {
            match value {
                FeatureValue::MultiArray(array) => {
                    outputs.insert(name, array);
                }
                other => {
                    return Err(CoreMLError::InvalidOutput(format!(
                        "output '{name}' is not a MultiArray: {other:?}"
                    )));
                }
            }
        }
        Ok(MLModelOutput { outputs })
    }
}

trait CreatorMetaCompat {
    fn creator_defined_metadata(&self) -> &BTreeMap<String, String>;
}

impl CreatorMetaCompat for crate::types::ModelDescription {
    fn creator_defined_metadata(&self) -> &BTreeMap<String, String> {
        &self.creator_defined_metadata
    }
}

pub(crate) fn load_inner_from_loader(
    loader: &CoreMLModelLoader,
    opts: &ModelOptions,
) -> Result<InnerModel, CoreMLError> {
    match loader {
        CoreMLModelLoader::ModelPath(path) => InnerModel::load_path(path, opts),
        CoreMLModelLoader::CompiledPath(path) => {
            if let Some(url) = path.to_str().filter(|s| s.starts_with("file://")) {
                InnerModel::load_compiled_url(url, opts)
            } else {
                InnerModel::load_compiled(path, opts)
            }
        }
        CoreMLModelLoader::Buffer(bytes) => InnerModel::load_bytes(bytes.clone(), opts),
        CoreMLModelLoader::Package { spec, blobs } => {
            InnerModel::load_package(spec.clone(), blobs.clone(), opts)
        }
    }
}

pub(crate) fn validate_tensor_input(
    model: &InnerModel,
    name: &str,
    shape: &[usize],
) -> Result<(), CoreMLError> {
    let Some(info) = model.description().input_tensor_info(name) else {
        return Err(CoreMLError::BadInputShape(format!(
            "Input feature name '{name}' not expected!"
        )));
    };
    if !info.accepts_shape(shape) {
        return Err(CoreMLError::BadInputShape(format!(
            "expected shape {} found {shape:?}",
            info.constraint
        )));
    }
    Ok(())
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mlbatchmodel::CoreMLBatchModelWithState;
    use crate::sys::model::{is_safe_relative_reference, model_path_references};

    #[test]
    fn load_error_debug_redacts_model_bytes() {
        let spec = vec![243, 244, 245];
        let weights = vec![246, 247, 248];
        let single = CoreMLLoadError {
            error: CoreMLError::Native(Box::new(NativeCoreMLError::bridge("invalid specification"))),
            model: Box::new(CoreMLModelWithState::from_buf(
                spec.clone(),
                CoreMLModelOptions::default(),
            )),
        };
        let batch = CoreMLLoadError {
            error: CoreMLError::Native(Box::new(NativeCoreMLError::bridge("invalid package"))),
            model: Box::new(CoreMLBatchModelWithState::from_package(
                spec.clone(),
                vec![("private-weights.bin".into(), weights.clone())],
                CoreMLModelOptions::default(),
            )),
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
        spec.extend_from_slice(b"\x0a\x1e@model_path/weights/weight.bin\x10\x40");
        spec.extend_from_slice(b"\x0a\x1e@model_path/weights/weight.bin\x10\x80\x08");
        spec.extend_from_slice(b"not/a/reference\x00");
        assert_eq!(
            model_path_references(&spec),
            vec!["weights/weight.bin".to_string()]
        );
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
        let err = read_package_dir(dir.path()).unwrap_err();
        assert!(matches!(err, CoreMLError::InvalidPath(_)));
    }

    #[test]
    fn stable_compiled_path_only_skips_file_scheme_urls() {
        let url = Path::new("file:///tmp/model.mlmodelc");
        assert_eq!(stable_compiled_path(url), url);

        let local = Path::new("file:model.mlmodelc");
        assert!(stable_compiled_path(local).is_absolute());
    }
}
