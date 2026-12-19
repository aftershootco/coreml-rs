use std::{
    collections::{BTreeMap, HashMap},
    path::Path,
};

pub use crate::mlmodel::MLModelOutput;
use crate::{
    error::{CoreMLError, CoreMLLoadError},
    mlarray::MLArray,
    mlmodel::{
        load_inner_from_loader, stable_compiled_path, validate_tensor_input, CoreMLModelInfo,
        CoreMLModelLoader, CoreMLModelOptions,
    },
    model::CoreMLModel as InnerModel,
    options::PredictOptions,
    sys::model::read_package_dir,
    types::{FeatureKind, FeatureMap, FeatureValue},
};

/// Batch-prediction output container returned by [`CoreMLBatchModelWithState`].
#[derive(Debug, Default)]
pub struct MLBatchModelOutput {
    pub outputs: Vec<HashMap<String, MLArray>>,
}

/// Stateful batch compatibility wrapper over [`crate::model::CoreMLModel`].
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

    pub fn load(self) -> Result<Self, CoreMLLoadError<Self>> {
        let Self::Unloaded(info, loader) = self else {
            return Ok(self);
        };
        let model_opts = info.opts.to_model_options();
        match load_inner_from_loader(&loader, &model_opts) {
            Ok(inner) => Ok(Self::Loaded(
                CoreMLBatchModel {
                    inner,
                    pending_inputs: Vec::new(),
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
        idx: isize,
    ) -> Result<(), CoreMLError> {
        match self {
            Self::Unloaded(_, _) => Err(CoreMLError::ModelNotLoaded),
            Self::Loaded(model, _, _) => model.add_input(tag, input, idx),
        }
    }

    pub fn predict(&mut self) -> Result<MLBatchModelOutput, CoreMLError> {
        match self {
            Self::Unloaded(_, _) => Err(CoreMLError::ModelNotLoaded),
            Self::Loaded(model, _, _) => model.predict(),
        }
    }
}

/// Thin batch compatibility wrapper around [`crate::model::CoreMLModel`].
#[derive(Debug)]
pub struct CoreMLBatchModel {
    inner: InnerModel,
    pending_inputs: Vec<FeatureMap>,
}

impl CoreMLBatchModel {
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
        &self.inner.description().creator_defined_metadata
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
        idx: isize,
    ) -> Result<(), CoreMLError> {
        if idx < 0 {
            return Err(CoreMLError::InvalidInput(format!(
                "batch input index {idx} must be non-negative"
            )));
        }
        let idx = idx as usize;
        let name = tag.as_ref();
        let array: MLArray = input.into();
        validate_tensor_input(&self.inner, name, array.shape())?;
        if idx >= self.pending_inputs.len() {
            self.pending_inputs.resize_with(idx + 1, FeatureMap::new);
        }
        self.pending_inputs[idx].insert(name.to_string(), FeatureValue::MultiArray(array));
        Ok(())
    }

    pub fn predict(&mut self) -> Result<MLBatchModelOutput, CoreMLError> {
        let items = std::mem::take(&mut self.pending_inputs);
        if items.is_empty() {
            return Ok(MLBatchModelOutput {
                outputs: Vec::new(),
            });
        }
        for (slot_idx, map) in items.iter().enumerate() {
            if map.is_empty() {
                return Err(CoreMLError::InvalidInput(format!(
                    "missing batch input at index {slot_idx}"
                )));
            }
        }
        let batch_out = self.inner.predict_batch(&items, &PredictOptions::default())?;
        let mut outputs = Vec::with_capacity(batch_out.len());
        for (slot_idx, map) in batch_out.into_iter().enumerate() {
            let mut values = HashMap::with_capacity(map.len());
            for (name, value) in map {
                match value {
                    FeatureValue::MultiArray(array) => {
                        values.insert(name, array);
                    }
                    other => {
                        return Err(CoreMLError::InvalidOutput(format!(
                            "batch output '{name}' at index {slot_idx} is not a MultiArray: {other:?}"
                        )));
                    }
                }
            }
            outputs.push(values);
        }
        Ok(MLBatchModelOutput { outputs })
    }
}
