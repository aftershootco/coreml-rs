use coreml_rs::{
    ComputePlatform, CoreMLModel, FeatureMap, FeatureValue, ModelOptions, PredictOptions,
};
use ndarray::{Array, Array4};

pub fn main() {
    let file = std::fs::read("./demo/model_3.mlmodel").unwrap();
    let opts = ModelOptions {
        compute_platform: ComputePlatform::CpuAndANE,
        ..Default::default()
    };

    let model = CoreMLModel::load_bytes(file, &opts).unwrap();

    let mut input = Array4::<f32>::zeros((1, 3, 512, 512));
    input.fill(1.0_f32);

    let mut inputs = FeatureMap::new();
    inputs.insert("image".into(), FeatureValue::MultiArray(input.into_dyn().into()));

    let outputs = model.predict(&inputs, &PredictOptions::default()).unwrap();
    for (_name, value) in outputs {
        if let FeatureValue::MultiArray(tensor) = value {
            let _output: Array<f32, _> = tensor.try_extract_to_tensor().unwrap();
        }
    }
}
