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

    let batch: Vec<FeatureMap> = (0..10)
        .map(|_| {
            let mut map = FeatureMap::new();
            map.insert(
                "image".into(),
                FeatureValue::MultiArray(input.clone().into_dyn().into()),
            );
            map
        })
        .collect();

    let outputs = model
        .predict_batch(&batch, &PredictOptions::default())
        .unwrap();
    for item in outputs {
        for (_name, value) in item {
            if let FeatureValue::MultiArray(tensor) = value {
                let _output: Array<f32, _> = tensor.try_extract_to_tensor().unwrap();
            }
        }
    }
}
