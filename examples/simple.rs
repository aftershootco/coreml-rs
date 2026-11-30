use coreml_rs::{ComputePlatform, CoreMLModelOptions, CoreMLModelWithState};
use ndarray::{Array, Array4};

pub fn main() {
    let file = std::fs::read("./demo/model_3.mlmodel").unwrap();

    let model_options = CoreMLModelOptions {
        compute_platform: ComputePlatform::CpuAndANE,
    };

    let mut model = CoreMLModelWithState::from_buf(file, model_options)
        .load()
        .unwrap();

    let mut input = Array4::<f32>::zeros((1, 3, 512, 512));
    input.fill(1.0f32);

    model
        .add_input("image", input.into_dyn())
        .expect("failed to add input feature `image` to the model");

    let output = model.predict().unwrap();
    for (_out, v) in output.outputs {
        let _output: Array<f32, _> = v.try_extract_to_tensor().unwrap();
    }

    // Use output as needed
}