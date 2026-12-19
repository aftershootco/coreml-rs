use coreml_rs::{
    ComputePlatform, CoreMLModel, FeatureMap, FeatureValue, ModelOptions, PredictOptions,
};
use ndarray::{Array, Array4};
use std::{io::Read, path::Path};

pub fn main() {
    let file = std::fs::File::open("./demo/model_2.zip").unwrap();
    let mut archive = zip::ZipArchive::new(file).unwrap();
    let payload = Path::new("model.mlpackage/Data/com.apple.CoreML");
    let mut spec = None;
    let mut blobs = Vec::new();
    for index in 0..archive.len() {
        let mut entry = archive.by_index(index).unwrap();
        if entry.is_dir() || entry.is_symlink() {
            continue;
        }
        let path = entry.enclosed_name().expect("valid ZIP path");
        let Ok(name) = path.strip_prefix(payload) else {
            continue;
        };
        let name = name.to_str().expect("UTF-8 payload name");
        let mut bytes = Vec::new();
        entry.read_to_end(&mut bytes).unwrap();
        if name == "model.mlmodel" {
            spec = Some(bytes);
        } else {
            blobs.push((name.to_owned(), bytes));
        }
    }

    let opts = ModelOptions {
        compute_platform: ComputePlatform::CpuAndANE,
        ..Default::default()
    };

    let model =
        CoreMLModel::load_package(spec.expect("ZIP contains model.mlmodel"), blobs, &opts).unwrap();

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
