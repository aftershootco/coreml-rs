use coreml_rs::{ComputePlatform, CoreMLModelOptions, CoreMLModelWithState};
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

    let model_options = CoreMLModelOptions {
        compute_platform: ComputePlatform::CpuAndANE,
    };

    let mut model = CoreMLModelWithState::from_package(
        spec.expect("ZIP contains model.mlmodel"),
        blobs,
        model_options,
    )
    .load()
    .unwrap();

    let mut input = Array4::<f32>::zeros((1, 3, 512, 512));
    input.fill(1.0f32);

    let Ok(_) = model.add_input("image", input.into_dyn()) else {
        panic!("failed to add input feature, `image` to the model");
    };

    let output = model.predict().unwrap();

    for (_out, v) in output.outputs {
        let _output: Array<f32, _> = v.try_extract_to_tensor().unwrap();
    }
}
