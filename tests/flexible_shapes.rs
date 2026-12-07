#![allow(clippy::result_large_err)]

use std::path::PathBuf;

use coreml_rs::{mlmodel::CoreMLError, CoreMLModelOptions, CoreMLModelWithState};
use ndarray::{Array, Array2, IxDyn};

fn load_demo(name: &str) -> Option<CoreMLModelWithState> {
    let path = PathBuf::from("./demo").join(name);
    if !path.exists() {
        eprintln!("skipping: {} is unavailable", path.display());
        return None;
    }
    let model = CoreMLModelWithState::new(&path, CoreMLModelOptions::default());
    Some(model.load().expect("demo model loads"))
}

fn run(model: &mut CoreMLModelWithState, faces: usize) -> Result<Vec<f32>, CoreMLError> {
    let rows = Array2::<f32>::from_shape_fn((faces, 4), |(row, col)| (row * 4 + col) as f32);
    model.add_input("faces", rows.into_dyn())?;
    model.add_input("frame", Array2::<f32>::ones((1, 4)).into_dyn())?;
    let mut outputs = model.predict()?.outputs;
    let output: Array<f32, IxDyn> = outputs
        .remove("output")
        .expect("output is present")
        .extract_to_tensor();
    Ok(output.into_raw_vec_and_offset().0)
}

fn expected(faces: usize) -> Vec<f32> {
    (0..4)
        .map(|col| 1.0 + (0..faces).map(|row| (row * 4 + col) as f32).sum::<f32>())
        .collect()
}

#[test]
fn range_dim_input_accepts_every_size_in_its_range() {
    let Some(mut model) = load_demo("flexible_range.mlpackage") else {
        return;
    };
    for faces in [1, 3, 4, 24] {
        assert_eq!(run(&mut model, faces).unwrap(), expected(faces), "faces = {faces}");
    }
    assert!(matches!(run(&mut model, 25), Err(CoreMLError::BadInputShape(_))));
}

#[test]
fn enumerated_input_accepts_only_listed_shapes() {
    let Some(mut model) = load_demo("flexible_enum.mlpackage") else {
        return;
    };
    for faces in [1, 3] {
        assert_eq!(run(&mut model, faces).unwrap(), expected(faces), "faces = {faces}");
    }
    assert!(matches!(run(&mut model, 2), Err(CoreMLError::BadInputShape(_))));
}

#[test]
fn fixed_input_rejects_other_shapes() {
    let Some(mut model) = load_demo("flexible_range.mlpackage") else {
        return;
    };
    let faces = Array2::<f32>::zeros((2, 4)).into_dyn();
    model.add_input("faces", faces).unwrap();
    let frame = Array2::<f32>::ones((2, 4)).into_dyn();
    assert!(matches!(
        model.add_input("frame", frame),
        Err(CoreMLError::BadInputShape(_))
    ));
}
