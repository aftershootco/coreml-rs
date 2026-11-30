use std::{
    collections::BTreeMap,
    io::Read,
    path::{Path, PathBuf},
    str::FromStr,
};

use coreml_rs::{
    mlarray::MLArray,
    mlbatchmodel::CoreMLBatchModelWithState,
    mlmodel::{CoreMLError, CoreMLModelLoader},
    ComputePlatform, CoreMLModelOptions, CoreMLModelWithState,
};
use ndarray::{Array, IxDyn};
use sha2::{Digest, Sha256};

const AFFINE: &[u8] = include_bytes!("fixtures/affine.mlmodel");

fn cpu_options() -> CoreMLModelOptions {
    CoreMLModelOptions {
        compute_platform: ComputePlatform::Cpu,
    }
}

fn f32_output(value: &MLArray) -> &[f32] {
    match value {
        MLArray::Float32Array(array) => array.as_slice().expect("contiguous output"),
        _ => panic!("expected an f32 tensor"),
    }
}

#[test]
pub fn load_empty() {
    let m = CoreMLModelWithState::from_buf(vec![], CoreMLModelOptions::default());
    let res = m.load();
    match res {
        Err(CoreMLError::FailedToLoadNative { error, .. }) => {
            assert!(!error.domain.is_empty());
            assert!(!error.description.is_empty());
        }
        other => panic!("expected FailedToLoadNative, got {other:?}"),
    }
}

#[test]
fn batch_clears_inputs_preserves_out_of_order_and_rejects_sparse() {
    let mut batch = CoreMLBatchModelWithState::from_buf(AFFINE.to_vec(), cpu_options())
        .load()
        .unwrap();

    // Insert index 1 before index 0 to catch `resize_with` truncation.
    let x0 = Array::from_vec(vec![1.0_f32, -2.0, 0.0, 3.0]).into_dyn();
    let x1 = Array::from_vec(vec![2.0_f32, 0.0, -1.0, 4.0]).into_dyn();
    batch.add_input("x", x1, 1).unwrap();
    batch.add_input("x", x0.clone(), 0).unwrap();
    let out = batch.predict().unwrap();
    assert_eq!(out.outputs.len(), 2);
    assert_eq!(f32_output(&out.outputs[0]["y"]), &[3.0, -3.0, 1.0, 7.0]);
    assert_eq!(f32_output(&out.outputs[1]["y"]), &[5.0, 1.0, -1.0, 9.0]);

    // Re-predicting without adding new inputs must yield an empty batch.
    let empty = batch.predict().unwrap();
    assert!(empty.outputs.is_empty());

    // Sparse gap at index 0 must return an error and still clear inputs.
    batch.add_input("x", x0.clone(), 1).unwrap();
    let err = batch.predict().err().expect("sparse batch should fail");
    assert!(err.to_string().contains("index 0"), "unexpected error: {err}");

    // Next batch starts clean without leftover sparse slot 1.
    batch.add_input("x", x0, 0).unwrap();
    let next = batch.predict().unwrap();
    assert_eq!(next.outputs.len(), 1);
    assert_eq!(f32_output(&next.outputs[0]["y"]), &[3.0, -3.0, 1.0, 7.0]);
}

#[test]
fn non_contiguous_input_and_compute_all_match_expected_outputs() {
    let mut model = CoreMLModelWithState::from_buf(
        AFFINE.to_vec(),
        CoreMLModelOptions {
            compute_platform: ComputePlatform::All,
        },
    )
    .load()
    .unwrap();

    // Strided non-contiguous array with step 2 -> logical [1.0, -2.0, 0.0, 3.0].
    let mut strided =
        Array::from_vec(vec![1.0_f32, 99.0, -2.0, 99.0, 0.0, 99.0, 3.0, 99.0]).into_dyn();
    strided.slice_collapse(ndarray::s![..;2]);
    assert!(!strided.is_standard_layout());
    model.add_input("x", strided).unwrap();
    let output = model.predict().unwrap();
    assert_eq!(f32_output(&output.outputs["y"]), &[3.0, -3.0, 1.0, 7.0]);
    assert_eq!(f32_output(&output.outputs["z"]), &[-1.0, 2.0, 0.0, -3.0]);

    // Shifted non-zero offset array (standard layout, offset 1) via `remove_axis`/slice:
    let shifted = Array::from_vec(vec![99.0_f32, 1.0, -2.0, 0.0, 3.0]);
    let mut view = shifted.into_dyn();
    view.slice_collapse(ndarray::s![1..]);
    model.add_input("x", view).unwrap();
    let output = model.predict().unwrap();
    assert_eq!(f32_output(&output.outputs["y"]), &[3.0, -3.0, 1.0, 7.0]);
}

#[test]
fn missing_model_path_and_invalid_package_keep_native_errors() {
    let dir = tempfile::tempdir().unwrap();
    let missing = dir.path().join("does-not-exist.mlmodel");
    match CoreMLModelWithState::new(&missing, cpu_options())
        .load()
        .unwrap_err()
    {
        CoreMLError::FailedToLoadNative { error, .. } => {
            assert_ne!(error.domain, "coreml-rs");
            assert!(!error.description.is_empty());
        }
        other => panic!("expected FailedToLoadNative for missing path, got {other:?}"),
    }

    match CoreMLModelWithState::from_package(vec![], vec![], cpu_options())
        .load()
        .unwrap_err()
    {
        CoreMLError::FailedToLoadNative { error, .. } => {
            assert!(!error.description.is_empty());
        }
        other => panic!("expected FailedToLoadNative for invalid package, got {other:?}"),
    }
}

/// Reads a fixture from the (gitignored) `demo` directory. Tests that need one
/// report a skip instead of failing with ENOENT when it is absent.
fn read_demo(name: &str) -> Option<Vec<u8>> {
    let path = PathBuf::from("./demo").join(name);
    match std::fs::read(&path) {
        Ok(buf) => Some(buf),
        Err(err) => {
            eprintln!("skipping: {} is unavailable ({err})", path.display());
            None
        }
    }
}

pub fn unzip_to_path_from_hash(buf: &[u8]) -> Option<PathBuf> {
    fn get_cache_filename(model_buffer: &[u8]) -> String {
        let mut hasher = Sha256::new();
        hasher.update(model_buffer);
        let hash = hasher.finalize();
        format!("{:x}.cache", hash)
    }
    let name = get_cache_filename(buf);

    // writing to tmp allows faster processing and usage as it's part of swap based in-memory tmpfs
    let path = PathBuf::from_str("/tmp/coreml-aftershoot/").ok()?;
    let path = path.join(name);

    let m = path.join("model.mlpackage");
    if m.exists() {
        return None;
    }

    _ = std::fs::remove_dir_all(&path);
    _ = std::fs::remove_file(&path);
    let mut res = zip::ZipArchive::new(std::io::Cursor::new(buf)).ok()?;
    res.extract(&path).ok()?;

    if m.exists() {
        Some(m)
    } else {
        None
    }
}

#[test]
pub fn reload_from_compiled_path() {
    let Some(buf) = read_demo("model.zip") else {
        return;
    };
    let Some(path) = unzip_to_path_from_hash(&buf) else {
        return;
    };
    let m = CoreMLModelWithState::new(&path, CoreMLModelOptions::default());
    let res = m.load();
    assert!(!matches!(res, Err(CoreMLError::FailedToLoadStatic(_, _))));
    let m = res.unwrap();
    let res = m.unload();
    assert!(!matches!(res, Err(CoreMLError::FailedToLoadStatic(_, _))));
    _ = std::fs::remove_dir_all(path);
    let m = res.unwrap();
    let res = m.load();
    assert!(!matches!(res, Err(CoreMLError::FailedToLoadStatic(_, _))));
}

#[test]
pub fn reload_from_buf() {
    let bytes = AFFINE.to_vec();
    let original = bytes.as_ptr();
    let model = CoreMLModelWithState::from_buf(bytes, cpu_options());
    let model = model.load().unwrap().unload().unwrap();
    assert!(matches!(
        &model,
        CoreMLModelWithState::Unloaded(_, CoreMLModelLoader::Buffer(bytes))
            if bytes.as_ptr() == original && bytes == AFFINE
    ));
    let model = model.load().unwrap();
    assert_eq!(model.output_names().unwrap(), ["y", "z"]);
}

#[test]
fn batch_reload_retains_the_original_buffer() {
    let bytes = AFFINE.to_vec();
    let original = bytes.as_ptr();
    let model = CoreMLBatchModelWithState::from_buf(bytes, cpu_options());
    let model = model.load().unwrap().unload().unwrap();
    assert!(matches!(
        &model,
        CoreMLBatchModelWithState::Unloaded(_, CoreMLModelLoader::Buffer(bytes))
            if bytes.as_ptr() == original && bytes == AFFINE
    ));
    let model = model.load().unwrap();
    assert_eq!(model.output_names().unwrap(), ["y", "z"]);
}

#[test]
fn compiled_loads_keep_native_errors_and_allow_retry() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("compiled model.mlmodelc");
    let single = CoreMLModelWithState::new_compiled(&path, cpu_options());
    let batch = CoreMLBatchModelWithState::new_compiled(&path, cpu_options());
    let single = match single.load().unwrap_err() {
        CoreMLError::FailedToLoadNative { error, model } => {
            assert_ne!(error.domain, "coreml-rs");
            assert!(!error.description.is_empty());
            assert!(matches!(
                &model,
                CoreMLModelWithState::Unloaded(_, CoreMLModelLoader::CompiledPath(source))
                    if source == &path
            ));
            model
        }
        error => panic!("expected a native single load error, got {error}"),
    };
    let batch = match batch.load().unwrap_err() {
        CoreMLError::FailedToLoadBatchNative { error, model } => {
            assert_ne!(error.domain, "coreml-rs");
            assert!(!error.description.is_empty());
            assert!(matches!(
                &model,
                CoreMLBatchModelWithState::Unloaded(_, CoreMLModelLoader::CompiledPath(source))
                    if source == &path
            ));
            model
        }
        error => panic!("expected a native batch load error, got {error}"),
    };

    let source = directory.path().join("affine.mlmodel");
    std::fs::write(&source, AFFINE).unwrap();
    CoreMLModelWithState::compile_to(&source, &path).unwrap();
    let before = snapshot_model(&path);
    let input = Array::from_vec(vec![1.0_f32, -2.0, 0.0, 3.0]).into_dyn();
    let mut single = single.load().unwrap();
    let mut batch = batch.load().unwrap();
    assert_eq!(
        single.inputs_info().unwrap(),
        [("x".into(), vec![4], "f32".into())]
    );
    assert_eq!(single.output_names().unwrap(), ["y", "z"]);
    assert_eq!(batch.inputs_info().unwrap(), single.inputs_info().unwrap());
    assert_eq!(batch.output_names().unwrap(), ["y", "z"]);
    for _ in 0..2 {
        single.add_input("x", input.clone()).unwrap();
        batch.add_input("x", input.clone(), 0).unwrap();
        let output = single.predict().unwrap();
        let batch_output = batch.predict().unwrap();
        assert_eq!(batch_output.outputs.len(), 1);
        for outputs in [&output.outputs, &batch_output.outputs[0]] {
            assert_eq!(outputs.len(), 2);
            assert_eq!(f32_output(&outputs["y"]), &[3.0, -3.0, 1.0, 7.0]);
            assert_eq!(f32_output(&outputs["z"]), &[-1.0, 2.0, 0.0, -3.0]);
        }
        single = single.unload().unwrap().load().unwrap();
        batch = batch.unload().unwrap().load().unwrap();
    }
    drop(single);
    drop(batch);

    let file_url = objc2_foundation::NSURL::from_directory_path(&path)
        .unwrap()
        .absoluteString()
        .unwrap()
        .to_string();
    let model = CoreMLModelWithState::new_compiled(file_url, cpu_options())
        .load()
        .unwrap();
    assert_eq!(model.output_names().unwrap(), ["y", "z"]);
    drop(model);
    assert_eq!(snapshot_model(&path), before);
}

#[derive(Debug, PartialEq, Eq)]
enum ModelEntry {
    Directory,
    File([u8; 32]),
    Symlink(PathBuf),
}

fn snapshot_model(root: &Path) -> BTreeMap<PathBuf, ModelEntry> {
    fn visit(
        root: &Path,
        directory: &Path,
        entries: &mut BTreeMap<PathBuf, ModelEntry>,
        scratch: &mut [u8],
    ) {
        for entry in std::fs::read_dir(directory).unwrap() {
            let entry = entry.unwrap();
            let path = entry.path();
            let kind = entry.file_type().unwrap();
            let value = if kind.is_dir() {
                visit(root, &path, entries, scratch);
                ModelEntry::Directory
            } else if kind.is_symlink() {
                ModelEntry::Symlink(std::fs::read_link(&path).unwrap())
            } else {
                assert!(kind.is_file(), "unexpected entry at {}", path.display());
                let mut file = std::fs::File::open(&path).unwrap();
                let mut hash = Sha256::new();
                loop {
                    let count = file.read(scratch).unwrap();
                    if count == 0 {
                        break;
                    }
                    hash.update(&scratch[..count]);
                }
                ModelEntry::File(hash.finalize().into())
            };
            entries.insert(path.strip_prefix(root).unwrap().to_path_buf(), value);
        }
    }

    let mut entries = BTreeMap::new();
    visit(root, root, &mut entries, &mut [0; 64 * 1024]);
    entries
}

fn fixture_path(variable: &str) -> PathBuf {
    PathBuf::from(std::env::var_os(variable).unwrap_or_else(|| panic!("set {variable}")))
}

fn read_f32_feature(directory: &Path, name: &str) -> Vec<f32> {
    let path = directory.join(format!("{}.f32", name.replace('/', "_")));
    let bytes = std::fs::read(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    assert_eq!(bytes.len() % 4, 0, "{} has a partial f32", path.display());
    bytes
        .chunks_exact(4)
        .map(|value| f32::from_le_bytes(value.try_into().unwrap()))
        .collect()
}

#[test]
#[ignore = "requires an authorized signed executable and an encrypted model fixture"]
fn encrypted_model_matches_external_baselines_after_reload() {
    let path = fixture_path("COREML_ENCRYPTED_MODEL");
    let inputs = fixture_path("COREML_INPUT_DIR");
    let baselines = fixture_path("COREML_BASELINE_DIR");
    let before = snapshot_model(&path);
    let mut model = CoreMLModelWithState::new_compiled(&path, cpu_options());
    for _ in 0..2 {
        model = model.load().unwrap();
        for (name, shape, dtype) in model.inputs_info().unwrap() {
            assert_eq!(dtype, "f32", "fixture requires an f32 input for {name}");
            let values = read_f32_feature(&inputs, &name);
            let array = Array::from_shape_vec(IxDyn(&shape), values)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            model.add_input(&name, array).unwrap();
        }
        let output = model.predict().unwrap();
        let names = model.output_names().unwrap();
        assert!(!names.is_empty());
        assert_eq!(output.outputs.len(), names.len());
        for name in names {
            let actual = f32_output(&output.outputs[&name]);
            let expected = read_f32_feature(&baselines, &name);
            assert_eq!(actual.len(), expected.len(), "output length for {name}");
            for (index, (&actual, expected)) in actual.iter().zip(expected).enumerate() {
                assert!(
                    actual.is_finite()
                        && expected.is_finite()
                        && (actual - expected).abs() <= 0.001 + 0.001 * expected.abs(),
                    "{name}[{index}] expected {expected}, got {actual}"
                );
            }
        }
        model = model.unload().unwrap();
        assert_eq!(snapshot_model(&path), before, "compiled source changed");
    }
}
