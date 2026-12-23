use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use block2::RcBlock;
use objc2::rc::Retained;
use objc2_core_ml::MLModel;
use objc2_foundation::{NSError, NSURL};

use crate::error::NativeCoreMLError;
use crate::sys::availability::{macos_13, wait_for_slot, with_pool, AsyncSlot};
use crate::sys::error::error_from_nserror;
use crate::sys::url::{path_to_file_url, url_to_pathbuf};

pub(crate) fn compile_model(
    package: &Path,
    timeout: Option<Duration>,
) -> Result<PathBuf, Box<NativeCoreMLError>> {
    with_pool(|| {
        let is_dir = std::fs::metadata(package).is_ok_and(|meta| meta.is_dir());
        let url = path_to_file_url(package, is_dir)?;
        let compiled = compile_model_at_url(&url, timeout)?;
        Ok(url_to_pathbuf(&compiled))
    })
}

pub(crate) fn compile_model_at_url(
    model_url: &NSURL,
    timeout: Option<Duration>,
) -> Result<Retained<NSURL>, Box<NativeCoreMLError>> {
    if !macos_13() {
        #[allow(deprecated)]
        return unsafe { MLModel::compileModelAtURL_error(model_url) }
            .map_err(|err| Box::new(error_from_nserror(&err)));
    }

    struct SendUrl(Retained<NSURL>);
    unsafe impl Send for SendUrl {}

    let state: AsyncSlot<SendUrl> = Arc::new((Mutex::new(None), Condvar::new()));
    let cb_state = Arc::clone(&state);
    let handler = RcBlock::new(move |compiled: *mut NSURL, error: *mut NSError| {
        let result = if let Some(error) = unsafe { error.as_ref() } {
            Err(Box::new(error_from_nserror(error)))
        } else if let Some(url) = unsafe { Retained::retain(compiled) } {
            Ok(SendUrl(url))
        } else {
            Err(Box::new(NativeCoreMLError::bridge(
                "MLModel.compileModelAtURL failed without reporting an error",
            )))
        };
        let (lock, cvar) = &*cb_state;
        if let Ok(mut guard) = lock.lock() {
            *guard = Some(result);
            cvar.notify_one();
        }
    });

    unsafe { MLModel::compileModelAtURL_completionHandler(model_url, &handler) };

    let SendUrl(url) = wait_for_slot(&state, timeout, "Core ML model compilation")?;
    Ok(url)
}

pub(crate) fn compile_and_persist(
    package: &Path,
    destination: &Path,
    timeout: Option<Duration>,
) -> Result<(), Box<NativeCoreMLError>> {
    with_pool(|| {
        let compiled = compile_model(package, timeout)?;
        if let Err(err) = persist_compiled(&compiled, destination) {
            let _ = remove_path(&compiled);
            return Err(Box::new(NativeCoreMLError::bridge(&err)));
        }
        Ok(())
    })
}

pub(crate) fn ensure_parent_dir(destination: &Path) -> Result<(), String> {
    if let Some(parent) = destination
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        std::fs::create_dir_all(parent).map_err(|err| err.to_string())?;
    }
    Ok(())
}

/// Atomically replaces `destination` with `compiled`, keeping any existing
/// artifact until the replacement is in place.
///
/// Cross-volume moves stage on `destination`'s volume first so `destination`
/// is never left half-copied if interrupted.
pub(crate) fn persist_compiled(compiled: &Path, destination: &Path) -> Result<(), String> {
    ensure_parent_dir(destination)?;
    if std::fs::symlink_metadata(destination).is_err() {
        return move_path(compiled, destination);
    }
    let staged = unique_sibling(destination, "staging");
    move_path(compiled, &staged)?;

    let backup = unique_sibling(destination, "backup");
    if let Err(err) = std::fs::rename(destination, &backup) {
        let _ = remove_path(&staged);
        return Err(format!("failed to move the existing model aside: {err}"));
    }
    match std::fs::rename(&staged, destination) {
        Ok(()) => {
            let _ = remove_path(&backup);
            Ok(())
        }
        Err(err) => {
            let _ = std::fs::rename(&backup, destination);
            let _ = remove_path(&staged);
            Err(format!(
                "failed to move {} to {}: {err}",
                staged.display(),
                destination.display()
            ))
        }
    }
}

pub(crate) fn move_path(source: &Path, destination: &Path) -> Result<(), String> {
    match std::fs::rename(source, destination) {
        Ok(()) => Ok(()),
        Err(rename_err) => {
            let staged = unique_sibling(destination, "staging");
            if let Err(copy_err) = copy_recursive(source, &staged) {
                let _ = remove_path(&staged);
                return Err(format!(
                    "failed to move {} to {}: rename failed ({rename_err}); copy failed ({copy_err})",
                    source.display(),
                    destination.display()
                ));
            }
            if let Err(staged_err) = std::fs::rename(&staged, destination) {
                let _ = remove_path(&staged);
                return Err(format!(
                    "failed to move {} to {}: rename failed ({rename_err}); staged rename failed ({staged_err})",
                    source.display(),
                    destination.display()
                ));
            }
            let _ = remove_path(source);
            Ok(())
        }
    }
}

const MAX_COPY_DEPTH: usize = 64;

fn copy_recursive(source: &Path, destination: &Path) -> std::io::Result<()> {
    copy_recursive_inner(source, destination, 0)
}

fn copy_recursive_inner(
    source: &Path,
    destination: &Path,
    depth: usize,
) -> std::io::Result<()> {
    if depth > MAX_COPY_DEPTH {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "maximum directory or symlink depth exceeded",
        ));
    }
    let metadata = std::fs::symlink_metadata(source)?;
    if metadata.file_type().is_symlink() {
        let target = std::fs::read_link(source)?;
        match std::os::unix::fs::symlink(&target, destination) {
            Ok(()) => Ok(()),
            Err(err)
                if err.kind() == std::io::ErrorKind::Unsupported
                    || matches!(err.raw_os_error(), Some(libc::ENOTSUP | libc::EOPNOTSUPP)) =>
            {
                let target_meta = std::fs::metadata(source)?;
                copy_dereferenced(source, destination, &target_meta, depth + 1)
            }
            Err(err) => Err(err),
        }
    } else {
        copy_dereferenced(source, destination, &metadata, depth)
    }
}

fn copy_dereferenced(
    source: &Path,
    destination: &Path,
    metadata: &std::fs::Metadata,
    depth: usize,
) -> std::io::Result<()> {
    if metadata.is_dir() {
        std::fs::create_dir_all(destination)?;
        for entry in std::fs::read_dir(source)? {
            let entry = entry?;
            copy_recursive_inner(&entry.path(), &destination.join(entry.file_name()), depth + 1)?;
        }
    } else {
        if let Some(parent) = destination
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
        {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::copy(source, destination)?;
    }
    Ok(())
}

pub(crate) fn remove_path(path: &Path) -> std::io::Result<()> {
    let metadata = std::fs::symlink_metadata(path)?;
    if metadata.is_dir() && !metadata.file_type().is_symlink() {
        std::fs::remove_dir_all(path)
    } else {
        std::fs::remove_file(path)
    }
}

pub(crate) fn unique_sibling(path: &Path, tag: &str) -> PathBuf {
    let name = path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "model".to_string());
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.subsec_nanos())
        .unwrap_or_default();
    path.with_file_name(format!(".{name}.{tag}-{}-{nanos}", std::process::id()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn persist_compiled_creates_and_replaces_atomically() {
        let tmp = tempfile::tempdir().unwrap();
        let src1 = tmp.path().join("src1.mlmodelc");
        std::fs::create_dir_all(&src1).unwrap();
        std::fs::write(src1.join("coremldata.bin"), b"v1").unwrap();

        let dest = tmp.path().join("out/model.mlmodelc");
        persist_compiled(&src1, &dest).unwrap();
        assert_eq!(std::fs::read(dest.join("coremldata.bin")).unwrap(), b"v1");
        assert!(!src1.exists());

        let src2 = tmp.path().join("src2.mlmodelc");
        std::fs::create_dir_all(&src2).unwrap();
        std::fs::write(src2.join("coremldata.bin"), b"v2").unwrap();
        persist_compiled(&src2, &dest).unwrap();
        assert_eq!(std::fs::read(dest.join("coremldata.bin")).unwrap(), b"v2");
        assert!(!src2.exists());

        let leftover: Vec<_> = std::fs::read_dir(dest.parent().unwrap())
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|name| name.contains(".staging-") || name.contains(".backup-"))
            .collect();
        assert!(leftover.is_empty(), "leftover staging/backup entries: {leftover:?}");
    }

    #[test]
    fn persist_compiled_preserves_existing_destination_on_missing_source() {
        let tmp = tempfile::tempdir().unwrap();
        let dest = tmp.path().join("model.mlmodelc");
        std::fs::create_dir_all(&dest).unwrap();
        std::fs::write(dest.join("coremldata.bin"), b"keep").unwrap();

        let missing = tmp.path().join("does-not-exist.mlmodelc");
        let err = persist_compiled(&missing, &dest).unwrap_err();
        assert!(!err.is_empty());
        assert_eq!(std::fs::read(dest.join("coremldata.bin")).unwrap(), b"keep");
    }

    #[test]
    fn copy_recursive_copies_nested_dirs_and_symlinks() {
        let tmp = tempfile::tempdir().unwrap();
        let src = tmp.path().join("src");
        let nested = src.join("sub");
        std::fs::create_dir_all(&nested).unwrap();
        std::fs::write(nested.join("data.bin"), b"payload").unwrap();
        std::os::unix::fs::symlink("sub/data.bin", src.join("link.bin")).unwrap();

        let dst = tmp.path().join("dst");
        copy_recursive(&src, &dst).unwrap();
        assert_eq!(std::fs::read(dst.join("sub/data.bin")).unwrap(), b"payload");
        assert_eq!(std::fs::read(dst.join("link.bin")).unwrap(), b"payload");
    }
}
