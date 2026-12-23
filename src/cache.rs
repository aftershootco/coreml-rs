use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::fs::{File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom};
use std::os::unix::io::AsRawFd;
use std::path::{Component, Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::options::{CacheConfig, CacheKeyMode, ModelOptions};
use crate::sys::availability::os_build_version;
use crate::sys::compile::{persist_compiled, remove_path, unique_sibling};

pub const CACHE_SCHEMA_VERSION: u32 = 2;

const MANIFEST_NAME: &str = "manifest.json";
const COMPILED_DIR_NAME: &str = "model.mlmodelc";
const FAST_FULL_HASH_LIMIT: u64 = 1024 * 1024;
const SAMPLE_WINDOW_BYTES: usize = 64 * 1024;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct ArtifactEntry {
    size: u64,
    sha256: String,
    sample_sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
struct CacheManifest {
    schema_version: u32,
    key: String,
    model_hash: String,
    arch: String,
    os_build_version: String,
    compile_opts_hash: String,
    created_at_unix_secs: u64,
    artifacts: BTreeMap<String, ArtifactEntry>,
}

/// Versioned, atomic, multi-process safe cache for compiled `.mlmodelc` bundles.
///
/// Caller-owned pre-compiled `.mlmodelc` bundles passed to `load_compiled` must
/// never be routed through this cache.
#[derive(Debug, Clone)]
pub struct CompiledCache {
    dir: PathBuf,
    max_entries: Option<usize>,
    key_mode: CacheKeyMode,
}

impl CompiledCache {
    pub fn new(config: &CacheConfig) -> Self {
        Self {
            dir: config.dir.clone(),
            max_entries: config.max_entries,
            key_mode: config.key_mode,
        }
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Computes a deterministic SHA-256 cache key over schema version, model
    /// content hash, host architecture, OS build version, and compile options.
    pub fn compute_key(model_hash: &str, opts: &ModelOptions) -> String {
        let os_version = os_build_version();
        let opts_hash = hash_compile_options(opts);
        Self::compute_key_with_env(model_hash, std::env::consts::ARCH, &os_version, &opts_hash)
    }

    fn compute_key_with_env(
        model_hash: &str,
        arch: &str,
        os_version: &str,
        opts_hash: &str,
    ) -> String {
        let mut hasher = Sha256::new();
        hash_field(&mut hasher, &CACHE_SCHEMA_VERSION.to_le_bytes());
        hash_field(&mut hasher, model_hash.as_bytes());
        hash_field(&mut hasher, arch.as_bytes());
        hash_field(&mut hasher, os_version.as_bytes());
        hash_field(&mut hasher, opts_hash.as_bytes());
        hex_encode(&hasher.finalize())
    }

    /// Computes the SHA-256 hex digest of in-memory bytes.
    pub fn hash_bytes(bytes: &[u8]) -> String {
        let mut hasher = Sha256::new();
        hasher.update(bytes);
        hex_encode(&hasher.finalize())
    }

    /// Computes a deterministic SHA-256 hex digest over a file or directory
    /// tree (`.mlpackage`).
    pub fn hash_path(path: &Path) -> io::Result<String> {
        let mut hasher = Sha256::new();
        hash_path_recursive(path, path, &mut hasher)?;
        Ok(hex_encode(&hasher.finalize()))
    }

    /// Computes a fast fingerprint over a file or directory tree (`.mlpackage`)
    /// using relative paths, sizes, modification timestamps, and full SHA-256
    /// only for metadata/spec files (`Manifest.json`, `model.mlmodel`, or files
    /// `<= 1 MiB`), avoiding re-reading large weight blobs on cache hits.
    pub fn hash_path_fast(path: &Path) -> io::Result<String> {
        let mut hasher = Sha256::new();
        hash_field(&mut hasher, b"metadata-fast-v1");
        hash_path_fast_recursive(path, path, &mut hasher)?;
        Ok(hex_encode(&hasher.finalize()))
    }

    /// Computes a model fingerprint according to `mode`.
    pub fn hash_path_with_mode(path: &Path, mode: CacheKeyMode) -> io::Result<String> {
        match mode {
            CacheKeyMode::FullSha256 => Self::hash_path(path),
            CacheKeyMode::MetadataFast => Self::hash_path_fast(path),
        }
    }

    /// Returns a cached `.mlmodelc` path for `model_hash` and `opts`, compiling
    /// into a unique sibling directory and atomically swapping it into place on
    /// miss under an advisory `flock`.
    pub fn get_or_compile<E>(
        &self,
        model_hash: &str,
        opts: &ModelOptions,
        compile_fn: impl FnOnce(&Path) -> Result<PathBuf, E>,
    ) -> Result<PathBuf, CacheError<E>> {
        self.get_or_compile_with_status(model_hash, opts, compile_fn)
            .map(|(path, _)| path)
    }

    pub(crate) fn get_or_compile_with_status<E>(
        &self,
        model_hash: &str,
        opts: &ModelOptions,
        compile_fn: impl FnOnce(&Path) -> Result<PathBuf, E>,
    ) -> Result<(PathBuf, bool), CacheError<E>> {
        std::fs::create_dir_all(&self.dir).map_err(CacheError::Io)?;
        let os_version = os_build_version();
        let opts_hash = hash_compile_options(opts);
        let key =
            Self::compute_key_with_env(model_hash, std::env::consts::ARCH, &os_version, &opts_hash);

        let lock_path = self.dir.join(format!("{key}.lock"));
        let _lock = FileLock::acquire(&lock_path).map_err(CacheError::Io)?;

        let entry_dir = self.dir.join(&key);
        let model_dir = entry_dir.join(COMPILED_DIR_NAME);
        let manifest_path = entry_dir.join(MANIFEST_NAME);

        if is_valid_entry(&manifest_path, &model_dir, &key, self.key_mode) {
            return Ok((model_dir, true));
        }

        // Remove any corrupt or partial entry before rebuilding.
        if std::fs::symlink_metadata(&entry_dir).is_ok() {
            let _ = remove_path(&entry_dir);
        }

        let staging_dir = unique_sibling(&entry_dir, "tmp");
        std::fs::create_dir_all(&staging_dir).map_err(CacheError::Io)?;
        let staged_model = staging_dir.join(COMPILED_DIR_NAME);
        let cleanup_staging = StagingGuard(staging_dir.clone());

        let compiled_src = compile_fn(&staged_model).map_err(CacheError::Compile)?;
        if compiled_src != staged_model {
            persist_compiled(&compiled_src, &staged_model)
                .map_err(|msg| CacheError::Io(io::Error::new(io::ErrorKind::Other, msg)))?;
        }
        if !staged_model.is_dir() {
            return Err(CacheError::Io(io::Error::new(
                io::ErrorKind::NotFound,
                format!(
                    "compile function did not produce a directory at {}",
                    staged_model.display()
                ),
            )));
        }

        let artifacts = collect_artifacts(&staged_model).map_err(CacheError::Io)?;
        if artifacts.is_empty() {
            return Err(CacheError::Io(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "compiled model directory contains no artifacts at {}",
                    staged_model.display()
                ),
            )));
        }

        let manifest = CacheManifest {
            schema_version: CACHE_SCHEMA_VERSION,
            key: key.clone(),
            model_hash: model_hash.to_string(),
            arch: std::env::consts::ARCH.to_string(),
            os_build_version: os_version,
            compile_opts_hash: opts_hash,
            created_at_unix_secs: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0),
            artifacts,
        };
        let manifest_bytes = serde_json::to_vec_pretty(&manifest)
            .map_err(|err| CacheError::Io(io::Error::new(io::ErrorKind::InvalidData, err)))?;
        std::fs::write(staging_dir.join(MANIFEST_NAME), manifest_bytes).map_err(CacheError::Io)?;

        persist_compiled(&staging_dir, &entry_dir)
            .map_err(|msg| CacheError::Io(io::Error::new(io::ErrorKind::Other, msg)))?;
        cleanup_staging.disarm();
        sync_dir(&self.dir);

        if let Some(max_entries) = self.max_entries {
            let _ = self.prune_oldest(max_entries, &key);
        }

        Ok((model_dir, false))
    }

    /// Removes the cached entry for `(model_hash, opts)` under its advisory lock.
    pub fn invalidate(&self, model_hash: &str, opts: &ModelOptions) -> io::Result<()> {
        if !self.dir.exists() {
            return Ok(());
        }
        let key = Self::compute_key(model_hash, opts);
        let lock_path = self.dir.join(format!("{key}.lock"));
        let _lock = FileLock::acquire(&lock_path)?;
        let entry_dir = self.dir.join(&key);
        if std::fs::symlink_metadata(&entry_dir).is_ok() {
            remove_path(&entry_dir)?;
        }
        sync_dir(&self.dir);
        Ok(())
    }

    fn prune_oldest(&self, max_entries: usize, keep_key: &str) -> io::Result<()> {
        if max_entries == 0 {
            return Ok(());
        }
        let mut entries: Vec<(u64, String, PathBuf)> = Vec::new();
        for item in std::fs::read_dir(&self.dir)? {
            let item = item?;
            let path = item.path();
            if !path.is_dir() {
                continue;
            }
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if name.starts_with('.') {
                continue;
            }
            let created = std::fs::read(path.join(MANIFEST_NAME))
                .ok()
                .and_then(|bytes| serde_json::from_slice::<CacheManifest>(&bytes).ok())
                .map(|m| m.created_at_unix_secs)
                .unwrap_or(0);
            entries.push((created, name.to_string(), path));
        }
        if entries.len() <= max_entries {
            return Ok(());
        }
        entries.sort_by_key(|(created, name, _)| (*created, name.clone()));
        let to_remove = entries.len() - max_entries;
        let mut removed = 0usize;
        for (_, name, path) in entries {
            if removed >= to_remove {
                break;
            }
            if name == keep_key {
                continue;
            }
            let _ = remove_path(&path);
            let _ = std::fs::remove_file(self.dir.join(format!("{name}.lock")));
            removed += 1;
        }
        Ok(())
    }
}

#[derive(Debug)]
pub enum CacheError<E> {
    Io(io::Error),
    Compile(E),
}

struct FileLock {
    file: File,
}

impl FileLock {
    fn acquire(path: &Path) -> io::Result<Self> {
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(path)?;
        loop {
            let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX) };
            if rc == 0 {
                return Ok(Self { file });
            }
            let err = io::Error::last_os_error();
            if err.kind() != io::ErrorKind::Interrupted {
                return Err(err);
            }
        }
    }
}

impl Drop for FileLock {
    fn drop(&mut self) {
        unsafe {
            libc::flock(self.file.as_raw_fd(), libc::LOCK_UN);
        }
    }
}

struct StagingGuard(PathBuf);

impl StagingGuard {
    fn disarm(self) {
        std::mem::forget(self);
    }
}

impl Drop for StagingGuard {
    fn drop(&mut self) {
        let _ = remove_path(&self.0);
    }
}

fn is_ignored_metadata_entry(name: &OsStr) -> bool {
    name.to_str()
        .is_some_and(|s| s.starts_with("._") || s == ".DS_Store")
}

fn is_critical_compiled_file(path: &Path) -> bool {
    matches!(
        path.file_name().and_then(|n| n.to_str()),
        Some("model.mil" | "model.espresso.net" | "model.espresso.shape" | "coremldata.bin")
    )
}

fn is_safe_artifact_rel_path(rel: &str) -> bool {
    if rel.is_empty() {
        return false;
    }
    let mut has_normal = false;
    for component in Path::new(rel).components() {
        match component {
            Component::Normal(_) => has_normal = true,
            _ => return false,
        }
    }
    has_normal
}

fn normalize_rel_path(root: &Path, path: &Path) -> String {
    let rel = path.strip_prefix(root).unwrap_or(path);
    rel.components()
        .map(|c| c.as_os_str().to_string_lossy())
        .collect::<Vec<_>>()
        .join("/")
}

fn hash_file_full(path: &Path) -> io::Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0_u8; SAMPLE_WINDOW_BYTES];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex_encode(&hasher.finalize()))
}

fn hash_sample_windows(file: &mut File, size: u64) -> io::Result<String> {
    let mut hasher = Sha256::new();
    hasher.update(size.to_le_bytes());
    let small_limit = (3 * SAMPLE_WINDOW_BYTES) as u64;
    if size <= small_limit {
        file.seek(SeekFrom::Start(0))?;
        let mut buf = [0_u8; SAMPLE_WINDOW_BYTES];
        loop {
            let n = file.read(&mut buf)?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
        }
        return Ok(hex_encode(&hasher.finalize()));
    }

    let mid = (size / 2).saturating_sub((SAMPLE_WINDOW_BYTES / 2) as u64);
    let tail = size.saturating_sub(SAMPLE_WINDOW_BYTES as u64);
    let mut buf = [0_u8; SAMPLE_WINDOW_BYTES];
    for offset in [0_u64, mid, tail] {
        file.seek(SeekFrom::Start(offset))?;
        let mut read_total = 0usize;
        while read_total < SAMPLE_WINDOW_BYTES {
            let n = file.read(&mut buf[read_total..])?;
            if n == 0 {
                break;
            }
            read_total += n;
        }
        hasher.update(&buf[..read_total]);
    }
    Ok(hex_encode(&hasher.finalize()))
}

fn hash_file_sample(path: &Path, size: u64) -> io::Result<String> {
    let mut file = File::open(path)?;
    hash_sample_windows(&mut file, size)
}

fn hash_file_full_and_sample(path: &Path, size: u64) -> io::Result<(String, String)> {
    let mut file = File::open(path)?;
    let small_limit = (3 * SAMPLE_WINDOW_BYTES) as u64;
    let mut full_hasher = Sha256::new();
    let mut buf = [0_u8; SAMPLE_WINDOW_BYTES];

    if size <= small_limit {
        let mut sample_hasher = Sha256::new();
        sample_hasher.update(size.to_le_bytes());
        loop {
            let n = file.read(&mut buf)?;
            if n == 0 {
                break;
            }
            full_hasher.update(&buf[..n]);
            sample_hasher.update(&buf[..n]);
        }
        return Ok((
            hex_encode(&full_hasher.finalize()),
            hex_encode(&sample_hasher.finalize()),
        ));
    }

    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        full_hasher.update(&buf[..n]);
    }
    let full = hex_encode(&full_hasher.finalize());
    let sample = hash_sample_windows(&mut file, size)?;
    Ok((full, sample))
}

fn collect_artifacts(root: &Path) -> io::Result<BTreeMap<String, ArtifactEntry>> {
    fn walk(
        root: &Path,
        dir: &Path,
        out: &mut BTreeMap<String, ArtifactEntry>,
    ) -> io::Result<()> {
        let mut entries: Vec<_> = std::fs::read_dir(dir)?.collect::<io::Result<_>>()?;
        entries.sort_by_key(|e| e.file_name());
        for entry in entries {
            if is_ignored_metadata_entry(&entry.file_name()) {
                continue;
            }
            let path = entry.path();
            let meta = std::fs::symlink_metadata(&path)?;
            if meta.is_dir() && !meta.file_type().is_symlink() {
                walk(root, &path, out)?;
            } else if meta.is_file() {
                let rel = normalize_rel_path(root, &path);
                let size = meta.len();
                let (sha256, sample_sha256) = hash_file_full_and_sample(&path, size)?;
                out.insert(
                    rel,
                    ArtifactEntry {
                        size,
                        sha256,
                        sample_sha256,
                    },
                );
            }
        }
        Ok(())
    }

    let mut artifacts = BTreeMap::new();
    walk(root, root, &mut artifacts)?;
    Ok(artifacts)
}

fn verify_artifacts(
    model_dir: &Path,
    artifacts: &BTreeMap<String, ArtifactEntry>,
    key_mode: CacheKeyMode,
) -> bool {
    if artifacts.is_empty() {
        return false;
    }
    for (rel, expected) in artifacts {
        if !is_safe_artifact_rel_path(rel) {
            return false;
        }
        let path = model_dir.join(rel);
        let Ok(meta) = std::fs::symlink_metadata(&path) else {
            return false;
        };
        if !meta.is_file() || meta.len() != expected.size {
            return false;
        }
        let check_full = key_mode == CacheKeyMode::FullSha256
            || expected.size <= FAST_FULL_HASH_LIMIT
            || is_critical_compiled_file(&path);
        if check_full {
            let Ok(actual) = hash_file_full(&path) else {
                return false;
            };
            if actual != expected.sha256 {
                return false;
            }
        } else {
            let Ok(actual) = hash_file_sample(&path, expected.size) else {
                return false;
            };
            if actual != expected.sample_sha256 {
                return false;
            }
        }
    }
    true
}

fn is_valid_entry(
    manifest_path: &Path,
    model_dir: &Path,
    expected_key: &str,
    key_mode: CacheKeyMode,
) -> bool {
    if !model_dir.is_dir() {
        return false;
    }
    let Ok(bytes) = std::fs::read(manifest_path) else {
        return false;
    };
    let Ok(manifest) = serde_json::from_slice::<CacheManifest>(&bytes) else {
        return false;
    };
    manifest.schema_version == CACHE_SCHEMA_VERSION
        && manifest.key == expected_key
        && verify_artifacts(model_dir, &manifest.artifacts, key_mode)
}

fn hash_compile_options(opts: &ModelOptions) -> String {
    let mut hasher = Sha256::new();
    hash_field(
        &mut hasher,
        opts.function_name.as_deref().unwrap_or("").as_bytes(),
    );
    hash_field(
        &mut hasher,
        &[u8::from(opts.allow_low_precision_accumulation_on_gpu)],
    );
    hash_field(
        &mut hasher,
        format!("{:?}", opts.reshape_frequency).as_bytes(),
    );
    hash_field(
        &mut hasher,
        format!("{:?}", opts.specialization_strategy).as_bytes(),
    );
    hex_encode(&hasher.finalize())
}

fn hash_field(hasher: &mut Sha256, bytes: &[u8]) {
    hasher.update((bytes.len() as u64).to_le_bytes());
    hasher.update(bytes);
}

fn hash_path_recursive(root: &Path, path: &Path, hasher: &mut Sha256) -> io::Result<()> {
    let meta = std::fs::symlink_metadata(path)?;
    if meta.is_dir() && !meta.file_type().is_symlink() {
        let mut entries: Vec<_> = std::fs::read_dir(path)?.collect::<io::Result<_>>()?;
        entries.sort_by_key(|e| e.file_name());
        for entry in entries {
            if is_ignored_metadata_entry(&entry.file_name()) {
                continue;
            }
            hash_path_recursive(root, &entry.path(), hasher)?;
        }
    } else if meta.is_file() {
        if path.file_name().is_some_and(is_ignored_metadata_entry) {
            return Ok(());
        }
        let rel = normalize_rel_path(root, path);
        hash_field(hasher, rel.as_bytes());
        let mut file = File::open(path)?;
        let mut buf = [0_u8; SAMPLE_WINDOW_BYTES];
        loop {
            let n = file.read(&mut buf)?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
        }
    }
    Ok(())
}

fn hash_path_fast_recursive(root: &Path, path: &Path, hasher: &mut Sha256) -> io::Result<()> {
    let meta = std::fs::symlink_metadata(path)?;
    if meta.is_dir() && !meta.file_type().is_symlink() {
        let mut entries: Vec<_> = std::fs::read_dir(path)?.collect::<io::Result<_>>()?;
        entries.sort_by_key(|e| e.file_name());
        for entry in entries {
            if is_ignored_metadata_entry(&entry.file_name()) {
                continue;
            }
            hash_path_fast_recursive(root, &entry.path(), hasher)?;
        }
    } else if meta.is_file() {
        if path.file_name().is_some_and(is_ignored_metadata_entry) {
            return Ok(());
        }
        let rel = normalize_rel_path(root, path);
        hash_field(hasher, rel.as_bytes());
        let len = meta.len();
        hasher.update(len.to_le_bytes());
        if let Ok(mtime) = meta.modified() {
            if let Ok(dur) = mtime.duration_since(UNIX_EPOCH) {
                hasher.update(dur.as_secs().to_le_bytes());
                hasher.update(dur.subsec_nanos().to_le_bytes());
            }
        }
        let file_name = path.file_name().and_then(|n| n.to_str());
        let hash_contents = len <= FAST_FULL_HASH_LIMIT
            || matches!(file_name, Some("Manifest.json" | "model.mlmodel"));
        if hash_contents {
            let mut file = File::open(path)?;
            let mut buf = [0_u8; SAMPLE_WINDOW_BYTES];
            loop {
                let n = file.read(&mut buf)?;
                if n == 0 {
                    break;
                }
                hasher.update(&buf[..n]);
            }
        }
    }
    Ok(())
}

fn sync_dir(dir: &Path) {
    if let Ok(file) = File::open(dir) {
        let _ = file.sync_all();
    }
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0f) as usize] as char);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_key_changes_with_env_and_options() {
        let opts_a = ModelOptions::default();
        let opts_b = ModelOptions {
            function_name: Some("triple".into()),
            ..Default::default()
        };
        let k1 = CompiledCache::compute_key("abc", &opts_a);
        let k2 = CompiledCache::compute_key("abc", &opts_b);
        assert_ne!(k1, k2);
        assert_eq!(k1, CompiledCache::compute_key("abc", &opts_a));

        let k_arch = CompiledCache::compute_key_with_env("abc", "x86_64", "26.3", "opts");
        let k_arm = CompiledCache::compute_key_with_env("abc", "aarch64", "26.3", "opts");
        assert_ne!(k_arch, k_arm);
    }

    #[test]
    fn cache_hits_recovers_from_corruption_and_prunes() {
        let tmp = tempfile::tempdir().unwrap();
        let cache = CompiledCache::new(&CacheConfig {
            dir: tmp.path().to_path_buf(),
            max_entries: Some(1),
            ..Default::default()
        });
        let opts = ModelOptions::default();
        let mut compiles = 0usize;

        let path1 = cache
            .get_or_compile::<String>("hash-1", &opts, |dest| {
                compiles += 1;
                std::fs::create_dir_all(dest).unwrap();
                std::fs::write(dest.join("weights.bin"), b"v1").unwrap();
                Ok(dest.to_path_buf())
            })
            .unwrap();
        assert_eq!(compiles, 1);

        // Second lookup is a hit.
        let path2 = cache
            .get_or_compile::<String>("hash-1", &opts, |_dest| {
                compiles += 1;
                Err("should not recompile".into())
            })
            .unwrap();
        assert_eq!(path1, path2);
        assert_eq!(compiles, 1);

        // Corrupt manifest -> cache recovers by recompiling.
        let manifest = path1.parent().unwrap().join(MANIFEST_NAME);
        std::fs::write(&manifest, b"{not valid json").unwrap();
        let _ = cache
            .get_or_compile::<String>("hash-1", &opts, |dest| {
                compiles += 1;
                std::fs::create_dir_all(dest).unwrap();
                std::fs::write(dest.join("weights.bin"), b"v2").unwrap();
                Ok(dest.to_path_buf())
            })
            .unwrap();
        assert_eq!(compiles, 2);

        // Adding a second key prunes the oldest entry because max_entries = 1.
        let _ = cache
            .get_or_compile::<String>("hash-2", &opts, |dest| {
                compiles += 1;
                std::fs::create_dir_all(dest).unwrap();
                std::fs::write(dest.join("weights.bin"), b"other").unwrap();
                Ok(dest.to_path_buf())
            })
            .unwrap();
        assert_eq!(compiles, 3);
        assert!(!path1.exists());
    }

    #[test]
    fn metadata_fast_fingerprint_tracks_spec_size_and_mtime() {
        let tmp = tempfile::tempdir().unwrap();
        let pkg = tmp.path().join("model.mlpackage");
        let weights = pkg.join("Data/com.apple.CoreML/weights");
        std::fs::create_dir_all(&weights).unwrap();
        let manifest = pkg.join("Manifest.json");
        let blob = weights.join("weight.bin");

        std::fs::write(&manifest, b"{\"v\":1}").unwrap();
        // >1 MiB blob takes the metadata-only branch.
        let large = vec![7_u8; 1024 * 1024 + 16];
        std::fs::write(&blob, &large).unwrap();

        let h1 = CompiledCache::hash_path_fast(&pkg).unwrap();
        let h1_repeat = CompiledCache::hash_path_with_mode(&pkg, CacheKeyMode::MetadataFast).unwrap();
        assert_eq!(h1, h1_repeat);
        assert_ne!(h1, CompiledCache::hash_path(&pkg).unwrap());

        // Changing small Manifest.json invalidates fast key.
        std::fs::write(&manifest, b"{\"v\":2}").unwrap();
        let h2 = CompiledCache::hash_path_fast(&pkg).unwrap();
        assert_ne!(h1, h2);

        // Changing large blob length invalidates fast key without reading full blob.
        let mut larger = large;
        larger.push(1);
        std::fs::write(&blob, &larger).unwrap();
        let h3 = CompiledCache::hash_path_fast(&pkg).unwrap();
        assert_ne!(h2, h3);
    }

    #[test]
    fn ignores_apple_double_and_ds_store_in_source_hashing() {
        let tmp = tempfile::tempdir().unwrap();
        let pkg = tmp.path().join("model.mlpackage");
        let data = pkg.join("Data/com.apple.CoreML");
        std::fs::create_dir_all(&data).unwrap();
        std::fs::write(pkg.join("Manifest.json"), b"{\"v\":1}").unwrap();
        std::fs::write(data.join("model.mlmodel"), b"spec-bytes").unwrap();

        let full_before = CompiledCache::hash_path(&pkg).unwrap();
        let fast_before = CompiledCache::hash_path_fast(&pkg).unwrap();

        std::fs::write(pkg.join("._Manifest.json"), b"appledouble").unwrap();
        std::fs::write(pkg.join(".DS_Store"), b"finder-meta").unwrap();
        std::fs::write(data.join("._model.mlmodel"), b"appledouble-spec").unwrap();

        let full_after = CompiledCache::hash_path(&pkg).unwrap();
        let fast_after = CompiledCache::hash_path_fast(&pkg).unwrap();
        assert_eq!(full_before, full_after);
        assert_eq!(fast_before, fast_after);
    }

    #[test]
    fn recovers_from_missing_truncated_and_zeroed_compiled_artifacts() {
        for mode in [CacheKeyMode::FullSha256, CacheKeyMode::MetadataFast] {
            let tmp = tempfile::tempdir().unwrap();
            let cache = CompiledCache::new(&CacheConfig {
                dir: tmp.path().to_path_buf(),
                key_mode: mode,
                ..Default::default()
            });
            let opts = ModelOptions::default();
            let mut compiles = 0usize;
            let large_len = 1024 * 1024 + 128 * 1024;

            let build_model = |dest: &Path, count: &mut usize| -> Result<PathBuf, String> {
                *count += 1;
                std::fs::create_dir_all(dest.join("weights")).unwrap();
                std::fs::write(dest.join("model.mil"), b"program-header-and-body").unwrap();
                std::fs::write(dest.join("coremldata.bin"), b"coreml-meta").unwrap();
                std::fs::write(dest.join("weights/weight.bin"), vec![0xA5_u8; large_len]).unwrap();
                Ok(dest.to_path_buf())
            };

            let (model_dir, was_hit) = cache
                .get_or_compile_with_status("hash-art", &opts, |dest| {
                    build_model(dest, &mut compiles)
                })
                .unwrap();
            assert!(!was_hit);
            assert_eq!(compiles, 1);

            // Warm hit succeeds.
            let (_, was_hit) = cache
                .get_or_compile_with_status::<String>("hash-art", &opts, |_dest| {
                    panic!("should be a cache hit")
                })
                .unwrap();
            assert!(was_hit);

            // 1) Missing weights file -> must detect and recompile.
            std::fs::remove_file(model_dir.join("weights/weight.bin")).unwrap();
            let (_, was_hit) = cache
                .get_or_compile_with_status("hash-art", &opts, |dest| {
                    build_model(dest, &mut compiles)
                })
                .unwrap();
            assert!(!was_hit);
            assert_eq!(compiles, 2);

            // 2) Truncated model.mil -> must detect and recompile.
            std::fs::write(model_dir.join("model.mil"), b"prog").unwrap();
            let (_, was_hit) = cache
                .get_or_compile_with_status("hash-art", &opts, |dest| {
                    build_model(dest, &mut compiles)
                })
                .unwrap();
            assert!(!was_hit);
            assert_eq!(compiles, 3);

            // 3) Same-size zeroed critical file (model.mil) -> must detect and recompile.
            let mil_len = std::fs::metadata(model_dir.join("model.mil")).unwrap().len() as usize;
            std::fs::write(model_dir.join("model.mil"), vec![0_u8; mil_len]).unwrap();
            let (_, was_hit) = cache
                .get_or_compile_with_status("hash-art", &opts, |dest| {
                    build_model(dest, &mut compiles)
                })
                .unwrap();
            assert!(!was_hit);
            assert_eq!(compiles, 4);

            // 4) Same-size zeroed >1 MiB weight blob -> must detect in BOTH modes.
            std::fs::write(model_dir.join("weights/weight.bin"), vec![0_u8; large_len]).unwrap();
            let (_, was_hit) = cache
                .get_or_compile_with_status("hash-art", &opts, |dest| {
                    build_model(dest, &mut compiles)
                })
                .unwrap();
            assert!(!was_hit);
            assert_eq!(compiles, 5);
        }
    }

    #[test]
    fn invalidate_removes_cached_entry_and_forces_recompile() {
        let tmp = tempfile::tempdir().unwrap();
        let cache = CompiledCache::new(&CacheConfig {
            dir: tmp.path().to_path_buf(),
            ..Default::default()
        });
        let opts = ModelOptions::default();
        let mut compiles = 0usize;

        let (dir1, hit1) = cache
            .get_or_compile_with_status::<String>("hash-inv", &opts, |dest| {
                compiles += 1;
                std::fs::create_dir_all(dest).unwrap();
                std::fs::write(dest.join("coremldata.bin"), b"v1").unwrap();
                Ok(dest.to_path_buf())
            })
            .unwrap();
        assert!(!hit1);
        assert!(dir1.exists());

        cache.invalidate("hash-inv", &opts).unwrap();
        assert!(!dir1.exists());

        let (_, hit2) = cache
            .get_or_compile_with_status::<String>("hash-inv", &opts, |dest| {
                compiles += 1;
                std::fs::create_dir_all(dest).unwrap();
                std::fs::write(dest.join("coremldata.bin"), b"v2").unwrap();
                Ok(dest.to_path_buf())
            })
            .unwrap();
        assert!(!hit2);
        assert_eq!(compiles, 2);
    }
}
