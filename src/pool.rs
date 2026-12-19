use std::collections::HashMap;
use std::marker::PhantomData;
use std::ptr::NonNull;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use objc2::rc::Retained;
use objc2_core_ml::MLMultiArray;

use crate::error::CoreMLError;
use crate::mlarray::MLDataType;
use crate::model::CoreMLModel;

/// Page-aligned heap allocation suitable for zero-copy Core ML `outputBackings`.
pub struct PageAlignedBuffer {
    ptr: NonNull<u8>,
    len: usize,
    dtype: MLDataType,
}

// SAFETY: `PageAlignedBuffer` uniquely owns its allocation and exposes mutable
// access only through `&mut self`.
unsafe impl Send for PageAlignedBuffer {}
unsafe impl Sync for PageAlignedBuffer {}

impl PageAlignedBuffer {
    pub fn new(dtype: MLDataType, element_count: usize) -> Result<Self, CoreMLError> {
        let byte_len = element_count
            .checked_mul(dtype.byte_size())
            .ok_or_else(|| CoreMLError::InvalidOutput("output buffer size overflows usize".into()))?;
        let page_size = host_page_size();
        let alloc_size = byte_len.max(1);
        let rounded = alloc_size
            .checked_add(page_size - 1)
            .map(|n| n / page_size * page_size)
            .ok_or_else(|| {
                CoreMLError::InvalidOutput("page-rounded output buffer size overflows usize".into())
            })?;
        let mut raw: *mut libc::c_void = std::ptr::null_mut();
        let rc = unsafe { libc::posix_memalign(&mut raw, page_size, rounded) };
        if rc != 0 {
            return Err(CoreMLError::Io(std::io::Error::from_raw_os_error(rc)));
        }
        let ptr = NonNull::new(raw.cast::<u8>())
            .ok_or_else(|| CoreMLError::InvalidOutput("posix_memalign returned null".into()))?;
        unsafe { std::ptr::write_bytes(ptr.as_ptr(), 0, rounded) };
        Ok(Self {
            ptr,
            len: byte_len,
            dtype,
        })
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    pub fn non_null_void(&mut self) -> NonNull<std::ffi::c_void> {
        self.ptr.cast()
    }

    pub fn byte_len(&self) -> usize {
        self.len
    }

    pub fn dtype(&self) -> MLDataType {
        self.dtype
    }

    pub fn as_bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl Drop for PageAlignedBuffer {
    fn drop(&mut self) {
        unsafe { libc::free(self.ptr.as_ptr().cast()) };
    }
}

fn host_page_size() -> usize {
    let raw = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if raw <= 0 {
        16 * 1024
    } else {
        raw as usize
    }
}

/// Bounded pool of reusable page-aligned buffers keyed by `(MLDataType, byte_len)`.
#[derive(Clone)]
pub struct BufferPool {
    inner: Arc<Mutex<BufferPoolInner>>,
}

struct BufferPoolInner {
    max_per_key: usize,
    buckets: HashMap<(MLDataType, usize), Vec<PageAlignedBuffer>>,
}

impl BufferPool {
    pub fn new(max_buffers_per_key: usize) -> Self {
        Self {
            inner: Arc::new(Mutex::new(BufferPoolInner {
                max_per_key: max_buffers_per_key,
                buckets: HashMap::new(),
            })),
        }
    }

    pub fn checkout(
        &self,
        dtype: MLDataType,
        element_count: usize,
    ) -> Result<PageAlignedBuffer, CoreMLError> {
        let byte_len = element_count
            .checked_mul(dtype.byte_size())
            .ok_or_else(|| CoreMLError::InvalidOutput("output buffer size overflows usize".into()))?;
        if let Ok(mut guard) = self.inner.lock() {
            if let Some(bucket) = guard.buckets.get_mut(&(dtype, byte_len)) {
                if let Some(buffer) = bucket.pop() {
                    return Ok(buffer);
                }
            }
        }
        PageAlignedBuffer::new(dtype, element_count)
    }

    pub fn return_buffer(&self, buffer: PageAlignedBuffer) {
        if let Ok(mut guard) = self.inner.lock() {
            let max = guard.max_per_key;
            let bucket = guard
                .buckets
                .entry((buffer.dtype(), buffer.byte_len()))
                .or_default();
            if bucket.len() < max {
                bucket.push(buffer);
            }
        }
    }
}

/// Cached `MLMultiArray` wrapper referencing a uniquely owned `PageAlignedBuffer`.
pub(crate) struct CachedArray {
    pub(crate) array: Retained<MLMultiArray>,
    pub(crate) shape: Vec<usize>,
    pub(crate) dtype: MLDataType,
    pub(crate) verified_model_id: Option<u64>,
}

// SAFETY: `CachedArray` is owned exclusively inside `OutputBuffers`, only
// accessed through `&mut OutputBuffers`, and dropped before the backing
// `PageAlignedBuffer` is freed or returned to a `BufferPool`.
unsafe impl Send for CachedArray {}
unsafe impl Sync for CachedArray {}

/// Owns a `PageAlignedBuffer` together with its cached `MLMultiArray` wrapper.
/// `cached` is declared before `buffer` so Rust drops the native wrapper before
/// freeing or returning the backing memory.
pub(crate) struct BackedEntry {
    pub(crate) cached: Option<CachedArray>,
    pub(crate) buffer: PageAlignedBuffer,
}

impl BackedEntry {
    fn from_buffer(buffer: PageAlignedBuffer) -> Self {
        Self {
            cached: None,
            buffer,
        }
    }

    fn into_buffer(mut self) -> PageAlignedBuffer {
        drop(self.cached.take());
        self.buffer
    }
}

/// Collection of named reusable output backing buffers, optionally returned to
/// a [`BufferPool`] on drop.
///
/// Reusing the same `OutputBuffers` across predictions also caches the native
/// `MLMultiArray` wrapper and model compatibility verification, avoiding
/// per-call allocations and `isAllowedValue:` checks.
pub struct OutputBuffers {
    buffers: HashMap<String, BackedEntry>,
    pool: Option<BufferPool>,
}

impl OutputBuffers {
    pub fn new() -> Self {
        Self {
            buffers: HashMap::new(),
            pool: None,
        }
    }

    pub fn with_pool(pool: BufferPool) -> Self {
        Self {
            buffers: HashMap::new(),
            pool: Some(pool),
        }
    }

    pub fn insert(&mut self, name: impl Into<String>, buffer: PageAlignedBuffer) {
        if let Some(old) = self.buffers.insert(name.into(), BackedEntry::from_buffer(buffer)) {
            let old_buf = old.into_buffer();
            if let Some(pool) = &self.pool {
                pool.return_buffer(old_buf);
            }
        }
    }

    pub fn checkout_into(
        &mut self,
        name: impl Into<String>,
        dtype: MLDataType,
        element_count: usize,
    ) -> Result<(), CoreMLError> {
        let buf = match &self.pool {
            Some(pool) => pool.checkout(dtype, element_count)?,
            None => PageAlignedBuffer::new(dtype, element_count)?,
        };
        self.insert(name, buf);
        Ok(())
    }

    pub fn get(&self, name: &str) -> Option<&PageAlignedBuffer> {
        self.buffers.get(name).map(|entry| &entry.buffer)
    }

    pub fn get_mut(&mut self, name: &str) -> Option<&mut PageAlignedBuffer> {
        self.buffers.get_mut(name).map(|entry| &mut entry.buffer)
    }

    pub fn remove(&mut self, name: &str) -> Option<PageAlignedBuffer> {
        self.buffers.remove(name).map(BackedEntry::into_buffer)
    }

    pub fn take_all(&mut self) -> HashMap<String, PageAlignedBuffer> {
        self.buffers
            .drain()
            .map(|(k, entry)| (k, entry.into_buffer()))
            .collect()
    }

    pub fn restore(&mut self, returned: HashMap<String, PageAlignedBuffer>) {
        self.buffers = returned
            .into_iter()
            .map(|(k, buf)| (k, BackedEntry::from_buffer(buf)))
            .collect();
    }

    pub(crate) fn entry_remove(&mut self, name: &str) -> Option<BackedEntry> {
        self.buffers.remove(name)
    }

    pub(crate) fn entry_insert(&mut self, name: String, entry: BackedEntry) {
        if let Some(old) = self.buffers.insert(name, entry) {
            let old_buf = old.into_buffer();
            if let Some(pool) = &self.pool {
                pool.return_buffer(old_buf);
            }
        }
    }
}

impl Default for OutputBuffers {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for OutputBuffers {
    fn drop(&mut self) {
        if let Some(pool) = &self.pool {
            for (_, entry) in self.buffers.drain() {
                pool.return_buffer(entry.into_buffer());
            }
        }
    }
}

/// Bounded concurrency pool over one or more `CoreMLModel` instances.
pub struct ModelPool {
    inner: Arc<(Mutex<Vec<Arc<CoreMLModel>>>, Condvar)>,
}

impl Clone for ModelPool {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl ModelPool {
    /// Creates a pool sharing a single `Arc<CoreMLModel>` with `max_concurrency`
    /// simultaneous prediction slots.
    pub fn shared(model: Arc<CoreMLModel>, max_concurrency: usize) -> Result<Self, CoreMLError> {
        if max_concurrency == 0 {
            return Err(CoreMLError::InvalidInput(
                "ModelPool max_concurrency must be >= 1".into(),
            ));
        }
        let slots = (0..max_concurrency).map(|_| Arc::clone(&model)).collect();
        Ok(Self {
            inner: Arc::new((Mutex::new(slots), Condvar::new())),
        })
    }

    /// Creates a pool distributing predictions across distinct model instances.
    pub fn instances(models: Vec<Arc<CoreMLModel>>) -> Result<Self, CoreMLError> {
        if models.is_empty() {
            return Err(CoreMLError::InvalidInput(
                "ModelPool requires at least one model instance".into(),
            ));
        }
        Ok(Self {
            inner: Arc::new((Mutex::new(models), Condvar::new())),
        })
    }

    pub fn acquire(&self) -> Result<ModelLease, CoreMLError> {
        let (lock, cvar) = &*self.inner;
        let mut guard = lock
            .lock()
            .map_err(|_| CoreMLError::InvalidInput("ModelPool lock poisoned".into()))?;
        loop {
            if let Some(model) = guard.pop() {
                return Ok(ModelLease {
                    model: Some(model),
                    pool: Arc::clone(&self.inner),
                    _not_sync: PhantomData,
                });
            }
            guard = cvar
                .wait(guard)
                .map_err(|_| CoreMLError::InvalidInput("ModelPool lock poisoned".into()))?;
        }
    }

    pub fn acquire_timeout(&self, timeout: Duration) -> Result<ModelLease, CoreMLError> {
        let (lock, cvar) = &*self.inner;
        let deadline = Instant::now() + timeout;
        let mut guard = lock
            .lock()
            .map_err(|_| CoreMLError::InvalidInput("ModelPool lock poisoned".into()))?;
        loop {
            if let Some(model) = guard.pop() {
                return Ok(ModelLease {
                    model: Some(model),
                    pool: Arc::clone(&self.inner),
                    _not_sync: PhantomData,
                });
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(CoreMLError::Timeout(timeout));
            }
            let (next_guard, wait_res) = cvar
                .wait_timeout(guard, remaining)
                .map_err(|_| CoreMLError::InvalidInput("ModelPool lock poisoned".into()))?;
            guard = next_guard;
            if let Some(model) = guard.pop() {
                return Ok(ModelLease {
                    model: Some(model),
                    pool: Arc::clone(&self.inner),
                    _not_sync: PhantomData,
                });
            }
            if wait_res.timed_out() {
                return Err(CoreMLError::Timeout(timeout));
            }
        }
    }
}

/// RAII handle returning a model slot to its [`ModelPool`] on drop.
pub struct ModelLease {
    model: Option<Arc<CoreMLModel>>,
    pool: Arc<(Mutex<Vec<Arc<CoreMLModel>>>, Condvar)>,
    _not_sync: PhantomData<std::cell::Cell<()>>,
}

impl std::ops::Deref for ModelLease {
    type Target = CoreMLModel;

    fn deref(&self) -> &Self::Target {
        self.model.as_ref().expect("ModelLease active")
    }
}

impl Drop for ModelLease {
    fn drop(&mut self) {
        if let Some(model) = self.model.take() {
            let (lock, cvar) = &*self.pool;
            if let Ok(mut guard) = lock.lock() {
                guard.push(model);
                cvar.notify_one();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn page_aligned_buffer_is_aligned_and_reusable() {
        let pool = BufferPool::new(2);
        let buf = pool.checkout(MLDataType::F32, 16).unwrap();
        let page = host_page_size();
        assert_eq!((buf.as_ptr() as usize) % page, 0);
        assert_eq!(buf.byte_len(), 64);
        let ptr = buf.as_ptr();
        pool.return_buffer(buf);
        let reused = pool.checkout(MLDataType::F32, 16).unwrap();
        assert_eq!(reused.as_ptr(), ptr);
    }
}
