use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

use block2::RcBlock;
use half::f16;
use ndarray::{Array, ArrayViewD, Dim, IxDyn, IxDynImpl, ShapeBuilder};
use objc2::rc::Retained;
use objc2::AnyThread;
use objc2_core_ml::{MLMultiArray, MLMultiArrayDataType};
use objc2_foundation::{NSArray, NSNumber};

use crate::error::NativeCoreMLError;
use crate::mlarray::{MLArray, MLDataType};
use crate::sys::error::error_from_nserror;

pub(crate) fn to_ns_data_type(dtype: MLDataType) -> MLMultiArrayDataType {
    match dtype {
        MLDataType::F64 => MLMultiArrayDataType::Float64,
        MLDataType::F32 => MLMultiArrayDataType::Float32,
        MLDataType::F16 => MLMultiArrayDataType::Float16,
        MLDataType::I32 => MLMultiArrayDataType::Int32,
        MLDataType::I8 => MLMultiArrayDataType::Int8,
    }
}

pub(crate) fn from_ns_data_type(dtype: MLMultiArrayDataType) -> Option<MLDataType> {
    match dtype {
        MLMultiArrayDataType::Float64 => Some(MLDataType::F64),
        MLMultiArrayDataType::Float32 => Some(MLDataType::F32),
        MLMultiArrayDataType::Float16 => Some(MLDataType::F16),
        MLMultiArrayDataType::Int32 => Some(MLDataType::I32),
        MLMultiArrayDataType::Int8 => Some(MLDataType::I8),
        _ => None,
    }
}

pub(crate) fn checked_product(dims: &[usize]) -> Result<usize, String> {
    dims.iter().try_fold(1usize, |acc, &dim| {
        acc.checked_mul(dim)
            .ok_or_else(|| format!("shape {dims:?} element count overflows usize"))
    })
}

pub(crate) fn row_major_strides(shape: &[usize]) -> Result<Vec<usize>, String> {
    let mut strides = vec![1usize; shape.len()];
    for index in (0..shape.len().saturating_sub(1)).rev() {
        strides[index] = strides[index + 1]
            .checked_mul(shape[index + 1])
            .ok_or_else(|| format!("strides for shape {shape:?} overflow usize"))?;
    }
    Ok(strides)
}

pub(crate) fn is_dense_row_major(shape: &[usize], strides: &[usize]) -> Result<bool, String> {
    if shape.len() != strides.len() {
        return Ok(false);
    }
    let expected = row_major_strides(shape)?;
    Ok(shape
        .iter()
        .zip(strides)
        .zip(expected)
        .all(|((&dim, &stride), expected)| dim <= 1 || stride == expected))
}

pub(crate) fn numbers_to_nsarray(values: &[usize]) -> Retained<NSArray<NSNumber>> {
    let numbers: Vec<Retained<NSNumber>> = values
        .iter()
        .map(|&value| NSNumber::new_usize(value))
        .collect();
    let refs: Vec<&NSNumber> = numbers.iter().map(|number| &**number).collect();
    NSArray::from_slice(&refs)
}

pub(crate) fn nsarray_to_shape(array: &NSArray<NSNumber>) -> Result<Vec<usize>, String> {
    let mut out = Vec::with_capacity(array.len());
    for index in 0..array.len() {
        let value = array.objectAtIndex(index).longLongValue();
        let dim = usize::try_from(value)
            .map_err(|_| format!("negative or out-of-range dimension {value} at axis {index}"))?;
        out.push(dim);
    }
    Ok(out)
}

pub(crate) fn into_contiguous_vec<T: Clone>(array: Array<T, Dim<IxDynImpl>>) -> Vec<T> {
    let len = array.len();
    let array = if array.is_standard_layout() {
        array
    } else {
        array.as_standard_layout().into_owned()
    };
    let (mut data, offset) = array.into_raw_vec_and_offset();
    match offset {
        None | Some(0) => {
            data.truncate(len);
            data
        }
        Some(start) => data[start..start + len].to_vec(),
    }
}

/// Creates an `MLMultiArray` owning a contiguous `Vec<T>` via a mutex-guarded
/// deallocator so the allocation is freed exactly once even if Core ML invokes
/// or skips the deallocator on error.
pub(crate) fn multi_array_from_vec<T: Send + 'static>(
    shape: &[usize],
    mut data: Vec<T>,
    dtype: MLDataType,
) -> Result<Retained<MLMultiArray>, String> {
    if !dtype.is_available_on_current_os() {
        return Err(format!(
            "MLMultiArray data type '{dtype}' is not available on this macOS version"
        ));
    }
    let count = checked_product(shape)?;
    if count > data.len() {
        return Err(format!(
            "tensor needs {count} elements for shape {shape:?}, got {}",
            data.len()
        ));
    }
    let ptr = data.as_mut_ptr();
    let Some(data_ptr) = NonNull::new(ptr.cast()) else {
        return Err("null tensor buffer pointer".to_string());
    };
    let ns_shape = numbers_to_nsarray(shape);
    let ns_strides = numbers_to_nsarray(&row_major_strides(shape)?);
    let holder = Arc::new(Mutex::new(Some(data)));
    let dealloc_holder = Arc::clone(&holder);
    let deallocator = RcBlock::new(move |_ptr: NonNull<std::ffi::c_void>| {
        if let Ok(mut guard) = dealloc_holder.lock() {
            guard.take();
        }
    });
    match unsafe {
        MLMultiArray::initWithDataPointer_shape_dataType_strides_deallocator_error(
            MLMultiArray::alloc(),
            data_ptr,
            &ns_shape,
            to_ns_data_type(dtype),
            &ns_strides,
            Some(&deallocator),
        )
    } {
        Ok(array) => Ok(array),
        Err(err) => {
            if let Ok(mut guard) = holder.lock() {
                guard.take();
            }
            Err(error_from_nserror(&err).to_string())
        }
    }
}

pub(crate) fn ml_array_to_ns(array: &MLArray) -> Result<Retained<MLMultiArray>, String> {
    match array {
        MLArray::Float64Array(a) => {
            multi_array_from_vec(a.shape(), into_contiguous_vec(a.clone()), MLDataType::F64)
        }
        MLArray::Float32Array(a) => {
            multi_array_from_vec(a.shape(), into_contiguous_vec(a.clone()), MLDataType::F32)
        }
        MLArray::Float16Array(a) => {
            multi_array_from_vec(a.shape(), into_contiguous_vec(a.clone()), MLDataType::F16)
        }
        MLArray::Int32Array(a) => {
            multi_array_from_vec(a.shape(), into_contiguous_vec(a.clone()), MLDataType::I32)
        }
        MLArray::Int8Array(a) => {
            multi_array_from_vec(a.shape(), into_contiguous_vec(a.clone()), MLDataType::I8)
        }
    }
}

/// Creates a borrowed `MLMultiArray` backed by caller-owned storage (e.g.
/// `PageAlignedBuffer`). The caller must ensure the `MLMultiArray` is dropped
/// before the backing buffer is freed.
///
/// # Safety
///
/// `ptr` must remain valid and uniquely addressable for at least
/// `product(shape) * dtype.byte_size()` bytes for the lifetime of the returned
/// `MLMultiArray`.
pub(crate) unsafe fn multi_array_borrowed(
    ptr: NonNull<std::ffi::c_void>,
    shape: &[usize],
    dtype: MLDataType,
) -> Result<Retained<MLMultiArray>, Box<NativeCoreMLError>> {
    if !dtype.is_available_on_current_os() {
        return Err(Box::new(NativeCoreMLError::bridge(&format!(
            "MLMultiArray data type '{dtype}' is not available on this macOS version"
        ))));
    }
    let strides = row_major_strides(shape).map_err(|e| Box::new(NativeCoreMLError::bridge(&e)))?;
    let ns_shape = numbers_to_nsarray(shape);
    let ns_strides = numbers_to_nsarray(&strides);
    let noop = RcBlock::new(|_ptr: NonNull<std::ffi::c_void>| {});
    MLMultiArray::initWithDataPointer_shape_dataType_strides_deallocator_error(
        MLMultiArray::alloc(),
        ptr,
        &ns_shape,
        to_ns_data_type(dtype),
        &ns_strides,
        Some(&noop),
    )
    .map_err(|err| Box::new(error_from_nserror(&err)))
}

/// Verifies inside `getBytesWithHandler:` that Core ML actually wrote densely
/// into the caller's backing pointer instead of reallocating or padding it.
pub(crate) fn verify_backing(
    array: &MLMultiArray,
    expected_ptr: *const std::ffi::c_void,
    expected_shape: &[usize],
    expected_dtype: MLDataType,
) -> bool {
    let actual_type = unsafe { array.dataType() };
    if from_ns_data_type(actual_type) != Some(expected_dtype) {
        return false;
    }
    let raw_shape = unsafe { array.shape() };
    let Ok(shape) = nsarray_to_shape(&raw_shape) else {
        return false;
    };
    if shape != expected_shape {
        return false;
    }
    let raw_strides = unsafe { array.strides() };
    let Ok(strides) = nsarray_to_shape(&raw_strides) else {
        return false;
    };
    if !matches!(is_dense_row_major(&shape, &strides), Ok(true)) {
        return false;
    }
    let Ok(count) = checked_product(&shape) else {
        return false;
    };
    let Some(expected_bytes) = count.checked_mul(expected_dtype.byte_size()) else {
        return false;
    };
    let ok = std::cell::Cell::new(false);
    let block = RcBlock::new(|ptr: NonNull<std::ffi::c_void>, size: isize| {
        if let Ok(available_bytes) = usize::try_from(size) {
            if std::ptr::eq(ptr.as_ptr(), expected_ptr) && available_bytes >= expected_bytes {
                ok.set(true);
            }
        }
    });
    unsafe { array.getBytesWithHandler(&block) };
    drop(block);
    ok.get()
}

/// Invokes `f` with a zero-copy `ArrayViewD<'_, T>` inside `getBytesWithHandler:`
/// (`NS_NOESCAPE`) using the array's runtime shape and strides (supporting both
/// dense row-major and strided layouts). Returns `Err` on dtype mismatch,
/// misalignment, rank mismatch, overflow, or undersized buffer.
pub(crate) fn with_array_view<T: Copy + 'static, R>(
    array: &MLMultiArray,
    expected_dtype: MLDataType,
    f: impl FnOnce(ArrayViewD<'_, T>) -> R,
) -> Result<R, String> {
    let actual_type = unsafe { array.dataType() };
    if from_ns_data_type(actual_type) != Some(expected_dtype) {
        return Err(format!(
            "output dtype mismatch: expected {expected_dtype}, got {actual_type:?}"
        ));
    }
    let raw_shape = unsafe { array.shape() };
    let shape = nsarray_to_shape(&raw_shape)?;
    let raw_strides = unsafe { array.strides() };
    let strides = nsarray_to_shape(&raw_strides)?;
    if shape.len() != strides.len() {
        return Err(format!(
            "output rank mismatch: shape {shape:?} vs strides {strides:?}"
        ));
    }
    let count = checked_product(&shape)?;
    let f_cell = std::cell::RefCell::new(Some(f));
    let out = std::cell::RefCell::new(None);
    let block = RcBlock::new(|ptr: NonNull<std::ffi::c_void>, size: isize| {
        let result = (|| -> Result<R, String> {
            let bytes = usize::try_from(size)
                .map_err(|_| format!("negative output byte length {size}"))?;
            let elem_size = std::mem::size_of::<T>();
            let available_elems = bytes / elem_size;
            if count > 0 {
                let max_offset = shape
                    .iter()
                    .zip(&strides)
                    .try_fold(0usize, |acc, (&dim, &stride)| {
                        let term = (dim - 1)
                            .checked_mul(stride)
                            .ok_or_else(|| "strided offset overflows usize".to_string())?;
                        acc.checked_add(term)
                            .ok_or_else(|| "strided offset overflows usize".to_string())
                    })?;
                let required = max_offset
                    .checked_add(1)
                    .ok_or_else(|| "required element count overflows usize".to_string())?;
                if available_elems < required {
                    return Err(format!(
                        "output buffer too small: need {required} elements, got {available_elems}"
                    ));
                }
            }
            if (ptr.as_ptr() as usize) % std::mem::align_of::<T>() != 0 {
                return Err("output buffer is not aligned for requested element type".to_string());
            }
            let slice = unsafe {
                std::slice::from_raw_parts(ptr.as_ptr().cast::<T>(), available_elems)
            };
            let view = ArrayViewD::from_shape(IxDyn(&shape).strides(IxDyn(&strides)), slice)
                .map_err(|err| format!("failed to build strided ArrayViewD: {err}"))?;
            let func = f_cell
                .borrow_mut()
                .take()
                .ok_or_else(|| "getBytesWithHandler invoked multiple times".to_string())?;
            Ok(func(view))
        })();
        *out.borrow_mut() = Some(result);
    });
    unsafe { array.getBytesWithHandler(&block) };
    drop(block);
    out.into_inner()
        .ok_or_else(|| "getBytesWithHandler did not invoke handler".to_string())?
}

/// Copies elements out of a potentially strided buffer into contiguous row-major order.
///
/// # Safety
///
/// `base` must be valid to read up to `available_elems` elements of type `T`.
pub(crate) unsafe fn copy_strided_elements<T: Copy>(
    base: *const T,
    available_elems: usize,
    shape: &[usize],
    strides: &[usize],
    count: usize,
) -> Result<Vec<T>, String> {
    if count == 0 {
        return Ok(Vec::new());
    }
    let max_offset = shape
        .iter()
        .zip(strides)
        .try_fold(0usize, |acc, (&dim, &stride)| {
            let term = (dim - 1)
                .checked_mul(stride)
                .ok_or_else(|| "strided offset overflows usize".to_string())?;
            acc.checked_add(term)
                .ok_or_else(|| "strided offset overflows usize".to_string())
        })?;
    let required_elems = max_offset
        .checked_add(1)
        .ok_or_else(|| "required element count overflows usize".to_string())?;
    if available_elems < required_elems {
        return Err(format!(
            "output buffer too small: need {required_elems} elements, got {available_elems}"
        ));
    }

    let aligned = (base as usize) % std::mem::align_of::<T>() == 0;
    if is_dense_row_major(shape, strides)? {
        if aligned {
            return Ok(std::slice::from_raw_parts(base, count).to_vec());
        }
        let mut dst = Vec::with_capacity(count);
        for index in 0..count {
            dst.push(std::ptr::read_unaligned(base.add(index)));
        }
        return Ok(dst);
    }

    let mut dst = Vec::with_capacity(count);
    let rank = shape.len();
    let mut coord = vec![0usize; rank];
    for _ in 0..count {
        let mut offset = 0usize;
        for d in 0..rank {
            offset += coord[d] * strides[d];
        }
        let value = if aligned {
            *base.add(offset)
        } else {
            std::ptr::read_unaligned(base.add(offset))
        };
        dst.push(value);
        for d in (0..rank).rev() {
            coord[d] += 1;
            if coord[d] < shape[d] {
                break;
            }
            coord[d] = 0;
        }
    }
    Ok(dst)
}

pub(crate) fn copy_ml_array(array: &MLMultiArray) -> Result<MLArray, String> {
    let raw_type = unsafe { array.dataType() };
    let dtype = from_ns_data_type(raw_type)
        .ok_or_else(|| format!("unsupported MLMultiArrayDataType: {raw_type:?}"))?;
    match dtype {
        MLDataType::F64 => with_array_view::<f64, _>(array, dtype, |v| {
            MLArray::Float64Array(v.to_owned())
        })
        .or_else(|_| {
            let (shape, data) = copy_typed::<f64>(array, dtype)?;
            Array::from_shape_vec(shape, data)
                .map(MLArray::Float64Array)
                .map_err(|err| err.to_string())
        }),
        MLDataType::F32 => with_array_view::<f32, _>(array, dtype, |v| {
            MLArray::Float32Array(v.to_owned())
        })
        .or_else(|_| {
            let (shape, data) = copy_typed::<f32>(array, dtype)?;
            Array::from_shape_vec(shape, data)
                .map(MLArray::Float32Array)
                .map_err(|err| err.to_string())
        }),
        MLDataType::F16 => with_array_view::<f16, _>(array, dtype, |v| {
            MLArray::Float16Array(v.to_owned())
        })
        .or_else(|_| {
            let (shape, data) = copy_typed::<f16>(array, dtype)?;
            Array::from_shape_vec(shape, data)
                .map(MLArray::Float16Array)
                .map_err(|err| err.to_string())
        }),
        MLDataType::I32 => with_array_view::<i32, _>(array, dtype, |v| {
            MLArray::Int32Array(v.to_owned())
        })
        .or_else(|_| {
            let (shape, data) = copy_typed::<i32>(array, dtype)?;
            Array::from_shape_vec(shape, data)
                .map(MLArray::Int32Array)
                .map_err(|err| err.to_string())
        }),
        MLDataType::I8 => with_array_view::<i8, _>(array, dtype, |v| {
            MLArray::Int8Array(v.to_owned())
        })
        .or_else(|_| {
            let (shape, data) = copy_typed::<i8>(array, dtype)?;
            Array::from_shape_vec(shape, data)
                .map(MLArray::Int8Array)
                .map_err(|err| err.to_string())
        }),
    }
}

pub(crate) fn copy_typed<T: Copy + 'static>(
    array: &MLMultiArray,
    expected_dtype: MLDataType,
) -> Result<(Vec<usize>, Vec<T>), String> {
    let actual_type = unsafe { array.dataType() };
    if from_ns_data_type(actual_type) != Some(expected_dtype) {
        return Err(format!(
            "output dtype mismatch: expected {expected_dtype}, got {actual_type:?}"
        ));
    }
    let raw_shape = unsafe { array.shape() };
    let shape = nsarray_to_shape(&raw_shape)?;
    let raw_strides = unsafe { array.strides() };
    let strides = nsarray_to_shape(&raw_strides)?;
    if shape.len() != strides.len() {
        return Err(format!(
            "output rank mismatch: shape {shape:?} vs strides {strides:?}"
        ));
    }
    let count = checked_product(&shape)?;
    if count == 0 {
        return Ok((shape, Vec::new()));
    }
    let result: std::cell::RefCell<Option<Result<Vec<T>, String>>> = std::cell::RefCell::new(None);
    let shape_ref = &shape;
    let strides_ref = &strides;
    let block = RcBlock::new(|ptr: NonNull<std::ffi::c_void>, size: isize| {
        let parsed = usize::try_from(size)
            .map_err(|_| format!("negative output byte length {size}"))
            .and_then(|bytes| {
                let available_elems = bytes / std::mem::size_of::<T>();
                unsafe {
                    copy_strided_elements(
                        ptr.as_ptr().cast::<T>(),
                        available_elems,
                        shape_ref,
                        strides_ref,
                        count,
                    )
                }
            });
        *result.borrow_mut() = Some(parsed);
    });
    unsafe { array.getBytesWithHandler(&block) };
    drop(block);
    let data = result
        .into_inner()
        .ok_or_else(|| "getBytesWithHandler did not invoke handler".to_string())??;
    Ok((shape, data))
}
