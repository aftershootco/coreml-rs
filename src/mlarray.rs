use half::f16;
use ndarray::{Array, ArrayBase, Dim, IxDynImpl, OwnedRepr};
use thiserror::Error;

#[derive(Debug)]
pub enum MLArray {
    Float32Array(ArrayBase<OwnedRepr<f32>, Dim<IxDynImpl>>),
    Float16Array(ArrayBase<OwnedRepr<f16>, Dim<IxDynImpl>>),
    Int32Array(ArrayBase<OwnedRepr<i32>, Dim<IxDynImpl>>),
    Int16Array(ArrayBase<OwnedRepr<i16>, Dim<IxDynImpl>>),
    Int8Array(ArrayBase<OwnedRepr<i8>, Dim<IxDynImpl>>),
    UInt32Array(ArrayBase<OwnedRepr<u32>, Dim<IxDynImpl>>),
    UInt16Array(ArrayBase<OwnedRepr<u16>, Dim<IxDynImpl>>),
    UInt8Array(ArrayBase<OwnedRepr<u8>, Dim<IxDynImpl>>),
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("MLArray type mismatch: expected {expected}, found {actual}")]
pub struct MLArrayTypeError {
    pub expected: &'static str,
    pub actual: &'static str,
}

impl MLArray {
    pub fn shape(&self) -> &[usize] {
        match self {
            MLArray::Float32Array(array_base) => array_base.shape(),
            MLArray::Float16Array(array_base) => array_base.shape(),
            MLArray::Int32Array(array_base) => array_base.shape(),
            MLArray::Int16Array(array_base) => array_base.shape(),
            MLArray::Int8Array(array_base) => array_base.shape(),
            MLArray::UInt32Array(array_base) => array_base.shape(),
            MLArray::UInt16Array(array_base) => array_base.shape(),
            MLArray::UInt8Array(array_base) => array_base.shape(),
        }
    }

    pub fn dtype_name(&self) -> &'static str {
        match self {
            MLArray::Float32Array(_) => "f32",
            MLArray::Float16Array(_) => "f16",
            MLArray::Int32Array(_) => "i32",
            MLArray::Int16Array(_) => "i16",
            MLArray::Int8Array(_) => "i8",
            MLArray::UInt32Array(_) => "u32",
            MLArray::UInt16Array(_) => "u16",
            MLArray::UInt8Array(_) => "u8",
        }
    }

    pub fn try_extract_to_tensor<T: MLType>(
        self,
    ) -> Result<Array<T, Dim<IxDynImpl>>, MLArrayTypeError> {
        T::from_ml_array(self)
    }

    #[deprecated(note = "use try_extract_to_tensor or TryFrom instead")]
    pub fn extract_to_tensor<T: MLType>(self) -> Array<T, Dim<IxDynImpl>> {
        self.try_extract_to_tensor()
            .unwrap_or_else(|err| panic!("{err}"))
    }

    pub fn try_into_f32(self) -> Result<Array<f32, Dim<IxDynImpl>>, MLArrayTypeError> {
        self.try_extract_to_tensor()
    }

    pub fn try_into_f16(self) -> Result<Array<f16, Dim<IxDynImpl>>, MLArrayTypeError> {
        self.try_extract_to_tensor()
    }

    pub fn try_into_i32(self) -> Result<Array<i32, Dim<IxDynImpl>>, MLArrayTypeError> {
        self.try_extract_to_tensor()
    }

    pub fn try_into_i16(self) -> Result<Array<i16, Dim<IxDynImpl>>, MLArrayTypeError> {
        self.try_extract_to_tensor()
    }

    pub fn try_into_i8(self) -> Result<Array<i8, Dim<IxDynImpl>>, MLArrayTypeError> {
        self.try_extract_to_tensor()
    }

    pub fn try_into_u32(self) -> Result<Array<u32, Dim<IxDynImpl>>, MLArrayTypeError> {
        self.try_extract_to_tensor()
    }

    pub fn try_into_u16(self) -> Result<Array<u16, Dim<IxDynImpl>>, MLArrayTypeError> {
        self.try_extract_to_tensor()
    }

    pub fn try_into_u8(self) -> Result<Array<u8, Dim<IxDynImpl>>, MLArrayTypeError> {
        self.try_extract_to_tensor()
    }
}

pub fn mean_absolute_error_bytes<
    T: core::ops::Sub<Output = T>
        + PartialOrd
        + Copy
        + core::ops::Add<Output = T>
        + num::cast::AsPrimitive<f64>
        + bytemuck::Pod
        + core::fmt::Debug,
>(
    lhs: &[u8],
    rhs: &[u8],
) -> f64 {
    let lhs = bytemuck::cast_slice(lhs);
    let rhs = bytemuck::cast_slice(rhs);

    assert_eq!(lhs.len(), rhs.len(), "lhs and rhs have different lengths");
    mean_absolute_error::<T>(lhs, rhs)
}

pub fn mean_absolute_error<
    T: core::ops::Sub<Output = T>
        + PartialOrd
        + Copy
        + core::ops::Add<Output = T>
        + num::cast::AsPrimitive<f64>,
>(
    lhs: impl AsRef<[T]>,
    rhs: impl AsRef<[T]>,
) -> f64 {
    let lhs = lhs.as_ref();
    let rhs = rhs.as_ref();
    assert_eq!(lhs.len(), rhs.len(), "lhs and rhs have different lengths");
    if lhs.is_empty() {
        return 0.0;
    }
    let (sum, count) = lhs
        .iter()
        .zip(rhs.iter())
        .map(|(&l, &r)| if l > r { l - r } else { r - l })
        .fold((0f64, 0usize), |(acc, count), x| (acc + x.as_(), count + 1));
    sum / count as f64
}

mod sealed {
    pub trait Sealed {}
}

pub trait MLType: sealed::Sealed + 'static {
    const TY: usize;

    #[doc(hidden)]
    fn into_ml_array(value: ArrayBase<OwnedRepr<Self>, Dim<IxDynImpl>>) -> MLArray
    where
        Self: Sized;

    #[doc(hidden)]
    fn from_ml_array(value: MLArray) -> Result<Array<Self, Dim<IxDynImpl>>, MLArrayTypeError>
    where
        Self: Sized;
}

macro_rules! impl_ml_type {
    ($ty:ty, $id:expr, $variant:ident, $name:expr) => {
        impl sealed::Sealed for $ty {}

        impl MLType for $ty {
            const TY: usize = $id;

            fn into_ml_array(value: ArrayBase<OwnedRepr<Self>, Dim<IxDynImpl>>) -> MLArray {
                MLArray::$variant(value)
            }

            fn from_ml_array(
                value: MLArray,
            ) -> Result<Array<Self, Dim<IxDynImpl>>, MLArrayTypeError> {
                match value {
                    MLArray::$variant(array) => Ok(array),
                    other => Err(MLArrayTypeError {
                        expected: $name,
                        actual: other.dtype_name(),
                    }),
                }
            }
        }
    };
}

impl_ml_type!(f32, 0, Float32Array, "f32");
impl_ml_type!(half::f16, 1, Float16Array, "f16");
impl_ml_type!(i32, 2, Int32Array, "i32");
impl_ml_type!(u16, 3, UInt16Array, "u16");
impl_ml_type!(u8, 4, UInt8Array, "u8");
impl_ml_type!(i16, 5, Int16Array, "i16");
impl_ml_type!(i8, 6, Int8Array, "i8");
impl_ml_type!(u32, 7, UInt32Array, "u32");

impl<T: MLType> From<ArrayBase<OwnedRepr<T>, Dim<IxDynImpl>>> for MLArray {
    fn from(value: ArrayBase<OwnedRepr<T>, Dim<IxDynImpl>>) -> Self {
        T::into_ml_array(value)
    }
}

impl<T: MLType> TryFrom<MLArray> for Array<T, Dim<IxDynImpl>> {
    type Error = MLArrayTypeError;

    fn try_from(value: MLArray) -> Result<Self, Self::Error> {
        value.try_extract_to_tensor()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn try_extract_matches_and_rejects_mismatch() {
        let input = Array::from_vec(vec![1.0_f32, 2.0, 3.0]).into_dyn();
        let ml = MLArray::from(input);
        assert_eq!(ml.dtype_name(), "f32");
        let extracted = ml.try_into_f32().unwrap();
        assert_eq!(extracted.as_slice().unwrap(), &[1.0, 2.0, 3.0]);

        let mismatch = MLArray::from(Array::from_vec(vec![1_i32, 2]).into_dyn());
        let err = mismatch.try_extract_to_tensor::<f32>().unwrap_err();
        assert_eq!(
            err,
            MLArrayTypeError {
                expected: "f32",
                actual: "i32",
            }
        );

        let via_try_from: Result<Array<f16, _>, _> =
            MLArray::from(Array::from_vec(vec![1_u16]).into_dyn()).try_into();
        assert_eq!(
            via_try_from.unwrap_err(),
            MLArrayTypeError {
                expected: "f16",
                actual: "u16",
            }
        );
    }

    #[test]
    #[should_panic(expected = "MLArray type mismatch: expected f32, found i32")]
    #[allow(deprecated)]
    fn deprecated_extract_panics_cleanly_on_mismatch() {
        let ml = MLArray::from(Array::from_vec(vec![42_i32]).into_dyn());
        let _ = ml.extract_to_tensor::<f32>();
    }

    #[test]
    fn mae_handles_empty_and_valid_slices() {
        assert_eq!(mean_absolute_error::<f32>([], []), 0.0);
        assert_eq!(mean_absolute_error([1.0_f32, 3.0], [2.0, 1.0]), 1.5);
    }

    #[test]
    #[should_panic(expected = "lhs and rhs have different lengths")]
    fn mae_panics_on_mismatched_lengths() {
        let _ = mean_absolute_error([1.0_f32, 2.0], [1.0]);
    }
}