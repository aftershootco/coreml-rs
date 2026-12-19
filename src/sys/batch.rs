use std::sync::Mutex;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2::{define_class, AnyThread, DefinedClass};
use objc2_core_ml::{MLBatchProvider, MLDictionaryFeatureProvider, MLFeatureProvider};
use objc2_foundation::{NSInteger, NSObject, NSObjectProtocol};

use crate::batch::BatchDataSource;
use crate::error::CoreMLError;
use crate::sys::availability::with_pool;
use crate::sys::feature::build_feature_provider;

pub(crate) struct BatchProviderIvars {
    source: Box<dyn BatchDataSource>,
    first_error: Mutex<Option<CoreMLError>>,
}

define_class!(
    // SAFETY:
    // - `NSObject` has no subclassing requirements.
    // - `RustBatchProvider` does not implement `Drop`.
    #[unsafe(super(NSObject))]
    #[name = "CoreMLRsBatchProvider"]
    #[ivars = BatchProviderIvars]
    pub(crate) struct RustBatchProvider;

    unsafe impl NSObjectProtocol for RustBatchProvider {}

    impl RustBatchProvider {
        #[unsafe(method(count))]
        fn count(&self) -> NSInteger {
            self.ivars().source.len() as NSInteger
        }

        #[unsafe(method(featuresAtIndex:))]
        fn features_at_index(
            &self,
            index: NSInteger,
        ) -> *mut ProtocolObject<dyn MLFeatureProvider> {
            // Build inside a local pool, then autorelease into the *caller's*
            // pool so the returned object stays alive across the ObjC boundary.
            let retained: Retained<ProtocolObject<dyn MLFeatureProvider>> = with_pool(|| {
                let len = self.ivars().source.len();
                let item_res = usize::try_from(index)
                    .ok()
                    .filter(|&i| i < len)
                    .ok_or_else(|| {
                        CoreMLError::InvalidInput(format!(
                            "batch index {index} out of bounds for len {len}"
                        ))
                    })
                    .and_then(|i| self.ivars().source.item(i))
                    .and_then(|map| {
                        build_feature_provider(&map, None).map_err(CoreMLError::Native)
                    });
                match item_res {
                    Ok(provider) => ProtocolObject::from_retained(provider),
                    Err(err) => {
                        if let Ok(mut guard) = self.ivars().first_error.lock() {
                            if guard.is_none() {
                                *guard = Some(err);
                            }
                        }
                        // Never unwind across Objective-C FFI: return an empty provider
                        // so Core ML fails cleanly and the caller reports `take_error()`.
                        let empty = unsafe { MLDictionaryFeatureProvider::new() };
                        ProtocolObject::from_retained(empty)
                    }
                }
            });
            Retained::autorelease_return(retained)
        }
    }
);

// SAFETY: `RustBatchProvider` exposes `count` and `featuresAtIndex:` matching
// the `MLBatchProvider` protocol selectors and signatures above.
unsafe impl MLBatchProvider for RustBatchProvider {}

impl RustBatchProvider {
    pub(crate) fn new(source: Box<dyn BatchDataSource>) -> Retained<Self> {
        let this = Self::alloc().set_ivars(BatchProviderIvars {
            source,
            first_error: Mutex::new(None),
        });
        unsafe { objc2::msg_send![super(this), init] }
    }

    pub(crate) fn take_error(&self) -> Option<CoreMLError> {
        self.ivars().first_error.lock().ok()?.take()
    }
}
