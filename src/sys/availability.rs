use objc2::rc::autoreleasepool;

/// Wraps a Core ML / Objective-C call in an autorelease pool.
pub(crate) fn with_pool<T>(f: impl FnOnce() -> T) -> T {
    autoreleasepool(|_pool| f())
}

pub(crate) fn macos_12_0() -> bool {
    objc2::available!(macos = 12.0)
}

pub(crate) fn macos_13() -> bool {
    objc2::available!(macos = 13.0)
}

pub(crate) fn macos_14() -> bool {
    objc2::available!(macos = 14.0)
}

pub(crate) fn macos_14_4() -> bool {
    objc2::available!(macos = 14.4)
}

pub(crate) fn macos_15() -> bool {
    objc2::available!(macos = 15.0)
}

pub(crate) fn macos_26() -> bool {
    objc2::available!(macos = 26.0)
}

/// Returns the host macOS build version (e.g. `"25D771280a"`) or OS version string
/// for keying compiled-model caches across OS updates.
#[cfg(feature = "cache")]
pub(crate) fn os_build_version() -> String {
    use objc2_foundation::NSProcessInfo;
    with_pool(|| {
        let info = NSProcessInfo::processInfo();
        let ver = info.operatingSystemVersion();
        format!(
            "{}.{}.{}-{}",
            ver.majorVersion,
            ver.minorVersion,
            ver.patchVersion,
            info.operatingSystemVersionString()
        )
    })
}
