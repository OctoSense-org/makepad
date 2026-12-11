//! OpenHarmony: no native image transport is wired (it would be `OH_NativeBuffer` with
//! VK_OHOS_external_memory), and an app there hosts no other process to share with. Textures
//! asked for as SHARED are refused; nothing is exported or imported.

use super::*;

/// The registry's handle type where no native allocation can be shared.
pub struct Unshared;
impl Unshared {
    pub(super) fn extensions() -> Vec<&'static CStr> { Vec::new() }
    pub(super) fn allocate(_dev: Arc<Device>, _desc: TextureObj) -> Result<Arc<Image>, String> {
        Err("shared textures are not available on OpenHarmony".into())
    }
    pub(super) fn import(_dev: Arc<Device>, _native: Arc<Self>) -> Result<Arc<Image>, String> {
        Err("native images cannot be imported on OpenHarmony".into())
    }
}
