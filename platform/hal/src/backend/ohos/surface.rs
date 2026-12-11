use super::shell::{lock, Shared};
use super::sys;
use crate::backend::android::state;
use crate::backend::vulkan::surface::{NativeSurface, SurfaceState, VkSurfaceSource};
use crate::Id;
use makepad_vulkan::{vk, Instance};
use std::{ffi::CStr, sync::Arc};

/// Each lease owns a reference to the XComponent's `OHNativeWindow`, the registry's current
/// window too. Replacing the registry's never drops the one a Vulkan surface still presents
/// into.
pub(super) struct Window(pub usize);
impl Window {
    /// # Safety
    /// `window` is the live `OHNativeWindow` an XComponent callback handed over.
    pub unsafe fn lease(window: *mut std::ffi::c_void) -> Self {
        sys::OH_NativeWindow_NativeObjectReference(window);
        Self(window as usize)
    }
}
impl Clone for Window {
    fn clone(&self) -> Self {
        // SAFETY: this lease holds a reference, so the window is alive to take another.
        unsafe { sys::OH_NativeWindow_NativeObjectReference(self.0 as _); }
        Self(self.0)
    }
}
impl Drop for Window {
    fn drop(&mut self) {
        // SAFETY: gives back the one reference this lease took.
        unsafe { sys::OH_NativeWindow_NativeObjectUnreference(self.0 as _); }
    }
}

#[derive(Default)]
pub(super) struct Registry {
    pub host: Option<Id>,
    pub state: state::SurfaceState,
    pub window: Option<Window>,
}

/// The Vulkan core's view of the XComponent's surface: a `VK_OHOS_surface` on a lease of its
/// `OHNativeWindow`, made again for each surface the XComponent creates.
pub struct OhosSurfaces;
impl VkSurfaceSource for OhosSurfaces {
    fn instance_extensions(&self) -> Vec<&'static CStr> { vec![vk::OHOS_SURFACE_NAME] }
    fn state(&mut self, sid: u32, id: Id, _: [u32; 2]) -> SurfaceState {
        let r = lock(&Shared::global().registry);
        if sid != crate::session::HOST || r.host != Some(id) { return SurfaceState::Lost; }
        match r.state.status() {
            state::SurfaceStatus::Lost => SurfaceState::Lost,
            state::SurfaceStatus::Native { generation, size } => SurfaceState::Native { generation, size },
        }
    }
    unsafe fn create(&mut self, instance: &Instance, sid: u32, id: Id) -> Result<NativeSurface, String> {
        let lease = {
            let r = lock(&Shared::global().registry);
            if sid != crate::session::HOST || r.host != Some(id) { return Err("unknown OpenHarmony host window".into()); }
            r.window.clone().ok_or("the XComponent has no surface")?
        };
        // a loader that lists the extension and has no entry for its call would otherwise panic
        if instance.table.create_surface_ohos.is_none() { return Err("vkCreateSurfaceOHOS is unavailable".into()); }
        let handle = instance.create_surface_ohos(&vk::SurfaceCreateInfoOHOS::default().window(lease.0 as _), None)
            .map_err(|e| format!("vkCreateSurfaceOHOS: {e:?}"))?;
        Ok(NativeSurface { handle, keep: Arc::new(lease) })
    }
}
