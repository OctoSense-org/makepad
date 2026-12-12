//! OpenHarmony's ability and its XComponent are ArkTS's; what they report arrives through
//! Node-API and the XComponent's native callbacks, which never enter the HAL's world lock.
//! The system refuses memory an app wrote and then makes executable, so an app here is always
//! compiled ahead (`standalone`): there is no makepad run host on this system.
//!
//! Frames go through the Vulkan core onto a `VK_OHOS_surface` of the XComponent's window
//! (`surface`). A GLES route would need a phone GLES core, which this line does not have.
pub mod sys;
mod shell;
mod surface;
pub mod napi;
mod ime;
pub mod socket;
pub mod assets;
pub mod media;
pub mod standalone;

pub use shell::{OhosBackend, OhosParams};
pub use surface::OhosSurfaces;
pub use napi::frame_requests_held;
pub(crate) use napi::surface_presented;
