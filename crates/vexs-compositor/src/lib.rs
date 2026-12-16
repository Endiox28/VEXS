//! Real-time `wgpu` GPU compositor for VEXS.
//!
//! Renders a [`vexs_core::Scene`] back-to-front onto an off-screen `Rgba8Unorm`
//! GPU texture suitable for both zero-copy UI preview in `egui-wgpu` and future
//! hardware video encoding.

pub mod compositor;
pub mod error;
pub mod overlay;
pub mod readback;
pub mod texture;

pub use compositor::{
    Compositor, CrossfadeUniforms, CustomFilterUniforms, DrawUniforms, OUTPUT_TEXTURE_FORMAT,
    TransitionState, TransitionUniforms, wrap_user_filter_wgsl, wrap_user_transition_wgsl,
};
pub use error::{CompositorError, Result};
pub use overlay::{RasterizedOverlay, TextRasterConfig, rasterize_frame_rgba, rasterize_text_rgba};
pub use readback::{
    AsyncFrameReadback, ReadbackFrame, ReadbackPixelFormat, ReadbackStats, YuvBufferLayout,
    yuv_buffer_layout,
};
pub use texture::GpuTexture;
