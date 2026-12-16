//! Platform-agnostic video capture traits, pixel formats, and non-blocking frame handoff.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use crate::error::Result;

/// Pixel layout of a captured CPU video frame ready for GPU upload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PixelFormat {
    /// 8-bit RGBA (`wgpu::TextureFormat::Rgba8Unorm`).
    Rgba8,
    /// 8-bit RGBx (`wgpu::TextureFormat::Rgba8Unorm`, alpha forced to `1.0` on GPU).
    Rgbx8,
    /// 8-bit BGRA (`wgpu::TextureFormat::Bgra8Unorm`).
    Bgra8,
    /// 8-bit BGRx (`wgpu::TextureFormat::Bgra8Unorm`, alpha forced to `1.0` on GPU).
    Bgrx8,
}

impl PixelFormat {
    /// Returns `true` when the 4th channel is padding (`x`) and must be treated as opaque `1.0`.
    #[must_use]
    pub const fn is_opaque_x(self) -> bool {
        matches!(self, Self::Rgbx8 | Self::Bgrx8)
    }

    /// Returns `true` when the byte order is BGR/BGRA instead of RGB/RGBA.
    #[must_use]
    pub const fn is_bgra(self) -> bool {
        matches!(self, Self::Bgra8 | Self::Bgrx8)
    }
}

/// A single decoded video frame produced by a [`VideoCaptureSource`].
#[derive(Debug, Clone)]
pub struct VideoFrame {
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Row stride in bytes (at least `width * 4`).
    pub stride_bytes: u32,
    /// Pixel memory format.
    pub format: PixelFormat,
    /// Monotonic capture timestamp in nanoseconds.
    pub timestamp_ns: u64,
    /// Raw pixel payload (`height * stride_bytes` bytes or tightly packed `width * height * 4`).
    pub data: Vec<u8>,
}

/// Real-time capture telemetry updated by the capture worker thread.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CaptureStats {
    /// Measured capture rate in frames per second.
    pub measured_fps: f32,
    /// Active frame width in pixels (`0` before the first frame/format).
    pub width: u32,
    /// Active frame height in pixels (`0` before the first frame/format).
    pub height: u32,
    /// Active pixel/wire format name (e.g. `"MJPEG"`, `"YUYV"`, `"BGRx"`).
    pub format_label: String,
}

/// Lifecycle state of a capture source.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CaptureState {
    /// Portal selection or device initialization is in progress.
    Starting,
    /// Actively delivering frames.
    Active,
    /// Temporarily paused or waiting for new frames.
    Paused,
    /// Cleanly stopped.
    Stopped,
    /// Fatal backend error occurred.
    Error(String),
}

/// Classification of a capturable desktop display or application window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScreenCaptureTargetKind {
    /// Physical monitor / display output.
    Monitor,
    /// Top-level desktop application window.
    Window,
}

/// Metadata describing an available monitor or window target for screen capture.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScreenCaptureTargetInfo {
    /// Target identifier passed via [`ScreenCaptureConfig::restore_token`].
    pub id: String,
    /// Human-readable display or window title.
    pub name: String,
    /// Whether this target represents a monitor or an application window.
    pub kind: ScreenCaptureTargetKind,
    /// Reported target width in pixels (`0` if unknown before stream start).
    pub width: u32,
    /// Reported target height in pixels (`0` if unknown before stream start).
    pub height: u32,
}

/// Metadata describing an available physical camera / capture device.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VideoDeviceInfo {
    /// Zero-based device index.
    pub index: u32,
    /// Human-readable device name.
    pub name: String,
    /// Additional driver or bus description.
    pub description: String,
}

/// Configuration for OS screen/window capture.
#[derive(Debug, Clone, Default)]
pub struct ScreenCaptureConfig {
    /// Optional portal restore token from a previous session.
    pub restore_token: Option<String>,
    /// Whether the OS cursor should be embedded in captured frames.
    pub show_cursor: bool,
    /// Allow selecting monitors/displays.
    pub allow_monitors: bool,
    /// Allow selecting application windows.
    pub allow_windows: bool,
}

/// Configuration for local webcam capture.
#[derive(Debug, Clone)]
pub struct WebcamCaptureConfig {
    /// Device index discovered via [`crate::list_webcams`].
    pub device_index: u32,
    /// Preferred capture width in pixels.
    pub preferred_width: u32,
    /// Preferred capture height in pixels.
    pub preferred_height: u32,
    /// Preferred capture frame rate.
    pub preferred_fps: u32,
}

/// OS-independent trait implemented by all live video capture backends.
pub trait VideoCaptureSource: Send {
    /// Starts asynchronous capture on a background thread.
    fn start(&mut self) -> Result<()>;

    /// Stops capture and joins/signals background resources.
    fn stop(&mut self);

    /// Returns the current lifecycle state.
    fn state(&self) -> CaptureState;

    /// Non-blocking poll returning the newest available frame, if any.
    fn try_recv_frame(&mut self) -> Option<VideoFrame>;

    /// Returns a buffer back to the source pool to avoid repeated allocations.
    fn recycle_frame_buffer(&mut self, _buffer: Vec<u8>) {}

    /// Returns the updated portal restore token if the backend supports persistence.
    fn restore_token(&self) -> Option<String> {
        None
    }

    /// Returns real-time capture statistics (FPS, active resolution, wire format).
    fn stats(&self) -> CaptureStats {
        CaptureStats::default()
    }

    /// Returns a human-readable label for diagnostics and UI.
    fn label(&self) -> &str;
}

const MAX_MAILBOX_POOL_BUFFERS: usize = 4;

/// Non-blocking single-slot mailbox keeping only the freshest [`VideoFrame`].
///
/// Overwrites stale frames instead of queueing so compositor latency stays bounded to 1 frame.
/// Recycles backing `Vec<u8>` allocations without zero-filling steady-state buffers.
#[derive(Debug, Clone, Default)]
pub struct LatestFrameMailbox {
    inner: Arc<Mutex<MailboxInner>>,
}

#[derive(Debug, Default)]
struct MailboxInner {
    latest: Option<VideoFrame>,
    recycled: Vec<Vec<u8>>,
}

impl LatestFrameMailbox {
    /// Creates an empty mailbox.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Takes a recycled buffer sized to `required_len` without unnecessary zero-fills.
    #[must_use]
    pub fn take_scratch(&self, required_len: usize) -> Vec<u8> {
        let mut buf = self
            .inner
            .lock()
            .ok()
            .and_then(|mut guard| guard.recycled.pop())
            .unwrap_or_default();
        if buf.len() != required_len {
            buf.resize(required_len, 0);
        }
        buf
    }

    /// Publishes a new frame, recycling any unconsumed previous frame buffer.
    pub fn publish(&self, frame: VideoFrame) {
        if let Ok(mut guard) = self.inner.lock()
            && let Some(old) = guard.latest.replace(frame)
            && guard.recycled.len() < MAX_MAILBOX_POOL_BUFFERS
        {
            guard.recycled.push(old.data);
        }
    }

    /// Non-blocking fetch of the latest frame for the UI/compositor thread.
    #[must_use]
    pub fn try_take(&self) -> Option<VideoFrame> {
        self.inner
            .try_lock()
            .ok()
            .and_then(|mut guard| guard.latest.take())
    }

    /// Returns a consumed frame buffer to the producer pool while keeping its length/capacity.
    pub fn recycle(&self, buffer: Vec<u8>) {
        if buffer.capacity() == 0 {
            return;
        }
        if let Ok(mut guard) = self.inner.try_lock()
            && guard.recycled.len() < MAX_MAILBOX_POOL_BUFFERS
        {
            guard.recycled.push(buffer);
        }
    }
}

/// Lock-free atomic telemetry store shared between capture worker threads and the UI thread.
#[derive(Debug, Default)]
pub(crate) struct AtomicCaptureStats {
    fps_tenths: AtomicU32,
    width: AtomicU32,
    height: AtomicU32,
    format_label: Mutex<String>,
}

impl AtomicCaptureStats {
    pub(crate) fn set_stream_format(&self, width: u32, height: u32, label: String) {
        self.width.store(width, Ordering::Relaxed);
        self.height.store(height, Ordering::Relaxed);
        if let Ok(mut guard) = self.format_label.lock() {
            *guard = label;
        }
    }

    pub(crate) fn set_fps(&self, fps: f32) {
        let tenths = (fps.max(0.0) * 10.0).round() as u32;
        self.fps_tenths.store(tenths, Ordering::Relaxed);
    }

    pub(crate) fn snapshot(&self) -> CaptureStats {
        let format_label = self
            .format_label
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default();
        CaptureStats {
            measured_fps: self.fps_tenths.load(Ordering::Relaxed) as f32 / 10.0,
            width: self.width.load(Ordering::Relaxed),
            height: self.height.load(Ordering::Relaxed),
            format_label,
        }
    }
}
