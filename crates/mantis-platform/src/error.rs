//! Error types for `mantis-platform`.

use thiserror::Error;

/// Result type alias using [`PlatformError`].
pub type Result<T> = std::result::Result<T, PlatformError>;

/// Errors produced by OS-level video and audio capture backends.
#[derive(Debug, Error)]
pub enum PlatformError {
    /// XDG Desktop Portal session or source selection failed or was cancelled.
    #[error("desktop portal error: {0}")]
    Portal(String),

    /// PipeWire daemon connection or stream negotiation error.
    #[error("PipeWire error: {0}")]
    PipeWire(String),

    /// Webcam / V4L2 device error.
    #[error("webcam error: {0}")]
    Webcam(String),

    /// Requested capture device could not be found.
    #[error("capture device not found: {0}")]
    DeviceNotFound(String),

    /// Current operating system is not supported by this backend.
    #[error("unsupported platform: {0}")]
    UnsupportedPlatform(&'static str),

    /// Failed to spawn or communicate with a background capture thread.
    #[error("background capture thread error: {0}")]
    Thread(#[from] std::io::Error),
}
