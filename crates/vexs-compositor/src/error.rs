//! Error types for `vexs-compositor`.

use std::path::PathBuf;

use thiserror::Error;

/// Result type alias using [`CompositorError`].
pub type Result<T> = std::result::Result<T, CompositorError>;

/// Errors produced during GPU texture loading or scene compositing.
#[derive(Debug, Error)]
pub enum CompositorError {
    /// Failed to read an image file from disk.
    #[error("failed to read image file {path}: {source}")]
    Io {
        /// Path that failed to load.
        path: PathBuf,
        /// Underlying I/O error.
        #[source]
        source: std::io::Error,
    },

    /// Failed to decode image pixel data.
    #[error("failed to decode image {path}: {source}")]
    ImageDecode {
        /// Path of the corrupted or unsupported image.
        path: PathBuf,
        /// Underlying decoder error.
        #[source]
        source: image::ImageError,
    },

    /// Attempted to create a texture or render target with zero dimensions.
    #[error("invalid GPU surface dimensions: {width}x{height}")]
    InvalidDimensions {
        /// Width in pixels.
        width: u32,
        /// Height in pixels.
        height: u32,
    },

    /// Raw pixel buffer length did not match `width * height * 4`.
    #[error("RGBA buffer length mismatch: expected {expected} bytes, got {actual}")]
    BufferSizeMismatch {
        /// Expected byte count.
        expected: usize,
        /// Actual byte count.
        actual: usize,
    },

    /// Custom WGSL shader failed validation or compilation.
    #[error("WGSL shader validation failed: {0}")]
    ShaderValidation(String),

    /// Propagated error from `vexs-core`.
    #[error(transparent)]
    Core(#[from] vexs_core::CoreError),
}
