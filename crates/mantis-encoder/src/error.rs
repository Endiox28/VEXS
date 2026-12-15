//! Error types for `mantis-encoder`.

use std::path::PathBuf;

use thiserror::Error;

/// Result type alias using [`EncoderError`].
pub type Result<T> = std::result::Result<T, EncoderError>;

/// Errors produced during FFmpeg encoder initialization, replay buffering, streaming, or muxing.
#[derive(Debug, Error)]
pub enum EncoderError {
    /// Failed to initialize or invoke FFmpeg libraries.
    #[error("FFmpeg error: {0}")]
    Ffmpeg(#[from] ffmpeg_next::Error),

    /// No usable H.264 video encoder (`h264_nvenc`, `h264_vaapi`, `libx264`) could be opened.
    #[error("no usable H.264 video encoder available: {0}")]
    NoVideoEncoder(String),

    /// No usable AAC audio encoder could be opened.
    #[error("AAC audio encoder unavailable: {0}")]
    NoAudioEncoder(String),

    /// Invalid recording, streaming, or replay configuration.
    #[error("invalid encoder configuration: {0}")]
    InvalidConfig(String),

    /// Replay buffer does not contain a complete keyframe segment yet.
    #[error("replay buffer has no keyframe segment ready yet")]
    ReplayBufferEmpty,

    /// Network streaming connection or muxer initialization failed.
    #[error("streaming error: {0}")]
    StreamConnect(String),

    /// Output directory creation or file I/O failure.
    #[error("output I/O error at {path}: {source}")]
    Io {
        /// File or directory path involved.
        path: PathBuf,
        /// Underlying I/O error.
        #[source]
        source: std::io::Error,
    },

    /// Encoding worker channel disconnected.
    #[error("encoder worker thread stopped unexpectedly")]
    WorkerStopped,
}
