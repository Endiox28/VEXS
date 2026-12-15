//! Error types for `mantis-audio`.

use mantis_core::AudioChannelId;
use thiserror::Error;

/// Result type alias using [`AudioError`].
pub type Result<T> = std::result::Result<T, AudioError>;

/// Errors produced by the audio mixer engine or DSP setup.
#[derive(Debug, Error)]
pub enum AudioError {
    /// Failed to spawn the real-time mixer worker thread.
    #[error("failed to spawn audio mixer thread: {0}")]
    ThreadSpawn(#[from] std::io::Error),

    /// Maximum supported mixer track capacity reached.
    #[error("mixer track capacity exceeded (max {0} tracks)")]
    TrackCapacityExceeded(usize),

    /// Referenced audio track is not registered in the mixer.
    #[error("audio track not found: {0}")]
    TrackNotFound(AudioChannelId),

    /// Lock-free command ring buffer is full.
    #[error("audio mixer command queue full")]
    CommandQueueFull,

    /// Underlying platform audio capture error.
    #[error(transparent)]
    Platform(#[from] mantis_platform::PlatformError),
}
