//! Core data model and configuration persistence for MantisStudio.
//!
//! This crate is platform-agnostic and defines scenes, sources, 2D transforms,
//! transitions, audio mixer configuration, and TOML serialization.

pub mod error;
pub mod history;
pub mod id;
pub mod project;
pub mod scene;
pub mod transform;

pub use error::{CoreError, Result};
pub use history::{CommandHistory, MAX_HISTORY_LEN};
pub use id::{AudioChannelId, SceneId, SourceId};
pub use project::{
    AudioChannelConfig, AudioMixerConfig, AudioSourceKind, CanvasConfig, ChapterMarker,
    EncodingPreset, MAX_REPLAY_DURATION_SECS, MIN_REPLAY_DURATION_SECS, RecordingConfig,
    RecordingContainer, ReplayBufferConfig, StreamConfig, StreamProtocol, StudioProject,
    TransitionConfig, TransitionKind, UiMode, VideoEncoderPreference,
};
pub use scene::{Scene, SceneItem, ScreenCaptureTarget, SourceKind, VideoFilter};
pub use transform::{CanvasRect, CropRect, Transform2D};
