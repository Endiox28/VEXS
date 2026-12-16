//! Project root model, canvas configuration, transitions, audio config, and TOML I/O.

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::{CoreError, Result};
use crate::id::{AudioChannelId, SceneId, SourceId};
use crate::macros::MacroSequence;
use crate::scene::{Scene, SourceKind};

/// Current configuration schema version.
pub const PROJECT_SCHEMA_VERSION: u32 = 1;

/// Video output canvas resolution, frame rate, and clear color.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CanvasConfig {
    /// Canvas width in pixels (e.g. 1920).
    pub width: u32,
    /// Canvas height in pixels (e.g. 1080).
    pub height: u32,
    /// Frame rate numerator (e.g. 60).
    pub fps_num: u32,
    /// Frame rate denominator (e.g. 1).
    pub fps_den: u32,
    /// Clear background color `[r, g, b, a]` in `[0.0, 1.0]`.
    pub background_color: [f32; 4],
}

impl Default for CanvasConfig {
    fn default() -> Self {
        Self {
            width: 1920,
            height: 1080,
            fps_num: 60,
            fps_den: 1,
            background_color: [0.04, 0.04, 0.05, 1.0],
        }
    }
}

impl CanvasConfig {
    /// Validates dimensions, framerate, and background color.
    pub fn validate(&self) -> Result<()> {
        if self.width == 0 || self.height == 0 {
            return Err(CoreError::InvalidCanvas(format!(
                "canvas dimensions must be > 0, got {}x{}",
                self.width, self.height
            )));
        }
        if self.fps_num == 0 || self.fps_den == 0 {
            return Err(CoreError::InvalidCanvas(format!(
                "canvas fps fraction must be > 0, got {}/{}",
                self.fps_num, self.fps_den
            )));
        }
        for channel in self.background_color {
            if !channel.is_finite() || !(0.0..=1.0).contains(&channel) {
                return Err(CoreError::InvalidCanvas(format!(
                    "background_color channel must be finite and in [0.0, 1.0], got {channel}"
                )));
            }
        }
        Ok(())
    }

    /// Returns the canvas aspect ratio (`width / height`).
    #[must_use]
    pub fn aspect_ratio(&self) -> f32 {
        self.width as f32 / (self.height.max(1)) as f32
    }
}

/// Easing curve applied to scene transition progress `t ∈ [0.0, 1.0]`.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum TransitionEasing {
    /// Constant velocity `t`.
    Linear,
    /// Smooth ease-in-out (`t² (3 - 2t)`).
    #[default]
    EaseInOut,
    /// Custom CSS-style cubic Bézier curve `(x1, y1, x2, y2)` with `x1, x2 ∈ [0.0, 1.0]`.
    CubicBezier {
        /// First control point X.
        x1: f32,
        /// First control point Y.
        y1: f32,
        /// Second control point X.
        x2: f32,
        /// Second control point Y.
        y2: f32,
    },
}

impl TransitionEasing {
    /// Evaluates the eased progression value in `[0.0, 1.0]` for normalized `t ∈ [0.0, 1.0]`.
    #[must_use]
    pub fn evaluate(&self, t: f32) -> f32 {
        let t = t.clamp(0.0, 1.0);
        match *self {
            Self::Linear => t,
            Self::EaseInOut => t * t * (3.0 - 2.0 * t),
            Self::CubicBezier { x1, y1, x2, y2 } => {
                let x1 = x1.clamp(0.0, 1.0);
                let x2 = x2.clamp(0.0, 1.0);
                // Binary search for curve parameter u where cubic_x(u) ≈ t, then evaluate cubic_y(u).
                let mut lo = 0.0_f32;
                let mut hi = 1.0_f32;
                for _ in 0..16 {
                    let mid = 0.5 * (lo + hi);
                    let x = cubic_bezier_1d(mid, x1, x2);
                    if x < t {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                let u = 0.5 * (lo + hi);
                cubic_bezier_1d(u, y1, y2).clamp(0.0, 1.25)
            }
        }
    }

    /// Concise French label for UI display.
    #[must_use]
    pub const fn display_name(&self) -> &'static str {
        match self {
            Self::Linear => "Linéaire",
            Self::EaseInOut => "EaseInOut",
            Self::CubicBezier { .. } => "CubicBezier",
        }
    }
}

fn cubic_bezier_1d(u: f32, p1: f32, p2: f32) -> f32 {
    let inv = 1.0 - u;
    3.0 * inv * inv * u * p1 + 3.0 * inv * u * u * p2 + u * u * u
}

/// Direction for [`TransitionKind::Slide`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SlideDirection {
    /// Incoming scene slides in from right toward left.
    #[default]
    Left,
    /// Incoming scene slides in from left toward right.
    Right,
    /// Incoming scene slides in from bottom upward.
    Up,
    /// Incoming scene slides in from top downward.
    Down,
}

impl SlideDirection {
    /// All four cardinal slide directions.
    pub const ALL: [Self; 4] = [Self::Left, Self::Right, Self::Up, Self::Down];

    /// French display name.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Left => "Gauche",
            Self::Right => "Droite",
            Self::Up => "Haut",
            Self::Down => "Bas",
        }
    }
}

/// Supported scene transition types (built-in presets + hot-reloadable `.wgsl`).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum TransitionKind {
    /// Immediate cut with zero duration.
    Cut,
    /// Smooth alpha crossfade (`Fade`) between outgoing and incoming scenes.
    #[default]
    Crossfade,
    /// Smooth 4-direction slide revealing the incoming scene.
    Slide {
        /// Slide motion direction.
        #[serde(default)]
        direction: SlideDirection,
    },
    /// Directional wipe with adjustable angle and soft edge feathering.
    Wipe {
        /// Wipe direction angle in degrees (`0.0..=360.0`).
        #[serde(default)]
        angle_deg: f32,
        /// Edge feathering width in normalized UV (`0.005..=0.5`).
        #[serde(default = "default_wipe_softness")]
        softness: f32,
    },
    /// Dynamic zoom + slight rotation swirl transition.
    ZoomRotate,
    /// Black-and-white luminance matte mask transition (`mask_path` optional).
    LumaMatte {
        /// Optional grayscale PNG/JPEG mask path (`None` falls back to built-in radial gradient).
        #[serde(default)]
        mask_path: Option<PathBuf>,
        /// Edge feathering softness (`0.005..=0.5`).
        #[serde(default = "default_wipe_softness")]
        softness: f32,
    },
    /// User-supplied external `.wgsl` fragment shader loaded from `~/.config/vexs/transitions/`.
    CustomShader {
        /// Path to the `.wgsl` transition shader file.
        #[serde(default)]
        shader_path: Option<PathBuf>,
    },
}

impl TransitionKind {
    /// Human-readable French name for UI selection.
    #[must_use]
    pub const fn display_name(&self) -> &'static str {
        match self {
            Self::Cut => "Cut (Coupure)",
            Self::Crossfade => "Fade (Fondu)",
            Self::Slide { .. } => "Slide (Glissement)",
            Self::Wipe { .. } => "Wipe (Volet)",
            Self::ZoomRotate => "ZoomRotate",
            Self::LumaMatte { .. } => "LumaMatte",
            Self::CustomShader { .. } => "Shader .wgsl",
        }
    }
}

const fn default_wipe_softness() -> f32 {
    0.08
}

const fn default_transition_intensity() -> f32 {
    1.0
}

const fn default_transition_color() -> [f32; 4] {
    [0.2, 0.85, 0.65, 1.0]
}

const fn default_transition_duration() -> u32 {
    350
}

/// Active transition configuration used when switching scenes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TransitionConfig {
    /// Transition effect kind.
    pub kind: TransitionKind,
    /// Transition duration in milliseconds (ignored for [`TransitionKind::Cut`]).
    #[serde(default = "default_transition_duration")]
    pub duration_ms: u32,
    /// Progression easing curve (`Linear`, `EaseInOut`, or `CubicBezier`).
    pub easing: TransitionEasing,
    /// Custom/shader intensity parameter (`0.0..=4.0`).
    #[serde(default = "default_transition_intensity")]
    pub intensity: f32,
    /// Custom/shader angle parameter in degrees (`0.0..=360.0`).
    #[serde(default)]
    pub angle_deg: f32,
    /// Custom/shader RGBA tint/accent color.
    #[serde(default = "default_transition_color")]
    pub color: [f32; 4],
}

impl Default for TransitionConfig {
    fn default() -> Self {
        Self {
            kind: TransitionKind::Crossfade,
            duration_ms: default_transition_duration(),
            easing: TransitionEasing::EaseInOut,
            intensity: default_transition_intensity(),
            angle_deg: 0.0,
            color: default_transition_color(),
        }
    }
}

impl TransitionConfig {
    /// Validates transition shader parameters and easing curve bounds.
    pub fn validate(&self) -> Result<()> {
        if !self.intensity.is_finite() || !self.angle_deg.is_finite() {
            return Err(CoreError::InvalidConfig(
                "transition intensity and angle_deg must be finite".to_owned(),
            ));
        }
        for c in self.color {
            if !c.is_finite() || !(0.0..=1.0).contains(&c) {
                return Err(CoreError::InvalidConfig(format!(
                    "transition color channel must be in [0.0, 1.0], got {c}"
                )));
            }
        }
        if let TransitionEasing::CubicBezier { x1, y1, x2, y2 } = self.easing
            && (!x1.is_finite()
                || !y1.is_finite()
                || !x2.is_finite()
                || !y2.is_finite()
                || !(0.0..=1.0).contains(&x1)
                || !(0.0..=1.0).contains(&x2))
        {
            return Err(CoreError::InvalidConfig(
                "cubic bezier x1/x2 must be in [0.0, 1.0]".to_owned(),
            ));
        }
        Ok(())
    }

    /// Returns `~/.config/vexs/transitions` on Linux where custom `.wgsl` transitions live.
    #[must_use]
    pub fn custom_transitions_dir() -> Option<PathBuf> {
        dirs::config_dir().map(|dir| dir.join("vexs").join("transitions"))
    }

    /// Enumerates sorted `.wgsl` custom transition files in [`Self::custom_transitions_dir`].
    #[must_use]
    pub fn discover_custom_transition_shaders() -> Vec<PathBuf> {
        let Some(dir) = Self::custom_transitions_dir() else {
            return Vec::new();
        };
        let Ok(entries) = fs::read_dir(dir) else {
            return Vec::new();
        };
        let mut found: Vec<PathBuf> = entries
            .filter_map(|e| e.ok().map(|de| de.path()))
            .filter(|p| {
                p.is_file()
                    && p.extension()
                        .and_then(|ext| ext.to_str())
                        .is_some_and(|ext| ext.eq_ignore_ascii_case("wgsl"))
            })
            .collect();
        found.sort();
        found
    }
}

/// Capture target for an audio mixer strip.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AudioSourceKind {
    /// System desktop audio monitor (default sink monitor unless `device_node` is set).
    #[default]
    DesktopMonitor,
    /// Microphone or line-in input (default source unless `device_node` is set).
    Microphone {
        /// Optional PipeWire/OS node name (`None` = system default input).
        #[serde(default)]
        device_node: Option<String>,
    },
    /// Specific PipeWire sink monitor node.
    OutputMonitorNode {
        /// PipeWire sink `node.name` to monitor.
        device_node: String,
    },
    /// Targeted audio capture from a specific application stream.
    Application {
        /// Application name or PipeWire `application.name` / `node.name`.
        target_app: String,
    },
    /// Audio track decoded directly from a [`SourceKind::MediaFile`] scene source.
    MediaSource {
        /// Identifier of the [`crate::SceneItem`] producing media audio.
        source_id: SourceId,
    },
}

/// Configuration for a single audio mixer strip.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AudioChannelConfig {
    /// Unique identifier of this channel.
    pub id: AudioChannelId,
    /// Human-readable channel name (e.g. "Desktop Audio", "Mic/Aux").
    pub name: String,
    /// Underlying OS audio capture source kind.
    pub source_kind: AudioSourceKind,
    /// Channel gain in decibels (`-60.0` to `+12.0`).
    pub gain_db: f32,
    /// Whether the channel is muted.
    pub muted: bool,
    /// Enables the real-time noise gate on this track.
    pub noise_gate_enabled: bool,
    /// Noise gate opening/closing threshold in dBFS (e.g. `-45.0`).
    pub noise_gate_threshold_db: f32,
    /// Noise gate release duration in milliseconds (e.g. `120.0`).
    pub noise_gate_release_ms: f32,
    /// Enables `nnnoiseless` RNNoise neural speech denoising on this track.
    pub rnnoise_enabled: bool,
    /// Enables the dynamic range compressor on this track.
    pub compressor_enabled: bool,
    /// Compressor threshold in dBFS (`-60.0` to `0.0`).
    pub compressor_threshold_db: f32,
    /// Compressor compression ratio (`1.0` to `20.0`).
    pub compressor_ratio: f32,
    /// Compressor attack time in milliseconds (`0.5` to `200.0`).
    pub compressor_attack_ms: f32,
    /// Compressor release time in milliseconds (`10.0` to `1000.0`).
    pub compressor_release_ms: f32,
    /// Enables sidechain ducking attenuating this track when a trigger track speaks.
    pub ducking_enabled: bool,
    /// Optional explicit sidechain trigger channel (`None` auto-monitors active microphones).
    pub ducking_source_id: Option<AudioChannelId>,
    /// Trigger level in dBFS above which ducking activates.
    pub ducking_threshold_db: f32,
    /// Target attenuation in dB applied when ducking is triggered (`-36.0` to `0.0`).
    pub ducking_amount_db: f32,
    /// Enables the soft anti-clipping limiter on this track.
    pub limiter_enabled: bool,
}

impl Default for AudioChannelConfig {
    fn default() -> Self {
        Self::new("Audio Track")
    }
}

impl AudioChannelConfig {
    /// Creates a new unmuted desktop monitor channel at unity gain (`0.0 dB`).
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self::with_source(name, AudioSourceKind::DesktopMonitor)
    }

    /// Creates a new unmuted audio channel for the given [`AudioSourceKind`].
    #[must_use]
    pub fn with_source(name: impl Into<String>, source_kind: AudioSourceKind) -> Self {
        let is_mic = matches!(source_kind, AudioSourceKind::Microphone { .. });
        Self {
            id: AudioChannelId::new(),
            name: name.into(),
            source_kind,
            gain_db: 0.0,
            muted: false,
            noise_gate_enabled: is_mic,
            noise_gate_threshold_db: -45.0,
            noise_gate_release_ms: 120.0,
            rnnoise_enabled: false,
            compressor_enabled: false,
            compressor_threshold_db: -18.0,
            compressor_ratio: 4.0,
            compressor_attack_ms: 10.0,
            compressor_release_ms: 120.0,
            ducking_enabled: false,
            ducking_source_id: None,
            ducking_threshold_db: -32.0,
            ducking_amount_db: -12.0,
            limiter_enabled: true,
        }
    }
}

/// Audio mixer configuration persisted with the project.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AudioMixerConfig {
    /// Sample rate in Hz (default `48000`).
    pub sample_rate: u32,
    /// Configured mixer channels.
    pub channels: Vec<AudioChannelConfig>,
}

impl Default for AudioMixerConfig {
    fn default() -> Self {
        Self {
            sample_rate: 48_000,
            channels: vec![
                AudioChannelConfig::with_source("Audio Bureau", AudioSourceKind::DesktopMonitor),
                AudioChannelConfig::with_source(
                    "Microphone",
                    AudioSourceKind::Microphone { device_node: None },
                ),
            ],
        }
    }
}

impl AudioMixerConfig {
    /// Validates audio sample rate and channel configurations.
    pub fn validate(&self) -> Result<()> {
        if self.sample_rate == 0 {
            return Err(CoreError::InvalidConfig(
                "audio sample_rate must be > 0".to_owned(),
            ));
        }
        let mut seen = HashSet::with_capacity(self.channels.len());
        for channel in &self.channels {
            if !seen.insert(channel.id) {
                return Err(CoreError::DuplicateId(channel.id.to_string()));
            }
            if channel.name.trim().is_empty() {
                return Err(CoreError::InvalidConfig(format!(
                    "audio channel {} cannot have an empty name",
                    channel.id
                )));
            }
            if !channel.gain_db.is_finite()
                || !channel.noise_gate_threshold_db.is_finite()
                || !channel.noise_gate_release_ms.is_finite()
                || channel.noise_gate_release_ms < 0.0
                || !channel.compressor_threshold_db.is_finite()
                || !channel.compressor_ratio.is_finite()
                || channel.compressor_ratio < 1.0
                || !channel.compressor_attack_ms.is_finite()
                || channel.compressor_attack_ms <= 0.0
                || !channel.compressor_release_ms.is_finite()
                || channel.compressor_release_ms <= 0.0
                || !channel.ducking_threshold_db.is_finite()
                || !channel.ducking_amount_db.is_finite()
            {
                return Err(CoreError::InvalidConfig(format!(
                    "audio channel {} has invalid DSP parameters",
                    channel.id
                )));
            }
        }
        Ok(())
    }
}

/// Output container format for local recordings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecordingContainer {
    /// Matroska (`.mkv`) — resilient to interrupted writes.
    #[default]
    Mkv,
    /// MPEG-4 Part 14 (`.mp4`).
    Mp4,
}

impl RecordingContainer {
    /// File extension without leading dot.
    #[must_use]
    pub const fn extension(self) -> &'static str {
        match self {
            Self::Mkv => "mkv",
            Self::Mp4 => "mp4",
        }
    }
}

/// Preferred video encoder backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VideoEncoderPreference {
    /// Automatic selection (hardware GPU encoder first, then `libx264`).
    #[default]
    Auto,
    /// NVIDIA NVENC H.264 (`h264_nvenc`).
    Nvenc,
    /// NVIDIA NVENC HEVC (`hevc_nvenc`).
    HevcNvenc,
    /// Windows Media Foundation hardware H.264 (`h264_mf`).
    MediaFoundation,
    /// Linux VA-API (`h264_vaapi`).
    Vaapi,
    /// Software x264 (`libx264`).
    SoftwareX264,
}

/// Local recording settings persisted with the project.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct RecordingConfig {
    /// Directory where recordings are written.
    pub output_dir: PathBuf,
    /// Container format (`mkv` or `mp4`).
    pub container: RecordingContainer,
    /// Target video bitrate in kbps.
    pub video_bitrate_kbps: u32,
    /// Target AAC audio bitrate in kbps.
    pub audio_bitrate_kbps: u32,
    /// Encoder backend preference.
    pub encoder_preference: VideoEncoderPreference,
    /// Record per-track isolated audio streams alongside the main mix (MKV recommended).
    pub multitrack_audio: bool,
}

impl Default for RecordingConfig {
    fn default() -> Self {
        let output_dir = dirs::video_dir()
            .or_else(|| dirs::home_dir().map(|h| h.join("Videos")))
            .unwrap_or_else(|| PathBuf::from("."))
            .join("VEXS");
        Self {
            output_dir,
            container: RecordingContainer::Mkv,
            video_bitrate_kbps: 8_000,
            audio_bitrate_kbps: 192,
            encoder_preference: VideoEncoderPreference::Auto,
            multitrack_audio: false,
        }
    }
}

impl RecordingConfig {
    /// Validates recording bitrate settings.
    pub fn validate(&self) -> Result<()> {
        if self.video_bitrate_kbps == 0 || self.audio_bitrate_kbps == 0 {
            return Err(CoreError::InvalidConfig(
                "recording video and audio bitrates must be > 0".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Minimum allowed Replay Buffer window in seconds.
pub const MIN_REPLAY_DURATION_SECS: u32 = 15;
/// Maximum allowed Replay Buffer window in seconds (5 minutes).
pub const MAX_REPLAY_DURATION_SECS: u32 = 300;

/// Configuration for the in-memory encoded packet Replay Buffer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ReplayBufferConfig {
    /// Rolling buffer window in seconds (`15` to `300`).
    pub duration_secs: u32,
    /// Global hotkey string used to save the replay buffer to disk.
    pub save_hotkey: String,
}

impl Default for ReplayBufferConfig {
    fn default() -> Self {
        Self {
            duration_secs: 30,
            save_hotkey: "Ctrl+Shift+R".to_owned(),
        }
    }
}

impl ReplayBufferConfig {
    /// Validates that `duration_secs` lies within `[15, 300]` seconds.
    pub fn validate(&self) -> Result<()> {
        if !(MIN_REPLAY_DURATION_SECS..=MAX_REPLAY_DURATION_SECS).contains(&self.duration_secs) {
            return Err(CoreError::InvalidConfig(format!(
                "replay buffer duration must be between {MIN_REPLAY_DURATION_SECS} and {MAX_REPLAY_DURATION_SECS} seconds, got {}",
                self.duration_secs
            )));
        }
        Ok(())
    }
}

/// Supported live streaming transport protocols.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StreamProtocol {
    /// Real-Time Messaging Protocol (`rtmp://`, FLV container).
    #[default]
    Rtmp,
    /// RTMP over TLS (`rtmps://`, FLV container).
    Rtmps,
    /// Secure Reliable Transport (`srt://`, MPEG-TS container).
    Srt,
}

impl StreamProtocol {
    /// FFmpeg muxer format short name.
    #[must_use]
    pub const fn muxer_format(self) -> &'static str {
        match self {
            Self::Rtmp | Self::Rtmps => "flv",
            Self::Srt => "mpegts",
        }
    }

    /// Display label for UI selectors.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Rtmp => "RTMP (FLV)",
            Self::Rtmps => "RTMPS (FLV)",
            Self::Srt => "SRT (MPEG-TS)",
        }
    }
}

/// Live network streaming configuration persisted with the project.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct StreamConfig {
    /// Streaming protocol (`rtmp`, `rtmps`, or `srt`).
    pub protocol: StreamProtocol,
    /// Server ingest URL (e.g. `rtmp://live.twitch.tv/app` or `srt://host:9000`).
    pub server_url: String,
    /// Secret stream key or SRT stream ID (masked in UI).
    pub stream_key: String,
    /// Target video bitrate in kbps.
    pub video_bitrate_kbps: u32,
    /// Target AAC audio bitrate in kbps.
    pub audio_bitrate_kbps: u32,
    /// Encoder preference when streaming starts without an already-open session.
    pub encoder_preference: VideoEncoderPreference,
}

impl Default for StreamConfig {
    fn default() -> Self {
        Self {
            protocol: StreamProtocol::Rtmp,
            server_url: "rtmp://localhost/live".to_owned(),
            stream_key: String::new(),
            video_bitrate_kbps: 6_000,
            audio_bitrate_kbps: 160,
            encoder_preference: VideoEncoderPreference::Auto,
        }
    }
}

impl StreamConfig {
    /// Validates streaming bitrates.
    pub fn validate(&self) -> Result<()> {
        if self.video_bitrate_kbps == 0 || self.audio_bitrate_kbps == 0 {
            return Err(CoreError::InvalidConfig(
                "streaming video and audio bitrates must be > 0".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Ready-to-use output presets configuring canvas resolution, framerate, and bitrates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EncodingPreset {
    /// Compact 720p60 profile tuned for Discord clips and replay sharing.
    DiscordClip720p60,
    /// Standard 1080p60 live streaming profile at 6000 kbps.
    Streaming1080p60,
    /// High-bitrate 1080p60 local MKV recording profile (18000 kbps).
    HighQualityRecording,
}

impl EncodingPreset {
    /// All presets in UI presentation order.
    pub const ALL: [Self; 3] = [
        Self::DiscordClip720p60,
        Self::Streaming1080p60,
        Self::HighQualityRecording,
    ];

    /// Localized French label shown in Settings.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::DiscordClip720p60 => "Discord Clip (720p60, débit optimisé)",
            Self::Streaming1080p60 => "Streaming 1080p60 (6000 kbps)",
            Self::HighQualityRecording => "Enregistrement Haute Qualité (1080p60)",
        }
    }
}

/// UI complexity level selectable in the studio header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UiMode {
    /// Streamlined beginner mode hiding detailed inspector and advanced DSP panels.
    Simple,
    /// Full studio workspace with inspector, filters, DSP, and multiview.
    #[default]
    Advanced,
}

/// Timestamped chapter marker embedded into MKV/MP4 recordings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChapterMarker {
    /// Monotonic 1-based chapter identifier.
    pub id: i64,
    /// Chapter start offset in milliseconds from recording start.
    pub start_ms: u64,
    /// Human-readable chapter title (e.g. `"Moment clé #1"`).
    pub title: String,
}

/// Complete VEXS project configuration, serializable to TOML.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct StudioProject {
    /// Configuration schema version.
    pub version: u32,
    /// Project display name.
    pub name: String,
    /// Output canvas settings.
    pub canvas: CanvasConfig,
    /// Active scene identifier.
    pub active_scene_id: Option<SceneId>,
    /// Default scene transition.
    pub transition: TransitionConfig,
    /// Ordered list of scenes.
    pub scenes: Vec<Scene>,
    /// Audio mixer settings.
    pub audio: AudioMixerConfig,
    /// Local recording settings.
    pub recording: RecordingConfig,
    /// RAM Replay Buffer settings.
    pub replay: ReplayBufferConfig,
    /// Live RTMP/RTMPS/SRT streaming settings.
    pub streaming: StreamConfig,
    /// Preferred UI layout complexity (`Simple` or `Advanced`).
    pub ui_mode: UiMode,
    /// User-defined automation macros triggered by shortcuts or scene changes.
    #[serde(default)]
    pub macros: Vec<MacroSequence>,
}

impl Default for StudioProject {
    fn default() -> Self {
        let initial_scene = Scene::new("Scene 1");
        let active_id = initial_scene.id;
        Self {
            version: PROJECT_SCHEMA_VERSION,
            name: "Untitled Project".to_owned(),
            canvas: CanvasConfig::default(),
            active_scene_id: Some(active_id),
            transition: TransitionConfig::default(),
            scenes: vec![initial_scene],
            audio: AudioMixerConfig::default(),
            recording: RecordingConfig::default(),
            replay: ReplayBufferConfig::default(),
            streaming: StreamConfig::default(),
            ui_mode: UiMode::default(),
            macros: Vec::new(),
        }
    }
}

impl StudioProject {
    /// Creates a new default project with one initial scene.
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            ..Self::default()
        }
    }

    /// Returns the currently active scene, falling back to the first scene if unset.
    #[must_use]
    pub fn active_scene(&self) -> Option<&Scene> {
        let id = self.active_scene_id?;
        self.scenes.iter().find(|s| s.id == id)
    }

    /// Returns a mutable reference to the currently active scene.
    #[must_use]
    pub fn active_scene_mut(&mut self) -> Option<&mut Scene> {
        let id = self.active_scene_id?;
        self.scenes.iter_mut().find(|s| s.id == id)
    }

    /// Adds a new empty scene with the given name and returns its [`SceneId`].
    pub fn add_scene(&mut self, name: impl Into<String>) -> SceneId {
        let scene = Scene::new(name);
        let id = scene.id;
        self.scenes.push(scene);
        if self.active_scene_id.is_none() {
            self.active_scene_id = Some(id);
        }
        id
    }

    /// Removes a scene by ID, refusing to delete the final remaining scene.
    pub fn remove_scene(&mut self, id: SceneId) -> Result<Scene> {
        if self.scenes.len() <= 1 && self.scenes.iter().any(|s| s.id == id) {
            return Err(CoreError::CannotRemoveLastScene(id));
        }
        let idx = self
            .scenes
            .iter()
            .position(|s| s.id == id)
            .ok_or(CoreError::SceneNotFound(id))?;
        let removed = self.scenes.remove(idx);
        if self.active_scene_id == Some(id) {
            let fallback_idx = idx.min(self.scenes.len().saturating_sub(1));
            self.active_scene_id = self.scenes.get(fallback_idx).map(|s| s.id);
        }
        Ok(removed)
    }

    /// Switches the active scene to `id`.
    pub fn set_active_scene(&mut self, id: SceneId) -> Result<()> {
        if !self.scenes.iter().any(|s| s.id == id) {
            return Err(CoreError::SceneNotFound(id));
        }
        self.active_scene_id = Some(id);
        Ok(())
    }

    /// Returns `true` if nesting `child_id` inside `parent_id` would create a cycle.
    #[must_use]
    pub fn would_create_scene_cycle(&self, parent_id: SceneId, child_id: SceneId) -> bool {
        if parent_id == child_id {
            return true;
        }
        let mut stack = vec![child_id];
        let mut visited = HashSet::new();
        while let Some(curr) = stack.pop() {
            if curr == parent_id {
                return true;
            }
            if !visited.insert(curr) {
                continue;
            }
            if let Some(scene) = self.scenes.iter().find(|s| s.id == curr) {
                for item in &scene.items {
                    if let SourceKind::NestedScene { scene_id } = item.kind {
                        stack.push(scene_id);
                    }
                }
            }
        }
        false
    }

    /// Detects whether any [`SourceKind::NestedScene`] cycle exists in the project.
    #[must_use]
    pub fn has_nested_scene_cycle(&self) -> bool {
        for scene in &self.scenes {
            let mut visited = HashSet::new();
            let mut stack: Vec<SceneId> = scene
                .items
                .iter()
                .filter_map(|item| match item.kind {
                    SourceKind::NestedScene { scene_id } => Some(scene_id),
                    _ => None,
                })
                .collect();
            while let Some(curr) = stack.pop() {
                if curr == scene.id {
                    return true;
                }
                if !visited.insert(curr) {
                    continue;
                }
                if let Some(child_scene) = self.scenes.iter().find(|s| s.id == curr) {
                    for item in &child_scene.items {
                        if let SourceKind::NestedScene { scene_id } = item.kind {
                            stack.push(scene_id);
                        }
                    }
                }
            }
        }
        false
    }

    /// Validates the entire project hierarchy.
    pub fn validate(&self) -> Result<()> {
        if self.version != PROJECT_SCHEMA_VERSION {
            return Err(CoreError::InvalidConfig(format!(
                "unsupported project schema version {}, expected {PROJECT_SCHEMA_VERSION}",
                self.version
            )));
        }
        if self.scenes.is_empty() {
            return Err(CoreError::InvalidConfig(
                "project must contain at least one scene".to_owned(),
            ));
        }
        self.canvas.validate()?;
        self.transition.validate()?;
        self.audio.validate()?;
        self.recording.validate()?;
        self.replay.validate()?;
        self.streaming.validate()?;
        for mac in &self.macros {
            mac.validate()?;
        }

        let mut seen_scenes = HashSet::with_capacity(self.scenes.len());
        for scene in &self.scenes {
            if !seen_scenes.insert(scene.id) {
                return Err(CoreError::DuplicateId(scene.id.to_string()));
            }
            scene.validate()?;
            for item in &scene.items {
                if let SourceKind::NestedScene { scene_id } = item.kind
                    && !self.scenes.iter().any(|s| s.id == scene_id)
                {
                    return Err(CoreError::SceneNotFound(scene_id));
                }
            }
        }
        if self.has_nested_scene_cycle() {
            return Err(CoreError::InvalidConfig(
                "nested scene cycle detected in project".to_owned(),
            ));
        }

        if let Some(active_id) = self.active_scene_id
            && !seen_scenes.contains(&active_id)
        {
            return Err(CoreError::SceneNotFound(active_id));
        }
        Ok(())
    }

    /// Serializes this project as pretty-printed TOML after validation.
    pub fn to_toml_string(&self) -> Result<String> {
        self.validate()?;
        Ok(toml::to_string_pretty(self)?)
    }

    /// Parses and validates a project from a TOML string.
    pub fn from_toml_str(input: &str) -> Result<Self> {
        let project: Self = toml::from_str(input)?;
        project.validate()?;
        Ok(project)
    }

    /// Applies an [`EncodingPreset`] updating canvas, bitrates, and container defaults.
    pub fn apply_encoding_preset(&mut self, preset: EncodingPreset) {
        match preset {
            EncodingPreset::DiscordClip720p60 => {
                self.canvas.width = 1280;
                self.canvas.height = 720;
                self.canvas.fps_num = 60;
                self.canvas.fps_den = 1;
                self.recording.video_bitrate_kbps = 4_500;
                self.recording.audio_bitrate_kbps = 128;
                self.recording.container = RecordingContainer::Mp4;
                self.streaming.video_bitrate_kbps = 4_500;
                self.streaming.audio_bitrate_kbps = 128;
                self.replay.duration_secs = 30;
            }
            EncodingPreset::Streaming1080p60 => {
                self.canvas.width = 1920;
                self.canvas.height = 1080;
                self.canvas.fps_num = 60;
                self.canvas.fps_den = 1;
                self.streaming.video_bitrate_kbps = 6_000;
                self.streaming.audio_bitrate_kbps = 160;
            }
            EncodingPreset::HighQualityRecording => {
                self.canvas.width = 1920;
                self.canvas.height = 1080;
                self.canvas.fps_num = 60;
                self.canvas.fps_den = 1;
                self.recording.video_bitrate_kbps = 18_000;
                self.recording.audio_bitrate_kbps = 192;
                self.recording.container = RecordingContainer::Mkv;
            }
        }
    }

    /// Returns the default auto-saved session path (`~/.config/vexs/session.toml` on Linux).
    #[must_use]
    pub fn default_session_path() -> Option<PathBuf> {
        dirs::config_dir().map(|dir| dir.join("vexs").join("session.toml"))
    }

    /// Loads the auto-saved session from [`Self::default_session_path`] if present.
    pub fn load_default_session() -> Result<Option<Self>> {
        let Some(path) = Self::default_session_path() else {
            return Ok(None);
        };
        if !path.exists() {
            return Ok(None);
        }
        Self::load_from_file(&path).map(Some)
    }

    /// Saves the current project to [`Self::default_session_path`], creating parent directories.
    pub fn save_default_session(&self) -> Result<PathBuf> {
        let path = Self::default_session_path().ok_or_else(|| {
            CoreError::InvalidConfig("unable to resolve user config directory".to_owned())
        })?;
        self.save_to_file(&path)?;
        Ok(path)
    }

    /// Saves the validated project to a TOML file on disk.
    pub fn save_to_file(&self, path: &Path) -> Result<()> {
        let content = self.to_toml_string()?;
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|source| CoreError::Io {
                path: parent.to_path_buf(),
                source,
            })?;
        }
        fs::write(path, content).map_err(|source| CoreError::Io {
            path: path.to_path_buf(),
            source,
        })
    }

    /// Loads and validates a project from a TOML file on disk.
    pub fn load_from_file(path: &Path) -> Result<Self> {
        let content = fs::read_to_string(path).map_err(|source| CoreError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Self::from_toml_str(&content)
    }
}
