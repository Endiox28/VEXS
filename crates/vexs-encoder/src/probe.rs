//! FFmpeg encoder initialization and hardware GPU encoder detection.

use std::sync::OnceLock;

use ffmpeg_next as ffmpeg;
use vexs_core::VideoEncoderPreference;

use crate::error::{EncoderError, Result};

static FFMPEG_INIT: OnceLock<std::result::Result<(), String>> = OnceLock::new();

/// Ensures `ffmpeg_next::init()` is executed once per process.
pub fn ensure_ffmpeg_init() -> Result<()> {
    let res = FFMPEG_INIT.get_or_init(|| ffmpeg::init().map_err(|err| err.to_string()));
    match res {
        Ok(()) => Ok(()),
        Err(msg) => Err(EncoderError::NoVideoEncoder(format!(
            "FFmpeg initialization failed: {msg}"
        ))),
    }
}

/// Active video encoder backend selected for a recording session.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActiveVideoEncoder {
    /// NVIDIA NVENC hardware H.264 (`h264_nvenc`).
    Nvenc,
    /// NVIDIA NVENC hardware HEVC (`hevc_nvenc`).
    HevcNvenc,
    /// Windows Media Foundation hardware H.264 (`h264_mf`).
    MediaFoundation,
    /// Linux VA-API hardware H.264 (`h264_vaapi`).
    Vaapi,
    /// Software x264 H.264 (`libx264`).
    SoftwareX264,
}

impl ActiveVideoEncoder {
    /// Returns the FFmpeg encoder name.
    #[must_use]
    pub const fn ffmpeg_name(self) -> &'static str {
        match self {
            Self::Nvenc => "h264_nvenc",
            Self::HevcNvenc => "hevc_nvenc",
            Self::MediaFoundation => "h264_mf",
            Self::Vaapi => "h264_vaapi",
            Self::SoftwareX264 => "libx264",
        }
    }

    /// Returns a concise UI-friendly label.
    #[must_use]
    pub const fn display_label(self) -> &'static str {
        match self {
            Self::Nvenc => "NVENC H.264 (GPU)",
            Self::HevcNvenc => "NVENC HEVC (GPU)",
            Self::MediaFoundation => "Media Foundation (GPU)",
            Self::Vaapi => "VA-API (GPU)",
            Self::SoftwareX264 => "x264 (CPU)",
        }
    }

    /// Preferred input pixel format before encoding.
    #[must_use]
    pub const fn pixel_format(self) -> ffmpeg::format::Pixel {
        match self {
            Self::Nvenc | Self::HevcNvenc | Self::MediaFoundation | Self::Vaapi => {
                ffmpeg::format::Pixel::NV12
            }
            Self::SoftwareX264 => ffmpeg::format::Pixel::YUV420P,
        }
    }
}

/// Available FFmpeg codecs detected on the current host.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EncoderCapabilities {
    /// `h264_nvenc` present in FFmpeg build.
    pub has_nvenc: bool,
    /// `hevc_nvenc` present in FFmpeg build.
    pub has_hevc_nvenc: bool,
    /// `h264_mf` (Windows Media Foundation) present in FFmpeg build.
    pub has_mf: bool,
    /// `h264_vaapi` present in FFmpeg build.
    pub has_vaapi: bool,
    /// `libx264` present in FFmpeg build.
    pub has_x264: bool,
    /// `aac` audio encoder present in FFmpeg build.
    pub has_aac: bool,
}

/// Probes FFmpeg for hardware and software H.264/HEVC + AAC encoders.
pub fn probe_encoders() -> Result<EncoderCapabilities> {
    ensure_ffmpeg_init()?;
    Ok(EncoderCapabilities {
        has_nvenc: ffmpeg::encoder::find_by_name("h264_nvenc").is_some(),
        has_hevc_nvenc: ffmpeg::encoder::find_by_name("hevc_nvenc").is_some(),
        has_mf: ffmpeg::encoder::find_by_name("h264_mf").is_some(),
        has_vaapi: ffmpeg::encoder::find_by_name("h264_vaapi").is_some(),
        has_x264: ffmpeg::encoder::find_by_name("libx264").is_some(),
        has_aac: ffmpeg::encoder::find_by_name("aac").is_some(),
    })
}

/// Ordered candidate encoder list derived from [`VideoEncoderPreference`].
#[must_use]
pub fn candidate_order(preference: VideoEncoderPreference) -> Vec<ActiveVideoEncoder> {
    match preference {
        VideoEncoderPreference::Auto => {
            #[cfg(target_os = "windows")]
            {
                vec![
                    ActiveVideoEncoder::Nvenc,
                    ActiveVideoEncoder::MediaFoundation,
                    ActiveVideoEncoder::HevcNvenc,
                    ActiveVideoEncoder::SoftwareX264,
                ]
            }
            #[cfg(not(target_os = "windows"))]
            {
                vec![
                    ActiveVideoEncoder::Vaapi,
                    ActiveVideoEncoder::Nvenc,
                    ActiveVideoEncoder::HevcNvenc,
                    ActiveVideoEncoder::SoftwareX264,
                ]
            }
        }
        VideoEncoderPreference::Nvenc => {
            vec![ActiveVideoEncoder::Nvenc, ActiveVideoEncoder::SoftwareX264]
        }
        VideoEncoderPreference::HevcNvenc => vec![
            ActiveVideoEncoder::HevcNvenc,
            ActiveVideoEncoder::Nvenc,
            ActiveVideoEncoder::SoftwareX264,
        ],
        VideoEncoderPreference::MediaFoundation => vec![
            ActiveVideoEncoder::MediaFoundation,
            ActiveVideoEncoder::SoftwareX264,
        ],
        VideoEncoderPreference::Vaapi => vec![
            ActiveVideoEncoder::Vaapi,
            ActiveVideoEncoder::Nvenc,
            ActiveVideoEncoder::SoftwareX264,
        ],
        VideoEncoderPreference::SoftwareX264 => vec![ActiveVideoEncoder::SoftwareX264],
    }
}
