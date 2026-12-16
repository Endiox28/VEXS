//! OS-level capture abstraction layer for VEXS.
//!
//! All platform-specific crates (`ashpd`, `pipewire`, `windows-capture`, `cpal`, `nokhwa`)
//! are strictly isolated behind [`VideoCaptureSource`] and [`AudioCaptureSource`].

pub mod audio;
pub mod error;
#[cfg(any(target_os = "linux", target_os = "windows"))]
mod nokhwa_webcam;
pub mod tray;
pub mod video;

#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "windows")]
mod windows;

pub use audio::{
    AudioCaptureConfig, AudioCaptureSource, AudioDeviceInfo, AudioDeviceKind, AudioFormat,
    AudioRingConsumer, AudioRingProducer, AudioSourceTarget, RingAudioSource,
    create_audio_ring_buffer, drain_ring_samples,
};
pub use error::{PlatformError, Result};
pub use tray::{
    SystemTrayHandle, TrayAction, TrayIconData, TrayWakeupCallback, default_tray_icon_rgba,
};
pub use video::{
    CaptureState, CaptureStats, LatestFrameMailbox, PixelFormat, ScreenCaptureConfig,
    ScreenCaptureTargetInfo, ScreenCaptureTargetKind, VideoCaptureSource, VideoDeviceInfo,
    VideoFrame, WebcamCaptureConfig,
};

/// Enumerates locally attached camera devices.
pub fn list_webcams() -> Result<Vec<VideoDeviceInfo>> {
    #[cfg(target_os = "linux")]
    {
        linux::list_webcams()
    }
    #[cfg(target_os = "windows")]
    {
        windows::list_webcams()
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        Err(PlatformError::UnsupportedPlatform(std::env::consts::OS))
    }
}

/// Enumerates available monitors and application windows for screen capture.
pub fn list_screen_capture_targets() -> Result<Vec<ScreenCaptureTargetInfo>> {
    #[cfg(target_os = "linux")]
    {
        linux::list_screen_capture_targets()
    }
    #[cfg(target_os = "windows")]
    {
        windows::list_screen_capture_targets()
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        Err(PlatformError::UnsupportedPlatform(std::env::consts::OS))
    }
}

/// Enumerates audio inputs, output sink monitors, and active application audio streams.
pub fn list_audio_sources() -> Result<Vec<AudioDeviceInfo>> {
    #[cfg(target_os = "linux")]
    {
        linux::list_audio_sources()
    }
    #[cfg(target_os = "windows")]
    {
        windows::list_audio_sources()
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        Err(PlatformError::UnsupportedPlatform(std::env::consts::OS))
    }
}

/// Creates a real-time audio capture source for the current operating system.
pub fn create_audio_capture(config: AudioCaptureConfig) -> Result<Box<dyn AudioCaptureSource>> {
    #[cfg(target_os = "linux")]
    {
        linux::create_audio_capture(config)
    }
    #[cfg(target_os = "windows")]
    {
        windows::create_audio_capture(config)
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        let _ = config;
        Err(PlatformError::UnsupportedPlatform(std::env::consts::OS))
    }
}

/// Creates a screen/window capture source for the current operating system.
pub fn create_screen_capture(config: ScreenCaptureConfig) -> Result<Box<dyn VideoCaptureSource>> {
    #[cfg(target_os = "linux")]
    {
        linux::create_screen_capture(config)
    }
    #[cfg(target_os = "windows")]
    {
        windows::create_screen_capture(config)
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        let _ = config;
        Err(PlatformError::UnsupportedPlatform(std::env::consts::OS))
    }
}

/// Creates a webcam capture source for the current operating system.
pub fn create_webcam_capture(config: WebcamCaptureConfig) -> Result<Box<dyn VideoCaptureSource>> {
    #[cfg(target_os = "linux")]
    {
        linux::create_webcam_capture(config)
    }
    #[cfg(target_os = "windows")]
    {
        windows::create_webcam_capture(config)
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        let _ = config;
        Err(PlatformError::UnsupportedPlatform(std::env::consts::OS))
    }
}

/// Spawns the OS desktop system tray icon and quick menu (`Afficher/Masquer`, `Replay`, `Quitter`).
pub fn spawn_system_tray(
    icon: Option<TrayIconData>,
    wakeup: Option<TrayWakeupCallback>,
) -> Result<Box<dyn SystemTrayHandle>> {
    #[cfg(target_os = "linux")]
    {
        linux::create_system_tray(icon, wakeup)
    }
    #[cfg(target_os = "windows")]
    {
        windows::create_system_tray(icon, wakeup)
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        let _ = (icon, wakeup);
        Err(PlatformError::UnsupportedPlatform(std::env::consts::OS))
    }
}
