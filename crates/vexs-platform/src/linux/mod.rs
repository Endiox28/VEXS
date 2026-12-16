//! Linux-specific capture backends (XDG Desktop Portal + PipeWire, V4L2 via nokhwa).

mod audio;
mod screencast;
mod tray;
mod webcam;

pub use audio::{LinuxAudioCapture, enumerate_audio_sources};
pub use screencast::LinuxScreenCapture;
pub use tray::LinuxSystemTray;
pub use webcam::{LinuxWebcamCapture, enumerate_webcams};

use crate::audio::{AudioCaptureConfig, AudioCaptureSource, AudioDeviceInfo};
use crate::error::Result;
use crate::video::{ScreenCaptureConfig, VideoCaptureSource, VideoDeviceInfo, WebcamCaptureConfig};

pub fn list_webcams() -> Result<Vec<VideoDeviceInfo>> {
    enumerate_webcams()
}

pub fn list_audio_sources() -> Result<Vec<AudioDeviceInfo>> {
    enumerate_audio_sources()
}

pub fn create_screen_capture(config: ScreenCaptureConfig) -> Result<Box<dyn VideoCaptureSource>> {
    Ok(Box::new(LinuxScreenCapture::new(config)))
}

pub fn create_webcam_capture(config: WebcamCaptureConfig) -> Result<Box<dyn VideoCaptureSource>> {
    Ok(Box::new(LinuxWebcamCapture::new(config)))
}

pub fn create_audio_capture(config: AudioCaptureConfig) -> Result<Box<dyn AudioCaptureSource>> {
    Ok(Box::new(LinuxAudioCapture::new(config)))
}

pub fn create_system_tray(
    icon: Option<crate::tray::TrayIconData>,
    wakeup: Option<crate::tray::TrayWakeupCallback>,
) -> Result<Box<dyn crate::tray::SystemTrayHandle>> {
    Ok(Box::new(LinuxSystemTray::spawn(icon, wakeup)?))
}
