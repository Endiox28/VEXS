//! Windows 11 native capture & desktop tray backends (WGC, Media Foundation webcam, WASAPI, Win32 tray).

pub mod audio;
pub mod screencast;
pub mod tray;
pub mod webcam;

pub use audio::enumerate_audio_sources;
pub use screencast::enumerate_screen_targets;
pub use webcam::enumerate_webcams;

use audio::WindowsAudioCapture;
use screencast::WindowsScreenCapture;
use tray::WindowsSystemTray;
use webcam::create_webcam_capture as build_webcam_capture;

use crate::audio::{AudioCaptureConfig, AudioCaptureSource, AudioDeviceInfo};
use crate::error::Result;
use crate::tray::{SystemTrayHandle, TrayIconData, TrayWakeupCallback};
use crate::video::{
    ScreenCaptureConfig, ScreenCaptureTargetInfo, VideoCaptureSource, VideoDeviceInfo,
    WebcamCaptureConfig,
};

pub fn list_webcams() -> Result<Vec<VideoDeviceInfo>> {
    enumerate_webcams()
}

pub fn list_screen_capture_targets() -> Result<Vec<ScreenCaptureTargetInfo>> {
    enumerate_screen_targets()
}

pub fn list_audio_sources() -> Result<Vec<AudioDeviceInfo>> {
    enumerate_audio_sources()
}

pub fn create_screen_capture(config: ScreenCaptureConfig) -> Result<Box<dyn VideoCaptureSource>> {
    Ok(Box::new(WindowsScreenCapture::new(config)))
}

pub fn create_webcam_capture(config: WebcamCaptureConfig) -> Result<Box<dyn VideoCaptureSource>> {
    Ok(Box::new(build_webcam_capture(config)))
}

pub fn create_audio_capture(config: AudioCaptureConfig) -> Result<Box<dyn AudioCaptureSource>> {
    Ok(Box::new(WindowsAudioCapture::new(config)))
}

pub fn create_system_tray(
    icon: Option<TrayIconData>,
    wakeup: Option<TrayWakeupCallback>,
) -> Result<Box<dyn SystemTrayHandle>> {
    Ok(Box::new(WindowsSystemTray::spawn(icon, wakeup)?))
}
