//! Linux-specific capture backends (XDG Desktop Portal + PipeWire, V4L2 via nokhwa).

mod audio;
mod screencast;
mod tray;
mod webcam;

pub use audio::enumerate_audio_sources;
pub use webcam::enumerate_webcams;

use audio::LinuxAudioCapture;
use screencast::LinuxScreenCapture;
use tray::LinuxSystemTray;
use webcam::create_webcam_capture as build_webcam_capture;

use crate::audio::{AudioCaptureConfig, AudioCaptureSource, AudioDeviceInfo};
use crate::error::Result;
use crate::video::{
    ScreenCaptureConfig, ScreenCaptureTargetInfo, ScreenCaptureTargetKind, VideoCaptureSource,
    VideoDeviceInfo, WebcamCaptureConfig,
};

pub fn list_webcams() -> Result<Vec<VideoDeviceInfo>> {
    enumerate_webcams()
}

pub fn list_screen_capture_targets() -> Result<Vec<ScreenCaptureTargetInfo>> {
    // Under Linux Wayland/X11, target selection goes through XDG Desktop Portal picker.
    Ok(vec![ScreenCaptureTargetInfo {
        id: "portal:interactive".to_owned(),
        name: "Sélection interactive (XDG Desktop Portal)".to_owned(),
        kind: ScreenCaptureTargetKind::Monitor,
        width: 0,
        height: 0,
    }])
}

pub fn list_audio_sources() -> Result<Vec<AudioDeviceInfo>> {
    enumerate_audio_sources()
}

pub fn create_screen_capture(config: ScreenCaptureConfig) -> Result<Box<dyn VideoCaptureSource>> {
    Ok(Box::new(LinuxScreenCapture::new(config)))
}

pub fn create_webcam_capture(config: WebcamCaptureConfig) -> Result<Box<dyn VideoCaptureSource>> {
    Ok(Box::new(build_webcam_capture(config)))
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
