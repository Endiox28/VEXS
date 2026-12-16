//! Windows Media Foundation (MSMF) webcam backend delegating to the shared `nokhwa` module.

use nokhwa::utils::ApiBackend;

use crate::error::Result;
use crate::nokhwa_webcam::{NokhwaWebcamCapture, enumerate_webcams as enumerate_with_backend};
use crate::video::{VideoDeviceInfo, WebcamCaptureConfig};

/// Queries local Windows camera devices via Media Foundation.
pub fn enumerate_webcams() -> Result<Vec<VideoDeviceInfo>> {
    enumerate_with_backend(ApiBackend::MediaFoundation)
}

/// Windows Media Foundation webcam capture handle backed by [`NokhwaWebcamCapture`].
pub type WindowsWebcamCapture = NokhwaWebcamCapture;

/// Creates an unstarted Media Foundation webcam capture instance.
#[must_use]
pub fn create_webcam_capture(config: WebcamCaptureConfig) -> WindowsWebcamCapture {
    NokhwaWebcamCapture::new(config, ApiBackend::MediaFoundation)
}
