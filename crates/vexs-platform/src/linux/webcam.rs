//! Linux V4L2 webcam backend delegating to the shared `nokhwa` capture module.

use nokhwa::utils::ApiBackend;

use crate::error::Result;
use crate::nokhwa_webcam::{NokhwaWebcamCapture, enumerate_webcams as enumerate_with_backend};
use crate::video::{VideoDeviceInfo, WebcamCaptureConfig};

/// Queries local Video4Linux camera devices.
pub fn enumerate_webcams() -> Result<Vec<VideoDeviceInfo>> {
    enumerate_with_backend(ApiBackend::Video4Linux)
}

/// Linux V4L2 webcam capture handle backed by [`NokhwaWebcamCapture`].
pub type LinuxWebcamCapture = NokhwaWebcamCapture;

/// Creates an unstarted V4L2 webcam capture instance.
#[must_use]
pub fn create_webcam_capture(config: WebcamCaptureConfig) -> LinuxWebcamCapture {
    NokhwaWebcamCapture::new(config, ApiBackend::Video4Linux)
}

#[cfg(test)]
mod tests {
    use crate::nokhwa_webcam::pick_best_format_from_map;
    use nokhwa::utils::{FrameFormat, Resolution};
    use std::collections::HashMap;

    #[test]
    fn prefers_exact_resolution_and_closest_fps() {
        let mut map = HashMap::new();
        map.insert(Resolution::new(640, 480), vec![15, 30, 60]);
        map.insert(Resolution::new(1280, 720), vec![30, 60]);
        map.insert(Resolution::new(1920, 1080), vec![15, 30]);

        let picked_1080 = pick_best_format_from_map(&map, FrameFormat::MJPEG, 1920, 1080, 30);
        assert!(picked_1080.is_some());
        if let Some(fmt) = picked_1080 {
            assert_eq!(fmt.width(), 1920);
            assert_eq!(fmt.height(), 1080);
            assert_eq!(fmt.frame_rate(), 30);
            assert_eq!(fmt.format(), FrameFormat::MJPEG);
        }

        let picked_720 = pick_best_format_from_map(&map, FrameFormat::MJPEG, 1280, 720, 60);
        assert!(picked_720.is_some());
        if let Some(fmt) = picked_720 {
            assert_eq!(fmt.width(), 1280);
            assert_eq!(fmt.height(), 720);
            assert_eq!(fmt.frame_rate(), 60);
        }
    }
}
