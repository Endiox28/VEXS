//! Lifecycle management for active video capture sources (`VideoCaptureSource`).

use std::collections::{HashMap, HashSet};

use mantis_compositor::Compositor;
use mantis_core::{Scene, ScreenCaptureTarget, SourceId, SourceKind};
use mantis_platform::{
    CaptureState, CaptureStats, ScreenCaptureConfig, VideoCaptureSource, WebcamCaptureConfig,
    create_screen_capture, create_webcam_capture,
};
use tracing::warn;

#[derive(Debug, Clone, PartialEq, Eq)]
enum CaptureConfigKey {
    Screen {
        show_cursor: bool,
        target: ScreenCaptureTarget,
    },
    Webcam {
        device_index: u32,
        width: u32,
        height: u32,
        fps: u32,
    },
}

struct ManagedCapture {
    key: CaptureConfigKey,
    source: Box<dyn VideoCaptureSource>,
    received_first_frame: bool,
}

/// Summary returned after polling active capture sources for a frame.
#[derive(Debug, Default)]
pub struct CaptureTickResult {
    /// True if at least one capture source is active or starting (needs continuous 60 FPS repaint).
    pub has_live_captures: bool,
    /// True if at least one new video frame was uploaded to the GPU during this tick.
    pub received_any_frame: bool,
    /// IDs of sources that just received their very first video frame (for initial auto-fit).
    pub newly_ready_sources: Vec<SourceId>,
    /// First non-fatal error message encountered during start/capture, if any.
    pub error_message: Option<String>,
}

/// Coordinates [`VideoCaptureSource`] threads for the active scene without blocking the UI.
#[derive(Default)]
pub struct CaptureManager {
    captures: HashMap<SourceId, ManagedCapture>,
}

impl CaptureManager {
    /// Creates an empty capture manager.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the live [`CaptureState`] for a video source if managed.
    #[must_use]
    pub fn state_for(&self, id: SourceId) -> Option<CaptureState> {
        self.captures.get(&id).map(|entry| entry.source.state())
    }

    /// Returns real-time [`CaptureStats`] (measured FPS, active format/resolution) if managed.
    #[must_use]
    pub fn stats_for(&self, id: SourceId) -> Option<CaptureStats> {
        self.captures.get(&id).map(|entry| entry.source.stats())
    }

    /// Forces a capture source to restart (e.g. re-opening the screen picker).
    pub fn restart(&mut self, id: SourceId) {
        if let Some(mut entry) = self.captures.remove(&id) {
            entry.source.stop();
        }
    }

    /// Stops all active capture threads (used on shutdown or scene/project replacement).
    pub fn stop_all(&mut self) {
        for (_, mut entry) in self.captures.drain() {
            entry.source.stop();
        }
    }

    /// Synchronizes active capture backends across all `scenes` and uploads new frames to `compositor`.
    pub fn tick_scenes(
        &mut self,
        scenes: &mut [Scene],
        compositor: &mut Compositor,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> CaptureTickResult {
        let mut result = CaptureTickResult::default();
        let mut active_video_ids = HashSet::new();

        for item in scenes.iter_mut().flat_map(|s| s.items.iter_mut()) {
            let desired = match &item.kind {
                SourceKind::ScreenCapture {
                    restore_token,
                    show_cursor,
                    target,
                } => Some((
                    CaptureConfigKey::Screen {
                        show_cursor: *show_cursor,
                        target: *target,
                    },
                    restore_token.clone(),
                )),
                SourceKind::Webcam {
                    device_index,
                    preferred_width,
                    preferred_height,
                    preferred_fps,
                    ..
                } => Some((
                    CaptureConfigKey::Webcam {
                        device_index: *device_index,
                        width: *preferred_width,
                        height: *preferred_height,
                        fps: *preferred_fps,
                    },
                    None,
                )),
                SourceKind::Image { .. }
                | SourceKind::Color { .. }
                | SourceKind::Frame { .. }
                | SourceKind::Text { .. }
                | SourceKind::NestedScene { .. }
                | SourceKind::MediaFile { .. }
                | SourceKind::Group { .. } => None,
            };

            let Some((key, restore_token)) = desired else {
                continue;
            };
            active_video_ids.insert(item.id);

            let needs_spawn = self
                .captures
                .get(&item.id)
                .is_none_or(|entry| entry.key != key);

            if needs_spawn {
                if let Some(mut old) = self.captures.remove(&item.id) {
                    old.source.stop();
                }

                let created = match &key {
                    CaptureConfigKey::Screen {
                        show_cursor,
                        target,
                    } => create_screen_capture(ScreenCaptureConfig {
                        restore_token,
                        show_cursor: *show_cursor,
                        allow_monitors: matches!(
                            target,
                            ScreenCaptureTarget::MonitorAndWindow | ScreenCaptureTarget::Monitor
                        ),
                        allow_windows: matches!(
                            target,
                            ScreenCaptureTarget::MonitorAndWindow | ScreenCaptureTarget::Window
                        ),
                    }),
                    CaptureConfigKey::Webcam {
                        device_index,
                        width,
                        height,
                        fps,
                    } => create_webcam_capture(WebcamCaptureConfig {
                        device_index: *device_index,
                        preferred_width: *width,
                        preferred_height: *height,
                        preferred_fps: *fps,
                    }),
                };

                match created {
                    Ok(mut source) => {
                        if let Err(err) = source.start() {
                            warn!(source_id = %item.id, error = %err, "failed to start video capture");
                            if result.error_message.is_none() {
                                result.error_message = Some(format!("Capture échouée : {err}"));
                            }
                        } else {
                            self.captures.insert(
                                item.id,
                                ManagedCapture {
                                    key,
                                    source,
                                    received_first_frame: false,
                                },
                            );
                        }
                    }
                    Err(err) => {
                        warn!(source_id = %item.id, error = %err, "failed to create video capture");
                        if result.error_message.is_none() {
                            result.error_message = Some(format!("Capture indisponible : {err}"));
                        }
                    }
                }
            }

            if let Some(entry) = self.captures.get_mut(&item.id) {
                // Persist any updated portal restore token back into mantis-core config.
                if let SourceKind::ScreenCapture {
                    restore_token: token_slot,
                    ..
                } = &mut item.kind
                    && let Some(new_token) = entry.source.restore_token()
                    && token_slot.as_deref() != Some(new_token.as_str())
                {
                    *token_slot = Some(new_token);
                }

                let state = entry.source.state();
                if matches!(
                    state,
                    CaptureState::Starting | CaptureState::Active | CaptureState::Paused
                ) {
                    result.has_live_captures = true;
                } else if let CaptureState::Error(ref msg) = state
                    && result.error_message.is_none()
                {
                    result.error_message = Some(format!("{} : {msg}", item.name));
                }

                if let Some(frame) = entry.source.try_recv_frame() {
                    result.received_any_frame = true;
                    if let Err(err) = compositor.update_video_frame(device, queue, item.id, &frame)
                    {
                        warn!(source_id = %item.id, error = %err, "GPU upload failed for video frame");
                    } else if !entry.received_first_frame {
                        entry.received_first_frame = true;
                        result.newly_ready_sources.push(item.id);
                    }
                    entry.source.recycle_frame_buffer(frame.data);
                }
            }
        }

        // Stop and remove captures that are no longer in the active scene.
        let stale_ids: Vec<SourceId> = self
            .captures
            .keys()
            .copied()
            .filter(|id| !active_video_ids.contains(id))
            .collect();
        for id in stale_ids {
            if let Some(mut old) = self.captures.remove(&id) {
                old.source.stop();
            }
        }

        result
    }
}

impl Drop for CaptureManager {
    fn drop(&mut self) {
        self.stop_all();
    }
}
