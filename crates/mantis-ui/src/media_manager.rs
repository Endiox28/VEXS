//! Manages local FFmpeg media players for `SourceKind::MediaFile` items across scenes.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;

use mantis_compositor::Compositor;
use mantis_core::{Scene, SourceId, SourceKind};
use mantis_encoder::MediaFilePlayer;
use mantis_platform::{LatestFrameMailbox, RingAudioSource};
use tracing::warn;

struct ActiveMediaEntry {
    path: PathBuf,
    player: MediaFilePlayer,
    mailbox: Arc<LatestFrameMailbox>,
    has_received_frame: bool,
}

/// Lifecycle manager synchronizing [`MediaFilePlayer`] instances with project scenes.
#[derive(Default)]
pub struct MediaManager {
    entries: HashMap<SourceId, ActiveMediaEntry>,
}

impl MediaManager {
    /// Synchronizes players for all [`SourceKind::MediaFile`] items across `scenes` and uploads new GPU frames.
    ///
    /// Returns `(received_any_frame, has_playing_media, first_error)`.
    pub fn tick_scenes(
        &mut self,
        scenes: &[Scene],
        compositor: &mut Compositor,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> (bool, bool, Vec<SourceId>, Option<String>) {
        let mut active_ids = HashSet::new();
        let mut received_any_frame = false;
        let mut has_playing = false;
        let mut newly_ready = Vec::new();
        let mut first_error = None;

        for item in scenes.iter().flat_map(|s| s.items.iter()) {
            let SourceKind::MediaFile {
                path,
                looping,
                playing,
            } = &item.kind
            else {
                continue;
            };
            active_ids.insert(item.id);
            if *playing {
                has_playing = true;
            }

            let needs_spawn = !matches!(
                self.entries.get(&item.id),
                Some(entry) if &entry.path == path
            );
            if needs_spawn {
                let player = MediaFilePlayer::spawn(path.clone(), *looping, *playing);
                let mailbox = player.mailbox();
                self.entries.insert(
                    item.id,
                    ActiveMediaEntry {
                        path: path.clone(),
                        player,
                        mailbox,
                        has_received_frame: false,
                    },
                );
            }

            if let Some(entry) = self.entries.get_mut(&item.id) {
                entry.player.set_looping(*looping);
                entry.player.set_playing(*playing);

                if let Some(frame) = entry.mailbox.try_take() {
                    received_any_frame = true;
                    if let Err(err) = compositor.update_video_frame(device, queue, item.id, &frame)
                    {
                        warn!(source_id = %item.id, error = %err, "failed to upload media video frame");
                        if first_error.is_none() {
                            first_error = Some(format!("Média : {err}"));
                        }
                    } else if !entry.has_received_frame {
                        entry.has_received_frame = true;
                        newly_ready.push(item.id);
                    }
                    entry.mailbox.recycle(frame.data);
                }

                if first_error.is_none()
                    && let Some(err) = entry.player.error_message()
                {
                    first_error = Some(err);
                }
            }
        }

        self.entries.retain(|id, entry| {
            if active_ids.contains(id) {
                true
            } else {
                entry.player.shutdown();
                false
            }
        });

        (received_any_frame, has_playing, newly_ready, first_error)
    }

    /// Transfers the decoded audio stream of a [`SourceKind::MediaFile`] to the audio mixer.
    pub fn take_audio_source(
        &mut self,
        source_id: SourceId,
        label: &str,
    ) -> Option<RingAudioSource> {
        self.entries
            .get_mut(&source_id)
            .and_then(|entry| entry.player.take_audio_source(label))
    }

    /// Restarts playback of `source_id` from the beginning.
    pub fn restart(&self, source_id: SourceId) {
        if let Some(entry) = self.entries.get(&source_id) {
            entry.player.restart();
        }
    }

    /// Stops all active media decode threads cleanly.
    pub fn stop_all(&mut self) {
        for (_, mut entry) in self.entries.drain() {
            entry.player.shutdown();
        }
    }
}
