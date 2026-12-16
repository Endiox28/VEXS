//! Bridges `StudioProject.audio` channels with `vexs-audio` and `vexs-platform`.

use std::collections::HashSet;

use anyhow::Result;
use tracing::warn;
use vexs_audio::{AudioMixerEngine, MeterSnapshot, SAMPLE_RATE_HZ};
use vexs_core::{AudioChannelConfig, AudioChannelId, AudioMixerConfig, AudioSourceKind};
use vexs_platform::{
    AudioCaptureConfig, AudioFormat, AudioRingConsumer, AudioSourceTarget, create_audio_capture,
    create_audio_ring_buffer,
};

use crate::render_worker::RenderWorker;

/// Owns the real-time [`AudioMixerEngine`] and synchronizes project tracks lock-free.
pub struct AudioManager {
    engine: AudioMixerEngine,
    failed_tracks: HashSet<AudioChannelId>,
}

impl AudioManager {
    /// Starts the real-time audio mixer engine.
    pub fn start() -> Result<Self> {
        let engine = AudioMixerEngine::start()?;
        Ok(Self {
            engine,
            failed_tracks: HashSet::new(),
        })
    }

    /// Synchronizes `audio_cfg.channels` with active mixer tracks and updates DSP parameters.
    ///
    /// Returns the first non-fatal backend error if a track failed to start.
    pub fn sync_channels(
        &mut self,
        audio_cfg: &AudioMixerConfig,
        render_worker: &RenderWorker,
    ) -> Option<String> {
        let mut first_error = None;
        let desired_ids: HashSet<AudioChannelId> =
            audio_cfg.channels.iter().map(|c| c.id).collect();

        // Remove tracks deleted from project configuration.
        let active_ids = self.engine.track_ids();
        for active_id in active_ids {
            if !desired_ids.contains(&active_id) {
                let _ = self.engine.remove_track(active_id);
                self.failed_tracks.remove(&active_id);
            }
        }
        self.failed_tracks.retain(|id| desired_ids.contains(id));

        for ch in &audio_cfg.channels {
            if self.engine.has_track(ch.id) {
                self.engine.sync_track_config(ch);
                continue;
            }
            if self.failed_tracks.contains(&ch.id) {
                continue;
            }

            if let AudioSourceKind::MediaSource { source_id } = &ch.source_kind {
                if let Some(media_audio) =
                    render_worker.take_media_audio_source(*source_id, &ch.name)
                    && let Err(err) = self.engine.add_track(ch, Box::new(media_audio))
                {
                    warn!(track = %ch.name, error = %err, "failed to attach media audio track");
                    self.failed_tracks.insert(ch.id);
                    if first_error.is_none() {
                        first_error = Some(format!("Audio Média ({}) : {err}", ch.name));
                    }
                }
                continue;
            }

            let target = match &ch.source_kind {
                AudioSourceKind::DesktopMonitor => AudioSourceTarget::DefaultOutputMonitor,
                AudioSourceKind::Microphone { device_node } => match device_node {
                    Some(node) => AudioSourceTarget::Node {
                        target_object: node.clone(),
                        is_sink_monitor: false,
                    },
                    None => AudioSourceTarget::DefaultInput,
                },
                AudioSourceKind::OutputMonitorNode { device_node } => AudioSourceTarget::Node {
                    target_object: device_node.clone(),
                    is_sink_monitor: true,
                },
                AudioSourceKind::Application { target_app } => AudioSourceTarget::Application {
                    target_app: target_app.clone(),
                },
                AudioSourceKind::MediaSource { .. } => continue,
            };

            let capture_cfg = AudioCaptureConfig {
                target,
                format: AudioFormat {
                    sample_rate: SAMPLE_RATE_HZ,
                    channels: 2,
                },
                ..AudioCaptureConfig::default()
            };

            match create_audio_capture(capture_cfg) {
                Ok(source) => {
                    if let Err(err) = self.engine.add_track(ch, source) {
                        warn!(track = %ch.name, error = %err, "failed to start audio track");
                        self.failed_tracks.insert(ch.id);
                        if first_error.is_none() {
                            first_error = Some(format!("Audio ({}) : {err}", ch.name));
                        }
                    }
                }
                Err(err) => {
                    warn!(track = %ch.name, error = %err, "failed to create audio source");
                    self.failed_tracks.insert(ch.id);
                    if first_error.is_none() {
                        first_error = Some(format!("Audio ({}) : {err}", ch.name));
                    }
                }
            }
        }

        first_error
    }

    /// Retries failed tracks (e.g. after launching a target application).
    pub fn retry_failed_tracks(&mut self) {
        self.failed_tracks.clear();
    }

    /// Returns latest Peak/RMS levels for a track.
    #[must_use]
    pub fn track_meters(&self, id: AudioChannelId) -> MeterSnapshot {
        self.engine.track_meters(id).unwrap_or_default()
    }

    /// Returns latest master bus Peak/RMS levels.
    #[must_use]
    pub fn master_meters(&self) -> MeterSnapshot {
        self.engine.master_meters()
    }

    /// Attaches lock-free ring buffers for recording the master mix (and optional isolated tracks).
    pub fn attach_recorder(
        &mut self,
        channels: &[AudioChannelConfig],
        multitrack: bool,
    ) -> Result<(AudioRingConsumer, Vec<(String, AudioRingConsumer)>)> {
        // 4 seconds buffer at 48 kHz stereo to absorb brief encoder back-pressure.
        let capacity = (SAMPLE_RATE_HZ as usize) * 2 * 4;
        let (mix_prod, mix_cons) = create_audio_ring_buffer(capacity);
        self.engine.set_encoder_mix_output(Some(mix_prod))?;

        let mut extra = Vec::new();
        if multitrack {
            for ch in channels {
                if self.engine.has_track(ch.id) {
                    let (t_prod, t_cons) = create_audio_ring_buffer(capacity);
                    if self.engine.set_track_recorder(ch.id, Some(t_prod)).is_ok() {
                        extra.push((ch.name.clone(), t_cons));
                    }
                }
            }
        }

        Ok((mix_cons, extra))
    }

    /// Detaches recording ring buffers cleanly when recording stops.
    pub fn detach_recorder(&mut self, channels: &[AudioChannelConfig]) {
        let _ = self.engine.set_encoder_mix_output(None);
        for ch in channels {
            if self.engine.has_track(ch.id) {
                let _ = self.engine.set_track_recorder(ch.id, None);
            }
        }
    }

    /// Shuts down the mixer engine and all PipeWire audio streams.
    pub fn shutdown(&mut self) {
        self.engine.shutdown();
    }
}
