//! Lock-free real-time multi-track audio mixer engine running on a dedicated thread.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use mantis_core::{AudioChannelConfig, AudioChannelId, AudioSourceKind};
use mantis_platform::{AudioCaptureSource, AudioRingProducer};
use ringbuf::HeapRb;
use ringbuf::traits::{Consumer, Producer, Split};
use tracing::{info, warn};

use crate::dsp::{
    AtomicMeterSnapshot, DspSettings, MeterAccumulator, MeterSnapshot, SoftLimiter, TrackDspChain,
};
use crate::error::{AudioError, Result};

/// Fixed internal mixer sample rate (48 kHz).
pub const SAMPLE_RATE_HZ: u32 = 48_000;
/// Fixed internal mixer channel count (stereo).
pub const STEREO_CHANNELS: usize = 2;
/// Frames processed per 10 ms mixer tick (`480` stereo frames = `960` `f32` samples).
pub const BLOCK_FRAMES: usize = 480;
/// Interleaved `f32` samples processed per 10 ms mixer tick.
pub const BLOCK_SAMPLES: usize = BLOCK_FRAMES * STEREO_CHANNELS;
/// Maximum simultaneous tracks supported without dynamic reallocation on the mixer thread.
pub const MAX_TRACKS: usize = 32;

/// Lock-free atomic parameters shared between the UI thread and the real-time mixer thread.
#[derive(Debug)]
pub struct TrackParameters {
    gain_db_bits: AtomicU32,
    muted: AtomicBool,
    rnnoise_enabled: AtomicBool,
    gate_enabled: AtomicBool,
    gate_threshold_db_bits: AtomicU32,
    gate_release_ms_bits: AtomicU32,
    compressor_enabled: AtomicBool,
    compressor_threshold_db_bits: AtomicU32,
    compressor_ratio_bits: AtomicU32,
    compressor_attack_ms_bits: AtomicU32,
    compressor_release_ms_bits: AtomicU32,
    ducking_enabled: AtomicBool,
    has_ducking_source: AtomicBool,
    ducking_source_hi: AtomicU64,
    ducking_source_lo: AtomicU64,
    ducking_threshold_db_bits: AtomicU32,
    ducking_amount_db_bits: AtomicU32,
    limiter_enabled: AtomicBool,
    meters: AtomicMeterSnapshot,
}

impl TrackParameters {
    /// Creates atomic parameters initialized from an [`AudioChannelConfig`].
    #[must_use]
    pub fn from_config(cfg: &AudioChannelConfig) -> Arc<Self> {
        let (has_src, hi, lo) = encode_optional_channel_id(cfg.ducking_source_id);
        Arc::new(Self {
            gain_db_bits: AtomicU32::new(cfg.gain_db.to_bits()),
            muted: AtomicBool::new(cfg.muted),
            rnnoise_enabled: AtomicBool::new(cfg.rnnoise_enabled),
            gate_enabled: AtomicBool::new(cfg.noise_gate_enabled),
            gate_threshold_db_bits: AtomicU32::new(cfg.noise_gate_threshold_db.to_bits()),
            gate_release_ms_bits: AtomicU32::new(cfg.noise_gate_release_ms.to_bits()),
            compressor_enabled: AtomicBool::new(cfg.compressor_enabled),
            compressor_threshold_db_bits: AtomicU32::new(cfg.compressor_threshold_db.to_bits()),
            compressor_ratio_bits: AtomicU32::new(cfg.compressor_ratio.to_bits()),
            compressor_attack_ms_bits: AtomicU32::new(cfg.compressor_attack_ms.to_bits()),
            compressor_release_ms_bits: AtomicU32::new(cfg.compressor_release_ms.to_bits()),
            ducking_enabled: AtomicBool::new(cfg.ducking_enabled),
            has_ducking_source: AtomicBool::new(has_src),
            ducking_source_hi: AtomicU64::new(hi),
            ducking_source_lo: AtomicU64::new(lo),
            ducking_threshold_db_bits: AtomicU32::new(cfg.ducking_threshold_db.to_bits()),
            ducking_amount_db_bits: AtomicU32::new(cfg.ducking_amount_db.to_bits()),
            limiter_enabled: AtomicBool::new(cfg.limiter_enabled),
            meters: AtomicMeterSnapshot::default(),
        })
    }

    /// Synchronizes UI-edited channel settings atomically into the mixer thread.
    pub fn update_from_config(&self, cfg: &AudioChannelConfig) {
        let (has_src, hi, lo) = encode_optional_channel_id(cfg.ducking_source_id);
        self.gain_db_bits
            .store(cfg.gain_db.to_bits(), Ordering::Relaxed);
        self.muted.store(cfg.muted, Ordering::Relaxed);
        self.rnnoise_enabled
            .store(cfg.rnnoise_enabled, Ordering::Relaxed);
        self.gate_enabled
            .store(cfg.noise_gate_enabled, Ordering::Relaxed);
        self.gate_threshold_db_bits
            .store(cfg.noise_gate_threshold_db.to_bits(), Ordering::Relaxed);
        self.gate_release_ms_bits
            .store(cfg.noise_gate_release_ms.to_bits(), Ordering::Relaxed);
        self.compressor_enabled
            .store(cfg.compressor_enabled, Ordering::Relaxed);
        self.compressor_threshold_db_bits
            .store(cfg.compressor_threshold_db.to_bits(), Ordering::Relaxed);
        self.compressor_ratio_bits
            .store(cfg.compressor_ratio.to_bits(), Ordering::Relaxed);
        self.compressor_attack_ms_bits
            .store(cfg.compressor_attack_ms.to_bits(), Ordering::Relaxed);
        self.compressor_release_ms_bits
            .store(cfg.compressor_release_ms.to_bits(), Ordering::Relaxed);
        self.ducking_enabled
            .store(cfg.ducking_enabled, Ordering::Relaxed);
        self.ducking_source_hi.store(hi, Ordering::Relaxed);
        self.ducking_source_lo.store(lo, Ordering::Relaxed);
        self.has_ducking_source.store(has_src, Ordering::Release);
        self.ducking_threshold_db_bits
            .store(cfg.ducking_threshold_db.to_bits(), Ordering::Relaxed);
        self.ducking_amount_db_bits
            .store(cfg.ducking_amount_db.to_bits(), Ordering::Relaxed);
        self.limiter_enabled
            .store(cfg.limiter_enabled, Ordering::Relaxed);
    }

    fn load_dsp_settings(&self) -> DspSettings {
        DspSettings {
            gain_db: f32::from_bits(self.gain_db_bits.load(Ordering::Relaxed)),
            muted: self.muted.load(Ordering::Relaxed),
            rnnoise_enabled: self.rnnoise_enabled.load(Ordering::Relaxed),
            gate_enabled: self.gate_enabled.load(Ordering::Relaxed),
            gate_threshold_db: f32::from_bits(self.gate_threshold_db_bits.load(Ordering::Relaxed)),
            gate_release_ms: f32::from_bits(self.gate_release_ms_bits.load(Ordering::Relaxed)),
            compressor_enabled: self.compressor_enabled.load(Ordering::Relaxed),
            compressor_threshold_db: f32::from_bits(
                self.compressor_threshold_db_bits.load(Ordering::Relaxed),
            ),
            compressor_ratio: f32::from_bits(self.compressor_ratio_bits.load(Ordering::Relaxed)),
            compressor_attack_ms: f32::from_bits(
                self.compressor_attack_ms_bits.load(Ordering::Relaxed),
            ),
            compressor_release_ms: f32::from_bits(
                self.compressor_release_ms_bits.load(Ordering::Relaxed),
            ),
            ducking_enabled: self.ducking_enabled.load(Ordering::Relaxed),
            ducking_threshold_db: f32::from_bits(
                self.ducking_threshold_db_bits.load(Ordering::Relaxed),
            ),
            ducking_amount_db: f32::from_bits(self.ducking_amount_db_bits.load(Ordering::Relaxed)),
            limiter_enabled: self.limiter_enabled.load(Ordering::Relaxed),
        }
    }

    fn load_ducking_source(&self) -> Option<AudioChannelId> {
        if !self.has_ducking_source.load(Ordering::Acquire) {
            return None;
        }
        let hi = u128::from(self.ducking_source_hi.load(Ordering::Relaxed));
        let lo = u128::from(self.ducking_source_lo.load(Ordering::Relaxed));
        Some(AudioChannelId::from_u128((hi << 64) | lo))
    }

    /// Reads the latest Peak/RMS meter levels for UI display.
    #[must_use]
    pub fn meter_snapshot(&self) -> MeterSnapshot {
        self.meters.load()
    }
}

fn encode_optional_channel_id(id: Option<AudioChannelId>) -> (bool, u64, u64) {
    match id {
        Some(ch_id) => {
            let raw = ch_id.as_uuid().as_u128();
            (true, (raw >> 64) as u64, raw as u64)
        }
        None => (false, 0, 0),
    }
}

struct TrackSlot {
    id: AudioChannelId,
    is_mic: bool,
    source: Box<dyn AudioCaptureSource>,
    params: Arc<TrackParameters>,
    dsp: TrackDspChain,
    isolated_out: Option<AudioRingProducer>,
}

enum MixerCommand {
    AddTrack(Box<TrackSlot>),
    RemoveTrack(AudioChannelId),
    SetMixEncoderOutput(Option<AudioRingProducer>),
    SetTrackRecorder {
        id: AudioChannelId,
        producer: Option<AudioRingProducer>,
    },
    Shutdown,
}

#[allow(dead_code)]
enum RetiredResource {
    Track(Box<TrackSlot>),
    Ring(AudioRingProducer),
}

struct TrackHandleEntry {
    id: AudioChannelId,
    params: Arc<TrackParameters>,
}

/// Lock-free real-time multi-track audio mixer engine.
///
/// The mixer worker thread processes 10 ms blocks (`480` frames @ `48 kHz` stereo) with
/// zero heap allocations, zero blocking mutexes, and zero I/O, deferring deallocation of
/// removed tracks back to the control thread.
pub struct AudioMixerEngine {
    cmd_prod: ringbuf::HeapProd<MixerCommand>,
    retired_cons: ringbuf::HeapCons<RetiredResource>,
    tracks: Vec<TrackHandleEntry>,
    master_meters: Arc<AtomicMeterSnapshot>,
    stop_flag: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}

impl AudioMixerEngine {
    /// Starts the dedicated real-time audio mixer thread.
    pub fn start() -> Result<Self> {
        let (cmd_prod, cmd_cons) = HeapRb::<MixerCommand>::new(128).split();
        let (retired_prod, retired_cons) = HeapRb::<RetiredResource>::new(128).split();
        let master_meters = Arc::new(AtomicMeterSnapshot::default());
        let stop_flag = Arc::new(AtomicBool::new(false));

        let master_meters_worker = Arc::clone(&master_meters);
        let stop_worker = Arc::clone(&stop_flag);

        let handle = std::thread::Builder::new()
            .name("mantis-audio-mixer".to_owned())
            .spawn(move || {
                run_mixer_loop(cmd_cons, retired_prod, &master_meters_worker, &stop_worker);
            })?;

        info!("mantis-audio real-time mixer started (48 kHz stereo)");

        Ok(Self {
            cmd_prod,
            retired_cons,
            tracks: Vec::with_capacity(MAX_TRACKS),
            master_meters,
            stop_flag,
            worker: Some(handle),
        })
    }

    fn reclaim_retired(&mut self) {
        while let Some(retired) = self.retired_cons.try_pop() {
            drop(retired);
        }
    }

    /// Adds and starts an audio track backed by `source` and `config`.
    pub fn add_track(
        &mut self,
        config: &AudioChannelConfig,
        mut source: Box<dyn AudioCaptureSource>,
    ) -> Result<Arc<TrackParameters>> {
        self.reclaim_retired();
        if self.tracks.len() >= MAX_TRACKS {
            return Err(AudioError::TrackCapacityExceeded(MAX_TRACKS));
        }

        source.start()?;
        let params = TrackParameters::from_config(config);
        let slot = Box::new(TrackSlot {
            id: config.id,
            is_mic: matches!(config.source_kind, AudioSourceKind::Microphone { .. }),
            source,
            params: Arc::clone(&params),
            dsp: TrackDspChain::new(SAMPLE_RATE_HZ as f32),
            isolated_out: None,
        });

        self.cmd_prod
            .try_push(MixerCommand::AddTrack(slot))
            .map_err(|_| AudioError::CommandQueueFull)?;

        self.tracks.push(TrackHandleEntry {
            id: config.id,
            params: Arc::clone(&params),
        });
        Ok(params)
    }

    /// Removes an active track from the mixer.
    pub fn remove_track(&mut self, id: AudioChannelId) -> Result<()> {
        self.reclaim_retired();
        let pos = self
            .tracks
            .iter()
            .position(|t| t.id == id)
            .ok_or(AudioError::TrackNotFound(id))?;
        self.tracks.remove(pos);

        self.cmd_prod
            .try_push(MixerCommand::RemoveTrack(id))
            .map_err(|_| AudioError::CommandQueueFull)?;
        Ok(())
    }

    /// Updates track DSP parameters lock-free from UI controls.
    pub fn sync_track_config(&mut self, config: &AudioChannelConfig) {
        self.reclaim_retired();
        if let Some(entry) = self.tracks.iter().find(|t| t.id == config.id) {
            entry.params.update_from_config(config);
        }
    }

    /// Returns the latest Peak/RMS meter levels for a given track.
    #[must_use]
    pub fn track_meters(&self, id: AudioChannelId) -> Option<MeterSnapshot> {
        self.tracks
            .iter()
            .find(|t| t.id == id)
            .map(|t| t.params.meter_snapshot())
    }

    /// Returns the latest master bus Peak/RMS meter levels.
    #[must_use]
    pub fn master_meters(&self) -> MeterSnapshot {
        self.master_meters.load()
    }

    /// Returns `true` if `id` is currently registered in the mixer.
    #[must_use]
    pub fn has_track(&self, id: AudioChannelId) -> bool {
        self.tracks.iter().any(|t| t.id == id)
    }

    /// Returns all currently active track IDs.
    #[must_use]
    pub fn track_ids(&self) -> Vec<AudioChannelId> {
        self.tracks.iter().map(|t| t.id).collect()
    }

    /// Attaches or detaches the lock-free mix ring buffer consumed by `mantis-encoder`.
    pub fn set_encoder_mix_output(&mut self, producer: Option<AudioRingProducer>) -> Result<()> {
        self.reclaim_retired();
        self.cmd_prod
            .try_push(MixerCommand::SetMixEncoderOutput(producer))
            .map_err(|_| AudioError::CommandQueueFull)
    }

    /// Attaches or detaches an isolated post-DSP ring buffer for multitrack recording.
    pub fn set_track_recorder(
        &mut self,
        id: AudioChannelId,
        producer: Option<AudioRingProducer>,
    ) -> Result<()> {
        self.reclaim_retired();
        if !self.has_track(id) {
            return Err(AudioError::TrackNotFound(id));
        }
        self.cmd_prod
            .try_push(MixerCommand::SetTrackRecorder { id, producer })
            .map_err(|_| AudioError::CommandQueueFull)
    }

    /// Cleanly stops the mixer thread and all capture sources.
    pub fn shutdown(&mut self) {
        self.stop_flag.store(true, Ordering::SeqCst);
        let _ = self.cmd_prod.try_push(MixerCommand::Shutdown);
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
        self.reclaim_retired();
        self.tracks.clear();
    }
}

impl Drop for AudioMixerEngine {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn run_mixer_loop(
    mut cmd_cons: ringbuf::HeapCons<MixerCommand>,
    mut retired_prod: ringbuf::HeapProd<RetiredResource>,
    master_meters: &AtomicMeterSnapshot,
    stop_flag: &AtomicBool,
) {
    // Pre-allocated fixed capacity: never reallocates during real-time mixing.
    let mut tracks: Vec<Box<TrackSlot>> = Vec::with_capacity(MAX_TRACKS);
    let mut mix_encoder_out: Option<AudioRingProducer> = None;
    let master_limiter = SoftLimiter::new(-0.3);
    let mut master_meter_acc = MeterAccumulator::default();

    let mut track_bufs = vec![[0.0_f32; BLOCK_SAMPLES]; MAX_TRACKS];
    let mut pre_peaks = [0.0_f32; MAX_TRACKS];
    let mut track_settings = [DspSettings::default(); MAX_TRACKS];
    let mut mix_buf = [0.0_f32; BLOCK_SAMPLES];
    let mut drain_buf = [0.0_f32; BLOCK_SAMPLES];

    let tick_duration = Duration::from_millis(10);
    let mut next_tick = Instant::now() + tick_duration;

    while !stop_flag.load(Ordering::Relaxed) {
        // 1. Process lock-free commands without allocating or deallocating.
        while let Some(cmd) = cmd_cons.try_pop() {
            match cmd {
                MixerCommand::AddTrack(slot) => {
                    if tracks.len() < MAX_TRACKS {
                        tracks.push(slot);
                    } else {
                        let _ = retired_prod.try_push(RetiredResource::Track(slot));
                    }
                }
                MixerCommand::RemoveTrack(id) => {
                    if let Some(idx) = tracks.iter().position(|t| t.id == id) {
                        let mut removed = tracks.swap_remove(idx);
                        removed.source.stop();
                        let _ = retired_prod.try_push(RetiredResource::Track(removed));
                    }
                }
                MixerCommand::SetMixEncoderOutput(next_out) => {
                    if let Some(prev) = mix_encoder_out.take() {
                        let _ = retired_prod.try_push(RetiredResource::Ring(prev));
                    }
                    mix_encoder_out = next_out;
                }
                MixerCommand::SetTrackRecorder { id, producer } => {
                    if let Some(slot) = tracks.iter_mut().find(|t| t.id == id)
                        && let Some(prev) = slot.isolated_out.take()
                    {
                        let _ = retired_prod.try_push(RetiredResource::Ring(prev));
                    }
                    if let Some(slot) = tracks.iter_mut().find(|t| t.id == id) {
                        slot.isolated_out = producer;
                    } else if let Some(unused) = producer {
                        let _ = retired_prod.try_push(RetiredResource::Ring(unused));
                    }
                }
                MixerCommand::Shutdown => {
                    while let Some(mut slot) = tracks.pop() {
                        slot.source.stop();
                        let _ = retired_prod.try_push(RetiredResource::Track(slot));
                    }
                    if let Some(prev) = mix_encoder_out.take() {
                        let _ = retired_prod.try_push(RetiredResource::Ring(prev));
                    }
                    return;
                }
            }
        }

        // 2. Two-pass lock-free mixing (enables sidechain ducking without allocations).
        mix_buf.fill(0.0);

        for (idx, slot) in tracks.iter_mut().enumerate() {
            let buf = &mut track_bufs[idx];
            buf.fill(0.0);
            let popped = slot.source.pop_samples(buf);

            // Prevent unbounded latency drift if producer pushed slightly faster than 10 ms.
            if popped == BLOCK_SAMPLES {
                let extra = slot.source.pop_samples(&mut drain_buf);
                if extra > 0 && extra < BLOCK_SAMPLES {
                    let _ = extra;
                }
            }

            let settings = slot.params.load_dsp_settings();
            track_settings[idx] = settings;
            pre_peaks[idx] = slot.dsp.process_pre_duck(buf, settings);
        }

        let track_count = tracks.len();
        for idx in 0..track_count {
            let settings = track_settings[idx];
            let trigger_peak = if settings.ducking_enabled {
                let explicit_src = tracks[idx].params.load_ducking_source();
                let mut peak = 0.0_f32;
                for other in 0..track_count {
                    if other == idx {
                        continue;
                    }
                    let matches = match explicit_src {
                        Some(target_id) => tracks[other].id == target_id,
                        None => tracks[other].is_mic,
                    };
                    if matches {
                        peak = peak.max(pre_peaks[other]);
                    }
                }
                peak
            } else {
                0.0
            };

            let slot = &mut tracks[idx];
            let buf = &mut track_bufs[idx];
            let snap = slot.dsp.process_post_duck(buf, settings, trigger_peak);
            slot.params.meters.store(snap);

            if let Some(iso) = slot.isolated_out.as_mut() {
                let _ = iso.push_slice(buf);
            }

            for (dst, &src) in mix_buf.iter_mut().zip(buf.iter()) {
                *dst += src;
            }
        }

        // 3. Apply master soft limiter + master Peak/RMS meters.
        for pair in mix_buf.as_chunks_mut::<2>().0.iter_mut() {
            let l = master_limiter.process_sample(pair[0]);
            let r = master_limiter.process_sample(pair[1]);
            pair[0] = l;
            pair[1] = r;
            master_meter_acc.push_frame(l, r);
        }
        master_meters.store(master_meter_acc.flush());

        if let Some(enc_out) = mix_encoder_out.as_mut() {
            let _ = enc_out.push_slice(&mix_buf);
        }

        // 4. Pace mixer loop to exact 10 ms (480 frames @ 48 kHz) cadence.
        let now = Instant::now();
        if next_tick > now {
            std::thread::sleep(next_tick - now);
            next_tick += tick_duration;
        } else {
            // Resync if host woke up > 50 ms late.
            if now - next_tick > Duration::from_millis(50) {
                warn!("audio mixer resynced after scheduling delay");
                next_tick = now + tick_duration;
            } else {
                next_tick += tick_duration;
            }
        }
    }

    while let Some(mut slot) = tracks.pop() {
        slot.source.stop();
        let _ = retired_prod.try_push(RetiredResource::Track(slot));
    }
    if let Some(prev) = mix_encoder_out.take() {
        let _ = retired_prod.try_push(RetiredResource::Ring(prev));
    }
}
