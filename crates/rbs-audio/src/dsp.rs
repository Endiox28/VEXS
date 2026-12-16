//! Pure Rust real-time `f32` DSP building blocks (zero heap allocation, zero locks).

use std::fmt;
use std::sync::atomic::{AtomicU32, Ordering};

use nnnoiseless::DenoiseState;

/// Minimum audible decibel floor below which gain snaps to `0.0`.
pub const MIN_DB: f32 = -60.0;

/// Converts decibels to a linear amplitude multiplier (`<= -60 dB` maps to silence `0.0`).
#[inline]
#[must_use]
pub fn db_to_linear(db: f32) -> f32 {
    if !db.is_finite() || db <= MIN_DB {
        0.0
    } else {
        10.0_f32.powf(db * 0.05)
    }
}

/// Converts a linear amplitude (`>= 0.0`) to decibels clamped at [`MIN_DB`].
#[inline]
#[must_use]
pub fn linear_to_db(linear: f32) -> f32 {
    if !linear.is_finite() || linear <= 0.0 {
        MIN_DB
    } else {
        (20.0 * linear.log10()).max(MIN_DB)
    }
}

/// Stateful stereo noise gate with smooth attack and release envelopes.
#[derive(Debug, Clone)]
pub struct NoiseGate {
    sample_rate: f32,
    threshold_linear: f32,
    close_threshold_linear: f32,
    attack_coeff: f32,
    release_coeff: f32,
    envelope: f32,
    gate_gain: f32,
    is_open: bool,
}

impl NoiseGate {
    /// Creates a new stereo noise gate tuned for `sample_rate` Hz.
    #[must_use]
    pub fn new(sample_rate: f32, threshold_db: f32, release_ms: f32) -> Self {
        let mut gate = Self {
            sample_rate: sample_rate.max(1.0),
            threshold_linear: 0.0,
            close_threshold_linear: 0.0,
            attack_coeff: 0.0,
            release_coeff: 0.0,
            envelope: 0.0,
            gate_gain: 0.0,
            is_open: false,
        };
        gate.configure(threshold_db, release_ms);
        gate
    }

    /// Updates threshold and release duration without allocating.
    pub fn configure(&mut self, threshold_db: f32, release_ms: f32) {
        self.threshold_linear = db_to_linear(threshold_db);
        // 4 dB hysteresis prevents chatter around the threshold.
        self.close_threshold_linear = db_to_linear((threshold_db - 4.0).max(MIN_DB));
        let attack_sec = 0.005_f32;
        let release_sec = (release_ms.max(5.0)) * 0.001;
        self.attack_coeff = (-1.0 / (attack_sec * self.sample_rate)).exp();
        self.release_coeff = (-1.0 / (release_sec * self.sample_rate)).exp();
    }

    /// Processes a single stereo frame `[left, right]` in-place.
    #[inline]
    pub fn process_frame(&mut self, left: &mut f32, right: &mut f32) {
        let level = left.abs().max(right.abs());
        if level > self.envelope {
            self.envelope = self.attack_coeff * self.envelope + (1.0 - self.attack_coeff) * level;
        } else {
            self.envelope = self.release_coeff * self.envelope + (1.0 - self.release_coeff) * level;
        }

        if self.is_open {
            if self.envelope < self.close_threshold_linear {
                self.is_open = false;
            }
        } else if self.envelope >= self.threshold_linear {
            self.is_open = true;
        }

        let target = if self.is_open { 1.0 } else { 0.0 };
        let coeff = if target > self.gate_gain {
            self.attack_coeff
        } else {
            self.release_coeff
        };
        self.gate_gain = coeff * self.gate_gain + (1.0 - coeff) * target;

        *left *= self.gate_gain;
        *right *= self.gate_gain;
    }
}

/// Transparent soft-knee anti-clipping limiter keeping output within `[-1.0, 1.0]`.
#[derive(Debug, Clone, Copy)]
pub struct SoftLimiter {
    threshold: f32,
}

impl Default for SoftLimiter {
    fn default() -> Self {
        Self::new(-0.5)
    }
}

impl SoftLimiter {
    /// Creates a limiter engaging smoothly above `threshold_db` (e.g. `-0.5 dBFS`).
    #[must_use]
    pub fn new(threshold_db: f32) -> Self {
        Self {
            threshold: db_to_linear(threshold_db).clamp(0.1, 0.99),
        }
    }

    /// Applies soft saturation above threshold and hard safety clamping to `[-1.0, 1.0]`.
    #[inline]
    #[must_use]
    pub fn process_sample(self, x: f32) -> f32 {
        let abs_x = x.abs();
        if abs_x <= self.threshold {
            return x;
        }
        let headroom = (1.0 - self.threshold).max(1e-4);
        let excess = (abs_x - self.threshold) / headroom;
        let limited = self.threshold + headroom * excess.tanh();
        (limited * x.signum()).clamp(-1.0, 1.0)
    }
}

/// Snapshot of stereo Peak and RMS linear levels (`0.0..=1.0`) for UI vu-meters.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct MeterSnapshot {
    /// Left channel peak amplitude.
    pub peak_left: f32,
    /// Right channel peak amplitude.
    pub peak_right: f32,
    /// Left channel RMS amplitude.
    pub rms_left: f32,
    /// Right channel RMS amplitude.
    pub rms_right: f32,
}

/// Lock-free atomic Peak/RMS meter shared between the mixer thread and the UI thread.
#[derive(Debug, Default)]
pub struct AtomicMeterSnapshot {
    peak_left: AtomicU32,
    peak_right: AtomicU32,
    rms_left: AtomicU32,
    rms_right: AtomicU32,
}

impl AtomicMeterSnapshot {
    /// Stores a new stereo meter snapshot atomically.
    pub fn store(&self, snap: MeterSnapshot) {
        self.peak_left
            .store(snap.peak_left.to_bits(), Ordering::Relaxed);
        self.peak_right
            .store(snap.peak_right.to_bits(), Ordering::Relaxed);
        self.rms_left
            .store(snap.rms_left.to_bits(), Ordering::Relaxed);
        self.rms_right
            .store(snap.rms_right.to_bits(), Ordering::Relaxed);
    }

    /// Reads the latest stereo meter snapshot lock-free.
    #[must_use]
    pub fn load(&self) -> MeterSnapshot {
        MeterSnapshot {
            peak_left: f32::from_bits(self.peak_left.load(Ordering::Relaxed)),
            peak_right: f32::from_bits(self.peak_right.load(Ordering::Relaxed)),
            rms_left: f32::from_bits(self.rms_left.load(Ordering::Relaxed)),
            rms_right: f32::from_bits(self.rms_right.load(Ordering::Relaxed)),
        }
    }
}

/// Accumulates Peak and RMS energy over fixed blocks with smooth decay.
#[derive(Debug, Clone, Default)]
pub struct MeterAccumulator {
    peak_l: f32,
    peak_r: f32,
    sq_sum_l: f32,
    sq_sum_r: f32,
    frames: u32,
    smoothed: MeterSnapshot,
}

impl MeterAccumulator {
    /// Records one post-DSP stereo sample pair.
    #[inline]
    pub fn push_frame(&mut self, left: f32, right: f32) {
        self.peak_l = self.peak_l.max(left.abs());
        self.peak_r = self.peak_r.max(right.abs());
        self.sq_sum_l += left * left;
        self.sq_sum_r += right * right;
        self.frames += 1;
    }

    /// Finalizes the current block, applies meter decay, and resets accumulators.
    pub fn flush(&mut self) -> MeterSnapshot {
        let (rms_l, rms_r) = if self.frames > 0 {
            let inv = 1.0 / (self.frames as f32);
            ((self.sq_sum_l * inv).sqrt(), (self.sq_sum_r * inv).sqrt())
        } else {
            (0.0, 0.0)
        };

        // Fast rise, smooth ~15% per 10 ms decay for readable UI vu-meters.
        let decay = 0.85_f32;
        self.smoothed = MeterSnapshot {
            peak_left: self.peak_l.max(self.smoothed.peak_left * decay).min(1.0),
            peak_right: self.peak_r.max(self.smoothed.peak_right * decay).min(1.0),
            rms_left: rms_l.max(self.smoothed.rms_left * decay).min(1.0),
            rms_right: rms_r.max(self.smoothed.rms_right * decay).min(1.0),
        };

        self.peak_l = 0.0;
        self.peak_r = 0.0;
        self.sq_sum_l = 0.0;
        self.sq_sum_r = 0.0;
        self.frames = 0;

        self.smoothed
    }
}

/// Per-frame RNNoise neural speech denoising filter (`480` frames @ `48 kHz` stereo, zero allocations).
#[derive(Clone)]
pub struct RnnoiseFilter {
    denoiser_l: Box<DenoiseState<'static>>,
    denoiser_r: Box<DenoiseState<'static>>,
    in_l: [f32; DenoiseState::FRAME_SIZE],
    out_l: [f32; DenoiseState::FRAME_SIZE],
    in_r: [f32; DenoiseState::FRAME_SIZE],
    out_r: [f32; DenoiseState::FRAME_SIZE],
}

impl Default for RnnoiseFilter {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for RnnoiseFilter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RnnoiseFilter").finish_non_exhaustive()
    }
}

impl RnnoiseFilter {
    /// Allocates both stereo RNNoise states upfront (never called on the audio thread).
    #[must_use]
    pub fn new() -> Self {
        Self {
            denoiser_l: DenoiseState::new(),
            denoiser_r: DenoiseState::new(),
            in_l: [0.0; DenoiseState::FRAME_SIZE],
            out_l: [0.0; DenoiseState::FRAME_SIZE],
            in_r: [0.0; DenoiseState::FRAME_SIZE],
            out_r: [0.0; DenoiseState::FRAME_SIZE],
        }
    }

    /// Processes stereo interleaved `f32` samples in-place in 480-frame chunks (`[-1.0, 1.0]`).
    pub fn process_interleaved(&mut self, interleaved_stereo: &mut [f32]) {
        const SCALE: f32 = 32_767.0;
        const INV_SCALE: f32 = 1.0 / 32_767.0;
        let frame_samples = DenoiseState::FRAME_SIZE * 2;

        for block in interleaved_stereo.chunks_exact_mut(frame_samples) {
            for (idx, pair) in block.as_chunks::<2>().0.iter().enumerate() {
                self.in_l[idx] = pair[0] * SCALE;
                self.in_r[idx] = pair[1] * SCALE;
            }
            self.denoiser_l.process_frame(&mut self.out_l, &self.in_l);
            self.denoiser_r.process_frame(&mut self.out_r, &self.in_r);

            for (idx, pair) in block.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                pair[0] = (self.out_l[idx] * INV_SCALE).clamp(-1.0, 1.0);
                pair[1] = (self.out_r[idx] * INV_SCALE).clamp(-1.0, 1.0);
            }
        }
    }
}

/// Stateful stereo dynamic range compressor (feed-forward peak/RMS envelope).
#[derive(Debug, Clone)]
pub struct DynamicCompressor {
    sample_rate: f32,
    threshold_db: f32,
    ratio: f32,
    attack_coeff: f32,
    release_coeff: f32,
    envelope: f32,
}

impl DynamicCompressor {
    /// Creates a new compressor tuned for `sample_rate` Hz.
    #[must_use]
    pub fn new(sample_rate: f32) -> Self {
        let mut comp = Self {
            sample_rate: sample_rate.max(1.0),
            threshold_db: -18.0,
            ratio: 4.0,
            attack_coeff: 0.0,
            release_coeff: 0.0,
            envelope: 0.0,
        };
        comp.configure(-18.0, 4.0, 10.0, 120.0);
        comp
    }

    /// Updates threshold, ratio, attack, and release without allocating.
    pub fn configure(&mut self, threshold_db: f32, ratio: f32, attack_ms: f32, release_ms: f32) {
        self.threshold_db = threshold_db.clamp(-60.0, 0.0);
        self.ratio = ratio.clamp(1.0, 20.0);
        let attack_sec = attack_ms.max(0.5) * 0.001;
        let release_sec = release_ms.max(5.0) * 0.001;
        self.attack_coeff = (-1.0 / (attack_sec * self.sample_rate)).exp();
        self.release_coeff = (-1.0 / (release_sec * self.sample_rate)).exp();
    }

    /// Compresses a single stereo sample pair in-place.
    #[inline]
    pub fn process_frame(&mut self, left: &mut f32, right: &mut f32) {
        let level = left.abs().max(right.abs());
        let coeff = if level > self.envelope {
            self.attack_coeff
        } else {
            self.release_coeff
        };
        self.envelope = coeff * self.envelope + (1.0 - coeff) * level;

        let env_db = linear_to_db(self.envelope);
        if env_db > self.threshold_db {
            let excess = env_db - self.threshold_db;
            let reduction_db = -excess * (1.0 - 1.0 / self.ratio);
            let gain = db_to_linear(reduction_db);
            *left *= gain;
            *right *= gain;
        }
    }
}

/// Smooth sidechain ducker reducing track volume whenever a trigger track exceeds threshold.
#[derive(Debug, Clone)]
pub struct SidechainDucker {
    attack_coeff: f32,
    release_coeff: f32,
    duck_gain: f32,
}

impl SidechainDucker {
    /// Creates a new ducker tuned for `sample_rate` Hz (5 ms attack, 220 ms release).
    #[must_use]
    pub fn new(sample_rate: f32) -> Self {
        let sr = sample_rate.max(1.0);
        Self {
            attack_coeff: (-1.0 / (0.005 * sr)).exp(),
            release_coeff: (-1.0 / (0.220 * sr)).exp(),
            duck_gain: 1.0,
        }
    }

    /// Applies smooth sidechain attenuation across `interleaved_stereo` based on `trigger_peak`.
    pub fn process_block(
        &mut self,
        interleaved_stereo: &mut [f32],
        trigger_peak: f32,
        threshold_db: f32,
        amount_db: f32,
    ) {
        let target_gain = if trigger_peak >= db_to_linear(threshold_db) {
            db_to_linear(amount_db.clamp(-48.0, 0.0))
        } else {
            1.0
        };
        let coeff = if target_gain < self.duck_gain {
            self.attack_coeff
        } else {
            self.release_coeff
        };

        for pair in interleaved_stereo.as_chunks_mut::<2>().0.iter_mut() {
            self.duck_gain = coeff * self.duck_gain + (1.0 - coeff) * target_gain;
            pair[0] *= self.duck_gain;
            pair[1] *= self.duck_gain;
        }
    }
}

/// Per-block DSP settings passed lock-free into [`TrackDspChain`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DspSettings {
    /// Channel gain in decibels.
    pub gain_db: f32,
    /// When `true`, output is silenced.
    pub muted: bool,
    /// Enables `nnnoiseless` neural denoising.
    pub rnnoise_enabled: bool,
    /// Enables the noise gate stage.
    pub gate_enabled: bool,
    /// Noise gate threshold in dBFS.
    pub gate_threshold_db: f32,
    /// Noise gate release duration in milliseconds.
    pub gate_release_ms: f32,
    /// Enables the dynamic range compressor stage.
    pub compressor_enabled: bool,
    /// Compressor threshold in dBFS.
    pub compressor_threshold_db: f32,
    /// Compressor ratio (`1.0..=20.0`).
    pub compressor_ratio: f32,
    /// Compressor attack time in milliseconds.
    pub compressor_attack_ms: f32,
    /// Compressor release time in milliseconds.
    pub compressor_release_ms: f32,
    /// Enables sidechain ducking stage.
    pub ducking_enabled: bool,
    /// Sidechain trigger threshold in dBFS.
    pub ducking_threshold_db: f32,
    /// Attenuation in dB while sidechain is active.
    pub ducking_amount_db: f32,
    /// Enables the soft anti-clipping limiter stage.
    pub limiter_enabled: bool,
}

impl Default for DspSettings {
    fn default() -> Self {
        Self {
            gain_db: 0.0,
            muted: false,
            rnnoise_enabled: false,
            gate_enabled: false,
            gate_threshold_db: -45.0,
            gate_release_ms: 120.0,
            compressor_enabled: false,
            compressor_threshold_db: -18.0,
            compressor_ratio: 4.0,
            compressor_attack_ms: 10.0,
            compressor_release_ms: 120.0,
            ducking_enabled: false,
            ducking_threshold_db: -32.0,
            ducking_amount_db: -12.0,
            limiter_enabled: true,
        }
    }
}

/// Complete per-track real-time DSP chain: RNNoise -> Gate -> Compressor -> Gain/Mute -> Ducking -> Limiter -> Meter.
#[derive(Debug, Clone)]
pub struct TrackDspChain {
    rnnoise: RnnoiseFilter,
    gate: NoiseGate,
    compressor: DynamicCompressor,
    ducker: SidechainDucker,
    limiter: SoftLimiter,
    meter: MeterAccumulator,
}

impl TrackDspChain {
    /// Creates a new DSP chain for `sample_rate` Hz.
    #[must_use]
    pub fn new(sample_rate: f32) -> Self {
        Self {
            rnnoise: RnnoiseFilter::new(),
            gate: NoiseGate::new(sample_rate, -45.0, 120.0),
            compressor: DynamicCompressor::new(sample_rate),
            ducker: SidechainDucker::new(sample_rate),
            limiter: SoftLimiter::default(),
            meter: MeterAccumulator::default(),
        }
    }

    /// Pass 1: runs RNNoise -> Noise Gate -> Compressor -> Gain/Mute and returns post-gain block peak.
    pub fn process_pre_duck(
        &mut self,
        interleaved_stereo: &mut [f32],
        settings: DspSettings,
    ) -> f32 {
        if settings.rnnoise_enabled && !settings.muted {
            self.rnnoise.process_interleaved(interleaved_stereo);
        }

        self.gate
            .configure(settings.gate_threshold_db, settings.gate_release_ms);
        self.compressor.configure(
            settings.compressor_threshold_db,
            settings.compressor_ratio,
            settings.compressor_attack_ms,
            settings.compressor_release_ms,
        );

        let gain_linear = if settings.muted {
            0.0
        } else {
            db_to_linear(settings.gain_db)
        };

        let mut block_peak = 0.0_f32;
        for pair in interleaved_stereo.as_chunks_mut::<2>().0.iter_mut() {
            let mut l = pair[0];
            let mut r = pair[1];

            if settings.gate_enabled {
                self.gate.process_frame(&mut l, &mut r);
            }
            if settings.compressor_enabled {
                self.compressor.process_frame(&mut l, &mut r);
            }

            l *= gain_linear;
            r *= gain_linear;

            pair[0] = l;
            pair[1] = r;
            block_peak = block_peak.max(l.abs().max(r.abs()));
        }
        block_peak
    }

    /// Pass 2: applies sidechain ducking (if enabled), soft limiter, and updates Peak/RMS meters.
    pub fn process_post_duck(
        &mut self,
        interleaved_stereo: &mut [f32],
        settings: DspSettings,
        trigger_peak: f32,
    ) -> MeterSnapshot {
        if settings.ducking_enabled {
            self.ducker.process_block(
                interleaved_stereo,
                trigger_peak,
                settings.ducking_threshold_db,
                settings.ducking_amount_db,
            );
        }

        for pair in interleaved_stereo.as_chunks_mut::<2>().0.iter_mut() {
            let mut l = pair[0];
            let mut r = pair[1];

            if settings.limiter_enabled {
                l = self.limiter.process_sample(l);
                r = self.limiter.process_sample(r);
            }

            pair[0] = l;
            pair[1] = r;
            self.meter.push_frame(l, r);
        }

        self.meter.flush()
    }

    /// Processes an interleaved stereo `f32` buffer in-place without sidechain ducking.
    pub fn process_block(
        &mut self,
        interleaved_stereo: &mut [f32],
        settings: DspSettings,
    ) -> MeterSnapshot {
        let _ = self.process_pre_duck(interleaved_stereo, settings);
        self.process_post_duck(interleaved_stereo, settings, 0.0)
    }
}
