//! Unit tests for `mantis-audio` DSP chain and lock-free mixer engine.

use std::time::Duration;

use mantis_core::{AudioChannelConfig, AudioSourceKind};
use mantis_platform::{
    AudioCaptureSource, AudioFormat, AudioRingConsumer, AudioRingProducer,
    Result as PlatformResult, create_audio_ring_buffer, drain_ring_samples,
};
use ringbuf::traits::Producer;

use mantis_audio::{
    AudioMixerEngine, DspSettings, DynamicCompressor, NoiseGate, RnnoiseFilter, SidechainDucker,
    SoftLimiter, TrackDspChain, db_to_linear, linear_to_db,
};

#[test]
fn db_conversion_and_soft_limiter_prevent_clipping() {
    assert!((db_to_linear(0.0) - 1.0).abs() < 1e-6);
    assert!((db_to_linear(-6.0) - 0.501187).abs() < 1e-4);
    assert_eq!(db_to_linear(-60.0), 0.0);
    assert_eq!(linear_to_db(0.0), -60.0);

    let limiter = SoftLimiter::default();
    assert!((limiter.process_sample(0.5) - 0.5).abs() < 1e-6);
    let hot = limiter.process_sample(4.0);
    assert!(hot <= 1.0 && hot > 0.9);
    let neg_hot = limiter.process_sample(-4.0);
    assert!((-1.0..-0.9).contains(&neg_hot));
}

#[test]
fn noise_gate_attenuates_quiet_signal_and_opens_on_loud_signal() {
    let mut gate = NoiseGate::new(48_000.0, -30.0, 50.0);

    // Feed quiet noise (-50 dB ~ 0.00316).
    let mut quiet_l = 0.0;
    let mut quiet_r;
    for _ in 0..480 {
        quiet_l = 0.002;
        quiet_r = 0.002;
        gate.process_frame(&mut quiet_l, &mut quiet_r);
    }
    assert!(quiet_l.abs() < 1e-4);

    // Feed loud speech (-10 dB ~ 0.316) for 20 ms -> gate must open.
    let mut loud_l = 0.0;
    let mut loud_r = 0.0;
    for _ in 0..960 {
        loud_l = 0.35;
        loud_r = 0.35;
        gate.process_frame(&mut loud_l, &mut loud_r);
    }
    assert!(loud_l > 0.30);
    assert!(loud_r > 0.30);
}

#[test]
fn track_dsp_chain_computes_peak_and_rms_meters() {
    let mut dsp = TrackDspChain::new(48_000.0);
    let mut buf = [0.5_f32; 960];

    let base = DspSettings::default();
    let snap = dsp.process_block(&mut buf, base);
    assert!((snap.peak_left - 0.5).abs() < 1e-4);
    assert!((snap.rms_left - 0.5).abs() < 1e-4);

    let muted_snap = dsp.process_block(
        &mut buf,
        DspSettings {
            muted: true,
            ..base
        },
    );
    assert_eq!(buf[0], 0.0);
    assert!(muted_snap.peak_left < 0.5);
}

struct MockToneSource {
    format: AudioFormat,
    prod: Option<AudioRingProducer>,
    cons: AudioRingConsumer,
    active: bool,
}

impl MockToneSource {
    fn new(amplitude: f32, samples: usize) -> Self {
        let (mut prod, cons) = create_audio_ring_buffer(samples.max(4096));
        let data = vec![amplitude; samples];
        let _ = prod.push_slice(&data);
        Self {
            format: AudioFormat::default(),
            prod: Some(prod),
            cons,
            active: false,
        }
    }
}

impl AudioCaptureSource for MockToneSource {
    fn format(&self) -> AudioFormat {
        self.format
    }

    fn start(&mut self) -> PlatformResult<()> {
        self.active = true;
        Ok(())
    }

    fn stop(&mut self) {
        self.active = false;
        let _ = self.prod.take();
    }

    fn is_active(&self) -> bool {
        self.active
    }

    fn pop_samples(&mut self, out: &mut [f32]) -> usize {
        drain_ring_samples(&mut self.cons, out)
    }

    fn label(&self) -> &str {
        "MockTone"
    }
}

#[test]
fn mixer_engine_sums_tracks_and_writes_encoder_ring_lock_free() -> mantis_audio::Result<()> {
    let mut mixer = AudioMixerEngine::start()?;
    let (enc_prod, mut enc_cons) = create_audio_ring_buffer(48_000);
    mixer.set_encoder_mix_output(Some(enc_prod))?;

    let cfg = AudioChannelConfig::with_source("TestTone", AudioSourceKind::DesktopMonitor);
    let source = Box::new(MockToneSource::new(0.25, 9600));
    let params = mixer.add_track(&cfg, source)?;

    std::thread::sleep(Duration::from_millis(80));

    let mut mixed = [0.0_f32; 960];
    let mut found_tone = false;
    loop {
        let read = drain_ring_samples(&mut enc_cons, &mut mixed);
        if read == 0 {
            break;
        }
        if mixed[..read].iter().any(|&s| (s - 0.25).abs() < 0.05) {
            found_tone = true;
        }
    }
    assert!(found_tone);
    assert!(params.meter_snapshot().peak_left > 0.05);

    mixer.remove_track(cfg.id)?;
    mixer.shutdown();
    Ok(())
}

#[test]
fn compressor_rnnoise_and_sidechain_ducking_process_audio_cleanly() {
    // 1. Compressor attenuates peaks above -20 dB (~0.1 linear) at 4:1 ratio.
    let mut comp = DynamicCompressor::new(48_000.0);
    comp.configure(-20.0, 4.0, 2.0, 80.0);
    let mut l = 0.8;
    let mut r;
    for _ in 0..960 {
        l = 0.8;
        r = 0.8;
        comp.process_frame(&mut l, &mut r);
    }
    assert!(l < 0.35, "compressed peak {l} should be well below 0.8");

    // 2. RNNoise processes a 480-frame stereo block without NaN or clipping.
    let mut rnnoise = RnnoiseFilter::new();
    let mut block = [0.05_f32; 960];
    rnnoise.process_interleaved(&mut block);
    assert!(
        block
            .iter()
            .all(|s| s.is_finite() && (-1.0..=1.0).contains(s))
    );

    // 3. Sidechain ducker reduces level smoothly when trigger exceeds threshold.
    let mut ducker = SidechainDucker::new(48_000.0);
    let mut game = [0.6_f32; 960];
    ducker.process_block(&mut game, 0.5, -30.0, -12.0);
    ducker.process_block(&mut game, 0.5, -30.0, -12.0);
    assert!(
        game[950] < 0.25,
        "ducked sample {} should drop toward -12 dB",
        game[950]
    );
}
