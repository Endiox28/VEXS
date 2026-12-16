//! Windows WASAPI audio input and desktop loopback capture via `cpal`.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::JoinHandle;
use std::time::Duration;

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{Device, Host, SampleFormat, StreamConfig};
use ringbuf::traits::Producer;
use tracing::{info, warn};

use crate::audio::{
    AudioCaptureConfig, AudioCaptureSource, AudioDeviceInfo, AudioDeviceKind, AudioFormat,
    AudioRingConsumer, AudioRingProducer, AudioSourceTarget, create_audio_ring_buffer,
    drain_ring_samples,
};
use crate::error::{PlatformError, Result};

/// Target canonical mixer sample rate expected by `vexs-audio`.
const TARGET_SAMPLE_RATE_HZ: u32 = 48_000;

/// Enumerates Windows WASAPI microphones (inputs) and output endpoints (loopback monitors).
pub fn enumerate_audio_sources() -> Result<Vec<AudioDeviceInfo>> {
    let host = cpal::default_host();
    let mut devices = Vec::new();

    if let Ok(inputs) = host.input_devices() {
        for dev in inputs {
            let name = dev
                .description()
                .map(|d| d.name().to_owned())
                .unwrap_or_else(|_| "Microphone Windows".to_owned());
            let id = dev
                .id()
                .map(|id| id.to_string())
                .unwrap_or_else(|_| name.clone());
            devices.push(AudioDeviceInfo {
                id: id.clone(),
                node_name: id,
                description: name,
                kind: AudioDeviceKind::Input,
            });
        }
    }

    if let Ok(outputs) = host.output_devices() {
        for dev in outputs {
            let name = dev
                .description()
                .map(|d| d.name().to_owned())
                .unwrap_or_else(|_| "Audio Bureau Windows".to_owned());
            let id = dev
                .id()
                .map(|id| id.to_string())
                .unwrap_or_else(|_| name.clone());
            devices.push(AudioDeviceInfo {
                id: id.clone(),
                node_name: id,
                description: format!("{name} (Loopback)"),
                kind: AudioDeviceKind::OutputMonitor,
            });
        }
    }

    Ok(devices)
}

/// Real-time WASAPI audio capture source pushing 48 kHz stereo `f32` PCM samples lock-free.
pub struct WindowsAudioCapture {
    config: AudioCaptureConfig,
    label: String,
    producer: Option<AudioRingProducer>,
    consumer: AudioRingConsumer,
    active: Arc<AtomicBool>,
    stop_requested: Arc<AtomicBool>,
    last_error: Arc<Mutex<Option<String>>>,
    worker: Option<JoinHandle<()>>,
}

impl WindowsAudioCapture {
    /// Creates a new unstarted Windows WASAPI capture source with an internal `ringbuf`.
    #[must_use]
    pub fn new(config: AudioCaptureConfig) -> Self {
        let label = match &config.target {
            AudioSourceTarget::DefaultInput => "WASAPI Default Mic".to_owned(),
            AudioSourceTarget::DefaultOutputMonitor => "WASAPI Desktop Loopback".to_owned(),
            AudioSourceTarget::Node { target_object, .. } => {
                format!("WASAPI Device ({target_object})")
            }
            AudioSourceTarget::Application { target_app } => {
                format!("WASAPI App ({target_app})")
            }
        };
        let (producer, consumer) = create_audio_ring_buffer(config.ring_capacity_samples);
        Self {
            config,
            label,
            producer: Some(producer),
            consumer,
            active: Arc::new(AtomicBool::new(false)),
            stop_requested: Arc::new(AtomicBool::new(false)),
            last_error: Arc::new(Mutex::new(None)),
            worker: None,
        }
    }
}

impl AudioCaptureSource for WindowsAudioCapture {
    fn format(&self) -> AudioFormat {
        self.config.format
    }

    fn start(&mut self) -> Result<()> {
        self.stop();

        let producer = if let Some(prod) = self.producer.take() {
            prod
        } else {
            let (prod, cons) = create_audio_ring_buffer(self.config.ring_capacity_samples);
            self.consumer = cons;
            prod
        };

        self.stop_requested.store(false, Ordering::SeqCst);
        self.active.store(false, Ordering::SeqCst);
        if let Ok(mut guard) = self.last_error.lock() {
            *guard = None;
        }

        let config = self.config.clone();
        let active = Arc::clone(&self.active);
        let stop_requested = Arc::clone(&self.stop_requested);
        let last_error = Arc::clone(&self.last_error);
        let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<()>>(1);

        let handle = std::thread::Builder::new()
            .name("vexs-wasapi-audio".to_owned())
            .spawn(move || {
                run_wasapi_owner(
                    &config,
                    producer,
                    ready_tx,
                    &active,
                    &stop_requested,
                    &last_error,
                );
            })?;

        match ready_rx.recv() {
            Ok(Ok(())) => {
                self.worker = Some(handle);
                Ok(())
            }
            Ok(Err(err)) => {
                let _ = handle.join();
                Err(err)
            }
            Err(_) => {
                let _ = handle.join();
                Err(PlatformError::PipeWire(
                    "WASAPI worker terminated before signaling ready".to_owned(),
                ))
            }
        }
    }

    fn stop(&mut self) {
        self.stop_requested.store(true, Ordering::SeqCst);
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
        self.active.store(false, Ordering::SeqCst);
    }

    fn is_active(&self) -> bool {
        self.active.load(Ordering::Acquire)
    }

    fn error_message(&self) -> Option<String> {
        self.last_error.lock().ok().and_then(|g| g.clone())
    }

    fn pop_samples(&mut self, out: &mut [f32]) -> usize {
        drain_ring_samples(&mut self.consumer, out)
    }

    fn label(&self) -> &str {
        &self.label
    }
}

impl Drop for WindowsAudioCapture {
    fn drop(&mut self) {
        self.stop();
    }
}

fn select_wasapi_device(host: &Host, target: &AudioSourceTarget) -> Result<(Device, bool)> {
    match target {
        AudioSourceTarget::DefaultInput => host
            .default_input_device()
            .map(|d| (d, false))
            .ok_or_else(|| {
                PlatformError::DeviceNotFound("Aucun microphone par défaut détecté".to_owned())
            }),
        AudioSourceTarget::DefaultOutputMonitor => host
            .default_output_device()
            .map(|d| (d, true))
            .ok_or_else(|| {
                PlatformError::DeviceNotFound("Aucune sortie audio par défaut détectée".to_owned())
            }),
        AudioSourceTarget::Node {
            target_object,
            is_sink_monitor,
        } => {
            let found = if *is_sink_monitor {
                host.output_devices()
                    .map_err(|e| PlatformError::PipeWire(e.to_string()))?
                    .find(|d| device_matches(d, target_object))
            } else {
                host.input_devices()
                    .map_err(|e| PlatformError::PipeWire(e.to_string()))?
                    .find(|d| device_matches(d, target_object))
            };
            found
                .map(|d| (d, *is_sink_monitor))
                .ok_or_else(|| PlatformError::DeviceNotFound(target_object.clone()))
        }
        AudioSourceTarget::Application { target_app } => Err(PlatformError::UnsupportedPlatform(
            "Windows capture par application spécifique (utilisez Loopback Bureau)",
        ))
        .inspect_err(|_| {
            warn!(app = %target_app, "per-app capture unavailable in WASAPI backend");
        }),
    }
}

fn device_matches(dev: &Device, target_object: &str) -> bool {
    if dev.id().is_ok_and(|id| id.to_string() == target_object) {
        return true;
    }
    dev.description()
        .is_ok_and(|d| d.name().eq_ignore_ascii_case(target_object))
}

fn run_wasapi_owner(
    config: &AudioCaptureConfig,
    producer: AudioRingProducer,
    ready_tx: mpsc::SyncSender<Result<()>>,
    active: &Arc<AtomicBool>,
    stop_requested: &Arc<AtomicBool>,
    last_error: &Arc<Mutex<Option<String>>>,
) {
    let host = cpal::default_host();
    let (device, is_loopback) = match select_wasapi_device(&host, &config.target) {
        Ok(res) => res,
        Err(err) => {
            let _ = ready_tx.send(Err(err));
            return;
        }
    };

    let supported = if is_loopback {
        device.default_output_config()
    } else {
        device.default_input_config()
    };
    let supported = match supported {
        Ok(cfg) => cfg,
        Err(err) => {
            let _ = ready_tx.send(Err(PlatformError::PipeWire(format!(
                "WASAPI config error: {err}"
            ))));
            return;
        }
    };

    let src_rate = supported.sample_rate().max(1);
    let src_channels = usize::from(supported.channels().max(1));
    let sample_format = supported.sample_format();
    let stream_cfg: StreamConfig = supported.into();

    let err_slot = Arc::clone(last_error);
    let err_active = Arc::clone(active);
    let err_fn = move |err: cpal::StreamError| {
        err_active.store(false, Ordering::Release);
        if let Ok(mut guard) = err_slot.lock() {
            *guard = Some(format!("WASAPI stream error: {err}"));
        }
    };

    let state = CallbackResamplerState::new(src_rate, src_channels, producer);
    let stream_res = match sample_format {
        SampleFormat::F32 => {
            build_typed_stream::<f32, _>(&device, &stream_cfg, state, |s| s, err_fn)
        }
        SampleFormat::I16 => build_typed_stream::<i16, _>(
            &device,
            &stream_cfg,
            state,
            |s| f32::from(s) / 32_768.0,
            err_fn,
        ),
        SampleFormat::U16 => build_typed_stream::<u16, _>(
            &device,
            &stream_cfg,
            state,
            |s| (f32::from(s) - 32_768.0) / 32_768.0,
            err_fn,
        ),
        SampleFormat::I32 => build_typed_stream::<i32, _>(
            &device,
            &stream_cfg,
            state,
            |s| (f64::from(s) / 2_147_483_648.0) as f32,
            err_fn,
        ),
        SampleFormat::F64 => {
            build_typed_stream::<f64, _>(&device, &stream_cfg, state, |s| s as f32, err_fn)
        }
        other => Err(PlatformError::PipeWire(format!(
            "Unsupported WASAPI sample format: {other:?}"
        ))),
    };

    let stream = match stream_res {
        Ok(s) => s,
        Err(err) => {
            let _ = ready_tx.send(Err(err));
            return;
        }
    };

    if let Err(err) = stream.play() {
        let _ = ready_tx.send(Err(PlatformError::PipeWire(format!(
            "WASAPI play error: {err}"
        ))));
        return;
    }

    info!(
        sample_rate = src_rate,
        channels = src_channels,
        ?sample_format,
        loopback = is_loopback,
        "Windows WASAPI audio capture started"
    );
    active.store(true, Ordering::Release);
    let _ = ready_tx.send(Ok(()));

    while !stop_requested.load(Ordering::Acquire) {
        std::thread::sleep(Duration::from_millis(25));
    }

    active.store(false, Ordering::Release);
    drop(stream);
}

fn build_typed_stream<T, E>(
    device: &Device,
    stream_cfg: &StreamConfig,
    mut state: CallbackResamplerState,
    convert: fn(T) -> f32,
    err_fn: E,
) -> Result<cpal::Stream>
where
    T: cpal::SizedSample + 'static,
    E: FnMut(cpal::StreamError) + Send + 'static,
{
    device
        .build_input_stream(
            stream_cfg,
            move |data: &[T], _info| {
                state.push_converted(data, convert);
            },
            err_fn,
            None,
        )
        .map_err(|err| PlatformError::PipeWire(format!("WASAPI build stream failed: {err}")))
}

/// Zero-allocation stack state converting input frames (`N ch @ src_rate`) to `48 kHz` stereo `f32`.
struct CallbackResamplerState {
    src_channels: usize,
    step: f64,
    phase: f64,
    prev_l: f32,
    prev_r: f32,
    producer: AudioRingProducer,
}

impl CallbackResamplerState {
    fn new(src_rate: u32, src_channels: usize, producer: AudioRingProducer) -> Self {
        Self {
            src_channels: src_channels.max(1),
            step: f64::from(src_rate.max(1)) / f64::from(TARGET_SAMPLE_RATE_HZ),
            phase: 0.0,
            prev_l: 0.0,
            prev_r: 0.0,
            producer,
        }
    }

    #[inline]
    fn push_converted<T: Copy>(&mut self, data: &[T], convert: fn(T) -> f32) {
        let ch = self.src_channels;
        if (self.step - 1.0).abs() < 1e-6 {
            for frame in data.chunks_exact(ch) {
                let left = convert(frame[0]);
                let right = if ch > 1 { convert(frame[1]) } else { left };
                let _ = self.producer.try_push(left);
                let _ = self.producer.try_push(right);
            }
            return;
        }

        for frame in data.chunks_exact(ch) {
            let cur_l = convert(frame[0]);
            let cur_r = if ch > 1 { convert(frame[1]) } else { cur_l };
            while self.phase < 1.0 {
                let t = self.phase as f32;
                let out_l = self.prev_l + (cur_l - self.prev_l) * t;
                let out_r = self.prev_r + (cur_r - self.prev_r) * t;
                let _ = self.producer.try_push(out_l);
                let _ = self.producer.try_push(out_r);
                self.phase += self.step;
            }
            self.phase -= 1.0;
            self.prev_l = cur_l;
            self.prev_r = cur_r;
        }
    }
}
