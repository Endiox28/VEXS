//! Linux PipeWire audio capture (microphones, desktop sink monitors, and per-app streams).
//!
//! The PipeWire `.process()` real-time callback strictly avoids heap allocations, locks,
//! and blocking I/O, pushing `f32` PCM samples directly into a lock-free `ringbuf`.

use std::cell::RefCell;
use std::io::Cursor;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use pipewire as pw;
use pw::properties::properties;
use pw::spa;
use pw::types::ObjectType;
use ringbuf::traits::Producer;
use spa::param::audio::{AudioFormat as SpaAudioFormat, AudioInfoRaw};
use spa::param::format::{MediaSubtype, MediaType};
use spa::param::format_utils;
use spa::pod::Pod;
use tracing::{debug, info, warn};

use crate::audio::{
    AudioCaptureConfig, AudioCaptureSource, AudioDeviceInfo, AudioDeviceKind, AudioFormat,
    AudioRingConsumer, AudioRingProducer, AudioSourceTarget, create_audio_ring_buffer,
    drain_ring_samples,
};
use crate::error::{PlatformError, Result};

/// Enumerates PipeWire microphones (`Audio/Source`), sink monitors (`Audio/Sink`),
/// and active application audio streams (`Stream/Output/Audio`).
pub fn enumerate_audio_sources() -> Result<Vec<AudioDeviceInfo>> {
    pw::init();

    let mainloop = pw::main_loop::MainLoopRc::new(None)
        .map_err(|err| PlatformError::PipeWire(err.to_string()))?;
    let context = pw::context::ContextRc::new(&mainloop, None)
        .map_err(|err| PlatformError::PipeWire(err.to_string()))?;
    let core = context
        .connect_rc(None)
        .map_err(|err| PlatformError::PipeWire(err.to_string()))?;
    let registry = core
        .get_registry_rc()
        .map_err(|err| PlatformError::PipeWire(err.to_string()))?;

    let devices: Rc<RefCell<Vec<AudioDeviceInfo>>> = Rc::new(RefCell::new(Vec::new()));
    let devices_cb = Rc::clone(&devices);

    let _reg_listener = registry
        .add_listener_local()
        .global(move |obj| {
            if obj.type_ != ObjectType::Node {
                return;
            }
            let Some(props) = obj.props else {
                return;
            };
            let Some(media_class) = props.get("media.class") else {
                return;
            };

            let kind = match media_class {
                "Audio/Source" | "Audio/Source/Virtual" => AudioDeviceKind::Input,
                "Audio/Sink" => AudioDeviceKind::OutputMonitor,
                "Stream/Output/Audio" => AudioDeviceKind::Application,
                _ => return,
            };

            let node_name = props.get("node.name").unwrap_or("").to_owned();
            let app_name = props.get("application.name").unwrap_or("");
            let desc = props
                .get("node.description")
                .or_else(|| props.get("node.nick"))
                .unwrap_or(&node_name);

            let display_desc = match kind {
                AudioDeviceKind::Application if !app_name.is_empty() => {
                    if desc.is_empty() || desc == app_name {
                        app_name.to_owned()
                    } else {
                        format!("{app_name} — {desc}")
                    }
                }
                _ => {
                    if desc.is_empty() {
                        node_name.clone()
                    } else {
                        desc.to_owned()
                    }
                }
            };

            let id = props
                .get("object.serial")
                .map(ToOwned::to_owned)
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| {
                    if !node_name.is_empty() {
                        node_name.clone()
                    } else {
                        obj.id.to_string()
                    }
                });

            devices_cb.borrow_mut().push(AudioDeviceInfo {
                id,
                node_name,
                description: display_desc,
                kind,
            });
        })
        .register();

    let pending_seq = core
        .sync(0)
        .map_err(|err| PlatformError::PipeWire(err.to_string()))?;

    let loop_weak = mainloop.downgrade();
    let _core_listener = core
        .add_listener_local()
        .done(move |id, seq| {
            if id == pw::core::PW_ID_CORE
                && seq == pending_seq
                && let Some(ml) = loop_weak.upgrade()
            {
                ml.quit();
            }
        })
        .register();

    mainloop.run();

    let mut list = devices.borrow().clone();
    list.sort_by(|a, b| a.description.cmp(&b.description));
    Ok(list)
}

/// Real-time PipeWire audio capture pushing 48 kHz stereo `f32` samples to a lock-free `ringbuf`.
pub struct LinuxAudioCapture {
    config: AudioCaptureConfig,
    label: String,
    consumer: AudioRingConsumer,
    pending_producer: Option<AudioRingProducer>,
    active: Arc<AtomicBool>,
    cancel_requested: Arc<AtomicBool>,
    error_slot: Arc<Mutex<Option<String>>>,
    stop_tx: Arc<Mutex<Option<pw::channel::Sender<()>>>>,
    worker: Option<JoinHandle<()>>,
}

impl LinuxAudioCapture {
    /// Creates an unstarted PipeWire audio capture stream.
    #[must_use]
    pub fn new(config: AudioCaptureConfig) -> Self {
        let label = match &config.target {
            AudioSourceTarget::DefaultInput => "PipeWire Default Mic".to_owned(),
            AudioSourceTarget::DefaultOutputMonitor => "PipeWire Desktop Monitor".to_owned(),
            AudioSourceTarget::Node { target_object, .. } => {
                format!("PipeWire Node ({target_object})")
            }
            AudioSourceTarget::Application { target_app } => {
                format!("PipeWire App ({target_app})")
            }
        };
        let (producer, consumer) = create_audio_ring_buffer(config.ring_capacity_samples);
        Self {
            config,
            label,
            consumer,
            pending_producer: Some(producer),
            active: Arc::new(AtomicBool::new(false)),
            cancel_requested: Arc::new(AtomicBool::new(false)),
            error_slot: Arc::new(Mutex::new(None)),
            stop_tx: Arc::new(Mutex::new(None)),
            worker: None,
        }
    }
}

impl AudioCaptureSource for LinuxAudioCapture {
    fn format(&self) -> AudioFormat {
        self.config.format
    }

    fn start(&mut self) -> Result<()> {
        self.stop();
        self.cancel_requested.store(false, Ordering::SeqCst);
        if let Ok(mut err_guard) = self.error_slot.lock() {
            *err_guard = None;
        }

        // Re-create a fresh lock-free pair on restart so stale samples are cleared.
        let (producer, consumer) = create_audio_ring_buffer(self.config.ring_capacity_samples);
        self.consumer = consumer;
        self.pending_producer = None;

        let config = self.config.clone();
        let active = Arc::clone(&self.active);
        let cancel_requested = Arc::clone(&self.cancel_requested);
        let error_slot = Arc::clone(&self.error_slot);
        let stop_tx_slot = Arc::clone(&self.stop_tx);

        let handle = std::thread::Builder::new()
            .name("mantis-pw-audio".to_owned())
            .spawn(move || {
                if let Err(err) =
                    run_audio_worker(&config, producer, &active, &cancel_requested, &stop_tx_slot)
                {
                    warn!(error = %err, "PipeWire audio worker stopped with error");
                    if let Ok(mut guard) = error_slot.lock() {
                        *guard = Some(err.to_string());
                    }
                }
                active.store(false, Ordering::SeqCst);
                if let Ok(mut guard) = stop_tx_slot.lock() {
                    *guard = None;
                }
            })?;

        self.worker = Some(handle);
        Ok(())
    }

    fn stop(&mut self) {
        self.cancel_requested.store(true, Ordering::SeqCst);
        if let Ok(guard) = self.stop_tx.lock()
            && let Some(tx) = guard.as_ref()
        {
            let _ = tx.send(());
        }
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
        self.active.store(false, Ordering::SeqCst);
    }

    fn is_active(&self) -> bool {
        self.active.load(Ordering::Relaxed)
    }

    fn error_message(&self) -> Option<String> {
        self.error_slot.lock().ok().and_then(|g| g.clone())
    }

    fn pop_samples(&mut self, out: &mut [f32]) -> usize {
        let _ = &self.pending_producer;
        drain_ring_samples(&mut self.consumer, out)
    }

    fn label(&self) -> &str {
        &self.label
    }
}

impl Drop for LinuxAudioCapture {
    fn drop(&mut self) {
        self.stop();
    }
}

struct AudioStreamUserData {
    format: AudioInfoRaw,
    producer: AudioRingProducer,
    active: Arc<AtomicBool>,
    /// Pre-allocated fixed scratch array (no heap allocation in RT callback).
    scratch: [f32; 512],
}

fn resolve_target_object(config: &AudioCaptureConfig) -> Result<(Option<String>, bool)> {
    match &config.target {
        AudioSourceTarget::DefaultInput => Ok((None, false)),
        AudioSourceTarget::DefaultOutputMonitor => Ok((None, true)),
        AudioSourceTarget::Node {
            target_object,
            is_sink_monitor,
        } => Ok((Some(target_object.clone()), *is_sink_monitor)),
        AudioSourceTarget::Application { target_app } => {
            let sources = enumerate_audio_sources()?;
            let needle = target_app.to_ascii_lowercase();
            let found = sources.into_iter().find(|dev| {
                dev.kind == AudioDeviceKind::Application
                    && (dev.description.to_ascii_lowercase().contains(&needle)
                        || dev.node_name.to_ascii_lowercase().contains(&needle)
                        || dev.id == *target_app)
            });
            match found {
                Some(dev) => Ok((Some(dev.id), false)),
                None => Err(PlatformError::DeviceNotFound(format!(
                    "application audio '{target_app}' introuvable ou inactive dans PipeWire"
                ))),
            }
        }
    }
}

fn run_audio_worker(
    config: &AudioCaptureConfig,
    producer: AudioRingProducer,
    active: &Arc<AtomicBool>,
    cancel_requested: &Arc<AtomicBool>,
    stop_tx_slot: &Arc<Mutex<Option<pw::channel::Sender<()>>>>,
) -> Result<()> {
    let (target_object, capture_sink) = resolve_target_object(config)?;
    if cancel_requested.load(Ordering::SeqCst) {
        return Ok(());
    }

    pw::init();

    let mainloop = pw::main_loop::MainLoopRc::new(None)
        .map_err(|err| PlatformError::PipeWire(err.to_string()))?;
    let context = pw::context::ContextRc::new(&mainloop, None)
        .map_err(|err| PlatformError::PipeWire(err.to_string()))?;
    let core = context
        .connect_rc(None)
        .map_err(|err| PlatformError::PipeWire(err.to_string()))?;

    let (stop_tx, stop_rx) = pw::channel::channel::<()>();
    if let Ok(mut guard) = stop_tx_slot.lock() {
        *guard = Some(stop_tx);
    }

    let loop_weak = mainloop.downgrade();
    let _stop_listener = stop_rx.attach(mainloop.loop_(), move |_| {
        if let Some(ml) = loop_weak.upgrade() {
            ml.quit();
        }
    });

    if cancel_requested.load(Ordering::SeqCst) {
        return Ok(());
    }

    let mut props = properties! {
        *pw::keys::MEDIA_TYPE => "Audio",
        *pw::keys::MEDIA_CATEGORY => "Capture",
        *pw::keys::MEDIA_ROLE => "Music",
    };
    if capture_sink {
        props.insert(*pw::keys::STREAM_CAPTURE_SINK, "true");
    }
    if let Some(target) = target_object {
        props.insert(*pw::keys::TARGET_OBJECT, target);
    }

    let stream = pw::stream::StreamBox::new(&core, "mantis-audio-capture", props)
        .map_err(|err| PlatformError::PipeWire(err.to_string()))?;

    let user_data = AudioStreamUserData {
        format: AudioInfoRaw::default(),
        producer,
        active: Arc::clone(active),
        scratch: [0.0; 512],
    };

    let _listener = stream
        .add_local_listener_with_user_data(user_data)
        .state_changed(|_, data, _old, new| {
            debug!(?new, "PipeWire audio stream state changed");
            let is_streaming = matches!(new, pw::stream::StreamState::Streaming);
            data.active.store(is_streaming, Ordering::SeqCst);
        })
        .param_changed(|_, data, id, param| {
            let Some(param) = param else {
                return;
            };
            if id != spa::param::ParamType::Format.as_raw() {
                return;
            }
            let Ok((media_type, media_subtype)) = format_utils::parse_format(param) else {
                return;
            };
            if media_type != MediaType::Audio || media_subtype != MediaSubtype::Raw {
                return;
            }
            if let Err(err) = data.format.parse(param) {
                warn!(error = ?err, "failed to parse PipeWire AudioInfoRaw");
                return;
            }
            info!(
                rate = data.format.rate(),
                channels = data.format.channels(),
                format = ?data.format.format(),
                "PipeWire audio capture format negotiated"
            );
        })
        .process(|stream, data| {
            // STRICT REAL-TIME PATH: zero heap allocations, zero Mutex locks, zero I/O.
            let Some(mut buffer) = stream.dequeue_buffer() else {
                return;
            };
            let datas = buffer.datas_mut();
            let Some(pw_data) = datas.first_mut() else {
                return;
            };

            let offset = pw_data.chunk().offset() as usize;
            let size = pw_data.chunk().size() as usize;
            if size < 4 {
                return;
            }

            let Some(mapped) = pw_data.data() else {
                return;
            };
            let end = offset.saturating_add(size);
            if end > mapped.len() {
                return;
            }

            let src = &mapped[offset..end];
            let channels = data.format.channels().max(1) as usize;
            push_f32le_to_stereo_ring(src, channels, &mut data.scratch, &mut data.producer);
        })
        .register()
        .map_err(|err| PlatformError::PipeWire(err.to_string()))?;

    let format_pod = build_audio_format_pod(config.format)?;
    let pod = Pod::from_bytes(&format_pod)
        .ok_or_else(|| PlatformError::PipeWire("invalid PipeWire audio pod".to_owned()))?;
    let mut params = [pod];

    stream
        .connect(
            spa::utils::Direction::Input,
            None,
            pw::stream::StreamFlags::AUTOCONNECT
                | pw::stream::StreamFlags::MAP_BUFFERS
                | pw::stream::StreamFlags::RT_PROCESS,
            &mut params,
        )
        .map_err(|err| PlatformError::PipeWire(err.to_string()))?;

    mainloop.run();
    active.store(false, Ordering::SeqCst);
    Ok(())
}

/// Converts raw `F32LE` PCM bytes (1, 2, or N channels) into interleaved stereo `f32`
/// without any heap allocations and pushes directly into `producer`.
fn push_f32le_to_stereo_ring(
    src: &[u8],
    channels: usize,
    scratch: &mut [f32; 512],
    producer: &mut AudioRingProducer,
) {
    let frame_bytes = channels.saturating_mul(4);
    if frame_bytes == 0 {
        return;
    }
    let total_frames = src.len() / frame_bytes;
    let mut frame_idx = 0usize;

    while frame_idx < total_frames {
        let mut out_idx = 0usize;
        while frame_idx < total_frames && out_idx + 2 <= scratch.len() {
            let base = frame_idx * frame_bytes;
            let left = read_f32_le(src, base);
            let right = if channels >= 2 {
                read_f32_le(src, base + 4)
            } else {
                left
            };
            scratch[out_idx] = left;
            scratch[out_idx + 1] = right;
            out_idx += 2;
            frame_idx += 1;
        }
        if out_idx > 0 {
            let _ = producer.push_slice(&scratch[..out_idx]);
        }
    }
}

#[inline]
fn read_f32_le(bytes: &[u8], offset: usize) -> f32 {
    if offset + 4 <= bytes.len() {
        f32::from_le_bytes([
            bytes[offset],
            bytes[offset + 1],
            bytes[offset + 2],
            bytes[offset + 3],
        ])
    } else {
        0.0
    }
}

fn build_audio_format_pod(format: AudioFormat) -> Result<Vec<u8>> {
    let mut audio_info = AudioInfoRaw::new();
    audio_info.set_format(SpaAudioFormat::F32LE);
    audio_info.set_rate(format.sample_rate);
    audio_info.set_channels(u32::from(format.channels));

    let obj = spa::pod::Object {
        type_: spa::utils::SpaTypes::ObjectParamFormat.as_raw(),
        id: spa::param::ParamType::EnumFormat.as_raw(),
        properties: audio_info.into(),
    };

    let (cursor, _) = spa::pod::serialize::PodSerializer::serialize(
        Cursor::new(Vec::new()),
        &spa::pod::Value::Object(obj),
    )
    .map_err(|err| {
        PlatformError::PipeWire(format!("failed to serialize SPA audio format pod: {err:?}"))
    })?;

    Ok(cursor.into_inner())
}
