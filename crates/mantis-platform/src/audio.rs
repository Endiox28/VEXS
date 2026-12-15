//! Platform-agnostic audio capture traits, device metadata, and lock-free `ringbuf` helpers.

use ringbuf::HeapRb;
use ringbuf::traits::{Consumer, Split};

use crate::error::Result;

/// PCM sample stream description.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioFormat {
    /// Samples per second (e.g. `48000`).
    pub sample_rate: u32,
    /// Interleaved channel count (e.g. `2` for stereo).
    pub channels: u16,
}

impl Default for AudioFormat {
    fn default() -> Self {
        Self {
            sample_rate: 48_000,
            channels: 2,
        }
    }
}

/// Classification of an OS audio source discovered by the platform backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioDeviceKind {
    /// Physical microphone or line input.
    Input,
    /// Output sink monitor (system/desktop audio loopback).
    OutputMonitor,
    /// Active audio stream belonging to a specific application.
    Application,
}

/// Metadata describing an available audio input, monitor, or application stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioDeviceInfo {
    /// Target identifier passed to [`AudioSourceTarget::Node`] (node name or object serial).
    pub id: String,
    /// Internal PipeWire/OS node name.
    pub node_name: String,
    /// Human-readable display description.
    pub description: String,
    /// Device or stream category.
    pub kind: AudioDeviceKind,
}

/// Target specification for creating an [`AudioCaptureSource`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AudioSourceTarget {
    /// System default microphone / audio input.
    DefaultInput,
    /// System default output sink monitor (desktop audio).
    DefaultOutputMonitor,
    /// Specific PipeWire/OS node (`node.name` or `object.serial`).
    Node {
        /// Target object name or serial.
        target_object: String,
        /// `true` when capturing the monitor ports of an output sink.
        is_sink_monitor: bool,
    },
    /// Specific application playback stream matched by app or node name.
    Application {
        /// Application display name or PipeWire `node.name`.
        target_app: String,
    },
}

/// Configuration for creating a platform audio capture stream.
#[derive(Debug, Clone)]
pub struct AudioCaptureConfig {
    /// Capture target (default mic, desktop monitor, node, or app).
    pub target: AudioSourceTarget,
    /// Desired PCM format (defaults to `48 kHz` stereo).
    pub format: AudioFormat,
    /// Lock-free ring buffer capacity in interleaved `f32` samples.
    pub ring_capacity_samples: usize,
}

impl Default for AudioCaptureConfig {
    fn default() -> Self {
        Self {
            target: AudioSourceTarget::DefaultOutputMonitor,
            format: AudioFormat::default(),
            // 2 seconds of 48 kHz stereo f32 samples.
            ring_capacity_samples: 48_000 * 2 * 2,
        }
    }
}

/// Lock-free single-producer handle used inside the real-time audio callback thread.
pub type AudioRingProducer = ringbuf::HeapProd<f32>;

/// Lock-free single-consumer handle drained by the mixer / DSP graph.
pub type AudioRingConsumer = ringbuf::HeapCons<f32>;

/// Allocates a lock-free SPSC audio ring buffer holding `capacity_samples` interleaved `f32` samples.
#[must_use]
pub fn create_audio_ring_buffer(capacity_samples: usize) -> (AudioRingProducer, AudioRingConsumer) {
    HeapRb::<f32>::new(capacity_samples.max(1)).split()
}

/// OS-independent trait for real-time audio capture sources.
///
/// Implementations must push samples into a lock-free [`AudioRingProducer`] inside the
/// real-time audio callback without heap allocations or mutex locks.
pub trait AudioCaptureSource: Send {
    /// Returns the stream sample format.
    fn format(&self) -> AudioFormat;

    /// Starts audio capture into the lock-free ring buffer.
    fn start(&mut self) -> Result<()>;

    /// Stops audio capture.
    fn stop(&mut self);

    /// Returns `true` while capture is active.
    fn is_active(&self) -> bool;

    /// Returns the latest backend error message if capture failed.
    fn error_message(&self) -> Option<String> {
        None
    }

    /// Non-blocking drain of interleaved `f32` samples from the ring buffer into `out`.
    ///
    /// Returns the number of samples written to `out`.
    fn pop_samples(&mut self, out: &mut [f32]) -> usize;

    /// Returns a human-readable source name.
    fn label(&self) -> &str;
}

/// Utility helper draining samples from an [`AudioRingConsumer`] without allocating.
pub fn drain_ring_samples(consumer: &mut AudioRingConsumer, out: &mut [f32]) -> usize {
    consumer.pop_slice(out)
}

/// Lock-free [`AudioCaptureSource`] backed directly by an [`AudioRingConsumer`] (e.g. local media playback).
pub struct RingAudioSource {
    label: String,
    format: AudioFormat,
    consumer: AudioRingConsumer,
    active: bool,
}

impl RingAudioSource {
    /// Wraps an already-fed [`AudioRingConsumer`] into an [`AudioCaptureSource`].
    #[must_use]
    pub fn new(label: impl Into<String>, format: AudioFormat, consumer: AudioRingConsumer) -> Self {
        Self {
            label: label.into(),
            format,
            consumer,
            active: false,
        }
    }
}

impl AudioCaptureSource for RingAudioSource {
    fn format(&self) -> AudioFormat {
        self.format
    }

    fn start(&mut self) -> Result<()> {
        self.active = true;
        Ok(())
    }

    fn stop(&mut self) {
        self.active = false;
    }

    fn is_active(&self) -> bool {
        self.active
    }

    fn pop_samples(&mut self, out: &mut [f32]) -> usize {
        if !self.active {
            return 0;
        }
        self.consumer.pop_slice(out)
    }

    fn label(&self) -> &str {
        &self.label
    }
}
