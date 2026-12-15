//! Real-time lock-free audio mixer and DSP processing crate for MantisStudio.

pub mod dsp;
pub mod error;
pub mod mixer;

pub use dsp::{
    AtomicMeterSnapshot, DspSettings, DynamicCompressor, MeterSnapshot, NoiseGate, RnnoiseFilter,
    SidechainDucker, SoftLimiter, TrackDspChain, db_to_linear, linear_to_db,
};
pub use error::{AudioError, Result};
pub use mixer::{AudioMixerEngine, SAMPLE_RATE_HZ, STEREO_CHANNELS, TrackParameters};
