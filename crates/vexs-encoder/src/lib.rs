//! Synchronized FFmpeg video + audio recording, RAM Replay Buffer, and RTMP/SRT streaming pipeline.

pub mod error;
pub mod media;
pub mod probe;
pub mod recorder;
pub mod replay;
pub mod session;
pub mod stream;
pub mod trim;

pub use error::{EncoderError, Result};
pub use media::MediaFilePlayer;
pub use probe::{ActiveVideoEncoder, EncoderCapabilities, candidate_order, probe_encoders};
pub use recorder::{
    EncodedVideoFormat, EncodedVideoInput, RecordingHandle, RecordingJobConfig, RecordingStats,
};
pub use replay::{BufferedPacket, ReplayPacketBuffer, ReplaySnapshot};
pub use session::{OutputSession, OutputSessionConfig, OutputVideoSink, SessionTelemetry};
pub use stream::{build_stream_target, redacted_server_label};
pub use trim::{probe_media_duration_secs, trim_media_lossless};
