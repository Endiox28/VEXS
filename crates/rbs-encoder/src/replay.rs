//! In-memory rolling Replay Buffer retaining encoded video/audio packets starting at an IDR keyframe.

use std::collections::VecDeque;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use ffmpeg_next as ffmpeg;
use ffmpeg_next::{Packet, Rational, codec, encoder, format};

use crate::error::{EncoderError, Result};

/// An encoded video or audio packet stored in the RAM Replay Buffer.
#[derive(Clone)]
pub struct BufferedPacket {
    /// Cloned FFmpeg packet payload and flags.
    pub packet: Packet,
    /// `true` for video stream packets, `false` for main-mix audio packets.
    pub is_video: bool,
    /// `true` if this is a video IDR keyframe.
    pub is_key: bool,
    /// Presentation timestamp expressed in `90_000 Hz` ticks.
    pub pts_90k: i64,
    /// Decoding timestamp expressed in `90_000 Hz` ticks.
    pub dts_90k: i64,
    /// Presentation timestamp in the packet's native encoder timebase.
    pub raw_pts: i64,
    /// Decoding timestamp in the packet's native encoder timebase.
    pub raw_dts: i64,
    /// Encoded payload size in bytes.
    pub byte_len: usize,
}

/// Rolling encoded packet ring buffer keeping at least `window` seconds starting at a keyframe.
pub struct ReplayPacketBuffer {
    packets: VecDeque<BufferedPacket>,
    window_90k: i64,
    total_bytes: usize,
    newest_video_pts_90k: Option<i64>,
}

impl ReplayPacketBuffer {
    /// Creates an empty replay buffer covering `window` seconds (`15..=300 s`).
    #[must_use]
    pub fn new(window: Duration) -> Self {
        let secs = window.as_secs().clamp(15, 300) as i64;
        Self {
            packets: VecDeque::with_capacity(1024),
            window_90k: secs * 90_000,
            total_bytes: 0,
            newest_video_pts_90k: None,
        }
    }

    /// Updates the rolling retention window duration (`15..=300 s`) and prunes excess packets.
    pub fn set_window(&mut self, window: Duration) {
        let secs = window.as_secs().clamp(15, 300) as i64;
        self.window_90k = secs * 90_000;
        self.prune();
    }

    /// Clears all buffered packets from RAM.
    pub fn clear(&mut self) {
        self.packets.clear();
        self.total_bytes = 0;
        self.newest_video_pts_90k = None;
    }

    /// Pushes an encoded packet into the rolling buffer and prunes old GOPs beyond the window.
    pub fn push(&mut self, pkt: BufferedPacket) {
        self.total_bytes = self.total_bytes.saturating_add(pkt.byte_len);
        if pkt.is_video {
            let next_newest = self
                .newest_video_pts_90k
                .map_or(pkt.pts_90k, |cur| cur.max(pkt.pts_90k));
            self.newest_video_pts_90k = Some(next_newest);
        }
        self.packets.push_back(pkt);
        self.prune();
    }

    fn prune(&mut self) {
        let Some(newest) = self.newest_video_pts_90k else {
            return;
        };
        let min_keep_pts = newest.saturating_sub(self.window_90k);

        // Find the latest video keyframe at or before `min_keep_pts` so the buffer
        // always starts cleanly on an IDR frame while retaining at least `window`.
        let mut trim_idx: Option<usize> = None;
        for (idx, pkt) in self.packets.iter().enumerate() {
            if pkt.is_video && pkt.is_key && pkt.pts_90k <= min_keep_pts {
                trim_idx = Some(idx);
            }
        }

        if let Some(target_idx) = trim_idx
            && target_idx > 0
        {
            for _ in 0..target_idx {
                if let Some(removed) = self.packets.pop_front() {
                    self.total_bytes = self.total_bytes.saturating_sub(removed.byte_len);
                }
            }
        }
    }

    /// Total encoded packet payload bytes currently resident in RAM.
    #[must_use]
    pub const fn ram_bytes(&self) -> u64 {
        self.total_bytes as u64
    }

    /// Approximate cached duration in seconds from the oldest retained keyframe to the newest frame.
    #[must_use]
    pub fn cached_duration_secs(&self) -> f32 {
        let Some(newest) = self.newest_video_pts_90k else {
            return 0.0;
        };
        let first_key = self
            .packets
            .iter()
            .find(|p| p.is_video && p.is_key)
            .map(|p| p.pts_90k);
        match first_key {
            Some(oldest) if newest >= oldest => (newest - oldest) as f32 / 90_000.0,
            _ => 0.0,
        }
    }

    /// Extracts a self-contained snapshot starting from the earliest IDR keyframe in RAM.
    pub fn snapshot(
        &self,
        video_params: codec::Parameters,
        audio_params: codec::Parameters,
        video_time_base: Rational,
        audio_time_base: Rational,
    ) -> Result<ReplaySnapshot> {
        let start_idx = self
            .packets
            .iter()
            .position(|p| p.is_video && p.is_key)
            .ok_or(EncoderError::ReplayBufferEmpty)?;

        let first_key_90k = self.packets[start_idx].pts_90k;
        let first_key_video_raw = self.packets[start_idx].raw_pts;
        let cloned: Vec<BufferedPacket> = self.packets.iter().skip(start_idx).cloned().collect();

        Ok(ReplaySnapshot {
            packets: cloned,
            base_pts_90k: first_key_90k,
            base_video_raw_pts: first_key_video_raw,
            video_params,
            audio_params,
            video_time_base,
            audio_time_base,
        })
    }
}

/// Self-contained snapshot of encoded packets ready to be muxed to disk without stalling encoding.
pub struct ReplaySnapshot {
    packets: Vec<BufferedPacket>,
    base_pts_90k: i64,
    base_video_raw_pts: i64,
    video_params: codec::Parameters,
    audio_params: codec::Parameters,
    video_time_base: Rational,
    audio_time_base: Rational,
}

impl ReplaySnapshot {
    /// Writes the snapshot packets cleanly to `output_path` (`.mkv` or `.mp4`).
    pub fn write_to_file(self, output_path: &Path) -> Result<PathBuf> {
        if let Some(parent) = output_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|source| EncoderError::Io {
                path: parent.to_path_buf(),
                source,
            })?;
        }

        let mut octx = format::output(output_path)?;

        let mut v_ost = octx.add_stream(encoder::find(codec::Id::None))?;
        let v_idx = v_ost.index();
        v_ost.set_parameters(self.video_params);
        v_ost.set_time_base(self.video_time_base);

        let mut a_ost = octx.add_stream(encoder::find(codec::Id::None))?;
        let a_idx = a_ost.index();
        a_ost.set_parameters(self.audio_params);
        a_ost.set_time_base(self.audio_time_base);

        octx.write_header()?;

        let v_ost_tb = octx
            .stream(v_idx)
            .map_or(self.video_time_base, |s| s.time_base());
        let a_ost_tb = octx
            .stream(a_idx)
            .map_or(self.audio_time_base, |s| s.time_base());

        let base_audio_samples = (i128::from(self.base_pts_90k)
            * i128::from(self.audio_time_base.denominator())
            / (90_000 * i128::from(self.audio_time_base.numerator().max(1))))
            as i64;

        let mut last_v_dts: i64 = -1;
        let mut last_a_dts: i64 = -1;

        for mut item in self.packets {
            if item.is_video {
                let rel_pts = (item.raw_pts - self.base_video_raw_pts).max(0);
                let mut rel_dts = (item.raw_dts - self.base_video_raw_pts).max(0);
                if rel_dts <= last_v_dts {
                    rel_dts = last_v_dts + 1;
                }
                last_v_dts = rel_dts;
                let adj_pts = rel_pts.max(rel_dts);

                item.packet.set_pts(Some(adj_pts));
                item.packet.set_dts(Some(rel_dts));
                item.packet.set_position(-1);
                item.packet.set_stream(v_idx);
                item.packet.rescale_ts(self.video_time_base, v_ost_tb);
                item.packet.write_interleaved(&mut octx)?;
            } else {
                if item.pts_90k < self.base_pts_90k {
                    continue;
                }
                let rel_pts = (item.raw_pts - base_audio_samples).max(0);
                let mut rel_dts = (item.raw_dts - base_audio_samples).max(0);
                if rel_dts <= last_a_dts {
                    rel_dts = last_a_dts + 1;
                }
                last_a_dts = rel_dts;
                let adj_pts = rel_pts.max(rel_dts);

                item.packet.set_pts(Some(adj_pts));
                item.packet.set_dts(Some(rel_dts));
                item.packet.set_position(-1);
                item.packet.set_stream(a_idx);
                item.packet.rescale_ts(self.audio_time_base, a_ost_tb);
                item.packet.write_interleaved(&mut octx)?;
            }
        }

        octx.write_trailer()?;
        let _ = ffmpeg::Error::Exit;
        Ok(output_path.to_path_buf())
    }
}
