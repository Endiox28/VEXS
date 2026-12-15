//! Network streaming URL formatting and muxer helpers for RTMP / RTMPS (FLV) and SRT (MPEG-TS).

use mantis_core::StreamProtocol;

use crate::error::{EncoderError, Result};

/// Builds the full FFmpeg ingest URL and selects the matching muxer format (`flv` or `mpegts`).
pub fn build_stream_target(
    protocol: StreamProtocol,
    server_url: &str,
    stream_key: &str,
) -> Result<(String, &'static str)> {
    let trimmed_url = server_url.trim();
    if trimmed_url.is_empty() {
        return Err(EncoderError::InvalidConfig(
            "l'URL du serveur de streaming ne peut pas être vide".to_owned(),
        ));
    }

    let trimmed_key = stream_key.trim();
    let full_url = match protocol {
        StreamProtocol::Rtmp | StreamProtocol::Rtmps => {
            let base = if trimmed_url.contains("://") {
                trimmed_url.to_owned()
            } else if protocol == StreamProtocol::Rtmps {
                format!("rtmps://{trimmed_url}")
            } else {
                format!("rtmp://{trimmed_url}")
            };

            if trimmed_key.is_empty() {
                base
            } else if base.ends_with('/') {
                format!("{base}{trimmed_key}")
            } else {
                format!("{base}/{trimmed_key}")
            }
        }
        StreamProtocol::Srt => {
            let base = if trimmed_url.contains("://") {
                trimmed_url.to_owned()
            } else {
                format!("srt://{trimmed_url}")
            };

            if trimmed_key.is_empty() || base.contains("streamid=") {
                base
            } else if base.contains('?') {
                format!("{base}&streamid={trimmed_key}")
            } else {
                format!("{base}?streamid={trimmed_key}")
            }
        }
    };

    Ok((full_url, protocol.muxer_format()))
}

/// Returns a redacted URL string safe for logs and UI status messages (never includes stream key).
#[must_use]
pub fn redacted_server_label(server_url: &str) -> String {
    let trimmed = server_url.trim();
    if let Some((prefix, _query)) = trimmed.split_once('?') {
        prefix.to_owned()
    } else {
        trimmed.to_owned()
    }
}
