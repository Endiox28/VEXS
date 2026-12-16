//! Fast lossless container trim (`remux` without re-encoding) via `ffmpeg-next`.

use std::path::{Path, PathBuf};

use ffmpeg_next::media::Type;
use ffmpeg_next::{Rational, codec, encoder, format};
use tracing::info;

use crate::error::{EncoderError, Result};
use crate::probe::ensure_ffmpeg_init;

/// Probes total media duration in seconds (`>= 0.0`) from container headers.
pub fn probe_media_duration_secs(path: &Path) -> Result<f64> {
    ensure_ffmpeg_init()?;
    let ictx = format::input(path).map_err(|source| {
        EncoderError::InvalidConfig(format!("impossible de lire {} : {source}", path.display()))
    })?;
    let raw = ictx.duration();
    if raw > 0 {
        return Ok((raw as f64) / 1_000_000.0);
    }

    // Fallback: inspect individual stream durations if container duration is unset.
    let mut max_secs = 0.0_f64;
    for stream in ictx.streams() {
        let d = stream.duration();
        if d > 0 {
            let tb = stream.time_base();
            let tb_s = f64::from(tb.numerator()) / f64::from(tb.denominator().max(1));
            max_secs = max_secs.max((d as f64) * tb_s);
        }
    }
    Ok(max_secs)
}

/// Remuxes `[start_secs, end_secs]` from `src_path` into `dst_path` without re-encoding video or audio.
pub fn trim_media_lossless(
    src_path: &Path,
    dst_path: &Path,
    start_secs: f64,
    end_secs: f64,
) -> Result<PathBuf> {
    ensure_ffmpeg_init()?;

    if !start_secs.is_finite()
        || !end_secs.is_finite()
        || start_secs < 0.0
        || end_secs <= start_secs + 0.05
    {
        return Err(EncoderError::InvalidConfig(format!(
            "plage de découpe invalide ({start_secs:.2}s -> {end_secs:.2}s)"
        )));
    }

    let mut ictx = format::input(src_path)?;
    let mut octx = format::output(dst_path)?;

    let stream_count = ictx.streams().count();
    let mut mapping: Vec<Option<(usize, Rational, Rational)>> = vec![None; stream_count];
    let mut primary_video_in_idx: Option<usize> = None;

    for ist in ictx.streams() {
        let in_idx = ist.index();
        let kind = ist.parameters().medium();
        if !matches!(kind, Type::Video | Type::Audio | Type::Subtitle) {
            continue;
        }
        if kind == Type::Video && primary_video_in_idx.is_none() {
            primary_video_in_idx = Some(in_idx);
        }

        let mut ost = octx.add_stream(encoder::find(codec::Id::None))?;
        let out_idx = ost.index();
        ost.set_parameters(ist.parameters());
        ost.set_time_base(ist.time_base());
        mapping[in_idx] = Some((out_idx, ist.time_base(), ist.time_base()));
    }

    // Preserve any chapter markers intersecting the trimmed [start_secs, end_secs] range.
    let mut next_ch_id = 1_i64;
    for ch in ictx.chapters() {
        let tb = ch.time_base();
        let tb_ms = (f64::from(tb.numerator()) * 1000.0) / f64::from(tb.denominator().max(1));
        let ch_start_s = (ch.start() as f64) * tb_ms * 0.001;
        let ch_end_s = (ch.end() as f64) * tb_ms * 0.001;
        if ch_end_s <= start_secs || ch_start_s >= end_secs {
            continue;
        }
        let rel_start_ms = ((ch_start_s - start_secs).max(0.0) * 1000.0).round() as i64;
        let rel_end_ms =
            (((ch_end_s - start_secs).min(end_secs - start_secs)).max(0.0) * 1000.0).round() as i64;
        let title = ch.metadata().get("title").unwrap_or("Chapitre").to_owned();
        if rel_end_ms >= rel_start_ms {
            let _ = octx.add_chapter(
                next_ch_id,
                Rational(1, 1000),
                rel_start_ms,
                rel_end_ms.max(rel_start_ms + 1),
                &title,
            );
            next_ch_id += 1;
        }
    }

    octx.write_header()?;

    for (in_idx, entry) in mapping.iter_mut().enumerate() {
        if let Some((out_idx, in_tb, out_tb)) = entry
            && let Some(ost) = octx.stream(*out_idx)
        {
            *out_tb = ost.time_base();
            let _ = (in_idx, *in_tb);
        }
    }

    if start_secs > 0.05 {
        let seek_us = (start_secs * 1_000_000.0) as i64;
        let _ = ictx.seek(seek_us, ..);
    }

    let mut base_secs: Option<f64> = if start_secs <= 0.05 { Some(0.0) } else { None };
    let mut last_out_dts: Vec<i64> = vec![-1; stream_count];
    let mut packets_written = 0_u64;

    for (stream, mut packet) in ictx.packets() {
        let in_idx = stream.index();
        let Some((out_idx, in_tb, out_tb)) = mapping.get(in_idx).and_then(|e| *e) else {
            continue;
        };

        let tb_f = f64::from(in_tb.numerator()) / f64::from(in_tb.denominator().max(1));
        let raw_ts = packet.pts().or_else(|| packet.dts()).unwrap_or(0);
        let pkt_secs = (raw_ts as f64) * tb_f;

        if base_secs.is_none() {
            let is_anchor = match primary_video_in_idx {
                Some(v_idx) => in_idx == v_idx && packet.is_key(),
                None => pkt_secs >= start_secs - 0.05,
            };
            if !is_anchor {
                continue;
            }
            base_secs = Some(pkt_secs);
        }

        let origin_secs = base_secs.unwrap_or(start_secs);
        if pkt_secs < origin_secs - 0.05 {
            continue;
        }
        if pkt_secs > end_secs + 0.05 {
            if primary_video_in_idx.is_none() || Some(in_idx) == primary_video_in_idx {
                break;
            }
            continue;
        }

        let offset_ticks = (origin_secs / tb_f.max(1e-9)).round() as i64;
        if let Some(pts) = packet.pts() {
            packet.set_pts(Some((pts - offset_ticks).max(0)));
        }
        if let Some(dts) = packet.dts() {
            packet.set_dts(Some((dts - offset_ticks).max(0)));
        }

        packet.set_stream(out_idx);
        packet.rescale_ts(in_tb, out_tb);
        packet.set_position(-1);

        let min_dts = last_out_dts[out_idx] + 1;
        if let Some(dts) = packet.dts()
            && dts < min_dts
        {
            let diff = min_dts - dts;
            packet.set_dts(Some(min_dts));
            if let Some(pts) = packet.pts() {
                packet.set_pts(Some(pts + diff));
            }
        }
        if let Some(dts) = packet.dts() {
            last_out_dts[out_idx] = dts;
        }

        packet.write_interleaved(&mut octx)?;
        packets_written += 1;
    }

    octx.write_trailer()?;
    info!(
        src = %src_path.display(),
        dst = %dst_path.display(),
        start_secs,
        end_secs,
        packets_written,
        "trimmed media losslessly via remux"
    );

    if packets_written == 0 {
        return Err(EncoderError::InvalidConfig(
            "aucun paquet vidéo/audio trouvé dans la plage sélectionnée".to_owned(),
        ));
    }

    Ok(dst_path.to_path_buf())
}
