//! CPU vector rasterizers for Text overlays and hollow rounded Frame borders.

use ab_glyph::{Font, FontRef, PxScale, ScaleFont, point};

/// Default logical dimensions for a text source before it has been rasterized.
pub const DEFAULT_TEXT_SOURCE_SIZE: [f32; 2] = [320.0, 72.0];

/// Rasterized RGBA8 pixel buffer ready for GPU texture upload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RasterizedOverlay {
    /// Texture width in pixels (`>= 1`).
    pub width: u32,
    /// Texture height in pixels (`>= 1`).
    pub height: u32,
    /// Tightly packed `Rgba8Unorm` bytes (`width * height * 4`).
    pub rgba: Vec<u8>,
}

/// Parameters controlling vector text rasterization.
#[derive(Debug, Clone, Copy)]
pub struct TextRasterConfig<'a> {
    /// Multi-line text content to render.
    pub text: &'a str,
    /// Target font size in pixels.
    pub font_size: f32,
    /// Foreground RGBA color in `[0.0, 1.0]`.
    pub color: [f32; 4],
    /// Whether to draw an offset drop shadow behind characters.
    pub drop_shadow: bool,
    /// Drop shadow RGBA color in `[0.0, 1.0]`.
    pub shadow_color: [f32; 4],
    /// Use `Hack` monospace font instead of `Ubuntu Light`.
    pub monospace: bool,
}

/// Rasterizes multi-line text using embedded OpenType fonts (`Ubuntu` or `Hack`) into RGBA8.
#[must_use]
pub fn rasterize_text_rgba(cfg: TextRasterConfig<'_>) -> RasterizedOverlay {
    let font_bytes = if cfg.monospace {
        epaint_default_fonts::HACK_REGULAR
    } else {
        epaint_default_fonts::UBUNTU_LIGHT
    };
    let Ok(font) = FontRef::try_from_slice(font_bytes) else {
        return RasterizedOverlay {
            width: 16,
            height: 16,
            rgba: vec![0; 16 * 16 * 4],
        };
    };

    let font_size = cfg.font_size.clamp(8.0, 300.0);
    let scaled = font.as_scaled(PxScale::from(font_size));
    let line_height = (scaled.height() + scaled.line_gap().max(font_size * 0.12)).max(font_size);
    let ascent = scaled.ascent();

    let shadow_offset = if cfg.drop_shadow {
        let off = (font_size * 0.06).clamp(1.0, 8.0);
        [off.round(), off.round()]
    } else {
        [0.0, 0.0]
    };

    let pad = 10.0_f32;
    let lines: Vec<&str> = if cfg.text.is_empty() {
        vec![" "]
    } else {
        cfg.text.lines().collect()
    };

    let mut glyphs = Vec::new();
    let mut max_line_width = 1.0_f32;

    for (line_idx, line) in lines.iter().enumerate() {
        let mut caret_x = pad;
        let baseline_y = pad + ascent + (line_idx as f32) * line_height;
        let mut prev_id = None;
        for ch in line.chars() {
            let id = font.glyph_id(ch);
            if let Some(prev) = prev_id {
                caret_x += scaled.kern(prev, id);
            }
            let glyph = id.with_scale_and_position(scaled.scale(), point(caret_x, baseline_y));
            glyphs.push(glyph);
            caret_x += scaled.h_advance(id);
            prev_id = Some(id);
        }
        max_line_width = max_line_width.max(caret_x + pad);
    }

    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = 0.0_f32;
    let mut max_y = 0.0_f32;
    let mut outlined = Vec::with_capacity(glyphs.len());

    for glyph in glyphs {
        if let Some(og) = font.outline_glyph(glyph) {
            let b = og.px_bounds();
            min_x = min_x.min(b.min.x);
            min_y = min_y.min(b.min.y);
            max_x = max_x.max(b.max.x);
            max_y = max_y.max(b.max.y);
            outlined.push(og);
        }
    }

    if outlined.is_empty() || !min_x.is_finite() {
        let w = (max_line_width.ceil() as u32).clamp(32, 4096);
        let h = ((lines.len() as f32 * line_height + pad * 2.0).ceil() as u32).clamp(24, 4096);
        return RasterizedOverlay {
            width: w,
            height: h,
            rgba: vec![0; (w as usize) * (h as usize) * 4],
        };
    }

    let shift_x = pad - min_x;
    let shift_y = pad - min_y;
    let width = ((max_x - min_x + pad * 2.0 + shadow_offset[0]).ceil() as u32).clamp(16, 4096);
    let height = ((max_y - min_y + pad * 2.0 + shadow_offset[1]).ceil() as u32).clamp(16, 4096);
    let w_usize = width as usize;
    let h_usize = height as usize;

    let mut fg_cov = vec![0.0_f32; w_usize * h_usize];
    let mut sh_cov = vec![0.0_f32; w_usize * h_usize];

    for og in &outlined {
        let bounds = og.px_bounds();
        let ox = (bounds.min.x + shift_x).round() as i32;
        let oy = (bounds.min.y + shift_y).round() as i32;
        let shx = ox + shadow_offset[0] as i32;
        let shy = oy + shadow_offset[1] as i32;

        og.draw(|gx, gy, cov| {
            let px = ox + gx as i32;
            let py = oy + gy as i32;
            if px >= 0 && py >= 0 && (px as usize) < w_usize && (py as usize) < h_usize {
                let idx = (py as usize) * w_usize + (px as usize);
                fg_cov[idx] = fg_cov[idx].max(cov.clamp(0.0, 1.0));
            }
            if cfg.drop_shadow {
                let sx = shx + gx as i32;
                let sy = shy + gy as i32;
                if sx >= 0 && sy >= 0 && (sx as usize) < w_usize && (sy as usize) < h_usize {
                    let sidx = (sy as usize) * w_usize + (sx as usize);
                    sh_cov[sidx] = sh_cov[sidx].max(cov.clamp(0.0, 1.0));
                }
            }
        });
    }

    let mut rgba = vec![0_u8; w_usize * h_usize * 4];
    for idx in 0..(w_usize * h_usize) {
        let fa = (fg_cov[idx] * cfg.color[3]).clamp(0.0, 1.0);
        let sa = if cfg.drop_shadow {
            (sh_cov[idx] * cfg.shadow_color[3]).clamp(0.0, 1.0)
        } else {
            0.0
        };

        // Composite foreground text over drop shadow in straight RGBA space for ALPHA_BLENDING.
        let out_a = fa + sa * (1.0 - fa);
        if out_a <= 1e-4 {
            continue;
        }
        let inv_a = 1.0 / out_a;
        let r = (cfg.color[0] * fa + cfg.shadow_color[0] * sa * (1.0 - fa)) * inv_a;
        let g = (cfg.color[1] * fa + cfg.shadow_color[1] * sa * (1.0 - fa)) * inv_a;
        let b = (cfg.color[2] * fa + cfg.shadow_color[2] * sa * (1.0 - fa)) * inv_a;

        let out = &mut rgba[idx * 4..idx * 4 + 4];
        out[0] = (r.clamp(0.0, 1.0) * 255.0).round() as u8;
        out[1] = (g.clamp(0.0, 1.0) * 255.0).round() as u8;
        out[2] = (b.clamp(0.0, 1.0) * 255.0).round() as u8;
        out[3] = (out_a * 255.0).round() as u8;
    }

    RasterizedOverlay {
        width,
        height,
        rgba,
    }
}

/// Rasterizes a hollow rectangular border/frame with optional rounded corners into RGBA8.
#[must_use]
pub fn rasterize_frame_rgba(
    rgba_color: [f32; 4],
    size: [u32; 2],
    border_thickness: f32,
    corner_radius: f32,
) -> RasterizedOverlay {
    let width = size[0].clamp(8, 4096);
    let height = size[1].clamp(8, 4096);
    let w_f = width as f32;
    let h_f = height as f32;
    let half_w = w_f * 0.5;
    let half_h = h_f * 0.5;
    let max_rad = half_w.min(half_h);
    let outer_r = corner_radius.clamp(0.0, max_rad);
    let thickness = border_thickness.clamp(1.0, max_rad);

    let r_u8 = (rgba_color[0].clamp(0.0, 1.0) * 255.0).round() as u8;
    let g_u8 = (rgba_color[1].clamp(0.0, 1.0) * 255.0).round() as u8;
    let b_u8 = (rgba_color[2].clamp(0.0, 1.0) * 255.0).round() as u8;
    let base_a = rgba_color[3].clamp(0.0, 1.0);

    let mut out = vec![0_u8; (width as usize) * (height as usize) * 4];
    for y in 0..height {
        let py = (y as f32 + 0.5) - half_h;
        for x in 0..width {
            let px = (x as f32 + 0.5) - half_w;
            let outer_sdf = rounded_box_sdf(px, py, half_w, half_h, outer_r);
            let inner_half_w = (half_w - thickness).max(0.0);
            let inner_half_h = (half_h - thickness).max(0.0);
            let inner_r = (outer_r - thickness).max(0.0);
            let inner_sdf = rounded_box_sdf(px, py, inner_half_w, inner_half_h, inner_r);

            // Smooth 1px anti-aliased edge on both outer and inner boundaries.
            let outer_cov = (0.5 - outer_sdf).clamp(0.0, 1.0);
            let inner_cov = (inner_sdf + 0.5).clamp(0.0, 1.0);
            let coverage = (outer_cov * inner_cov).clamp(0.0, 1.0);
            if coverage <= 1e-4 {
                continue;
            }
            let idx = ((y as usize) * (width as usize) + (x as usize)) * 4;
            out[idx] = r_u8;
            out[idx + 1] = g_u8;
            out[idx + 2] = b_u8;
            out[idx + 3] = ((coverage * base_a) * 255.0).round() as u8;
        }
    }

    RasterizedOverlay {
        width,
        height,
        rgba: out,
    }
}

fn rounded_box_sdf(px: f32, py: f32, half_w: f32, half_h: f32, radius: f32) -> f32 {
    let bx = (half_w - radius).max(0.0);
    let by = (half_h - radius).max(0.0);
    let qx = px.abs() - bx;
    let qy = py.abs() - by;
    let out_dist = (qx.max(0.0).powi(2) + qy.max(0.0).powi(2)).sqrt();
    let in_dist = qx.max(qy).min(0.0);
    out_dist + in_dist - radius
}
