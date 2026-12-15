//! OS-agnostic system tray abstraction for quick studio actions.

use std::sync::Arc;

/// High-level actions triggered from the desktop tray menu.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrayAction {
    /// Toggle main studio window visibility (show / hide).
    ToggleVisibility,
    /// Save the active RAM Replay Buffer snapshot to disk.
    SaveReplay,
    /// Exit MantisStudio cleanly.
    Quit,
}

/// Pre-decoded RGBA8 pixels passed to OS desktop tray backends.
#[derive(Debug, Clone)]
pub struct TrayIconData {
    /// Tightly packed RGBA8 pixel buffer (`width * height * 4` bytes).
    pub rgba: Vec<u8>,
    /// Icon width in pixels.
    pub width: u32,
    /// Icon height in pixels.
    pub height: u32,
}

/// Optional callback invoked when a tray event arrives so UI loops can repaint immediately.
pub type TrayWakeupCallback = Arc<dyn Fn() + Send + Sync>;

/// Running OS tray icon handle polled by the UI event loop.
pub trait SystemTrayHandle: Send {
    /// Returns the next queued tray menu action, if any.
    fn poll_action(&mut self) -> Option<TrayAction>;

    /// Stops the tray backend and removes the icon cleanly.
    fn shutdown(&mut self);
}

/// Generates a 32x32 RGBA8 studio icon (dark slate badge with emerald mantis lens accent).
#[must_use]
pub fn default_tray_icon_rgba(size: u32) -> Vec<u8> {
    let size = size.max(16);
    let mut rgba = vec![0_u8; (size as usize) * (size as usize) * 4];
    let center = (size as f32) * 0.5;
    let outer_r = center - 1.5;
    let inner_r = outer_r * 0.48;

    for y in 0..size {
        for x in 0..size {
            let dx = (x as f32 + 0.5) - center;
            let dy = (y as f32 + 0.5) - center;
            let dist = (dx * dx + dy * dy).sqrt();
            if dist > outer_r + 0.8 {
                continue;
            }
            let edge_cov = (outer_r + 0.8 - dist).clamp(0.0, 1.0);
            let is_ring = dist <= outer_r && dist >= inner_r * 1.15;
            let is_core = dist < inner_r * 0.72;

            let (r, g, b) = if is_core {
                // Emerald studio core dot
                (52_u8, 211_u8, 153_u8)
            } else if is_ring {
                // Cyan-emerald outer lens bezel
                (34_u8, 197_u8, 94_u8)
            } else {
                // Deep dark studio frame
                (17_u8, 24_u8, 39_u8)
            };
            let idx = ((y as usize) * (size as usize) + (x as usize)) * 4;
            rgba[idx] = r;
            rgba[idx + 1] = g;
            rgba[idx + 2] = b;
            rgba[idx + 3] = (edge_cov * 255.0).round() as u8;
        }
    }
    rgba
}
