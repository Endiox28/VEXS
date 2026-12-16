//! Native `eframe` / `egui` studio binary for VEXS.

mod app;
mod audio_manager;
mod canvas_view;
mod capture_manager;
mod hotkeys;
mod logo;
mod media_manager;
mod panels;
mod render_worker;
mod studio_panels;
mod websocket;

use anyhow::Result;
use tracing_subscriber::EnvFilter;

use crate::app::VexsApp;
use crate::logo::StudioLogo;

fn main() -> Result<()> {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    tracing_subscriber::fmt().with_env_filter(filter).init();

    let studio_logo = StudioLogo::load_embedded();

    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("VEXS — Video Engine & eXchange Studio")
            .with_inner_size([1440.0, 900.0])
            .with_min_inner_size([960.0, 600.0])
            .with_icon(studio_logo.to_viewport_icon())
            .with_drag_and_drop(true),
        renderer: eframe::Renderer::Wgpu,
        system_font_fallback: false,
        ..Default::default()
    };

    eframe::run_native(
        "VEXS — Video Engine & eXchange Studio",
        native_options,
        Box::new(move |cc| Ok(Box::new(VexsApp::new(cc, &studio_logo)?))),
    )
    .map_err(|err| anyhow::anyhow!("failed to launch eframe application: {err}"))?;

    Ok(())
}
