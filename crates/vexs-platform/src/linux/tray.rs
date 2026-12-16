//! Linux system tray implementation via `tray-icon` and a dedicated GTK loop thread.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use tracing::{info, warn};
use tray_icon::menu::{Menu, MenuEvent, MenuItem, PredefinedMenuItem};
use tray_icon::{Icon, TrayIconBuilder};

use crate::error::{PlatformError, Result};
use crate::tray::{
    SystemTrayHandle, TrayAction, TrayIconData, TrayWakeupCallback, default_tray_icon_rgba,
};

/// Linux AppIndicator / GTK tray handle running its own isolated event thread.
pub struct LinuxSystemTray {
    rx: Receiver<TrayAction>,
    running: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl LinuxSystemTray {
    /// Spawns a dedicated GTK/AppIndicator thread hosting the tray icon and menu.
    pub fn spawn(icon: Option<TrayIconData>, wakeup: Option<TrayWakeupCallback>) -> Result<Self> {
        let (action_tx, action_rx) = mpsc::channel();
        let (ready_tx, ready_rx) = mpsc::sync_channel::<std::result::Result<(), String>>(1);
        let running = Arc::new(AtomicBool::new(true));
        let thread_running = Arc::clone(&running);

        let handle = thread::Builder::new()
            .name("vexs-tray".to_owned())
            .spawn(move || {
                if let Err(err) = gtk::init() {
                    let _ = ready_tx.send(Err(format!("GTK init unavailable: {err}")));
                    return;
                }

                let (icon_rgba, icon_w, icon_h) = match icon {
                    Some(data)
                        if data.width > 0
                            && data.height > 0
                            && data.rgba.len()
                                == (data.width as usize) * (data.height as usize) * 4 =>
                    {
                        (data.rgba, data.width, data.height)
                    }
                    _ => {
                        let size = 32_u32;
                        (default_tray_icon_rgba(size), size, size)
                    }
                };
                let icon = match Icon::from_rgba(icon_rgba, icon_w, icon_h) {
                    Ok(ic) => ic,
                    Err(err) => {
                        let _ = ready_tx.send(Err(format!("tray icon RGBA error: {err}")));
                        return;
                    }
                };

                let menu = Menu::new();
                let item_toggle = MenuItem::new("Afficher / Masquer", true, None);
                let item_replay = MenuItem::new("Sauvegarder le Replay", true, None);
                let item_quit = MenuItem::new("Quitter VEXS", true, None);

                let id_toggle = item_toggle.id().clone();
                let id_replay = item_replay.id().clone();
                let id_quit = item_quit.id().clone();

                let sep = PredefinedMenuItem::separator();
                if let Err(err) = menu.append_items(&[&item_toggle, &item_replay, &sep, &item_quit])
                {
                    let _ = ready_tx.send(Err(format!("tray menu append error: {err}")));
                    return;
                }

                let tray = match TrayIconBuilder::new()
                    .with_menu(Box::new(menu))
                    .with_tooltip("VEXS — Video Engine & eXchange Studio")
                    .with_title("VEXS")
                    .with_icon(icon)
                    .build()
                {
                    Ok(tray) => tray,
                    Err(err) => {
                        let _ = ready_tx.send(Err(format!("tray build failed: {err}")));
                        return;
                    }
                };

                info!("Linux system tray icon initialized");
                let _ = ready_tx.send(Ok(()));

                let menu_rx = MenuEvent::receiver();
                while thread_running.load(Ordering::Acquire) {
                    while gtk::events_pending() {
                        gtk::main_iteration_do(false);
                    }
                    while let Ok(event) = menu_rx.try_recv() {
                        let mapped = if event.id == id_toggle {
                            Some(TrayAction::ToggleVisibility)
                        } else if event.id == id_replay {
                            Some(TrayAction::SaveReplay)
                        } else if event.id == id_quit {
                            Some(TrayAction::Quit)
                        } else {
                            None
                        };
                        if let Some(action) = mapped {
                            let _ = action_tx.send(action);
                            if let Some(cb) = &wakeup {
                                cb();
                            }
                        }
                    }
                    thread::sleep(Duration::from_millis(45));
                }

                drop(tray);
            })
            .map_err(|err| PlatformError::Portal(format!("failed to spawn tray thread: {err}")))?;

        match ready_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                rx: action_rx,
                running,
                thread: Some(handle),
            }),
            Ok(Err(reason)) => {
                running.store(false, Ordering::Release);
                let _ = handle.join();
                warn!(reason = %reason, "system tray unavailable on this desktop session");
                Err(PlatformError::Portal(reason))
            }
            Err(_) => {
                running.store(false, Ordering::Release);
                let _ = handle.join();
                Err(PlatformError::Portal(
                    "tray thread exited before initialization".to_owned(),
                ))
            }
        }
    }
}

impl SystemTrayHandle for LinuxSystemTray {
    fn poll_action(&mut self) -> Option<TrayAction> {
        self.rx.try_recv().ok()
    }

    fn shutdown(&mut self) {
        self.running.store(false, Ordering::Release);
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for LinuxSystemTray {
    fn drop(&mut self) {
        self.shutdown();
    }
}
