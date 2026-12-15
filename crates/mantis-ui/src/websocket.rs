//! Lightweight local WebSocket remote-control server (`127.0.0.1:4455`) using `tokio-tungstenite`.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, RwLock};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use futures_util::{SinkExt, StreamExt};
use serde::{Deserialize, Serialize};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{oneshot, watch};
use tokio_tungstenite::accept_async;
use tokio_tungstenite::tungstenite::Message;
use tracing::{info, warn};

/// Default bind address matching standard studio WebSocket control port `4455`.
pub const DEFAULT_WS_BIND_ADDR: &str = "127.0.0.1:4455";

/// Lightweight scene descriptor exposed over WebSocket JSON responses.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct WsSceneInfo {
    pub id: String,
    pub name: String,
}

/// Thread-safe snapshot of studio state read directly by async WebSocket handlers.
#[derive(Debug, Clone, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct StudioWsSnapshot {
    pub scenes: Vec<WsSceneInfo>,
    pub current_preview_scene: String,
    pub current_program_scene: String,
    pub studio_mode: bool,
    pub recording_active: bool,
    pub streaming_active: bool,
    pub replay_active: bool,
}

/// Commands requiring UI-thread execution with an async oneshot reply channel.
pub enum WsCommandKind {
    SetCurrentScene(String),
    SaveReplayBuffer,
    ToggleRecord,
    ToggleStream,
}

/// Queued inbound WebSocket command waiting for [`crate::app::MantisApp`] execution.
pub struct WsPendingCommand {
    pub kind: WsCommandKind,
    pub reply_tx: oneshot::Sender<std::result::Result<serde_json::Value, String>>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawWsRequest {
    command: Option<String>,
    request_type: Option<String>,
    op: Option<String>,
    request_id: Option<String>,
    scene: Option<String>,
    scene_name: Option<String>,
    scene_id: Option<String>,
}

/// Parsed WebSocket command envelope.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParsedWsRequest {
    GetSceneList {
        request_id: Option<String>,
    },
    GetStatus {
        request_id: Option<String>,
    },
    SetCurrentScene {
        request_id: Option<String>,
        scene: String,
    },
    SaveReplayBuffer {
        request_id: Option<String>,
    },
    ToggleRecord {
        request_id: Option<String>,
    },
    ToggleStream {
        request_id: Option<String>,
    },
}

/// Parses an inbound JSON text message into a normalized [`ParsedWsRequest`].
pub fn parse_ws_request(raw_json: &str) -> std::result::Result<ParsedWsRequest, String> {
    let env: RawWsRequest =
        serde_json::from_str(raw_json).map_err(|err| format!("JSON invalide : {err}"))?;
    let cmd_name = env
        .command
        .or(env.request_type)
        .or(env.op)
        .ok_or_else(|| "Champ 'command' ou 'requestType' manquant".to_owned())?;
    let request_id = env.request_id;

    match cmd_name.trim() {
        "GetSceneList" => Ok(ParsedWsRequest::GetSceneList { request_id }),
        "GetStatus" => Ok(ParsedWsRequest::GetStatus { request_id }),
        "SetCurrentScene" | "SetCurrentProgramScene" => {
            let target = env
                .scene
                .or(env.scene_name)
                .or(env.scene_id)
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| "Paramètre 'scene' manquant".to_owned())?;
            Ok(ParsedWsRequest::SetCurrentScene {
                request_id,
                scene: target,
            })
        }
        "SaveReplayBuffer" => Ok(ParsedWsRequest::SaveReplayBuffer { request_id }),
        "ToggleRecord" => Ok(ParsedWsRequest::ToggleRecord { request_id }),
        "ToggleStream" => Ok(ParsedWsRequest::ToggleStream { request_id }),
        other => Err(format!("Commande inconnue : {other}")),
    }
}

/// Background WebSocket API server handle owned by [`crate::app::MantisApp`].
pub struct WsApiServer {
    snapshot: Arc<RwLock<StudioWsSnapshot>>,
    cmd_rx: Receiver<WsPendingCommand>,
    listening: Arc<AtomicBool>,
    bind_error: Arc<RwLock<Option<String>>>,
    shutdown_tx: Option<watch::Sender<bool>>,
    worker: Option<JoinHandle<()>>,
}

impl WsApiServer {
    /// Launches the local WebSocket API server on `bind_addr` (e.g. `"127.0.0.1:4455"`).
    pub fn start(bind_addr: &str, wakeup: Arc<dyn Fn() + Send + Sync>) -> Self {
        let snapshot = Arc::new(RwLock::new(StudioWsSnapshot::default()));
        let (cmd_tx, cmd_rx) = mpsc::channel();
        let listening = Arc::new(AtomicBool::new(false));
        let bind_error = Arc::new(RwLock::new(None));
        let (shutdown_tx, shutdown_rx) = watch::channel(false);

        let snap_clone = Arc::clone(&snapshot);
        let listening_clone = Arc::clone(&listening);
        let err_clone = Arc::clone(&bind_error);
        let addr_owned = bind_addr.to_owned();

        let worker = thread::Builder::new()
            .name("mantis-ws-api".to_owned())
            .spawn(move || {
                let rt = match tokio::runtime::Builder::new_multi_thread()
                    .worker_threads(2)
                    .enable_all()
                    .build()
                {
                    Ok(rt) => rt,
                    Err(err) => {
                        if let Ok(mut g) = err_clone.write() {
                            *g = Some(format!("Tokio runtime error: {err}"));
                        }
                        return;
                    }
                };

                rt.block_on(run_ws_accept_loop(
                    addr_owned,
                    snap_clone,
                    cmd_tx,
                    wakeup,
                    listening_clone,
                    err_clone,
                    shutdown_rx,
                ));
            })
            .ok();

        Self {
            snapshot,
            cmd_rx,
            listening,
            bind_error,
            shutdown_tx: Some(shutdown_tx),
            worker,
        }
    }

    /// Updates the read-only studio snapshot served to `GetSceneList` / `GetStatus`.
    pub fn update_snapshot(&self, next: StudioWsSnapshot) {
        if let Ok(mut guard) = self.snapshot.write() {
            *guard = next;
        }
    }

    /// Drains the next queued mutating WebSocket command on the UI thread.
    pub fn poll_command(&self) -> Option<WsPendingCommand> {
        self.cmd_rx.try_recv().ok()
    }

    /// Returns `true` when the WebSocket listener socket is bound and active.
    #[must_use]
    pub fn is_listening(&self) -> bool {
        self.listening.load(Ordering::Relaxed)
    }

    /// Returns a concise status string for the UI status bar.
    #[must_use]
    pub fn status_label(&self) -> String {
        if self.is_listening() {
            format!("WS {DEFAULT_WS_BIND_ADDR}")
        } else if let Ok(g) = self.bind_error.read()
            && let Some(err) = g.as_ref()
        {
            format!("WS Inactif ({err})")
        } else {
            "WS Démarrage...".to_owned()
        }
    }

    /// Stops the WebSocket runtime and joins the worker thread cleanly.
    pub fn shutdown(&mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(true);
        }
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for WsApiServer {
    fn drop(&mut self) {
        self.shutdown();
    }
}

async fn run_ws_accept_loop(
    bind_addr: String,
    snapshot: Arc<RwLock<StudioWsSnapshot>>,
    cmd_tx: Sender<WsPendingCommand>,
    wakeup: Arc<dyn Fn() + Send + Sync>,
    listening: Arc<AtomicBool>,
    bind_error: Arc<RwLock<Option<String>>>,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    let listener = match TcpListener::bind(&bind_addr).await {
        Ok(l) => {
            listening.store(true, Ordering::Release);
            info!(addr = %bind_addr, "WebSocket control API listening");
            l
        }
        Err(err) => {
            warn!(addr = %bind_addr, error = %err, "failed to bind WebSocket control API");
            if let Ok(mut g) = bind_error.write() {
                *g = Some(err.to_string());
            }
            return;
        }
    };

    loop {
        tokio::select! {
            _ = shutdown_rx.changed() => {
                if *shutdown_rx.borrow() {
                    break;
                }
            }
            accepted = listener.accept() => {
                match accepted {
                    Ok((stream, peer)) => {
                        let snap = Arc::clone(&snapshot);
                        let tx = cmd_tx.clone();
                        let wake = Arc::clone(&wakeup);
                        let conn_shutdown = shutdown_rx.clone();
                        tokio::spawn(async move {
                            handle_ws_connection(stream, peer.to_string(), snap, tx, wake, conn_shutdown).await;
                        });
                    }
                    Err(err) => {
                        warn!(error = %err, "WebSocket accept error");
                        tokio::time::sleep(Duration::from_millis(50)).await;
                    }
                }
            }
        }
    }

    listening.store(false, Ordering::Release);
}

async fn handle_ws_connection(
    stream: TcpStream,
    peer: String,
    snapshot: Arc<RwLock<StudioWsSnapshot>>,
    cmd_tx: Sender<WsPendingCommand>,
    wakeup: Arc<dyn Fn() + Send + Sync>,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    let ws = match accept_async(stream).await {
        Ok(ws) => ws,
        Err(err) => {
            warn!(peer = %peer, error = %err, "WebSocket handshake failed");
            return;
        }
    };
    let (mut sink, mut source) = ws.split();

    loop {
        tokio::select! {
            _ = shutdown_rx.changed() => {
                if *shutdown_rx.borrow() {
                    break;
                }
            }
            next_msg = source.next() => {
                let Some(msg_res) = next_msg else {
                    break;
                };
                match msg_res {
                    Ok(Message::Text(txt)) => {
                        let response = process_json_message(&txt, &snapshot, &cmd_tx, &wakeup).await;
                        if sink.send(Message::text(response)).await.is_err() {
                            break;
                        }
                    }
                    Ok(Message::Ping(payload)) => {
                        if sink.send(Message::Pong(payload)).await.is_err() {
                            break;
                        }
                    }
                    Ok(Message::Close(_)) | Err(_) => break,
                    _ => {}
                }
            }
        }
    }
}

async fn process_json_message(
    raw: &str,
    snapshot: &Arc<RwLock<StudioWsSnapshot>>,
    cmd_tx: &Sender<WsPendingCommand>,
    wakeup: &Arc<dyn Fn() + Send + Sync>,
) -> String {
    match parse_ws_request(raw) {
        Ok(ParsedWsRequest::GetSceneList { request_id }) => {
            let snap = snapshot.read().map(|g| g.clone()).unwrap_or_default();
            serde_json::json!({
                "ok": true,
                "command": "GetSceneList",
                "requestId": request_id,
                "currentPreviewScene": snap.current_preview_scene,
                "currentProgramScene": snap.current_program_scene,
                "studioMode": snap.studio_mode,
                "scenes": snap.scenes,
            })
            .to_string()
        }
        Ok(ParsedWsRequest::GetStatus { request_id }) => {
            let snap = snapshot.read().map(|g| g.clone()).unwrap_or_default();
            serde_json::json!({
                "ok": true,
                "command": "GetStatus",
                "requestId": request_id,
                "studioMode": snap.studio_mode,
                "recordingActive": snap.recording_active,
                "streamingActive": snap.streaming_active,
                "replayActive": snap.replay_active,
            })
            .to_string()
        }
        Ok(ParsedWsRequest::SetCurrentScene { request_id, scene }) => {
            dispatch_ui_command(
                "SetCurrentScene",
                request_id,
                WsCommandKind::SetCurrentScene(scene),
                cmd_tx,
                wakeup,
            )
            .await
        }
        Ok(ParsedWsRequest::SaveReplayBuffer { request_id }) => {
            dispatch_ui_command(
                "SaveReplayBuffer",
                request_id,
                WsCommandKind::SaveReplayBuffer,
                cmd_tx,
                wakeup,
            )
            .await
        }
        Ok(ParsedWsRequest::ToggleRecord { request_id }) => {
            dispatch_ui_command(
                "ToggleRecord",
                request_id,
                WsCommandKind::ToggleRecord,
                cmd_tx,
                wakeup,
            )
            .await
        }
        Ok(ParsedWsRequest::ToggleStream { request_id }) => {
            dispatch_ui_command(
                "ToggleStream",
                request_id,
                WsCommandKind::ToggleStream,
                cmd_tx,
                wakeup,
            )
            .await
        }
        Err(err) => serde_json::json!({
            "ok": false,
            "error": err,
        })
        .to_string(),
    }
}

async fn dispatch_ui_command(
    command_label: &str,
    request_id: Option<String>,
    kind: WsCommandKind,
    cmd_tx: &Sender<WsPendingCommand>,
    wakeup: &Arc<dyn Fn() + Send + Sync>,
) -> String {
    let (reply_tx, reply_rx) = oneshot::channel();
    if cmd_tx.send(WsPendingCommand { kind, reply_tx }).is_err() {
        return serde_json::json!({
            "ok": false,
            "command": command_label,
            "requestId": request_id,
            "error": "Interface MantisStudio fermée",
        })
        .to_string();
    }
    wakeup();

    match tokio::time::timeout(Duration::from_millis(800), reply_rx).await {
        Ok(Ok(Ok(data))) => serde_json::json!({
            "ok": true,
            "command": command_label,
            "requestId": request_id,
            "data": data,
        })
        .to_string(),
        Ok(Ok(Err(err))) => serde_json::json!({
            "ok": false,
            "command": command_label,
            "requestId": request_id,
            "error": err,
        })
        .to_string(),
        Ok(Err(_)) | Err(_) => serde_json::json!({
            "ok": false,
            "command": command_label,
            "requestId": request_id,
            "error": "Délai dépassé côté interface",
        })
        .to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_supported_websocket_commands() -> std::result::Result<(), String> {
        assert_eq!(
            parse_ws_request(r#"{"command":"GetSceneList","requestId":"1"}"#)?,
            ParsedWsRequest::GetSceneList {
                request_id: Some("1".to_owned()),
            }
        );
        assert_eq!(
            parse_ws_request(r#"{"requestType":"SetCurrentScene","sceneName":"Jeu"}"#)?,
            ParsedWsRequest::SetCurrentScene {
                request_id: None,
                scene: "Jeu".to_owned(),
            }
        );
        assert_eq!(
            parse_ws_request(r#"{"command":"SaveReplayBuffer"}"#)?,
            ParsedWsRequest::SaveReplayBuffer { request_id: None }
        );
        assert_eq!(
            parse_ws_request(r#"{"command":"ToggleRecord"}"#)?,
            ParsedWsRequest::ToggleRecord { request_id: None }
        );
        assert_eq!(
            parse_ws_request(r#"{"command":"ToggleStream"}"#)?,
            ParsedWsRequest::ToggleStream { request_id: None }
        );
        assert!(parse_ws_request(r#"{"command":"UnknownOp"}"#).is_err());
        Ok(())
    }
}
