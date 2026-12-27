// ============================================================================
// SearchWala — Voice typing: HTTP and WebSocket endpoints
//
//   GET    /api/voice/status        which backends can start
//   POST   /api/voice/model         download the local model
//   POST   /api/voice/model/cancel  stop the download
//   DELETE /api/voice/model         delete the local model
//   POST   /api/voice/files         add a model by its Hugging Face link
//   DELETE /api/voice/files         stop adding, or delete an added model
//   GET    /api/voice               WebSocket, one recording
//
// WebSocket: the page sends `{"type":"start",...SessionConfig}`, then binary
// frames of 16 kHz mono 16-bit little-endian PCM, then `{"type":"stop"}` or
// `{"type":"cancel"}`. The server sends `VoiceEvent`s.
//
// All routes answer only SearchWala's own page. The rest of the API is open to
// other origins, and browsers do not apply CORS to WebSockets at all, so
// without this check any website could use the engine through a visitor.
// ============================================================================

use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use axum::extract::rejection::JsonRejection;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::State;
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use tokio::sync::Semaphore;
use tokio::time::timeout;

use super::backend::{
    BackendKind, BackendStatus, EndReason, SessionConfig, SpeechBackend, VoiceError, VoiceEvent,
    SAMPLE_RATE,
};
use super::custom::CustomBackend;
use super::local::{LocalBackend, LANGUAGES};
use super::model::{ModelFile, ModelStore};

/// Longest recording.
const MAX_SECONDS: usize = 10 * 60;
/// Stop after this long without a new word.
const SILENCE_SECONDS: usize = 60;
/// Two seconds of audio; the page sends about 50 ms at a time.
const MAX_FRAME: usize = 2 * SAMPLE_RATE * 2;
/// The page streams continuously, so a gap this long means it is gone.
const QUIET_SOCKET: Duration = Duration::from_secs(15);

/// Decides whether a request comes from SearchWala's own page.
pub type Guard = Arc<dyn Fn(&HeaderMap) -> bool + Send + Sync>;

pub struct Voice {
    local: Arc<LocalBackend>,
    custom: CustomBackend,
    model: Arc<ModelStore>,
    /// The model being added by link, or the last one.
    adding: Mutex<Option<Arc<ModelStore>>>,
    /// One recording at a time: the engine wants the whole CPU.
    slot: Arc<Semaphore>,
    guard: Guard,
}

impl Voice {
    /// `allow_local`: whether a custom speech service may be on this machine
    /// or network. Safe when only this machine can reach SearchWala.
    pub fn new(
        model: Arc<ModelStore>,
        guard: impl Fn(&HeaderMap) -> bool + Send + Sync + 'static,
        allow_local: bool,
    ) -> Arc<Self> {
        Arc::new(Self {
            local: LocalBackend::new(model.clone()),
            custom: CustomBackend { allow_local },
            model,
            adding: Mutex::default(),
            slot: Arc::new(Semaphore::new(1)),
            guard: Arc::new(guard),
        })
    }

    fn adding(&self) -> MutexGuard<'_, Option<Arc<ModelStore>>> {
        self.adding.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn backend(&self, kind: BackendKind) -> Result<&dyn SpeechBackend, VoiceError> {
        match kind {
            BackendKind::Local => Ok(&*self.local),
            // Browser recognition never reaches the server.
            BackendKind::Custom => Ok(&self.custom),
            BackendKind::Browser => Err(VoiceError::BackendUnavailable),
        }
    }
}

pub fn routes(voice: Arc<Voice>) -> Router {
    Router::new()
        .route("/api/voice", get(socket_handler))
        .route("/api/voice/status", get(status_handler))
        .route(
            "/api/voice/model",
            post(download_handler).delete(remove_handler),
        )
        .route("/api/voice/model/cancel", post(cancel_handler))
        .route(
            "/api/voice/files",
            post(add_file_handler).delete(remove_file_handler),
        )
        .with_state(voice)
}

fn forbidden() -> Response {
    let message = "voice typing is only available to the SearchWala page on this machine";
    (
        StatusCode::FORBIDDEN,
        Json(serde_json::json!({ "error": message })),
    )
        .into_response()
}

fn status(voice: &Voice) -> Response {
    let adding = voice.adding().as_ref().map(|a| {
        let mut state = serde_json::json!(a.status());
        state["name"] = a.name().into();
        state
    });
    Json(serde_json::json!({
        "local": voice.local.status(),
        "languages": LANGUAGES,
        "files": voice.model.custom_files(),
        "adding": adding,
        "folder": voice.model.dir(),
    }))
    .into_response()
}

async fn status_handler(State(v): State<Arc<Voice>>, headers: HeaderMap) -> Response {
    if !(v.guard)(&headers) {
        return forbidden();
    }
    status(&v)
}

async fn download_handler(State(v): State<Arc<Voice>>, headers: HeaderMap) -> Response {
    if !(v.guard)(&headers) {
        return forbidden();
    }
    v.model.download();
    status(&v)
}

async fn cancel_handler(State(v): State<Arc<Voice>>, headers: HeaderMap) -> Response {
    if !(v.guard)(&headers) {
        return forbidden();
    }
    v.model.cancel();
    status(&v)
}

async fn remove_handler(State(v): State<Arc<Voice>>, headers: HeaderMap) -> Response {
    if !(v.guard)(&headers) {
        return forbidden();
    }
    v.local.unload().await;
    match v.model.remove() {
        Ok(()) => status(&v),
        Err(e) => problem(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

#[derive(Deserialize)]
struct AddFile {
    url: String,
}

#[derive(Deserialize)]
struct RemoveFile {
    name: String,
}

fn problem(code: StatusCode, error: impl std::fmt::Display) -> Response {
    let error = error.to_string();
    (code, Json(serde_json::json!({ "error": error }))).into_response()
}

async fn add_file_handler(
    State(v): State<Arc<Voice>>,
    headers: HeaderMap,
    body: Result<Json<AddFile>, JsonRejection>,
) -> Response {
    if !(v.guard)(&headers) {
        return forbidden();
    }
    let body = match body {
        Ok(Json(b)) => b,
        Err(e) => return e.into_response(),
    };
    let busy = |v: &Voice| {
        let adding = v.adding();
        let running = |a: &Arc<ModelStore>| matches!(a.status(), BackendStatus::Downloading { .. });
        adding.as_ref().is_some_and(running)
    };
    if busy(&v) {
        return problem(StatusCode::CONFLICT, "another model is being added");
    }
    let file = match ModelFile::from_link(&body.url).await {
        Ok(f) if f.name == v.model.name() => {
            return problem(StatusCode::BAD_REQUEST, "this is the standard model");
        }
        Ok(f) => f,
        Err(e) => return problem(StatusCode::BAD_REQUEST, e),
    };
    // Checked again: two clicks could both have waited for Hugging Face.
    if busy(&v) {
        return problem(StatusCode::CONFLICT, "another model is being added");
    }
    let store = ModelStore::new(file, v.model.dir().to_path_buf());
    store.download();
    *v.adding() = Some(store);
    status(&v)
}

/// Deletes an added model, or stops the one being added and forgets it.
async fn remove_file_handler(
    State(v): State<Arc<Voice>>,
    headers: HeaderMap,
    body: Result<Json<RemoveFile>, JsonRejection>,
) -> Response {
    if !(v.guard)(&headers) {
        return forbidden();
    }
    let body = match body {
        Ok(Json(b)) => b,
        Err(e) => return e.into_response(),
    };
    let adding = v.adding().take_if(|a| a.name() == body.name);
    let removed = match (adding, v.model.custom_path(&body.name)) {
        (Some(a), _) => a.remove(),
        (None, Some(path)) => std::fs::remove_file(path),
        (None, None) => return problem(StatusCode::NOT_FOUND, "there is no such model"),
    };
    v.local.unload().await;
    match removed {
        Ok(()) => status(&v),
        Err(e) => problem(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

async fn socket_handler(
    State(v): State<Arc<Voice>>,
    headers: HeaderMap,
    upgrade: WebSocketUpgrade,
) -> Response {
    // Browsers always name the origin of a WebSocket. Anything without one
    // is not our page.
    if !headers.contains_key(header::ORIGIN) || !(v.guard)(&headers) {
        return forbidden();
    }
    upgrade
        .max_message_size(MAX_FRAME)
        .max_frame_size(MAX_FRAME)
        .on_upgrade(move |mut socket| async move {
            let last = match record(&v, &mut socket).await {
                Ok(last) => last,
                Err(e) => Some(e.into()),
            };
            if let Some(event) = last {
                let _ = send(&mut socket, &event).await;
            }
            let _ = socket.send(Message::Close(None)).await;
        })
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
enum Command {
    Start(SessionConfig),
    Stop,
    Cancel,
}

fn command(text: &str) -> Result<Command, VoiceError> {
    serde_json::from_str(text).map_err(|_| VoiceError::Protocol)
}

async fn send(socket: &mut WebSocket, event: &VoiceEvent) -> Result<(), axum::Error> {
    let json = serde_json::to_string(event).map_err(axum::Error::new)?;
    socket.send(Message::Text(json.into())).await
}

/// Runs one recording and returns the last event to send, or `None` when the
/// page cancelled or left. Dropping the session discards its audio.
async fn record(v: &Voice, socket: &mut WebSocket) -> Result<Option<VoiceEvent>, VoiceError> {
    let config = match timeout(QUIET_SOCKET, socket.recv()).await {
        Ok(Some(Ok(Message::Text(t)))) => match command(&t)? {
            Command::Start(c) => c,
            _ => return Err(VoiceError::Protocol),
        },
        Ok(Some(Ok(_))) => return Err(VoiceError::Protocol),
        _ => return Ok(None),
    };
    let _slot = v
        .slot
        .clone()
        .try_acquire_owned()
        .map_err(|_| VoiceError::Busy)?;
    // Loading the model can take seconds. Audio sent meanwhile waits in the
    // socket, so the first words are not lost.
    let mut session = v.backend(config.backend)?.open(config).await?;
    if send(socket, &VoiceEvent::Ready).await.is_err() {
        return Ok(None);
    }

    let (mut heard, mut last_word) = (0, 0);
    let reason = loop {
        let message = match timeout(QUIET_SOCKET, socket.recv()).await {
            Ok(Some(Ok(m))) => m,
            _ => return Ok(None),
        };
        match message {
            Message::Binary(b) => {
                let (pairs, []) = b.as_chunks::<2>() else {
                    return Err(VoiceError::Protocol);
                };
                let samples: Vec<f32> = pairs
                    .iter()
                    .map(|p| i16::from_le_bytes(*p) as f32 / 32768.0)
                    .collect();
                heard += samples.len();
                if let Some(t) = session.push(&samples).await? {
                    last_word = heard;
                    if send(socket, &VoiceEvent::Transcript(t)).await.is_err() {
                        return Ok(None);
                    }
                }
                if heard >= MAX_SECONDS * SAMPLE_RATE {
                    break EndReason::Limit;
                }
                if heard - last_word >= SILENCE_SECONDS * SAMPLE_RATE {
                    break EndReason::Silence;
                }
            }
            Message::Text(t) => match command(&t)? {
                Command::Stop => break EndReason::Stopped,
                Command::Cancel => return Ok(None),
                Command::Start(_) => return Err(VoiceError::Protocol),
            },
            Message::Close(_) => return Ok(None),
            Message::Ping(_) | Message::Pong(_) => {}
        }
    };
    let text = session.finish().await?;
    Ok(Some(VoiceEvent::Final { text, reason }))
}

#[cfg(test)]
mod tests {
    use super::super::model::ModelFile;
    use super::*;
    use futures::{SinkExt, StreamExt};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio_tungstenite::tungstenite::{client::IntoClientRequest, Message as Ws};

    /// Accepts requests without an Origin, as the real guard does for GET.
    fn guard(h: &HeaderMap) -> bool {
        h.get(header::ORIGIN).is_none_or(|o| o == "http://own.page")
    }

    async fn server() -> String {
        let dir = std::env::temp_dir().join("sw-voice-http-none");
        serve(ModelStore::new(ModelFile::nemotron_q5(), dir)).await
    }

    async fn serve(model: Arc<ModelStore>) -> String {
        let voice = Voice::new(model, guard, false);
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap().to_string();
        tokio::spawn(async move { axum::serve(l, routes(voice)).await });
        addr
    }

    /// Sends `messages` and returns the first event, or the refusal status.
    async fn first_event(
        addr: &str,
        origin: Option<&str>,
        messages: &[Ws],
    ) -> Result<serde_json::Value, u16> {
        let mut request = format!("ws://{addr}/api/voice")
            .into_client_request()
            .unwrap();
        if let Some(o) = origin {
            request.headers_mut().insert("origin", o.parse().unwrap());
        }
        let mut ws = match tokio_tungstenite::connect_async(request).await {
            Ok((ws, _)) => ws,
            Err(tokio_tungstenite::tungstenite::Error::Http(r)) => return Err(r.status().as_u16()),
            Err(e) => panic!("{e}"),
        };
        for m in messages {
            ws.send(m.clone()).await.unwrap();
        }
        let Some(Ok(Ws::Text(t))) = ws.next().await else {
            panic!("expected an event");
        };
        Ok(serde_json::from_str(&t).unwrap())
    }

    #[tokio::test]
    async fn only_our_own_page_can_connect() {
        let addr = server().await;
        let start = [Ws::text(r#"{"type":"start","backend":"local"}"#)];
        assert_eq!(first_event(&addr, None, &start).await, Err(403));
        let other = Some("http://evil.example");
        assert_eq!(first_event(&addr, other, &start).await, Err(403));
        let own = first_event(&addr, Some("http://own.page"), &start).await;
        assert_eq!(own.unwrap()["code"], "model_missing");

        let client = wreq::Client::new();
        for (method, path) in [
            ("GET", "status"),
            ("POST", "model"),
            ("POST", "model/cancel"),
            ("DELETE", "model"),
            ("POST", "files"),
            ("DELETE", "files"),
        ] {
            let r = client
                .request(
                    method.parse().unwrap(),
                    format!("http://{addr}/api/voice/{path}"),
                )
                .header("origin", "http://evil.example")
                .send()
                .await
                .unwrap();
            assert_eq!(r.status().as_u16(), 403, "{method} {path}");
        }
    }

    #[tokio::test]
    async fn unexpected_messages_end_with_a_clear_error() {
        let addr = server().await;
        let own = Some("http://own.page");
        for (message, code) in [
            (Ws::text("nonsense"), "protocol"),
            (Ws::text(r#"{"type":"stop"}"#), "protocol"),
            (Ws::binary(vec![0, 0]), "protocol"),
            (
                Ws::text(r#"{"type":"start","backend":"browser"}"#),
                "backend_unavailable",
            ),
            (
                Ws::text(r#"{"type":"start","backend":"local","model":"../secret.gguf"}"#),
                "model_missing",
            ),
            (
                Ws::text(r#"{"type":"start","backend":"local","language":"xx"}"#),
                "unsupported_language",
            ),
        ] {
            let e = first_event(&addr, own, std::slice::from_ref(&message)).await;
            assert_eq!(e.unwrap()["code"], code, "{message:?}");
        }
    }

    /// The model is 560 MB: only the Download button may fetch it.
    #[tokio::test]
    async fn only_the_download_request_fetches_the_model() {
        // Stands in for the download site and counts every request.
        let hits = Arc::new(AtomicUsize::new(0));
        let seen = hits.clone();
        let site = Router::new().fallback(move || {
            seen.fetch_add(1, Ordering::SeqCst);
            async { StatusCode::NOT_FOUND }
        });
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/m", l.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(l, site).await });

        let dir = std::env::temp_dir().join(format!("sw-voice-{}-opt-in", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let file = ModelFile {
            name: "m.gguf".into(),
            url,
            bytes: 10,
            sha256: "00".into(),
        };
        let addr = serve(ModelStore::new(file, dir.clone())).await;
        let client = wreq::Client::new();
        let call = async |method: &str, path: &str| {
            let url = format!("http://{addr}/api/voice/{path}");
            let r = client.request(method.parse().unwrap(), url);
            let r = r.header("origin", "http://own.page").send().await.unwrap();
            assert_eq!(r.status().as_u16(), 200, "{method} {path}");
            let body = r.text().await.unwrap();
            serde_json::from_str::<serde_json::Value>(&body).unwrap()["local"]["state"].clone()
        };

        for (method, path) in [
            ("GET", "status"),
            ("GET", "status"),
            ("POST", "model/cancel"),
            ("DELETE", "model"),
            ("GET", "status"),
        ] {
            for (backend, code) in [
                ("local", "model_missing"),
                ("browser", "backend_unavailable"),
            ] {
                let start = Ws::text(format!(r#"{{"type":"start","backend":"{backend}"}}"#));
                let e = first_event(&addr, Some("http://own.page"), &[start]).await;
                assert_eq!(e.unwrap()["code"], code);
            }
            assert_eq!(call(method, path).await, "needs_download");
        }
        // A download would run in the background, so give one time to show.
        tokio::time::sleep(Duration::from_millis(300)).await;
        assert_eq!(hits.load(Ordering::SeqCst), 0);
        assert!(!dir.exists());

        // The same check does notice a real download.
        call("POST", "model").await;
        for _ in 0..200 {
            if hits.load(Ordering::SeqCst) > 0 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        assert_eq!(hits.load(Ordering::SeqCst), 1);
        call("POST", "model/cancel").await;
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
