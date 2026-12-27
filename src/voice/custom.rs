// ============================================================================
// SearchWala — Voice typing: the Custom backend
//
// Any speech service with the common "/audio/transcriptions" address: OpenAI,
// Groq, or a server the user runs, such as whisper.cpp or Speaches. These
// take a finished recording, so the current sentence is sent again as it
// grows to show words while speaking, and once more when it ends.
// ============================================================================

use std::sync::{Arc, OnceLock};
use std::time::Duration;

use async_trait::async_trait;
use futures::StreamExt;

use super::backend::{
    BackendKind, BackendStatus, CustomConfig, SessionConfig, SpeechBackend, SpeechSession,
    Transcript, VoiceError, SAMPLE_RATE,
};
use super::gain::Gain;
use crate::ssrf;

/// Silence that ends a sentence.
const PAUSE: usize = SAMPLE_RATE * 8 / 10;
/// New sound before an unfinished sentence is sent again.
const REFRESH: usize = SAMPLE_RATE * 2;
/// Services work best below 30 seconds.
const LONGEST: usize = SAMPLE_RATE * 28;
/// Kept from before the first word, so its beginning is not cut off.
const LEAD: usize = SAMPLE_RATE / 2;
/// Largest JSON response accepted from a custom speech service.
const MAX_RESPONSE_BYTES: usize = 1_048_576;

pub struct CustomBackend {
    /// Whether addresses on this machine and network may be used.
    pub allow_local: bool,
}

#[async_trait]
impl SpeechBackend for CustomBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Custom
    }

    fn status(&self) -> BackendStatus {
        BackendStatus::Ready
    }

    async fn open(&self, config: SessionConfig) -> Result<Box<dyn SpeechSession>, VoiceError> {
        let custom = config
            .custom
            .ok_or_else(|| VoiceError::Provider("no address was given".into()))?;
        // People paste the whole address from the documentation.
        let base = custom.base_url.trim().trim_end_matches('/');
        let base = base.strip_suffix("/audio/transcriptions").unwrap_or(base);
        ssrf::validate_base_url_with(base, self.allow_local).map_err(VoiceError::Provider)?;
        Ok(Box::new(CustomSession {
            url: format!("{base}/audio/transcriptions"),
            // The services know "hi", not "hi-IN".
            language: config
                .language
                .filter(|l| l != "auto")
                .and_then(|l| l.split('-').next().map(str::to_lowercase)),
            config: custom,
            allow_local: self.allow_local,
            gain: Gain::default(),
            sentence: Vec::new(),
            sent: 0,
            now: Transcript::default(),
        }))
    }
}

struct CustomSession {
    url: String,
    language: Option<String>,
    config: CustomConfig,
    allow_local: bool,
    gain: Gain,
    /// Sound of the current sentence, and how much of it was sent already.
    sentence: Vec<f32>,
    sent: usize,
    now: Transcript,
}

fn client(allow_local: bool) -> &'static wreq::Client {
    static PUBLIC: OnceLock<wreq::Client> = OnceLock::new();
    static LOCAL: OnceLock<wreq::Client> = OnceLock::new();
    let slot = if allow_local { &LOCAL } else { &PUBLIC };
    slot.get_or_init(|| {
        wreq::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .timeout(Duration::from_secs(40))
            // Guard against DNS rebinding and always block cloud metadata IPs.
            .dns_resolver(Arc::new(ssrf::FilteredResolver { allow_local }))
            // The address was checked; a redirect could lead anywhere.
            .redirect(wreq::redirect::Policy::none())
            .build()
            .expect("speech HTTP client")
    })
}

/// 16-bit mono WAV.
fn wav(samples: &[f32]) -> Vec<u8> {
    let bytes = (samples.len() * 2) as u32;
    let rate = SAMPLE_RATE as u32;
    let mut out = Vec::with_capacity(44 + samples.len() * 2);
    out.extend(b"RIFF");
    out.extend((36 + bytes).to_le_bytes());
    out.extend(b"WAVEfmt ");
    out.extend(16u32.to_le_bytes());
    out.extend(1u16.to_le_bytes());
    out.extend(1u16.to_le_bytes());
    out.extend(rate.to_le_bytes());
    out.extend((rate * 2).to_le_bytes());
    out.extend(2u16.to_le_bytes());
    out.extend(16u16.to_le_bytes());
    out.extend(b"data");
    out.extend(bytes.to_le_bytes());
    for s in samples {
        out.extend(((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes());
    }
    out
}

/// A multipart form with the given text fields and the recording.
fn form(boundary: &str, fields: &[(&str, &str)], recording: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(recording.len() + 1024);
    for (name, value) in fields {
        // A line break in a value could start a field of its own.
        let value: String = value.chars().filter(|c| !c.is_control()).collect();
        out.extend(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n"
            )
            .into_bytes(),
        );
    }
    out.extend(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; \
             filename=\"speech.wav\"\r\nContent-Type: audio/wav\r\n\r\n"
        )
        .into_bytes(),
    );
    out.extend(recording);
    out.extend(format!("\r\n--{boundary}--\r\n").into_bytes());
    out
}

impl CustomSession {
    async fn transcribe(&self) -> Result<String, VoiceError> {
        let boundary = format!("searchwala{:016x}", rand::random::<u64>());
        let mut fields = vec![
            ("model", self.config.model.as_str()),
            ("response_format", "json"),
        ];
        if let Some(l) = &self.language {
            fields.push(("language", l));
        }
        let mut request = client(self.allow_local).post(&self.url).header(
            "Content-Type",
            format!("multipart/form-data; boundary={boundary}"),
        );
        let key = self
            .config
            .api_key
            .as_ref()
            .map_or("", |k| k.expose().trim());
        if key.chars().any(char::is_control) {
            return Err(VoiceError::Provider(
                "the API key contains invalid characters".into(),
            ));
        }
        if !key.is_empty() {
            request = request.header("Authorization", format!("Bearer {key}"));
        }
        let failed =
            |e: wreq::Error| VoiceError::Provider(crate::llm::redact_key(&e.to_string(), key));
        let response = request
            .body(form(&boundary, &fields, &wav(&self.sentence)))
            .send()
            .await
            .map_err(failed)?;
        let status = response.status();
        let mut raw = Vec::new();
        let mut stream = response.bytes_stream();
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.map_err(failed)?;
            if raw.len() + chunk.len() > MAX_RESPONSE_BYTES {
                return Err(VoiceError::Provider(
                    "the speech service sent too much data".into(),
                ));
            }
            raw.extend_from_slice(&chunk);
        }
        let body = String::from_utf8_lossy(&raw);
        let json: serde_json::Value = serde_json::from_str(&body).unwrap_or_default();
        if !status.is_success() {
            let error = &json["error"];
            let why = error["message"]
                .as_str()
                .or(error.as_str())
                .unwrap_or("no reason given");
            let why = crate::util::truncate_chars(why, 200);
            let why = crate::llm::redact_key(why, key);
            return Err(VoiceError::Provider(format!("{}: {why}", status.as_u16())));
        }
        json["text"]
            .as_str()
            .map(|t| t.split_whitespace().collect::<Vec<_>>().join(" "))
            .ok_or_else(|| VoiceError::Provider("the answer held no text".into()))
    }

    /// The sentence is over: its text is final and the next one starts.
    async fn settle(&mut self) -> Result<(), VoiceError> {
        let text = self.transcribe().await?;
        if !text.is_empty() {
            if !self.now.committed.is_empty() {
                self.now.committed.push(' ');
            }
            self.now.committed.push_str(&text);
        }
        self.now.tail.clear();
        self.sentence.clear();
        self.sent = 0;
        self.gain.forget_speech();
        Ok(())
    }
}

#[async_trait]
impl SpeechSession for CustomSession {
    /// Waits for the service when there is something to send. Sound that
    /// arrives meanwhile is queued by the connection, which also keeps the
    /// requests from piling up.
    async fn push(&mut self, samples: &[f32]) -> Result<Option<Transcript>, VoiceError> {
        self.gain.push(samples, &mut self.sentence);
        // These models make up words when given silence, so it is never sent.
        let Some(silence) = self.gain.since_speech() else {
            let extra = self.sentence.len().saturating_sub(LEAD);
            self.sentence.drain(..extra);
            return Ok(None);
        };
        let before = self.now.clone();
        if silence >= PAUSE || self.sentence.len() >= LONGEST {
            self.settle().await?;
        } else if self.config.live && self.sentence.len() >= self.sent + REFRESH {
            self.sent = self.sentence.len();
            let text = self.transcribe().await?;
            let gap = if self.now.committed.is_empty() {
                ""
            } else {
                " "
            };
            self.now.tail = format!("{gap}{text}");
        }
        Ok(Some(self.now.clone()).filter(|now| *now != before))
    }

    async fn finish(mut self: Box<Self>) -> Result<String, VoiceError> {
        if self.gain.since_speech().is_some() {
            self.settle().await?;
        }
        Ok(self.now.committed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{body::Bytes, http::HeaderMap, http::StatusCode, routing::post, Json, Router};
    use std::sync::{Arc, Mutex};

    type Seen = Arc<Mutex<Vec<(HeaderMap, Vec<u8>)>>>;

    /// Answers with the number of the request, or an error for key "bad".
    async fn service() -> (String, Seen) {
        let seen = Seen::default();
        let log = seen.clone();
        let app = Router::new().route(
            "/v1/audio/transcriptions",
            post(move |h: HeaderMap, b: Bytes| async move {
                let bad = h
                    .get("authorization")
                    .is_some_and(|k| k == "Bearer bad-key-123");
                let n = {
                    let mut log = log.lock().unwrap();
                    log.push((h, b.to_vec()));
                    log.len()
                };
                if bad {
                    let e = serde_json::json!({"error": {"message": "wrong key bad-key-123"}});
                    return (StatusCode::UNAUTHORIZED, Json(e));
                }
                (
                    StatusCode::OK,
                    Json(serde_json::json!({ "text": format!(" part {n} ") })),
                )
            }),
        );
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/v1", l.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(l, app).await });
        (url, seen)
    }

    fn config(base_url: &str, key: &str, live: bool) -> SessionConfig {
        SessionConfig {
            backend: BackendKind::Custom,
            language: Some("hi-IN".into()),
            model: None,
            custom: Some(CustomConfig {
                base_url: base_url.into(),
                model: "whisper-1".into(),
                api_key: Some(super::super::backend::ApiKey::new(key)),
                live,
            }),
        }
    }

    fn sound(seconds: f32, loud: bool) -> Vec<f32> {
        let level = if loud { 0.3 } else { 0.0 };
        (0..(seconds * 16_000.0) as usize)
            .map(|i| (i as f32 * 0.1).sin() * level)
            .collect()
    }

    async fn feed(s: &mut Box<dyn SpeechSession>, x: &[f32]) -> Vec<Transcript> {
        let mut out = Vec::new();
        for piece in x.chunks(800) {
            out.extend(s.push(piece).await.unwrap());
        }
        out
    }

    #[tokio::test]
    async fn sentences_are_sent_as_they_grow_and_settled_at_a_pause() {
        let (url, seen) = service().await;
        let backend = CustomBackend { allow_local: true };
        // The full address works as well as the base.
        let url = format!("{url}/audio/transcriptions/");
        let mut s = backend
            .open(config(&url, "secret-key", true))
            .await
            .unwrap();

        assert!(feed(&mut s, &sound(3.0, false)).await.is_empty());
        assert!(seen.lock().unwrap().is_empty(), "silence was sent");

        let shown = feed(&mut s, &[sound(3.0, true), sound(1.0, false)].concat()).await;
        assert_eq!(shown.first().unwrap().tail, "part 1");
        let settled = shown.last().unwrap();
        assert!(settled.tail.is_empty() && settled.committed.starts_with("part "));
        feed(&mut s, &sound(1.0, true)).await;
        let n = seen.lock().unwrap().len() + 1;
        let text = s.finish().await.unwrap();
        assert_eq!(text, format!("{} part {n}", settled.committed));

        let seen = seen.lock().unwrap();
        let (headers, body) = &seen[0];
        assert_eq!(headers["authorization"], "Bearer secret-key");
        let body = String::from_utf8_lossy(body);
        for part in [
            "name=\"model\"\r\n\r\nwhisper-1\r\n",
            "name=\"language\"\r\n\r\nhi\r\n",
            "RIFF",
        ] {
            assert!(body.contains(part), "missing {part:?}");
        }
    }

    #[tokio::test]
    async fn without_live_text_each_sentence_is_sent_once() {
        let (url, seen) = service().await;
        let backend = CustomBackend { allow_local: true };
        let mut s = backend.open(config(&url, "", false)).await.unwrap();
        feed(&mut s, &[sound(6.0, true), sound(1.5, false)].concat()).await;
        assert_eq!(s.finish().await.unwrap(), "part 1");
        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 1);
        assert!(!seen[0].0.contains_key("authorization"));
    }

    #[tokio::test]
    async fn errors_are_explained_without_the_key() {
        let (url, _) = service().await;
        let backend = CustomBackend { allow_local: true };
        let mut s = backend
            .open(config(&url, "bad-key-123", false))
            .await
            .unwrap();
        s.push(&sound(1.0, true)).await.unwrap();
        let e = s.finish().await.unwrap_err().to_string();
        assert!(
            e.contains("401: wrong key") && !e.contains("bad-key"),
            "{e}"
        );

        let backend = CustomBackend { allow_local: false };
        assert!(backend.open(config(&url, "", true)).await.is_err());
        let meta = "http://169.254.169.254/v1";
        let backend = CustomBackend { allow_local: true };
        assert!(backend.open(config(meta, "", true)).await.is_err());
    }

    #[tokio::test]
    async fn control_chars_in_key_and_oversized_responses_are_rejected() {
        let app = Router::new().route(
            "/v1/audio/transcriptions",
            post(|| async { "x".repeat(MAX_RESPONSE_BYTES + 16) }),
        );
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/v1", l.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(l, app).await });

        let backend = CustomBackend { allow_local: true };
        let mut s = backend
            .open(config(&url, "secret\r\nX-Injected: 1", false))
            .await
            .unwrap();
        s.push(&sound(1.0, true)).await.unwrap();
        let e = s.finish().await.unwrap_err().to_string();
        assert!(
            e.contains("invalid characters") && !e.contains("secret"),
            "{e}"
        );

        let mut s = backend.open(config(&url, "", false)).await.unwrap();
        s.push(&sound(1.0, true)).await.unwrap();
        let e = s.finish().await.unwrap_err().to_string();
        assert!(e.contains("too much data"), "{e}");
    }
}
