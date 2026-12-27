// ============================================================================
// SearchWala — Voice typing: the Local backend
//
// Connects the speech engine to the shared backend contract. The model loads
// on the first recording and all engine work runs on blocking threads, so
// transcription never stalls searches being served at the same time.
// ============================================================================

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Weak};
use std::time::Duration;

use async_trait::async_trait;
use tokio::sync::Mutex;
use tokio::task::spawn_blocking;

use super::backend::{
    BackendKind, BackendStatus, SessionConfig, SpeechBackend, SpeechSession, Transcript, VoiceError,
};
use super::engine::{default_threads, Engine, Recording, DEFAULT_LOOKAHEAD};
use super::model::ModelStore;

/// Languages NVIDIA lists as ready to use. The model file knows more tags, but
/// for those it was not trained far enough to be useful.
pub const LANGUAGES: &[&str] = &[
    "en-US", "en-GB", "hi-IN", "es-ES", "es-US", "fr-FR", "fr-CA", "de-DE", "it-IT", "pt-BR",
    "pt-PT", "nl-NL", "tr-TR", "ru-RU", "ar-AR", "ja-JP", "ko-KR", "vi-VN", "uk-UA", "pl-PL",
    "sv-SE", "cs-CZ", "nb-NO", "da-DK", "bg-BG", "fi-FI", "hr-HR", "sk-SK", "zh-CN", "hu-HU",
    "ro-RO", "et-EE",
];

/// The model leaves memory after this long without a recording.
const IDLE: Duration = Duration::from_secs(5 * 60);

pub struct LocalBackend {
    model: Arc<ModelStore>,
    /// The model in memory and the file it came from.
    engine: Mutex<Option<(PathBuf, Arc<Engine>)>>,
    /// Counts recordings, so an old idle timer can tell it is out of date.
    recordings: AtomicU64,
    idle: Duration,
    /// Handed to sessions, which start the idle timer when they end.
    me: Weak<Self>,
}

fn stopped(e: tokio::task::JoinError) -> VoiceError {
    VoiceError::Internal(e.to_string())
}

impl LocalBackend {
    pub fn new(model: Arc<ModelStore>) -> Arc<Self> {
        Self::with_idle(model, IDLE)
    }

    fn with_idle(model: Arc<ModelStore>, idle: Duration) -> Arc<Self> {
        Arc::new_cyclic(|me| Self {
            model,
            engine: Mutex::new(None),
            recordings: AtomicU64::new(0),
            idle,
            me: me.clone(),
        })
    }

    /// The loaded model. The lock is held while loading, so two recordings
    /// started together load it once.
    async fn engine(&self, path: PathBuf) -> Result<Arc<Engine>, VoiceError> {
        let mut slot = self.engine.lock().await;
        if let Some((_, e)) = slot.as_ref().filter(|(loaded, _)| *loaded == path) {
            return Ok(e.clone());
        }
        // Free the other model first; two would need twice the memory.
        *slot = None;
        let from = path.clone();
        let loaded = spawn_blocking(move || Engine::load(&from, DEFAULT_LOOKAHEAD))
            .await
            .map_err(stopped)??;
        *slot = Some((path, loaded.clone()));
        Ok(loaded)
    }

    /// The file to use: one the user added, or the standard model.
    fn file(&self, custom: Option<&str>) -> Result<PathBuf, VoiceError> {
        match custom {
            Some(name) => self.model.custom_path(name),
            None => self.model.is_ready().then(|| self.model.path()),
        }
        .ok_or(VoiceError::ModelMissing)
    }

    /// Free the model's memory. A recording in progress keeps its own handle
    /// and is not affected.
    pub async fn unload(&self) {
        *self.engine.lock().await = None;
    }
}

/// Held by a session; when it ends, the idle countdown starts.
struct InUse {
    backend: Weak<LocalBackend>,
    number: u64,
}

impl Drop for InUse {
    fn drop(&mut self) {
        let (backend, number) = (self.backend.clone(), self.number);
        // No runtime means the server is shutting down.
        let Ok(runtime) = tokio::runtime::Handle::try_current() else {
            return;
        };
        runtime.spawn(async move {
            let Some(idle) = backend.upgrade().map(|b| b.idle) else {
                return;
            };
            tokio::time::sleep(idle).await;
            if let Some(b) = backend.upgrade() {
                if b.recordings.load(Ordering::SeqCst) == number {
                    b.unload().await;
                    tracing::info!("voice: speech model released after idle time");
                }
            }
        });
    }
}

#[async_trait]
impl SpeechBackend for LocalBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Local
    }

    fn status(&self) -> BackendStatus {
        self.model.status()
    }

    async fn open(&self, config: SessionConfig) -> Result<Box<dyn SpeechSession>, VoiceError> {
        let language = config.language.unwrap_or_else(|| "auto".into());
        // An added model knows its own languages and refuses the others.
        let standard = config.model.is_none();
        if standard && language != "auto" && !LANGUAGES.contains(&language.as_str()) {
            return Err(VoiceError::UnsupportedLanguage(language));
        }
        // Counted before loading, so a timer cannot unload what we load.
        let in_use = InUse {
            backend: self.me.clone(),
            number: self.recordings.fetch_add(1, Ordering::SeqCst) + 1,
        };
        let engine = self.engine(self.file(config.model.as_deref())?).await?;
        let recording = spawn_blocking(move || engine.record(&language, default_threads()))
            .await
            .map_err(stopped)??;
        Ok(Box::new(LocalSession {
            recording: Some(recording),
            _in_use: in_use,
        }))
    }
}

struct LocalSession {
    /// Lent to a blocking thread while it works. Absent afterwards only if
    /// that thread panicked, which ends the recording.
    recording: Option<Recording>,
    _in_use: InUse,
}

impl LocalSession {
    async fn work<T: Send + 'static>(
        &mut self,
        f: impl FnOnce(&mut Recording) -> T + Send + 'static,
    ) -> Result<T, VoiceError> {
        let mut recording = self
            .recording
            .take()
            .ok_or_else(|| VoiceError::Internal("the recording has already failed".into()))?;
        let (recording, out) = spawn_blocking(move || {
            let out = f(&mut recording);
            (recording, out)
        })
        .await
        .map_err(stopped)?;
        self.recording = Some(recording);
        Ok(out)
    }
}

#[async_trait]
impl SpeechSession for LocalSession {
    async fn push(&mut self, samples: &[f32]) -> Result<Option<Transcript>, VoiceError> {
        let samples = samples.to_vec();
        self.work(move |r| {
            let before = r.transcript();
            r.push(&samples);
            Some(r.transcript()).filter(|now| *now != before)
        })
        .await
    }

    async fn finish(mut self: Box<Self>) -> Result<String, VoiceError> {
        self.work(Recording::finish).await
    }
}

#[cfg(test)]
mod tests {
    use super::super::model::ModelFile;
    use super::*;

    fn language(tag: &str) -> SessionConfig {
        SessionConfig {
            language: Some(tag.into()),
            ..Default::default()
        }
    }

    #[tokio::test]
    async fn missing_model_and_unknown_language_are_reported() {
        let b = LocalBackend::new(ModelStore::new(
            ModelFile::nemotron_q5(),
            "/nonexistent".into(),
        ));
        assert!(matches!(b.status(), BackendStatus::NeedsDownload { .. }));
        let err = b.open(SessionConfig::default()).await.err();
        assert_eq!(err, Some(VoiceError::ModelMissing));
        // The model file has a tag for Tamil but was not trained for it.
        let err = b.open(language("ta-IN")).await.err();
        assert_eq!(err, Some(VoiceError::UnsupportedLanguage("ta-IN".into())));
    }

    /// Runs with the real model. `VOICE_TEST_DIR` holds the downloaded file:
    /// `VOICE_TEST_DIR=~/.searchwala/models VOICE_TEST_WAV=clip.wav cargo test --release -- --ignored voice`
    #[tokio::test]
    #[ignore = "needs the model file and a recording"]
    async fn a_real_recording_streams_growing_text_then_unloads() {
        let dir = std::env::var("VOICE_TEST_DIR").expect("VOICE_TEST_DIR");
        let wav = std::fs::read(std::env::var("VOICE_TEST_WAV").expect("VOICE_TEST_WAV")).unwrap();
        let samples: Vec<f32> = wav[44..]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| i16::from_le_bytes(*b) as f32 / 32768.0)
            .collect();
        let store = ModelStore::new(ModelFile::nemotron_q5(), dir.into());
        let backend = LocalBackend::with_idle(store, Duration::from_millis(300));
        let mut finals = Vec::new();
        for piece in [333, 1600, 16_000] {
            let mut s = backend.open(language("hi-IN")).await.unwrap();
            let mut last = String::new();
            for p in samples.chunks(piece) {
                if let Some(t) = s.push(p).await.unwrap() {
                    assert!(t.committed.starts_with(&last) && t.tail.is_empty());
                    last = t.committed;
                }
            }
            let text = s.finish().await.unwrap();
            assert!(!last.is_empty() && text.starts_with(last.trim_end()));
            finals.push(text);
        }
        assert!(finals.windows(2).all(|w| w[0] == w[1]), "{finals:?}");
        for tag in LANGUAGES {
            assert!(backend.open(language(tag)).await.is_ok(), "{tag}");
        }
        assert!(backend.engine.lock().await.is_some());
        tokio::time::sleep(Duration::from_millis(800)).await;
        assert!(backend.engine.lock().await.is_none(), "still loaded");
    }
}
