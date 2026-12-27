// ============================================================================
// SearchWala — Voice typing: the Local backend
//
// Connects the speech engine to the shared backend contract. The model loads
// on the first recording and all engine work runs on blocking threads, so
// transcription never stalls searches being served at the same time.
// ============================================================================

use std::path::PathBuf;
use std::sync::Arc;

use async_trait::async_trait;
use tokio::sync::Mutex;
use tokio::task::spawn_blocking;

use super::backend::{
    BackendKind, BackendStatus, SessionConfig, SpeechBackend, SpeechSession, VoiceError, VoiceEvent,
};
use super::engine::{default_threads, Engine, Recording, DEFAULT_LOOKAHEAD};

pub struct LocalBackend {
    model: PathBuf,
    /// Size of the download the page offers while the file is missing.
    model_bytes: u64,
    engine: Mutex<Option<Arc<Engine>>>,
}

fn stopped(e: tokio::task::JoinError) -> VoiceError {
    VoiceError::Internal(e.to_string())
}

impl LocalBackend {
    pub fn new(model: PathBuf, model_bytes: u64) -> Self {
        Self {
            model,
            model_bytes,
            engine: Mutex::new(None),
        }
    }

    /// The loaded model. The lock is held while loading, so two recordings
    /// started together load it once.
    async fn engine(&self) -> Result<Arc<Engine>, VoiceError> {
        let mut slot = self.engine.lock().await;
        if let Some(e) = &*slot {
            return Ok(e.clone());
        }
        let path = self.model.clone();
        let loaded = spawn_blocking(move || Engine::load(&path, DEFAULT_LOOKAHEAD))
            .await
            .map_err(stopped)??;
        Ok(slot.insert(loaded).clone())
    }

    /// Free the model's memory. A recording in progress keeps its own handle
    /// and is not affected.
    pub async fn unload(&self) {
        *self.engine.lock().await = None;
    }
}

#[async_trait]
impl SpeechBackend for LocalBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Local
    }

    fn status(&self) -> BackendStatus {
        if self.model.is_file() {
            BackendStatus::Ready
        } else {
            BackendStatus::NeedsDownload {
                bytes: self.model_bytes,
            }
        }
    }

    async fn open(&self, config: SessionConfig) -> Result<Box<dyn SpeechSession>, VoiceError> {
        let engine = self.engine().await?;
        let language = config.language.unwrap_or_else(|| "auto".into());
        let recording = spawn_blocking(move || engine.record(&language, default_threads()))
            .await
            .map_err(stopped)??;
        Ok(Box::new(LocalSession {
            recording: Some(recording),
        }))
    }
}

struct LocalSession {
    /// Lent to a blocking thread while it works. Absent afterwards only if
    /// that thread panicked, which ends the recording.
    recording: Option<Recording>,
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
    async fn push(&mut self, samples: &[f32]) -> Result<Option<VoiceEvent>, VoiceError> {
        let samples = samples.to_vec();
        self.work(move |r| {
            let before = r.text().len();
            r.push(&samples);
            // The engine never revises what it has written, so the text
            // changed exactly when it grew, and none of it is tentative.
            (r.text().len() != before).then(|| VoiceEvent::Transcript {
                committed: r.text().to_string(),
                tail: String::new(),
            })
        })
        .await
    }

    async fn finish(mut self: Box<Self>) -> Result<VoiceEvent, VoiceError> {
        self.work(|r| VoiceEvent::Final {
            text: r.finish().trim_end().to_string(),
        })
        .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn missing_model_is_reported_before_and_at_start() {
        let b = LocalBackend::new("/nonexistent/model.gguf".into(), 42);
        assert_eq!(b.status(), BackendStatus::NeedsDownload { bytes: 42 });
        let err = b.open(SessionConfig::default()).await.err();
        assert_eq!(err, Some(VoiceError::ModelMissing));
    }

    /// Runs with the real model:
    /// `VOICE_TEST_MODEL=model.gguf VOICE_TEST_WAV=clip.wav cargo test --release -- --ignored voice`
    #[tokio::test]
    #[ignore = "needs a model file and a recording"]
    async fn a_real_recording_streams_growing_text() {
        let model = std::env::var("VOICE_TEST_MODEL").expect("VOICE_TEST_MODEL");
        let wav = std::fs::read(std::env::var("VOICE_TEST_WAV").expect("VOICE_TEST_WAV")).unwrap();
        let samples: Vec<f32> = wav[44..]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| i16::from_le_bytes(*b) as f32 / 32768.0)
            .collect();
        let backend = LocalBackend::new(model.into(), 0);
        let mut finals = Vec::new();
        for piece in [333, 1600, 16_000] {
            let mut s = backend.open(SessionConfig::default()).await.unwrap();
            let mut last = String::new();
            for p in samples.chunks(piece) {
                if let Some(VoiceEvent::Transcript { committed, tail }) = s.push(p).await.unwrap() {
                    assert!(committed.starts_with(&last) && tail.is_empty());
                    last = committed;
                }
            }
            let VoiceEvent::Final { text } = s.finish().await.unwrap() else {
                panic!("expected the final text");
            };
            assert!(!last.is_empty() && text.starts_with(last.trim_end()));
            finals.push(text);
        }
        assert!(finals.windows(2).all(|w| w[0] == w[1]), "{finals:?}");
    }
}
