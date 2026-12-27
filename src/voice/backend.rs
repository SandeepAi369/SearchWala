// ============================================================================
// SearchWala — Voice typing: the contract every speech backend follows
//
// Three backends sit behind one mic button:
//
//   Browser  the page's own SpeechRecognition; never reaches this server
//   Local    our Rust engine (`engine.rs`); audio stays on this machine
//   Cloud    a provider the user pays with their own key (BYOK)
//
// Local and Cloud implement the traits below. The Browser backend lives in the
// page and turns recognition results into the same `VoiceEvent`s, so the text
// box has one code path whichever backend is active.
//
// There is deliberately no automatic fallback between backends: moving audio
// from a private backend to a remote one is the user's decision, not ours.
// ============================================================================

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

/// Audio every backend receives: mono, 16 kHz, samples in -1.0..=1.0.
pub const SAMPLE_RATE: usize = 16_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BackendKind {
    #[default]
    Browser,
    Local,
    Cloud,
}

/// Whether a backend can start right now, for the settings page.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum BackendStatus {
    Ready,
    /// The model file is not on disk yet.
    NeedsDownload {
        bytes: u64,
        /// Why the last download failed.
        error: Option<String>,
    },
    Downloading {
        done: u64,
        bytes: u64,
    },
    /// No API key was supplied.
    NeedsKey,
    Unavailable {
        reason: String,
    },
}

/// A user's provider key. `Debug` never prints it and it cannot be
/// serialized, so it cannot leak through a log line or a response.
#[derive(Clone, Deserialize)]
#[serde(transparent)]
pub struct ApiKey(String);

impl ApiKey {
    pub fn new(key: impl Into<String>) -> Self {
        Self(key.into())
    }

    /// The raw key, for the provider's Authorization header only.
    pub fn expose(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Debug for ApiKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ApiKey(***)")
    }
}

/// Provider settings for the Cloud backend, sent by the page per session.
#[derive(Debug, Clone, Deserialize)]
pub struct CloudConfig {
    pub provider: String,
    pub api_key: ApiKey,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub base_url: Option<String>,
}

/// What the page asks for when the mic is clicked.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct SessionConfig {
    #[serde(default)]
    pub backend: BackendKind,
    /// BCP 47 tag such as `hi-IN`. Absent means detect automatically.
    #[serde(default)]
    pub language: Option<String>,
    #[serde(default)]
    pub cloud: Option<CloudConfig>,
}

/// The whole dictated text so far, not a delta, so a lost or repeated update
/// cannot corrupt the box.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct Transcript {
    /// Will not change any more.
    pub committed: String,
    /// May still be revised; shown dimmed.
    pub tail: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum EndReason {
    /// The user stopped.
    Stopped,
    /// No new words for a while.
    Silence,
    /// The longest allowed recording was reached.
    Limit,
}

/// Everything the page can be told during a recording.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum VoiceEvent {
    Ready,
    Transcript(Transcript),
    Final { text: String, reason: EndReason },
    Error { code: &'static str, message: String },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VoiceError {
    UnsupportedLanguage(String),
    /// The requested backend cannot be used through the server.
    BackendUnavailable,
    /// Another recording is running.
    Busy,
    /// The page sent something unexpected.
    Protocol,
    ModelMissing,
    ModelInvalid(String),
    KeyMissing,
    /// Upstream provider refused or failed.
    Provider(String),
    Internal(String),
}

impl VoiceError {
    /// Stable identifier the page switches on.
    pub fn code(&self) -> &'static str {
        match self {
            Self::UnsupportedLanguage(_) => "unsupported_language",
            Self::BackendUnavailable => "backend_unavailable",
            Self::Busy => "busy",
            Self::Protocol => "protocol",
            Self::ModelMissing => "model_missing",
            Self::ModelInvalid(_) => "model_invalid",
            Self::KeyMissing => "key_missing",
            Self::Provider(_) => "provider",
            Self::Internal(_) => "internal",
        }
    }
}

impl std::fmt::Display for VoiceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnsupportedLanguage(l) => write!(f, "the language {l} is not supported"),
            Self::BackendUnavailable => f.write_str("this voice option is not available"),
            Self::Busy => f.write_str("voice typing is already in use, perhaps in another tab"),
            Self::Protocol => f.write_str("the page sent an unexpected voice message"),
            Self::ModelMissing => f.write_str("the speech model has not been downloaded"),
            Self::ModelInvalid(why) => write!(f, "the speech model cannot be used: {why}"),
            Self::KeyMissing => f.write_str("this provider needs an API key"),
            Self::Provider(why) => write!(f, "the speech provider failed: {why}"),
            Self::Internal(why) => write!(f, "voice typing failed: {why}"),
        }
    }
}

impl std::error::Error for VoiceError {}

impl From<VoiceError> for VoiceEvent {
    fn from(e: VoiceError) -> Self {
        Self::Error {
            code: e.code(),
            message: e.to_string(),
        }
    }
}

/// A server-side source of transcripts.
#[async_trait]
pub trait SpeechBackend: Send + Sync {
    fn kind(&self) -> BackendKind;
    fn status(&self) -> BackendStatus;
    async fn open(&self, config: SessionConfig) -> Result<Box<dyn SpeechSession>, VoiceError>;
}

/// One recording. Dropping it cancels the recording and discards its audio.
#[async_trait]
pub trait SpeechSession: Send {
    /// Feed audio of any length. `None` means there is nothing new to show.
    async fn push(&mut self, samples: &[f32]) -> Result<Option<Transcript>, VoiceError>;
    /// The user stopped speaking: flush and return the final text.
    async fn finish(self: Box<Self>) -> Result<String, VoiceError>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn events_have_the_wire_shape_the_page_expects() {
        let json = |e: VoiceEvent| serde_json::to_value(e).unwrap();
        assert_eq!(
            json(VoiceEvent::Transcript(Transcript {
                committed: "नमस्ते".into(),
                tail: " wor".into()
            })),
            serde_json::json!({"type":"transcript","committed":"नमस्ते","tail":" wor"})
        );
        assert_eq!(
            json(VoiceEvent::Final {
                text: "hi".into(),
                reason: EndReason::Silence
            }),
            serde_json::json!({"type":"final","text":"hi","reason":"silence"})
        );
        assert_eq!(
            json(VoiceError::ModelMissing.into()),
            serde_json::json!({
                "type":"error",
                "code":"model_missing",
                "message":"the speech model has not been downloaded"
            })
        );
    }

    #[test]
    fn browser_is_the_default_backend() {
        let c: SessionConfig = serde_json::from_str("{}").unwrap();
        assert_eq!(c.backend, BackendKind::Browser);
        assert!(c.language.is_none() && c.cloud.is_none());
    }

    #[test]
    fn api_key_never_appears_in_debug_output() {
        let c: SessionConfig = serde_json::from_str(
            r#"{"backend":"cloud","cloud":{"provider":"openai","api_key":"sk-secret"}}"#,
        )
        .unwrap();
        assert!(!format!("{c:?}").contains("sk-secret"));
        assert_eq!(c.cloud.unwrap().api_key.expose(), "sk-secret");
    }
}
