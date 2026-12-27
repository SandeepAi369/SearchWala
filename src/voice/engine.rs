// ============================================================================
// SearchWala — Voice typing: the local speech engine
//
// Pure Rust, CPU only. `Engine` is the loaded model and can be shared;
// `Recording` is one microphone session.
// ============================================================================

use std::path::Path;
use std::sync::Arc;

use super::backend::{Transcript, VoiceError, SAMPLE_RATE};
use super::decoder::Decoder;
use super::encoder::{Encoder, EncoderState};
use super::gain::Gain;
use super::gguf::Gguf;
use super::listener::Listener;
use super::mel::{MelStream, MelTables, BANDS};
use super::pool::Pool;

/// 320 ms steps: a good balance of delay and accuracy. NVIDIA reports 7.41%
/// Hindi word errors here, 8.13% at 80 ms and 6.81% at 1120 ms.
pub const DEFAULT_LOOKAHEAD: usize = 3;

pub const NOT_NEMOTRON: &str = "it is not a Nemotron 3.5 speech model in GGUF format";

/// More threads than this gain little; memory bandwidth is the limit.
const MAX_THREADS: usize = 4;

/// Loading alternates reading and decoding, so it can use more threads.
const LOAD_THREADS: usize = 8;

pub fn default_threads() -> usize {
    let logical = std::thread::available_parallelism().map_or(2, |n| n.get());
    (logical / 2).clamp(1, MAX_THREADS)
}

pub struct Engine {
    mel: MelTables,
    encoder: Encoder,
    decoder: Decoder,
    lookahead: usize,
}

impl Engine {
    pub fn load(path: &Path, lookahead: usize) -> Result<Arc<Self>, VoiceError> {
        let file = std::fs::File::open(path).map_err(|e| match e.kind() {
            std::io::ErrorKind::NotFound => VoiceError::ModelMissing,
            _ => VoiceError::ModelInvalid(e.to_string()),
        })?;
        let g = Gguf::open(file)?;
        if !g.is_speech_model() {
            return Err(VoiceError::ModelInvalid(NOT_NEMOTRON.into()));
        }
        let encoder = Encoder::load(&g, lookahead, LOAD_THREADS)?;
        Ok(Arc::new(Self {
            mel: MelTables::default(),
            decoder: Decoder::load(&g, encoder.width())?,
            encoder,
            lookahead,
        }))
    }

    /// Start a recording. `language` is a tag such as `hi-IN`, or `auto` for
    /// Hindi and English.
    pub fn record(
        self: &Arc<Self>,
        language: &str,
        threads: usize,
    ) -> Result<Recording, VoiceError> {
        let mut pool = Pool::new(threads);
        Ok(Recording {
            engine: self.clone(),
            listener: Listener::new(&self.decoder, &mut pool, language)?,
            encoder: self.encoder.start(),
            gain: Gain::default(),
            mel: MelStream::default(),
            pending: Vec::new(),
            pool,
        })
    }
}

pub struct Recording {
    engine: Arc<Engine>,
    pool: Pool,
    gain: Gain,
    mel: MelStream,
    /// Mel frames waiting for a full step.
    pending: Vec<f32>,
    encoder: EncoderState,
    listener: Listener,
}

impl Recording {
    /// Feed 16 kHz mono samples, any amount. Returns how many steps ran;
    /// the text can only have changed if that is not zero.
    pub fn push(&mut self, samples: &[f32]) -> usize {
        let e = self.engine.clone();
        let mut leveled = Vec::with_capacity(samples.len() + 160);
        self.gain.push(samples, &mut leveled);
        self.mel.push(&e.mel, &leveled, &mut self.pending);
        let mut steps = 0;
        loop {
            let need = e.encoder.mel_frames_needed(&self.encoder) * BANDS;
            if self.pending.len() < need {
                return steps;
            }
            let x = e
                .encoder
                .step(&mut self.pool, &mut self.encoder, &self.pending[..need]);
            self.pending.drain(..need);
            self.listener.push(&e.decoder, &mut self.pool, &x);
            steps += 1;
        }
    }

    /// The user stopped: push enough silence for the last words to come out.
    pub fn finish(&mut self) -> String {
        let frames = 2 * (self.engine.lookahead + 1);
        self.push(&vec![0.0; frames * SAMPLE_RATE * 80 / 1000]);
        let t = self.transcript();
        (t.committed + &t.tail).trim().to_string()
    }

    /// Everything recognized so far.
    pub fn transcript(&self) -> Transcript {
        self.listener.transcript()
    }
}
