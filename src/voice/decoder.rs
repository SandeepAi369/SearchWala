// ============================================================================
// SearchWala — Voice typing: encoder frames to text
//
// An RNN-T decoder: for each 80 ms frame it either emits a word piece and asks
// again, or moves on. It never revises what it has emitted.
//
// The language is an input here, after the encoder. That matters for mixed
// Hindi and English: a second decoder in another language can reuse the same
// encoder output at a small extra cost.
// ============================================================================

use super::backend::VoiceError;
use super::gguf::Gguf;
use super::kernels::{axpy, log_softmax_max, QInput, QMat};
use super::pool::Pool;

/// Stops a frame from emitting forever on unusual input.
const MAX_PER_FRAME: usize = 10;

struct Linear {
    w: QMat,
    bias: Vec<f32>,
}

impl Linear {
    fn load(g: &Gguf, name: &str, rows: usize, cols: usize) -> Result<Self, VoiceError> {
        Ok(Self {
            w: g.matrix(&format!("{name}.weight"), rows, cols)?,
            bias: g.floats(&format!("{name}.bias"), rows)?,
        })
    }

    fn run(&self, pool: &mut Pool, x: &[f32], tmp: &mut QInput) -> Vec<f32> {
        let mut out = Vec::new();
        self.w.mul(pool, x, &mut out, tmp);
        for frame in out.chunks_exact_mut(self.bias.len()) {
            axpy(1.0, &self.bias, frame);
        }
        out
    }
}

struct Lstm {
    input: QMat,
    hidden: QMat,
    bias: Vec<f32>,
}

pub struct Decoder {
    /// (tag, prompt index) pairs from the model file.
    languages: Vec<(String, usize)>,
    prompts: usize,
    pieces: Vec<String>,
    blank: usize,
    prompt: [Linear; 2],
    embed: QMat,
    lstm: Vec<Lstm>,
    joint_enc: Linear,
    joint_pred: Linear,
    joint_out: Linear,
}

/// One recording decoded in one language.
pub struct DecoderState {
    language: usize,
    /// (hidden, cell) per LSTM layer, for the last emitted piece.
    memory: Vec<(Vec<f32>, Vec<f32>)>,
    predicted: Vec<f32>,
    text: String,
    /// Log-probability of every decision so far.
    score: f32,
    /// Frames since the last piece was emitted.
    quiet: usize,
    tmp: QInput,
}

impl DecoderState {
    /// Text since the last `next_sentence`, usually with a leading space.
    pub fn text(&self) -> &str {
        &self.text
    }

    /// How sure the model is of this text in its language. Comparable only
    /// between decoders that heard the same frames.
    pub fn score(&self) -> f32 {
        self.score
    }

    pub fn quiet_frames(&self) -> usize {
        self.quiet
    }

    /// Hand over the text and count the score afresh, but keep the
    /// predictor's memory: a decoder that starts anew misses short sentences.
    pub fn next_sentence(&mut self) -> String {
        self.score = 0.0;
        std::mem::take(&mut self.text)
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

impl Decoder {
    pub fn load(g: &Gguf, width: usize) -> Result<Self, VoiceError> {
        let get = |k: &str| g.usize(&format!("stt.parakeet.{k}"));
        let tags = g.strings("stt.parakeet.prompt.dictionary.locales")?;
        let ids = g.ints("stt.parakeet.prompt.dictionary.indices")?;
        let (hidden, vocab) = (get("predictor.hidden")?, get("predictor.vocab")?);
        let (joint, prompts) = (get("joint.hidden")?, get("prompt.num_prompts")?);
        let mlp = get("prompt.hidden")?;
        let n_layers = get("predictor.n_layers")?;
        let pieces = g.strings("tokenizer.ggml.tokens")?;
        let blank = g.usize("tokenizer.ggml.blank_token_id")?;
        let valid_dims = (1..=16_384).contains(&hidden)
            && (1..=262_144).contains(&vocab)
            && (1..=16_384).contains(&joint)
            && (1..=4_096).contains(&prompts)
            && (1..=16_384).contains(&mlp)
            && (1..=16).contains(&n_layers)
            && width.checked_add(prompts).is_some();
        let Some(gate_hidden) = 4usize.checked_mul(hidden) else {
            return Err(VoiceError::ModelInvalid("predictor size overflow".into()));
        };
        if !valid_dims
            || tags.len() != ids.len()
            || pieces.len() != vocab
            || blank >= vocab
            || ids.iter().any(|&i| i >= prompts)
        {
            return Err(VoiceError::ModelInvalid("inconsistent vocabulary".into()));
        }
        let lstm = (0..n_layers)
            .map(|i| {
                let mut bias = g.floats(&format!("pred.lstm.{i}.bias"), gate_hidden)?;
                let second = format!("pred.lstm.{i}.bias2");
                if g.has(&second) {
                    axpy(1.0, &g.floats(&second, gate_hidden)?, &mut bias);
                }
                Ok(Lstm {
                    input: g.matrix(&format!("pred.lstm.{i}.Wx"), gate_hidden, hidden)?,
                    hidden: g.matrix(&format!("pred.lstm.{i}.Wh"), gate_hidden, hidden)?,
                    bias,
                })
            })
            .collect::<Result<_, VoiceError>>()?;
        Ok(Self {
            languages: tags.into_iter().zip(ids).collect(),
            prompts,
            pieces,
            blank,
            prompt: [
                Linear::load(g, "prompt.mlp.0", mlp, width + prompts)?,
                Linear::load(g, "prompt.mlp.2", width, mlp)?,
            ],
            embed: g.matrix("pred.embed.weight", vocab, hidden)?,
            lstm,
            joint_enc: Linear::load(g, "joint.enc", joint, width)?,
            joint_pred: Linear::load(g, "joint.pred", joint, hidden)?,
            joint_out: Linear::load(g, "joint.out", vocab, joint)?,
        })
    }

    /// The tags this model file knows, `hi-IN` for example.
    pub fn languages(&self) -> impl Iterator<Item = &str> {
        self.languages
            .iter()
            .map(|(tag, _)| tag.as_str())
            .filter(|t| *t != "auto")
    }

    pub fn start(&self, pool: &mut Pool, language: &str) -> Result<DecoderState, VoiceError> {
        let language = self
            .languages
            .iter()
            .find(|(tag, _)| tag.eq_ignore_ascii_case(language))
            .ok_or_else(|| VoiceError::UnsupportedLanguage(language.into()))?
            .1;
        let zeros = || vec![0.0; self.embed.cols()];
        let mut s = DecoderState {
            language,
            memory: self.lstm.iter().map(|_| (zeros(), zeros())).collect(),
            predicted: Vec::new(),
            text: String::new(),
            score: 0.0,
            quiet: 0,
            tmp: QInput::default(),
        };
        // Before any speech the predictor sees "blank", which embeds to zero.
        self.advance(pool, &mut s, self.blank);
        Ok(s)
    }

    /// Feed an emitted piece to the predictor.
    fn advance(&self, pool: &mut Pool, s: &mut DecoderState, piece: usize) {
        let mut x = self.embed.row(piece);
        let n = x.len();
        let (mut wx, mut wh) = (Vec::new(), Vec::new());
        for (layer, (h, c)) in self.lstm.iter().zip(&mut s.memory) {
            layer.input.mul(pool, &x, &mut wx, &mut s.tmp);
            layer.hidden.mul(pool, h, &mut wh, &mut s.tmp);
            let gate = |g: usize, i: usize| {
                let at = g * n + i;
                wx[at] + wh[at] + layer.bias[at]
            };
            for i in 0..n {
                c[i] = sigmoid(gate(1, i)) * c[i] + sigmoid(gate(0, i)) * gate(2, i).tanh();
                h[i] = sigmoid(gate(3, i)) * c[i].tanh();
            }
            x.copy_from_slice(h);
        }
        s.predicted = self.joint_pred.run(pool, &x, &mut s.tmp);
    }

    /// Decode encoder frames, appending to the state's text.
    pub fn push(&self, pool: &mut Pool, s: &mut DecoderState, encoded: &[f32]) {
        let width = self.joint_enc.w.cols();
        let mut x = Vec::with_capacity(encoded.len() / width * (width + self.prompts));
        for frame in encoded.chunks_exact(width) {
            x.extend_from_slice(frame);
            let at = x.len();
            x.resize(at + self.prompts, 0.0);
            x[at + s.language] = 1.0;
        }
        let mut x = self.prompt[0].run(pool, &x, &mut s.tmp);
        x.iter_mut().for_each(|v| *v = v.max(0.0));
        let x = self.prompt[1].run(pool, &x, &mut s.tmp);
        let x = self.joint_enc.run(pool, &x, &mut s.tmp);

        for frame in x.chunks_exact(self.joint_enc.w.rows()) {
            s.quiet += 1;
            for _ in 0..MAX_PER_FRAME {
                let both: Vec<f32> = frame
                    .iter()
                    .zip(&s.predicted)
                    .map(|(a, b)| (a + b).max(0.0))
                    .collect();
                let logits = self.joint_out.run(pool, &both, &mut s.tmp);
                let (best, log) = log_softmax_max(&logits);
                s.score += log;
                if best == self.blank {
                    break;
                }
                self.emit(s, best);
                self.advance(pool, s, best);
            }
        }
    }

    fn emit(&self, s: &mut DecoderState, piece: usize) {
        s.quiet = 0;
        let p = &self.pieces[piece];
        // Tags such as <hi-IN> and <unk> are not text.
        if !(p.starts_with('<') && p.ends_with('>')) {
            s.text.push_str(&p.replace('\u{2581}', " "));
        }
    }
}
