// ============================================================================
// SearchWala — Voice typing: the streaming encoder
//
// A 24-layer cache-aware FastConformer. Each step takes a fixed number of new
// 80 ms frames; what earlier audio contributes is carried in `EncoderState`,
// so no audio is ever processed twice and the cost of a step stays constant
// however long the recording is.
//
// The state keeps attention keys and values rather than the layer inputs that
// NVIDIA's implementation keeps. The projections have no context, so the
// result is the same, and 56 old frames per layer need not be projected again
// at every step.
// ============================================================================

use super::backend::VoiceError;
use super::gguf::Gguf;
use super::kernels::{
    add_mul, axpy, dot, glu, layer_norm, pointwise_conv, softmax, swish, QInput, QMat,
};
use super::mel::BANDS;
use super::pool::Pool;

/// Mel frames per encoder frame (10 ms to 80 ms).
pub const SUBSAMPLING: usize = 8;
/// Earlier mel frames each step after the first sees again.
const MEL_OVERLAP: usize = 9;
/// Encoder frames that overlap produces, already emitted by the last step.
const DROP: usize = 2;
/// Channels in the subsampling convolutions.
const CHANNELS: usize = 256;

struct Norm {
    gain: Vec<f32>,
    bias: Vec<f32>,
}

impl Norm {
    fn load(g: &Gguf, name: &str, d: usize) -> Result<Self, VoiceError> {
        Ok(Self {
            gain: g.floats(&format!("{name}.weight"), d)?,
            bias: g.floats(&format!("{name}.bias"), d)?,
        })
    }

    /// Normalize every frame of `x` into `out`.
    fn apply(&self, x: &[f32], out: &mut Vec<f32>) {
        out.resize(x.len(), 0.0);
        let d = self.gain.len();
        for (x, o) in x.chunks_exact(d).zip(out.chunks_exact_mut(d)) {
            layer_norm(x, &self.gain, &self.bias, o);
        }
    }
}

struct FeedForward {
    norm: Norm,
    up: QMat,
    down: QMat,
}

struct Layer {
    ff1: FeedForward,
    attn_norm: Norm,
    q: QMat,
    k: QMat,
    v: QMat,
    out: QMat,
    /// Projected encodings for every distance a step can see.
    distance: Vec<f32>,
    bias_u: Vec<f32>,
    bias_v: Vec<f32>,
    conv_norm: Norm,
    gate: QMat,
    /// Depthwise filters, one row of `conv_kernel` taps per channel.
    depthwise: Vec<f32>,
    depthwise_norm: Norm,
    conv_out: QMat,
    ff2: FeedForward,
    norm_out: Norm,
}

/// A 3x3 convolution with stride 2 in both directions.
struct Conv {
    weight: Vec<f32>,
    bias: Vec<f32>,
}

struct Subsampling {
    first: Conv,
    /// (depthwise 3x3, pointwise) pairs.
    rest: [(Conv, Conv); 2],
    out: QMat,
    out_bias: Vec<f32>,
}

pub struct Encoder {
    d: usize,
    heads: usize,
    left: usize,
    /// New 80 ms frames per step.
    step: usize,
    kernel: usize,
    sub: Subsampling,
    layers: Vec<Layer>,
}

#[derive(Default)]
struct LayerState {
    keys: Vec<f32>,
    values: Vec<f32>,
    /// Convolution inputs from the last `kernel - 1` frames.
    conv: Vec<f32>,
}

/// Everything one recording carries from step to step.
pub struct EncoderState {
    layers: Vec<LayerState>,
    mel_tail: Vec<f32>,
    /// Reused buffers, so a step allocates almost nothing.
    a: Vec<f32>,
    b: Vec<f32>,
    c: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    mixed: Vec<f32>,
    scores: Vec<f32>,
    qu: Vec<f32>,
    qv: Vec<f32>,
    sub_out: Vec<f32>,
    tmp: QInput,
}

/// Sinusoidal encoding of a distance in frames.
fn sinusoid(distance: f64, d: usize) -> Vec<f32> {
    (0..d)
        .map(|i| {
            let angle = distance * (-(10_000f64.ln()) * (i / 2 * 2) as f64 / d as f64).exp();
            (if i % 2 == 0 { angle.sin() } else { angle.cos() }) as f32
        })
        .collect()
}

impl Encoder {
    /// `lookahead` is how many 80 ms frames past the current one a step may
    /// hear. The model was trained for 0, 1, 3, 6 and 13.
    pub fn load(g: &Gguf, lookahead: usize, threads: usize) -> Result<Self, VoiceError> {
        let get = |k: &str| g.usize(&format!("stt.parakeet.encoder.{k}"));
        let (d, d_ff) = (get("d_model")?, get("d_ff")?);
        let (heads, left, kernel) = (
            get("n_heads")?,
            get("att_context_left")?,
            get("conv_kernel")?,
        );
        let count = get("n_layers")?;
        let known = (1..=16_384).contains(&d)
            && (1..=65_536).contains(&d_ff)
            && (1..=256).contains(&count)
            && (1..=256).contains(&heads)
            && left <= 4_096
            && (1..=64).contains(&kernel)
            && lookahead <= 64
            && get("subsampling_factor")? == SUBSAMPLING
            && get("subsampling_channels")? == CHANNELS
            && get("conv_context_left")?.checked_add(1) == Some(kernel)
            && d.checked_mul(kernel).is_some()
            && 2usize.checked_mul(d).is_some()
            && d.is_multiple_of(heads);
        if !known {
            return Err(VoiceError::ModelInvalid("unknown encoder layout".into()));
        }
        let step = lookahead + 1;
        let reach = left + step;
        // Distances from `reach - 1` frames back to `step - 1` ahead, one per
        // row, so that row = distance + step - 1.
        let encodings: Vec<f32> = (0..reach + step - 1)
            .flat_map(|r| sinusoid(r as f64 - (step - 1) as f64, d))
            .collect();

        let layer = |i: usize| {
            let p = format!("enc.blocks.{i}");
            let mat = |n: &str, r, c| g.matrix(&format!("{p}.{n}.weight"), r, c);
            let norm = |n: &str| Norm::load(g, &format!("{p}.{n}"), d);
            let ff = |n: &str, norm_name: &str| {
                Ok::<_, VoiceError>(FeedForward {
                    norm: norm(norm_name)?,
                    up: mat(&format!("{n}.linear1"), d_ff, d)?,
                    down: mat(&format!("{n}.linear2"), d, d_ff)?,
                })
            };
            let mut distance = Vec::new();
            mat("attn.linear_pos", d, d)?.mul(
                &mut Pool::new(1),
                &encodings,
                &mut distance,
                &mut QInput::default(),
            );
            Ok::<_, VoiceError>(Layer {
                ff1: ff("ff1", "norm_ff1")?,
                attn_norm: norm("norm_attn")?,
                q: mat("attn.linear_q", d, d)?,
                k: mat("attn.linear_k", d, d)?,
                v: mat("attn.linear_v", d, d)?,
                out: mat("attn.linear_out", d, d)?,
                distance,
                bias_u: g.floats(&format!("{p}.attn.pos_bias_u"), d)?,
                bias_v: g.floats(&format!("{p}.attn.pos_bias_v"), d)?,
                conv_norm: norm("norm_conv")?,
                gate: mat("conv.pointwise1", 2 * d, d)?,
                depthwise: {
                    // Transpose from [d][kernel] to [kernel][d] so convolution
                    // runs contiguous SIMD FMA instead of stride-kernel gathers.
                    let raw = g.floats(&format!("{p}.conv.depthwise.weight"), d * kernel)?;
                    let mut tr = vec![0.0; d * kernel];
                    for ch in 0..d {
                        for tap in 0..kernel {
                            tr[tap * d + ch] = raw[ch * kernel + tap];
                        }
                    }
                    tr
                },
                depthwise_norm: norm("conv.bn")?,
                conv_out: mat("conv.pointwise2", d, d)?,
                ff2: ff("ff2", "norm_ff2")?,
                norm_out: norm("norm_out")?,
            })
        };
        // Decoding the weights takes seconds on one thread, and the first
        // recording is waiting for it.
        let parts: Vec<Result<Vec<Layer>, VoiceError>> = std::thread::scope(|s| {
            let (layer, threads) = (&layer, threads.max(1));
            let jobs: Vec<_> = (0..threads)
                .map(|t| count * t / threads..count * (t + 1) / threads)
                .map(|range| s.spawn(move || range.map(layer).collect()))
                .collect();
            jobs.into_iter()
                .map(|j| j.join().unwrap_or_else(|p| std::panic::resume_unwind(p)))
                .collect()
        });
        let mut layers = Vec::with_capacity(count);
        for part in parts {
            layers.extend(part?);
        }

        let conv = |i: usize, weights: usize| {
            let p = format!("enc.pre_encode.conv.{i}");
            Ok::<_, VoiceError>(Conv {
                weight: g.floats(&format!("{p}.weight"), weights)?,
                bias: g.floats(&format!("{p}.bias"), CHANNELS)?,
            })
        };
        let (dw, pw) = (9 * CHANNELS, CHANNELS * CHANNELS);
        let flat = CHANNELS * halved(halved(halved(BANDS)));
        Ok(Self {
            sub: Subsampling {
                first: conv(0, dw)?,
                rest: [(conv(2, dw)?, conv(3, pw)?), (conv(5, dw)?, conv(6, pw)?)],
                out: g.matrix("enc.pre_encode.out.weight", d, flat)?,
                out_bias: g.floats("enc.pre_encode.out.bias", d)?,
            },
            d,
            heads,
            left,
            step,
            kernel,
            layers,
        })
    }

    pub fn width(&self) -> usize {
        self.d
    }

    pub fn start(&self) -> EncoderState {
        let layer = || LayerState {
            conv: vec![0.0; (self.kernel - 1) * self.d],
            ..Default::default()
        };
        EncoderState {
            layers: self.layers.iter().map(|_| layer()).collect(),
            mel_tail: Vec::new(),
            a: Vec::new(),
            b: Vec::new(),
            c: Vec::new(),
            q: Vec::new(),
            k: Vec::new(),
            v: Vec::new(),
            mixed: Vec::new(),
            scores: Vec::new(),
            qu: Vec::new(),
            qv: Vec::new(),
            sub_out: Vec::new(),
            tmp: QInput::default(),
        }
    }

    /// New mel frames the next step needs. The first encoder frame depends on
    /// a single mel frame, so the first step is shorter.
    pub fn mel_frames_needed(&self, s: &EncoderState) -> usize {
        if s.mel_tail.is_empty() {
            1 + SUBSAMPLING * (self.step - 1)
        } else {
            SUBSAMPLING * self.step
        }
    }

    /// Encode one step. `mel` holds exactly `mel_frames_needed` frames; the
    /// result is `step` frames of `width()` values.
    pub fn step(&self, pool: &mut Pool, s: &mut EncoderState, mel: &[f32]) -> Vec<f32> {
        debug_assert_eq!(mel.len(), self.mel_frames_needed(s) * BANDS);
        let first = s.mel_tail.is_empty();
        let mut input = std::mem::take(&mut s.mel_tail);
        input.extend_from_slice(mel);
        // With no lookahead the first step is a single frame; the frames
        // before the recording then count as zeros.
        let short = (MEL_OVERLAP * BANDS).saturating_sub(input.len());
        s.mel_tail = vec![0.0; short];
        s.mel_tail
            .extend_from_slice(&input[input.len() + short - MEL_OVERLAP * BANDS..]);

        let mut x = self.sub.run(pool, &input, s);
        if !first {
            x.drain(..DROP * self.d);
        }
        debug_assert_eq!(x.len(), self.step * self.d);

        let EncoderState {
            layers,
            a,
            b,
            c,
            q,
            k,
            v,
            mixed,
            scores,
            qu,
            qv,
            tmp,
            ..
        } = s;
        for (layer, state) in self.layers.iter().zip(layers) {
            layer.ff1.add_half(pool, &mut x, a, b, tmp);
            self.attention(
                pool,
                layer,
                state,
                &mut x,
                [a, q, k, v, mixed, scores, qu, qv],
                tmp,
            );
            self.convolution(pool, layer, state, &mut x, [a, b, c], tmp);
            layer.ff2.add_half(pool, &mut x, a, b, tmp);
            layer.norm_out.apply(&x, a);
            std::mem::swap(&mut x, a);
        }
        x
    }

    #[allow(clippy::too_many_arguments)]
    fn attention(
        &self,
        pool: &mut Pool,
        layer: &Layer,
        state: &mut LayerState,
        x: &mut [f32],
        [normed, q, k, v, mixed, scores, qu, qv]: [&mut Vec<f32>; 8],
        tmp: &mut QInput,
    ) {
        let (d, dh) = (self.d, self.d / self.heads);
        let frames = x.len() / d;
        layer.attn_norm.apply(x, normed);
        tmp.set(normed);
        layer.q.mul_quantized(pool, tmp, frames, q);
        layer.k.mul_quantized(pool, tmp, frames, k);
        layer.v.mul_quantized(pool, tmp, frames, v);
        state.keys.extend_from_slice(k);
        state.values.extend_from_slice(v);

        let seen = state.keys.len() / d;
        let old = seen - frames;
        let scale = 1.0 / (dh as f32).sqrt();
        mixed.clear();
        mixed.resize(x.len(), 0.0);
        scores.resize(seen, 0.0);
        qu.resize(dh, 0.0);
        qv.resize(dh, 0.0);
        for t in 0..frames {
            for h in 0..self.heads {
                let head = h * dh..(h + 1) * dh;
                let query = &q[t * d..][head.clone()];
                for i in 0..dh {
                    qu[i] = query[i] + layer.bias_u[h * dh + i];
                    qv[i] = query[i] + layer.bias_v[h * dh + i];
                }
                for (j, s) in scores.iter_mut().enumerate() {
                    let row = old + t + self.step - 1 - j;
                    let key = &state.keys[j * d..][head.clone()];
                    let dist = &layer.distance[row * d..][head.clone()];
                    *s = (dot(qu, key) + dot(qv, dist)) * scale;
                }
                softmax(scores);
                let out = &mut mixed[t * d..][head.clone()];
                for (j, &s) in scores.iter().enumerate() {
                    axpy(s, &state.values[j * d..][head.clone()], out);
                }
            }
        }
        layer.out.mul(pool, mixed, normed, tmp);
        axpy(1.0, normed, x);

        let excess = seen.saturating_sub(self.left) * d;
        state.keys.drain(..excess);
        state.values.drain(..excess);
    }

    fn convolution(
        &self,
        pool: &mut Pool,
        layer: &Layer,
        state: &mut LayerState,
        x: &mut [f32],
        [a, b, c]: [&mut Vec<f32>; 3],
        tmp: &mut QInput,
    ) {
        let d = self.d;
        layer.conv_norm.apply(x, a);
        layer.gate.mul(pool, a, b, tmp);
        // `state.conv` becomes the previous frames followed by the new ones.
        let old = state.conv.len();
        state.conv.resize(old + x.len(), 0.0);
        for (ab, o) in b
            .chunks_exact(2 * d)
            .zip(state.conv[old..].chunks_exact_mut(d))
        {
            glu(ab, o);
        }
        a.clear();
        a.resize(x.len(), 0.0);
        for (t, out) in a.chunks_exact_mut(d).enumerate() {
            let window = &state.conv[t * d..][..self.kernel * d];
            for (tap, frame) in window.chunks_exact(d).enumerate() {
                add_mul(frame, &layer.depthwise[tap * d..][..d], out);
            }
        }
        layer.depthwise_norm.apply(a, c);
        swish(c);
        layer.conv_out.mul(pool, c, a, tmp);
        axpy(1.0, a, x);
        state.conv.drain(..x.len());
    }
}

impl FeedForward {
    /// x += 0.5 * feed_forward(x)
    fn add_half(
        &self,
        pool: &mut Pool,
        x: &mut [f32],
        a: &mut Vec<f32>,
        b: &mut Vec<f32>,
        tmp: &mut QInput,
    ) {
        self.norm.apply(x, a);
        self.up.mul(pool, a, b, tmp);
        swish(b);
        self.down.mul(pool, b, a, tmp);
        axpy(0.5, a, x);
    }
}

/// Output size of a causal stride-2 convolution (two before, one after).
fn halved(n: usize) -> usize {
    n / 2 + 1
}

/// Channel-major planes: `data[channel][time][band]`.
struct Planes {
    data: Vec<f32>,
    time: usize,
    bands: usize,
}

impl Planes {
    /// 3x3 stride-2 convolution of each input plane, or of the single input
    /// plane once per output channel.
    fn conv3x3(&self, conv: &Conv) -> Planes {
        let (time, bands) = (halved(self.time), halved(self.bands));
        let size = self.time * self.bands;
        let depthwise = self.data.len() > size;
        let mut data = vec![0.0; CHANNELS * time * bands];
        for (ch, out) in data.chunks_exact_mut(time * bands).enumerate() {
            let input = &self.data[if depthwise { ch * size } else { 0 }..][..size];
            let w = &conv.weight[ch * 9..][..9];
            for t in 0..time {
                for f in 0..bands {
                    let mut sum = conv.bias[ch];
                    for i in 0..3 {
                        // Input index is 2 * t + i - 2; outside is silence.
                        let Some(ti) = (2 * t + i).checked_sub(2).filter(|&v| v < self.time) else {
                            continue;
                        };
                        for j in 0..3 {
                            if let Some(fj) = (2 * f + j).checked_sub(2).filter(|&v| v < self.bands)
                            {
                                sum += w[i * 3 + j] * input[ti * self.bands + fj];
                            }
                        }
                    }
                    out[t * bands + f] = sum;
                }
            }
        }
        Planes { data, time, bands }
    }

    /// Mix channels at every position, in parallel over output channels.
    fn pointwise(&self, pool: &mut Pool, conv: &Conv, buf: &mut Vec<f32>) -> Planes {
        let size = self.time * self.bands;
        pointwise_conv(
            pool,
            &self.data,
            &conv.weight,
            &conv.bias,
            CHANNELS,
            size,
            buf,
        );
        Planes {
            data: std::mem::take(buf),
            time: self.time,
            bands: self.bands,
        }
    }

    fn relu(mut self) -> Self {
        self.data.iter_mut().for_each(|v| *v = v.max(0.0));
        self
    }
}

impl Subsampling {
    fn run(&self, pool: &mut Pool, mel: &[f32], s: &mut EncoderState) -> Vec<f32> {
        let mut x = Planes {
            data: mel.to_vec(),
            time: mel.len() / BANDS,
            bands: BANDS,
        }
        .conv3x3(&self.first)
        .relu();
        for (depthwise, pointwise) in &self.rest {
            x = x
                .conv3x3(depthwise)
                .pointwise(pool, pointwise, &mut s.sub_out)
                .relu();
        }
        // [channel][time][band] to [time][channel][band].
        s.a.clear();
        for t in 0..x.time {
            for plane in x.data.chunks_exact(x.time * x.bands) {
                s.a.extend_from_slice(&plane[t * x.bands..][..x.bands]);
            }
        }
        let mut out = Vec::new();
        self.out.mul(pool, &s.a, &mut out, &mut s.tmp);
        for frame in out.chunks_exact_mut(self.out_bias.len()) {
            axpy(1.0, &self.out_bias, frame);
        }
        out
    }
}
