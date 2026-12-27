// ============================================================================
// SearchWala — Voice typing: GGUF model file reader
//
// Reads only what the speech engine needs: a few metadata types, plain floats,
// and the four quantized layouts used by the published Nemotron files. Every
// length comes from the file, so every read is bounds-checked and a damaged
// file ends in an error rather than a panic. Weights are read one tensor at a
// time, so loading never holds the file and the engine's copy together.
// ============================================================================

use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom};
use std::sync::Mutex;

use super::backend::VoiceError;
use super::kernels::QMat;

/// Values per block in the ggml Q8_0 layout, which is also our memory layout.
pub const BLOCK: usize = 32;
/// Values per super-block in the ggml K-quant layouts.
pub(super) const SUPER: usize = 256;
pub(super) const Q5K_BYTES: usize = 176;
pub(super) const Q4K_BYTES: usize = 144;

/// Settings, vocabulary and tensor list; about 1 MB in the published files.
const MAX_HEADER: u64 = 32 << 20;
const MAX_TENSORS: usize = 65_536;
const MAX_META: usize = 65_536;
const MAX_ARRAY_LEN: usize = 1_000_000;
const MAX_ALIGN: usize = 1 << 20;

fn min_item_bytes(ty: u32) -> Result<usize, VoiceError> {
    Ok(match ty {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4..=6 => 4,
        8 | 10..=12 => 8,
        _ => return Err(bad(format!("unknown metadata type {ty}"))),
    })
}

trait Source: Read + Seek + Send {}
impl<T: Read + Seek + Send> Source for T {}

fn bad(why: impl Into<String>) -> VoiceError {
    VoiceError::ModelInvalid(why.into())
}

#[derive(Debug, Clone)]
pub enum Value {
    Int(i64),
    Str(String),
    Array(Vec<Value>),
    /// Floats and booleans: read past, never needed.
    Unused,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    F32,
    F16,
    Q8_0,
    Q4K,
    Q5K,
    Q6K,
}

impl Kind {
    fn from_id(id: u32) -> Option<Self> {
        Some(match id {
            0 => Self::F32,
            1 => Self::F16,
            8 => Self::Q8_0,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            _ => return None,
        })
    }

    /// (values per block, bytes per block)
    fn block(self) -> (usize, usize) {
        match self {
            Self::F32 => (1, 4),
            Self::F16 => (1, 2),
            Self::Q8_0 => (BLOCK, 34),
            Self::Q4K => (SUPER, 144),
            Self::Q5K => (SUPER, 176),
            Self::Q6K => (SUPER, 210),
        }
    }
}

struct Tensor {
    /// ggml order: the first dimension is contiguous in memory.
    dims: Vec<usize>,
    kind: Kind,
    offset: usize,
}

pub struct Gguf {
    /// Locked only while reading, so tensors can be decoded in parallel.
    source: Mutex<Box<dyn Source>>,
    size: u64,
    meta: HashMap<String, Value>,
    tensors: HashMap<String, Tensor>,
    data_start: usize,
}

struct Reader<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], VoiceError> {
        let end = self.at.checked_add(n).filter(|&e| e <= self.b.len());
        let end = end.ok_or_else(|| bad("file is truncated"))?;
        let s = &self.b[self.at..end];
        self.at = end;
        Ok(s)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N], VoiceError> {
        let mut a = [0u8; N];
        a.copy_from_slice(self.take(N)?);
        Ok(a)
    }

    fn u32(&mut self) -> Result<u32, VoiceError> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    fn len(&mut self) -> Result<usize, VoiceError> {
        usize::try_from(u64::from_le_bytes(self.array()?)).map_err(|_| bad("length overflow"))
    }

    fn string(&mut self) -> Result<String, VoiceError> {
        let n = self.len()?;
        String::from_utf8(self.take(n)?.to_vec()).map_err(|_| bad("text is not UTF-8"))
    }

    fn skip(&mut self, n: usize) -> Result<Value, VoiceError> {
        self.take(n).map(|_| Value::Unused)
    }

    fn value(&mut self, ty: u32, depth: u8) -> Result<Value, VoiceError> {
        Ok(match ty {
            0 => Value::Int(self.array::<1>()?[0] as i64),
            1 => Value::Int(self.array::<1>()?[0] as i8 as i64),
            2 => Value::Int(u16::from_le_bytes(self.array()?) as i64),
            3 => Value::Int(i16::from_le_bytes(self.array()?) as i64),
            4 => Value::Int(self.u32()? as i64),
            5 => Value::Int(i32::from_le_bytes(self.array()?) as i64),
            6 => self.skip(4)?,
            7 => self.skip(1)?,
            8 => Value::Str(self.string()?),
            9 if depth == 0 => {
                let item = self.u32()?;
                let min = min_item_bytes(item)?;
                let n = self.len()?;
                if n > MAX_ARRAY_LEN {
                    return Err(bad("array has too many items"));
                }
                let need = n
                    .checked_mul(min)
                    .filter(|&bytes| bytes <= self.b.len() - self.at)
                    .ok_or_else(|| bad("array is longer than the file"))?;
                if matches!(item, 6 | 7 | 12) {
                    return self.skip(need);
                }
                let mut v = Vec::with_capacity(n.min(4096));
                for _ in 0..n {
                    v.push(self.value(item, 1)?);
                }
                Value::Array(v)
            }
            10 | 11 => Value::Int(i64::from_le_bytes(self.array()?)),
            12 => self.skip(8)?,
            _ => return Err(bad(format!("unknown metadata type {ty}"))),
        })
    }
}

impl Gguf {
    pub fn open(mut source: impl Read + Seek + Send + 'static) -> Result<Self, VoiceError> {
        let io = |e: std::io::Error| bad(e.to_string());
        let size = source.seek(SeekFrom::End(0)).map_err(io)?;
        source.rewind().map_err(io)?;
        let mut header = Vec::new();
        source
            .by_ref()
            .take(MAX_HEADER)
            .read_to_end(&mut header)
            .map_err(io)?;
        let mut r = Reader { b: &header, at: 0 };
        if r.take(4)? != b"GGUF" {
            return Err(bad("not a GGUF file"));
        }
        let version = r.u32()?;
        if !(2..=3).contains(&version) {
            return Err(bad(format!("GGUF version {version} is not supported")));
        }
        let n_tensors = r.len()?;
        let n_meta = r.len()?;
        if n_tensors > MAX_TENSORS {
            return Err(bad(format!("too many tensors ({n_tensors})")));
        }
        if n_meta > MAX_META {
            return Err(bad(format!("too many metadata entries ({n_meta})")));
        }

        let mut meta = HashMap::new();
        for _ in 0..n_meta {
            let key = r.string()?;
            let ty = r.u32()?;
            let v = r.value(ty, 0)?;
            meta.insert(key, v);
        }

        let mut tensors = HashMap::new();
        for _ in 0..n_tensors {
            let name = r.string()?;
            let n_dims = r.u32()?;
            if n_dims > 4 {
                return Err(bad(format!("{name} has {n_dims} dimensions")));
            }
            let mut dims = Vec::with_capacity(n_dims as usize);
            for _ in 0..n_dims {
                dims.push(r.len()?);
            }
            let id = r.u32()?;
            let kind =
                Kind::from_id(id).ok_or_else(|| bad(format!("{name} uses number format {id}")))?;
            let offset = r.len()?;
            tensors.insert(name, Tensor { dims, kind, offset });
        }

        let align = match meta.get("general.alignment") {
            None => 32,
            Some(Value::Int(a)) => usize::try_from(*a)
                .ok()
                .filter(|&a| a.is_power_of_two() && a <= MAX_ALIGN)
                .ok_or_else(|| bad("invalid alignment"))?,
            Some(_) => return Err(bad("alignment is not a number")),
        };
        let data_start =
            r.at.checked_next_multiple_of(align)
                .ok_or_else(|| bad("alignment overflow"))?;
        if meta.contains_key("asr.head_type") {
            rename_nemo(&mut meta, &mut tensors)?;
        }
        Ok(Self {
            meta,
            tensors,
            data_start,
            source: Mutex::new(Box::new(source)),
            size,
        })
    }

    pub fn meta(&self, key: &str) -> Result<&Value, VoiceError> {
        self.meta
            .get(key)
            .ok_or_else(|| bad(format!("missing setting {key}")))
    }

    pub fn usize(&self, key: &str) -> Result<usize, VoiceError> {
        match self.meta(key)? {
            Value::Int(v) => usize::try_from(*v).map_err(|_| bad(format!("{key} is negative"))),
            _ => Err(bad(format!("{key} is not a number"))),
        }
    }

    /// Whether this is a Nemotron speech model, judged by its tensor names.
    pub fn is_speech_model(&self) -> bool {
        ["enc.blocks.0.attn.linear_q.weight", "prompt.mlp.0.weight"]
            .iter()
            .all(|t| self.has(t))
    }

    pub fn has(&self, tensor: &str) -> bool {
        self.tensors.contains_key(tensor)
    }

    pub fn strings(&self, key: &str) -> Result<Vec<String>, VoiceError> {
        let Value::Array(items) = self.meta(key)? else {
            return Err(bad(format!("{key} is not a list")));
        };
        items
            .iter()
            .map(|v| match v {
                Value::Str(s) => Ok(s.clone()),
                _ => Err(bad(format!("{key} holds something other than text"))),
            })
            .collect()
    }

    pub fn ints(&self, key: &str) -> Result<Vec<usize>, VoiceError> {
        let Value::Array(items) = self.meta(key)? else {
            return Err(bad(format!("{key} is not a list")));
        };
        items
            .iter()
            .map(|v| match v {
                Value::Int(i) => usize::try_from(*i).map_err(|_| bad(format!("{key} < 0"))),
                _ => Err(bad(format!("{key} holds something other than numbers"))),
            })
            .collect()
    }

    fn raw(&self, name: &str) -> Result<(Kind, usize, Vec<u8>), VoiceError> {
        let t = self
            .tensors
            .get(name)
            .ok_or_else(|| bad(format!("missing weights {name}")))?;
        let overflow = || bad(format!("{name} does not fit in the file"));
        let n = t
            .dims
            .iter()
            .try_fold(1usize, |a, &d| a.checked_mul(d))
            .ok_or_else(overflow)?;
        let (per, size) = t.kind.block();
        if !n.is_multiple_of(per) {
            return Err(bad(format!("{name} has a partial block")));
        }
        let len = (n / per).checked_mul(size).ok_or_else(overflow)?;
        let start = self.data_start.checked_add(t.offset).ok_or_else(overflow)?;
        // Checked before allocating, so a false size cannot exhaust memory.
        if start.checked_add(len).ok_or_else(overflow)? as u64 > self.size {
            return Err(overflow());
        }
        let mut data = vec![0; len];
        let mut source = self.source.lock().unwrap_or_else(|e| e.into_inner());
        source
            .seek(SeekFrom::Start(start as u64))
            .and_then(|_| source.read_exact(&mut data))
            .map_err(|e| bad(format!("{name}: {e}")))?;
        Ok((t.kind, n, data))
    }

    /// Any tensor as plain floats, checked against the expected element count.
    pub fn floats(&self, name: &str, expect: usize) -> Result<Vec<f32>, VoiceError> {
        let (kind, n, data) = self.raw(name)?;
        if n != expect {
            return Err(bad(format!("{name} has {n} values, expected {expect}")));
        }
        let mut out = Vec::with_capacity(n);
        let (_, size) = kind.block();
        for b in data.chunks_exact(size) {
            decode_block(kind, b, &mut out);
        }
        Ok(out)
    }

    /// A weight matrix kept in Q8_0, Q5_K, or Q4_K directly (no unpacking to
    /// 8-bit for Q5_K/Q4_K). Other formats (F16, F32, Q6_K) are stream-quantized
    /// to Q8_0 without double-reading or allocating a full float tensor.
    pub fn matrix(&self, name: &str, rows: usize, cols: usize) -> Result<QMat, VoiceError> {
        let (kind, n, data) = self.raw(name)?;
        let expected = rows
            .checked_mul(cols)
            .ok_or_else(|| bad(format!("{name} matrix dimensions overflow")))?;
        if n != expected || !cols.is_multiple_of(BLOCK) {
            return Err(bad(format!("{name} is not a {rows} x {cols} matrix")));
        }
        let native_k = *super::kernels::SIMD != super::kernels::Simd::Portable;
        match kind {
            Kind::Q5K if native_k && cols.is_multiple_of(SUPER) => {
                return Ok(QMat::from_q5k(rows, cols, data));
            }
            Kind::Q4K if native_k && cols.is_multiple_of(SUPER) => {
                return Ok(QMat::from_q4k(rows, cols, data));
            }
            Kind::Q8_0 => {
                let mut weights = Vec::with_capacity(n);
                let mut scales = Vec::with_capacity(n / BLOCK);
                for b in data.as_chunks::<34>().0 {
                    scales.push(half(b[0], b[1]));
                    // -128 never comes out of the quantizer and would break the
                    // |x| * sign(w) trick in the kernels.
                    weights.extend(b[2..].iter().map(|&v| (v as i8).max(-127)));
                }
                return Ok(QMat::from_parts(rows, cols, weights, scales));
            }
            _ => {}
        }
        let mut weights = vec![0i8; n];
        let mut scales = vec![0f32; n / BLOCK];
        let (per, size) = kind.block();
        let mut buf = Vec::with_capacity(per.max(BLOCK));
        let mut at = 0;
        for b in data.chunks_exact(size) {
            decode_block(kind, b, &mut buf);
            if buf.len() >= BLOCK {
                let ready = buf.len() / BLOCK * BLOCK;
                super::kernels::quantize_raw(
                    &buf[..ready],
                    &mut weights[at..at + ready],
                    &mut scales[at / BLOCK..(at + ready) / BLOCK],
                );
                at += ready;
                let rem = buf.len() - ready;
                if rem == 0 {
                    buf.clear();
                } else {
                    buf.copy_within(ready.., 0);
                    buf.truncate(rem);
                }
            }
        }
        debug_assert_eq!(at, n);
        debug_assert!(buf.is_empty());
        Ok(QMat::from_parts(rows, cols, weights, scales))
    }
}

/// Files made with NVIDIA's NeMo tools hold the same model under other names.
/// Most published fine-tunes use that layout. Translate it into ours.
fn rename_nemo(
    meta: &mut HashMap<String, Value>,
    tensors: &mut HashMap<String, Tensor>,
) -> Result<(), VoiceError> {
    // Longer names first where one contains another.
    const NAMES: &[(&str, &str)] = &[
        ("encoder.pre_encode.", "enc.pre_encode."),
        ("encoder.layers.", "enc.blocks."),
        (".norm_feed_forward", ".norm_ff"),
        (".feed_forward", ".ff"),
        (".norm_self_att.", ".norm_attn."),
        (".self_attn.", ".attn."),
        (".conv.pointwise_conv", ".conv.pointwise"),
        (".conv.depthwise_conv.", ".conv.depthwise."),
        (".conv.batch_norm.", ".conv.bn."),
        ("decoder.prediction.embed.", "pred.embed."),
        ("decoder.prediction.dec_rnn.lstm.", "pred.lstm."),
        ("joint.joint_net.2.", "joint.out."),
        ("prompt_kernel.", "prompt.mlp."),
    ];
    let old = std::mem::take(tensors);
    for (name, tensor) in old {
        let mut name = NAMES.iter().fold(name, |n, (from, to)| n.replace(from, to));
        // pred.lstm.ih_l0.weight -> pred.lstm.0.Wx, and so on. Both halves
        // have a bias here; the engine adds them up.
        for (part, weight, bias) in [("ih_l", "Wx", "bias"), ("hh_l", "Wh", "bias2")] {
            if let Some(rest) = name.strip_prefix(&format!("pred.lstm.{part}")) {
                name = match rest.split_once('.') {
                    Some((layer, "weight")) => format!("pred.lstm.{layer}.{weight}"),
                    Some((layer, "bias")) => format!("pred.lstm.{layer}.{bias}"),
                    _ => name,
                };
                break;
            }
        }
        tensors.insert(name, tensor);
    }

    for (ours, theirs) in [
        ("encoder.d_model", "encoder.d_model"),
        ("encoder.d_ff", "encoder.d_ff"),
        ("encoder.n_heads", "encoder.n_heads"),
        ("encoder.n_layers", "encoder.n_layers"),
        ("encoder.att_context_left", "encoder.train_left_ctx"),
        ("encoder.conv_kernel", "encoder.conv_kernel_size"),
        ("encoder.subsampling_factor", "encoder.subsampling_factor"),
        (
            "encoder.subsampling_channels",
            "encoder.subsampling_conv_channels",
        ),
        ("predictor.hidden", "rnnt.pred_hidden"),
        ("predictor.n_layers", "rnnt.pred_num_layers"),
        ("predictor.vocab", "rnnt.vocab_size"),
        ("joint.hidden", "rnnt.joint_dim"),
        ("prompt.num_prompts", "rnnt.num_prompts"),
    ] {
        if let Some(v) = meta.get(&format!("asr.{theirs}")) {
            meta.insert(format!("stt.parakeet.{ours}"), v.clone());
        }
    }
    if let Some(Value::Int(kernel)) = meta.get("asr.encoder.conv_kernel_size") {
        let left = kernel
            .checked_sub(1)
            .filter(|&v| v >= 0)
            .ok_or_else(|| bad("invalid conv kernel"))?;
        meta.insert(
            "stt.parakeet.encoder.conv_context_left".into(),
            Value::Int(left),
        );
    }
    // Weights are stored inputs first, so the second size is the outputs.
    if let Some(t) = tensors.get("prompt.mlp.0.weight") {
        let hidden = *t.dims.get(1).unwrap_or(&0) as i64;
        meta.insert("stt.parakeet.prompt.hidden".into(), Value::Int(hidden));
    }
    if let Some(blank) = meta.get("asr.rnnt.blank_id").cloned() {
        meta.insert("tokenizer.ggml.blank_token_id".into(), blank);
    }
    // The vocabulary leaves out the blank, which comes last.
    if let Some(Value::Array(mut pieces)) = meta.remove("asr.tokenizer.vocab") {
        pieces.push(Value::Str("<blank>".into()));
        meta.insert("tokenizer.ggml.tokens".into(), Value::Array(pieces));
    }
    // Languages come as "hi-IN:6".
    let Some(Value::Array(prompts)) = meta.remove("asr.rnnt.prompt_dictionary") else {
        return Err(bad("the model lists no languages"));
    };
    let (mut tags, mut ids) = (Vec::new(), Vec::new());
    for p in &prompts {
        let Value::Str(p) = p else { continue };
        let Some((tag, id)) = p.rsplit_once(':') else {
            continue;
        };
        let id = id.parse().map_err(|_| bad("damaged language list"))?;
        tags.push(Value::Str(tag.into()));
        ids.push(Value::Int(id));
    }
    let key = "stt.parakeet.prompt.dictionary";
    meta.insert(format!("{key}.locales"), Value::Array(tags));
    meta.insert(format!("{key}.indices"), Value::Array(ids));
    Ok(())
}

#[inline(always)]
pub(super) fn half(lo: u8, hi: u8) -> f32 {
    let h = u16::from_le_bytes([lo, hi]) as u32;
    let sign = (h & 0x8000) << 16;
    let exp = (h >> 10) & 0x1f;
    let frac = h & 0x3ff;
    match exp {
        0 => f32::from_bits(sign | (frac as f32 / 16_777_216.0).to_bits()),
        31 => f32::from_bits(sign | 0x7f80_0000 | (frac << 13)),
        _ => f32::from_bits(sign | ((exp + 112) << 23) | (frac << 13)),
    }
}

/// The eight 6-bit (scale, minimum) pairs shared by Q4_K and Q5_K.
#[inline(always)]
pub(super) fn scales_and_mins(s: &[u8]) -> [(f32, f32); 8] {
    let mut out = [(0.0, 0.0); 8];
    for i in 0..4 {
        let (d, m, hi) = (s[i], s[4 + i], s[8 + i]);
        out[i] = ((d & 63) as f32, (m & 63) as f32);
        out[4 + i] = (
            ((hi & 15) | ((d >> 2) & 0x30)) as f32,
            ((hi >> 4) | ((m >> 2) & 0x30)) as f32,
        );
    }
    out
}

pub(super) fn decode_q5k_block(b: &[u8], out: &mut Vec<f32>) {
    decode_block(Kind::Q5K, b, out);
}

pub(super) fn decode_q4k_block(b: &[u8], out: &mut Vec<f32>) {
    decode_block(Kind::Q4K, b, out);
}

fn decode_block(kind: Kind, b: &[u8], out: &mut Vec<f32>) {
    match kind {
        Kind::F32 => out.push(f32::from_le_bytes([b[0], b[1], b[2], b[3]])),
        Kind::F16 => out.push(half(b[0], b[1])),
        Kind::Q8_0 => {
            let d = half(b[0], b[1]);
            out.extend(b[2..].iter().map(|&v| v as i8 as f32 * d));
        }
        Kind::Q4K | Kind::Q5K => {
            let (d, dmin) = (half(b[0], b[1]), half(b[2], b[3]));
            let sm = scales_and_mins(&b[4..16]);
            // Q5_K keeps each value's fifth bit in a separate 32-byte plane.
            let (high, low) = if kind == Kind::Q5K {
                (Some(&b[16..48]), &b[48..])
            } else {
                (None, &b[16..])
            };
            for (sub, &(scale, min)) in sm.iter().enumerate() {
                let nibbles = &low[sub / 2 * 32..][..32];
                for (i, &byte) in nibbles.iter().enumerate() {
                    let mut q = if sub % 2 == 0 { byte & 15 } else { byte >> 4 };
                    if let Some(h) = high {
                        q |= ((h[i] >> sub) & 1) << 4;
                    }
                    out.push(q as f32 * (d * scale) - dmin * min);
                }
            }
        }
        Kind::Q6K => {
            let (ql, rest) = b.split_at(128);
            let (qh, rest) = rest.split_at(64);
            let (scales, d) = rest.split_at(16);
            let d = half(d[0], d[1]);
            for i in 0..SUPER {
                let (part, i32_) = ((i % 128) / 32, i % 32);
                let lo = ql[i / 128 * 64 + (part % 2) * 32 + i32_];
                let lo = if part < 2 { lo & 15 } else { lo >> 4 };
                let hi = (qh[i / 128 * 32 + i32_] >> (2 * part)) & 3;
                let q = (lo | (hi << 4)) as i32 - 32;
                out.push(q as f32 * (d * scales[i / 16] as i8 as f32));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_floats_decode() {
        for (bits, want) in [
            (0x3c00u16, 1.0f32),
            (0xc000, -2.0),
            (0x0001, 5.960_464_5e-8),
            (0x7bff, 65504.0),
            (0x0000, 0.0),
        ] {
            let [lo, hi] = bits.to_le_bytes();
            assert_eq!(half(lo, hi), want);
        }
    }

    #[test]
    fn quantized_blocks_match_the_official_library() {
        // Expected values from gguf-py's `dequantize` on the same bytes.
        for (kind, half_at, sample, total) in [
            (
                Kind::Q4K,
                vec![0, 2],
                [-1.5, -1.96875, 51.65625, 35.4375],
                407_659.593_75,
            ),
            (
                Kind::Q5K,
                vec![0, 2],
                [0.46875, -1.96875, 73.21875, 84.9375],
                1_033_546.125,
            ),
            (
                Kind::Q6K,
                vec![208],
                [18.375, -93.65625, 72.0, 86.625],
                227_055.187_5,
            ),
        ] {
            let mut b: Vec<u8> = (0..kind.block().1)
                .map(|i| ((i * 167 + 13) * (i + 7) / 3 % 256) as u8)
                .collect();
            for h in half_at {
                b[h..h + 2].copy_from_slice(&[0x00, 0x2e]);
            }
            let mut v = Vec::new();
            decode_block(kind, &b, &mut v);
            assert_eq!([v[0], v[32], v[95], v[255]], sample, "{kind:?}");
            let sum: f64 = (1..).zip(&v).map(|(i, &v)| i as f64 * v as f64).sum();
            assert_eq!(sum, total, "{kind:?}");
        }
    }

    fn open(b: Vec<u8>) -> Result<Gguf, VoiceError> {
        Gguf::open(std::io::Cursor::new(b))
    }

    #[test]
    fn damaged_files_are_errors_not_panics() {
        assert!(open(vec![]).is_err());
        assert!(open(b"GGUF\x03\0\0\0".to_vec()).is_err());
        // Claims an enormous metadata string.
        let mut f = b"GGUF\x03\0\0\0".to_vec();
        f.extend(0u64.to_le_bytes());
        f.extend(1u64.to_le_bytes());
        f.extend(u64::MAX.to_le_bytes());
        assert!(open(f).is_err());
    }

    #[test]
    fn tensor_outside_the_file_is_an_error() {
        let mut f = b"GGUF\x03\0\0\0".to_vec();
        f.extend(1u64.to_le_bytes());
        f.extend(0u64.to_le_bytes());
        f.extend(1u64.to_le_bytes());
        f.push(b'w');
        f.extend(1u32.to_le_bytes());
        f.extend(64u64.to_le_bytes());
        f.extend(0u32.to_le_bytes());
        f.extend((u64::MAX - 8).to_le_bytes());
        let g = open(f).unwrap();
        assert!(g.floats("w", 64).is_err());
        assert!(g.floats("missing", 1).is_err());
    }

    #[test]
    fn hostile_metadata_and_headers_are_rejected() {
        let header = |n_tensors: u64, n_meta: u64| {
            let mut f = b"GGUF\x03\0\0\0".to_vec();
            f.extend(n_tensors.to_le_bytes());
            f.extend(n_meta.to_le_bytes());
            f
        };
        // Too many tensors.
        assert!(open(header((MAX_TENSORS + 1) as u64, 0)).is_err());
        // Claims 10M strings in a tiny buffer.
        let mut f = header(0, 1);
        f.extend(1u64.to_le_bytes());
        f.push(b'a');
        f.extend(9u32.to_le_bytes()); // array
        f.extend(8u32.to_le_bytes()); // string
        f.extend(10_000_000u64.to_le_bytes());
        assert!(open(f).is_err());
        // Claims 30M u8s in a tiny buffer (exceeds MAX_ARRAY_LEN and buffer size).
        let mut f = header(0, 1);
        f.extend(1u64.to_le_bytes());
        f.push(b'b');
        f.extend(9u32.to_le_bytes());
        f.extend(0u32.to_le_bytes()); // u8
        f.extend(30_000_000u64.to_le_bytes());
        assert!(open(f).is_err());
        // Non-power-of-two alignment and oversized alignment.
        for align in [0u64, 3, (MAX_ALIGN as u64) * 2] {
            let mut f = header(0, 1);
            let k = b"general.alignment";
            f.extend((k.len() as u64).to_le_bytes());
            f.extend(k);
            f.extend(10u32.to_le_bytes()); // uint64
            f.extend(align.to_le_bytes());
            assert!(open(f).is_err(), "align {align}");
        }
        // NeMo conv kernel = i64::MIN must error instead of overflowing.
        let mut f = header(0, 2);
        let add_kv = |buf: &mut Vec<u8>, k: &[u8], ty: u32, v: &[u8]| {
            buf.extend((k.len() as u64).to_le_bytes());
            buf.extend(k);
            buf.extend(ty.to_le_bytes());
            buf.extend(v);
        };
        add_kv(&mut f, b"asr.head_type", 8, &[0; 8]);
        add_kv(
            &mut f,
            b"asr.encoder.conv_kernel_size",
            11,
            &i64::MIN.to_le_bytes(),
        );
        assert!(open(f).is_err());
    }
}
