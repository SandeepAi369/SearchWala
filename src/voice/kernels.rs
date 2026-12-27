// ============================================================================
// SearchWala — Voice typing: number crunching
//
// The engine spends nearly all its time multiplying 8-bit weight matrices by a
// few audio frames, so that one routine has hand-written AVX-512 and AVX2
// versions. Everything else is plain Rust compiled a second time with AVX2
// enabled, which the compiler vectorizes well. The fastest version the CPU
// supports is chosen at run time; other CPUs use the portable code.
//
// Weights use blocks of 32 values with one scale per block, as in ggml's Q8_0.
// ============================================================================

use std::sync::LazyLock;

use super::gguf::{half, scales_and_mins, BLOCK, Q4K_BYTES, Q5K_BYTES, SUPER};
use super::pool::Pool;

/// Frames multiplied together, so each weight is read from memory once.
const LANES: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Simd {
    Portable,
    #[cfg(target_arch = "aarch64")]
    Neon,
    #[cfg(target_arch = "aarch64")]
    NeonDotProd,
    Avx2,
    Avx512Vnni,
}

/// The best instruction set this CPU offers. `VOICE_SIMD=portable|avx2`
/// lowers it, to measure what slower machines will see.
pub static SIMD: LazyLock<Simd> = LazyLock::new(|| {
    let best = detect();
    match std::env::var("VOICE_SIMD").as_deref() {
        Ok("portable") => Simd::Portable,
        Ok("avx2") => best.min(Simd::Avx2),
        _ => best,
    }
});

#[cfg(target_arch = "x86_64")]
fn detect() -> Simd {
    let avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    if avx2
        && is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("avx512bw")
        && is_x86_feature_detected!("avx512vnni")
    {
        Simd::Avx512Vnni
    } else if avx2 {
        Simd::Avx2
    } else {
        Simd::Portable
    }
}

#[cfg(target_arch = "aarch64")]
fn detect() -> Simd {
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        Simd::NeonDotProd
    } else {
        Simd::Neon
    }
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
fn detect() -> Simd {
    Simd::Portable
}

/// Runs `$body` as an ordinary function, or as a copy compiled for AVX2+FMA
/// when the CPU has them. `FMA` tells the body which of the two it is.
macro_rules! vectorized {
    ($(#[$doc:meta])* $vis:vis fn $name:ident($($arg:ident: $ty:ty),*) $(-> $ret:ty)? $body:block) => {
        $(#[$doc])*
        $vis fn $name($($arg: $ty),*) $(-> $ret)? {
            #[inline(always)]
            fn imp<const FMA: bool>($($arg: $ty),*) $(-> $ret)? $body
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2,fma")]
                fn wide($($arg: $ty),*) $(-> $ret)? { imp::<true>($($arg),*) }
                if *SIMD >= Simd::Avx2 {
                    // SAFETY: `SIMD` is Avx2 or above only when both features
                    // were detected on this CPU.
                    return unsafe { wide($($arg),*) };
                }
            }
            imp::<false>($($arg),*)
        }
    };
}

/// a * b + c. Without hardware FMA, `mul_add` is a slow library call.
#[inline(always)]
fn fma<const FMA: bool>(a: f32, b: f32, c: f32) -> f32 {
    if FMA {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

vectorized! {
    pub fn dot(a: &[f32], b: &[f32]) -> f32 {
        let mut acc = [0f32; 16];
        let ((ca, ra), (cb, rb)) = (a.as_chunks::<16>(), b.as_chunks::<16>());
        let mut tail = 0.0;
        for (x, y) in ra.iter().zip(rb) {
            tail += x * y;
        }
        for (x, y) in ca.iter().zip(cb) {
            for i in 0..16 {
                acc[i] = fma::<FMA>(x[i], y[i], acc[i]);
            }
        }
        acc.iter().sum::<f32>() + tail
    }
}

vectorized! {
    /// y += a * x
    pub fn axpy(a: f32, x: &[f32], y: &mut [f32]) {
        for (y, x) in y.iter_mut().zip(x) {
            *y = fma::<FMA>(a, *x, *y);
        }
    }
}

vectorized! {
    /// out[i] += x[i] * w[i]
    pub fn add_mul(x: &[f32], w: &[f32], out: &mut [f32]) {
        for ((o, x), w) in out.iter_mut().zip(x).zip(w) {
            *o += *x * *w;
        }
    }
}

/// Parallel pointwise convolution writing directly to disjoint output channels.
pub fn pointwise_conv(
    pool: &mut Pool,
    data: &[f32],
    weight: &[f32],
    bias: &[f32],
    channels: usize,
    size: usize,
    out: &mut Vec<f32>,
) {
    out.resize(channels * size, 0.0);
    let dst = Out(out.as_mut_ptr());
    let parts = pool.threads();
    pool.run(&|p| {
        let range = channels * p / parts..channels * (p + 1) / parts;
        for ch in range {
            // SAFETY: `out` holds `channels * size` floats and each worker owns
            // a disjoint channel range. `pool.run` completes before `out` is reused.
            let slice = unsafe { std::slice::from_raw_parts_mut(dst.at(ch * size), size) };
            slice.fill(bias[ch]);
            let w = &weight[ch * channels..][..channels];
            for (&wv, input) in w.iter().zip(data.chunks_exact(size)) {
                axpy(wv, input, slice);
            }
        }
    });
}

/// e^x to about 1e-7 relative error, without branches so loops vectorize.
#[inline(always)]
fn exp<const FMA: bool>(x: f32) -> f32 {
    // Adding 1.5 * 2^23 rounds to an integer held in the low mantissa bits.
    const ROUND: f32 = 12_582_912.0;
    let x = x.clamp(-87.0, 88.0);
    let z = fma::<FMA>(x, std::f32::consts::LOG2_E, ROUND);
    let n = z - ROUND;
    let r = fma::<FMA>(n, -0.693_359_4, x);
    let r = fma::<FMA>(n, 2.121_944_4e-4, r);
    let mut p = 1.987_569_2e-4;
    for c in [
        1.398_199_9e-3,
        8.333_452e-3,
        4.166_579_6e-2,
        1.666_666_5e-1,
        0.5,
        1.0,
        1.0,
    ] {
        p = fma::<FMA>(p, r, c);
    }
    p * f32::from_bits((z.to_bits() << 23).wrapping_add(0x3f80_0000))
}

vectorized! {
    /// Swish: x * sigmoid(x)
    pub fn swish(x: &mut [f32]) {
        for v in x {
            *v /= 1.0 + exp::<FMA>(-*v);
        }
    }
}

vectorized! {
    /// Gated linear unit: out = a * sigmoid(b), where `ab` is a then b.
    pub fn glu(ab: &[f32], out: &mut [f32]) {
        let (a, b) = ab.split_at(out.len());
        for ((o, a), b) in out.iter_mut().zip(a).zip(b) {
            *o = a / (1.0 + exp::<FMA>(-*b));
        }
    }
}

vectorized! {
    pub fn softmax(x: &mut [f32]) {
        let max = x.iter().fold(f32::NEG_INFINITY, |m, &v| if v > m { v } else { m });
        for v in x.iter_mut() {
            *v = exp::<FMA>(*v - max);
        }
        let inv = 1.0 / x.iter().sum::<f32>();
        for v in x {
            *v *= inv;
        }
    }
}

vectorized! {
    /// The largest value's index and its log-probability among all of `x`.
    pub fn log_softmax_max(x: &[f32]) -> (usize, f32) {
        let max = x.iter().fold(f32::NEG_INFINITY, |m, &v| if v > m { v } else { m });
        let mut sums = [0f32; 16];
        let (chunks, rest) = x.as_chunks::<16>();
        for c in chunks {
            for i in 0..16 {
                sums[i] += exp::<FMA>(c[i] - max);
            }
        }
        let rest: f32 = rest.iter().map(|v| exp::<FMA>(v - max)).sum();
        let at = x.iter().position(|&v| v == max).unwrap_or(0);
        (at, -(sums.iter().sum::<f32>() + rest).ln())
    }
}

vectorized! {
    /// Normalize one frame to mean 0 and variance 1, then scale and shift.
    pub fn layer_norm(x: &[f32], gain: &[f32], bias: &[f32], out: &mut [f32]) {
        let (chunks, rest) = x.as_chunks::<16>();
        let mut sums = [0f32; 16];
        for c in chunks {
            for i in 0..16 {
                sums[i] += c[i];
            }
        }
        let n = x.len() as f32;
        let mean = (sums.iter().sum::<f32>() + rest.iter().sum::<f32>()) / n;
        let mut sq = [0f32; 16];
        for c in chunks {
            for i in 0..16 {
                let d = c[i] - mean;
                sq[i] = fma::<FMA>(d, d, sq[i]);
            }
        }
        let rest_sq: f32 = rest
            .iter()
            .map(|&v| {
                let d = v - mean;
                d * d
            })
            .sum();
        let inv = 1.0 / ((sq.iter().sum::<f32>() + rest_sq) / n + 1e-5).sqrt();
        for (((o, x), g), b) in out.iter_mut().zip(x).zip(gain).zip(bias) {
            *o = fma::<FMA>((x - mean) * inv, *g, *b);
        }
    }
}

/// A weight matrix stored in Q8_0, Q5_K, or Q4_K: `rows` outputs from `cols` inputs.
enum QData {
    Q8_0 { w: Vec<i8>, scales: Vec<f32> },
    Q5K { blocks: Vec<u8> },
    Q4K { blocks: Vec<u8> },
}

pub struct QMat {
    rows: usize,
    cols: usize,
    data: QData,
}

/// Input frames quantized the same way as the weights. `abs` is used by Q8_0
/// x86 instructions; `scaled_sums` is `scale * sum(q)` per 32-element block for K-quants.
#[derive(Default)]
pub struct QInput {
    abs: Vec<u8>,
    q: Vec<i8>,
    scales: Vec<f32>,
    scaled_sums: Vec<f32>,
}

#[inline(always)]
fn quantize_block(x: &[f32], q: &mut [i8]) -> f32 {
    let max = x.iter().fold(0f32, |m, v| m.max(v.abs()));
    if max == 0.0 || !max.is_finite() {
        q.fill(0);
        return 0.0;
    }
    let inv = 127.0 / max;
    for (q, x) in q.iter_mut().zip(x) {
        *q = (x * inv).round_ties_even() as i8;
    }
    max / 127.0
}

vectorized! {
    /// Quantize float weights directly to Q8_0 without allocating `abs` or `sums`.
    pub(super) fn quantize_raw(x: &[f32], q: &mut [i8], scales: &mut [f32]) {
        for ((x, q), s) in x
            .as_chunks::<BLOCK>().0
            .iter()
            .zip(q.as_chunks_mut::<BLOCK>().0)
            .zip(scales)
        {
            *s = quantize_block(x, q);
        }
    }
}

vectorized! {
    fn quantize_all(x: &[f32], q: &mut [i8], abs: &mut [u8], scales: &mut [f32], scaled_sums: &mut [f32]) {
        for ((((x, q), a), s), sum) in x
            .as_chunks::<BLOCK>().0
            .iter()
            .zip(q.as_chunks_mut::<BLOCK>().0)
            .zip(abs.as_chunks_mut::<BLOCK>().0)
            .zip(scales)
            .zip(scaled_sums)
        {
            let sc = quantize_block(x, q);
            *s = sc;
            let mut total = 0i32;
            for (a, &qv) in a.iter_mut().zip(q.iter()) {
                *a = qv.unsigned_abs();
                total += qv as i32;
            }
            *sum = sc * total as f32;
        }
    }
}

impl QInput {
    pub(super) fn set(&mut self, x: &[f32]) {
        assert!(x.len().is_multiple_of(BLOCK));
        self.abs.resize(x.len(), 0);
        self.q.resize(x.len(), 0);
        self.scales.resize(x.len() / BLOCK, 0.0);
        self.scaled_sums.resize(x.len() / BLOCK, 0.0);
        quantize_all(
            x,
            &mut self.q,
            &mut self.abs,
            &mut self.scales,
            &mut self.scaled_sums,
        );
    }
}

/// A pointer the pool's threads may share; each part writes its own rows.
#[derive(Clone, Copy)]
struct Out(*mut f32);
// SAFETY: see the write in `QMat::mul`; no two parts touch the same element.
unsafe impl Send for Out {}
// SAFETY: as above.
unsafe impl Sync for Out {}
impl Out {
    fn at(self, i: usize) -> *mut f32 {
        self.0.wrapping_add(i)
    }
}

impl QMat {
    pub fn from_parts(rows: usize, cols: usize, w: Vec<i8>, scales: Vec<f32>) -> Self {
        assert!(cols.is_multiple_of(BLOCK));
        assert_eq!(w.len(), rows * cols);
        assert_eq!(scales.len(), rows * cols / BLOCK);
        Self {
            rows,
            cols,
            data: QData::Q8_0 { w, scales },
        }
    }

    pub fn from_q5k(rows: usize, cols: usize, blocks: Vec<u8>) -> Self {
        assert!(cols.is_multiple_of(SUPER));
        assert_eq!(blocks.len(), rows * (cols / SUPER) * Q5K_BYTES);
        Self {
            rows,
            cols,
            data: QData::Q5K { blocks },
        }
    }

    pub fn from_q4k(rows: usize, cols: usize, blocks: Vec<u8>) -> Self {
        assert!(cols.is_multiple_of(SUPER));
        assert_eq!(blocks.len(), rows * (cols / SUPER) * Q4K_BYTES);
        Self {
            rows,
            cols,
            data: QData::Q4K { blocks },
        }
    }

    #[cfg(test)]
    pub fn quantize(rows: usize, cols: usize, x: &[f32]) -> Self {
        let mut input = QInput::default();
        input.set(x);
        Self::from_parts(rows, cols, input.q, input.scales)
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    /// One row as floats, for embedding lookups.
    pub fn row(&self, r: usize) -> Vec<f32> {
        match &self.data {
            QData::Q8_0 { w, scales } => {
                let w = &w[r * self.cols..][..self.cols];
                let s = &scales[r * self.cols / BLOCK..][..self.cols / BLOCK];
                w.as_chunks::<BLOCK>()
                    .0
                    .iter()
                    .zip(s)
                    .flat_map(|(w, s)| w.iter().map(move |&w| w as f32 * s))
                    .collect()
            }
            QData::Q5K { blocks } => {
                let row_bytes = (self.cols / SUPER) * Q5K_BYTES;
                let mut out = Vec::with_capacity(self.cols);
                for b in blocks[r * row_bytes..][..row_bytes]
                    .as_chunks::<Q5K_BYTES>()
                    .0
                {
                    super::gguf::decode_q5k_block(b, &mut out);
                }
                out
            }
            QData::Q4K { blocks } => {
                let row_bytes = (self.cols / SUPER) * Q4K_BYTES;
                let mut out = Vec::with_capacity(self.cols);
                for b in blocks[r * row_bytes..][..row_bytes]
                    .as_chunks::<Q4K_BYTES>()
                    .0
                {
                    super::gguf::decode_q4k_block(b, &mut out);
                }
                out
            }
        }
    }

    /// `out[t] = self * x[t]` for every frame `t`. Frames are stored one
    /// after another in both `x` and `out`.
    pub fn mul(&self, pool: &mut Pool, x: &[f32], out: &mut Vec<f32>, tmp: &mut QInput) {
        let frames = x.len() / self.cols;
        assert_eq!(x.len(), frames * self.cols);
        tmp.set(x);
        self.mul_quantized(pool, tmp, frames, out);
    }

    /// Same as `mul`, reusing an already-quantized input across projections
    /// (such as Q, K and V in attention).
    pub fn mul_quantized(
        &self,
        pool: &mut Pool,
        input: &QInput,
        frames: usize,
        out: &mut Vec<f32>,
    ) {
        out.resize(frames * self.rows, 0.0);
        let dst = Out(out.as_mut_ptr());
        let parts = pool.threads();
        pool.run(&|part| {
            let rows = self.rows * part / parts..self.rows * (part + 1) / parts;
            for t0 in (0..frames).step_by(LANES) {
                let lanes = LANES.min(frames - t0);
                for r in rows.clone() {
                    let v = self.row_dot(r, input, t0, lanes);
                    for (i, v) in v.iter().enumerate().take(lanes) {
                        // SAFETY: `out` holds frames * rows floats, the index
                        // is below that, and row ranges of different parts
                        // are disjoint. `run` returns before `out` is reused.
                        unsafe { *dst.at((t0 + i) * self.rows + r) = *v };
                    }
                }
            }
        });
    }

    /// Row `r` times up to four consecutive input frames.
    #[inline]
    fn row_dot(&self, r: usize, x: &QInput, t0: usize, lanes: usize) -> [f32; LANES] {
        match lanes {
            1 => self.row_dot_l::<1>(r, x, t0),
            2 => self.row_dot_l::<2>(r, x, t0),
            3 => self.row_dot_l::<3>(r, x, t0),
            _ => self.row_dot_l::<4>(r, x, t0),
        }
    }

    #[inline]
    fn row_dot_l<const L: usize>(&self, r: usize, x: &QInput, t0: usize) -> [f32; LANES] {
        let n = self.cols;
        let t: [usize; L] = std::array::from_fn(|i| t0 + i);
        match &self.data {
            QData::Q8_0 { w, scales } => {
                let w = &w[r * n..][..n];
                let ws = &scales[r * n / BLOCK..][..n / BLOCK];
                let q: [&[i8]; L] = t.map(|ti| &x.q[ti * n..][..n]);
                let xs: [&[f32]; L] = t.map(|ti| &x.scales[ti * n / BLOCK..][..n / BLOCK]);
                #[cfg(target_arch = "x86_64")]
                {
                    let abs: [&[u8]; L] = t.map(|ti| &x.abs[ti * n..][..n]);
                    match *SIMD {
                        // SAFETY: features detected; slices span `n` values (or n / 32
                        // scales) and n is a multiple of 64.
                        Simd::Avx512Vnni if n.is_multiple_of(2 * BLOCK) => {
                            return pad_lanes(unsafe { x86::dot_vnni::<L>(w, ws, q, abs, xs) });
                        }
                        // SAFETY: as above, with n a multiple of 32.
                        Simd::Avx2 | Simd::Avx512Vnni => {
                            return pad_lanes(unsafe { x86::dot_avx2::<L>(w, ws, q, abs, xs) });
                        }
                        Simd::Portable => {}
                    }
                }
                #[cfg(target_arch = "aarch64")]
                match *SIMD {
                    // SAFETY: feature detected; slices span `n` values (multiple of 32).
                    Simd::NeonDotProd => {
                        return pad_lanes(unsafe { arm::dot_q8_dotprod::<L>(w, ws, q, xs) });
                    }
                    // SAFETY: NEON is baseline on aarch64.
                    Simd::Neon => {
                        return pad_lanes(unsafe { arm::dot_q8_neon::<L>(w, ws, q, xs) });
                    }
                    _ => {}
                }
                pad_lanes(dot_q8_portable::<L>(w, ws, q, xs))
            }
            QData::Q5K { blocks } => self.k_row_dot::<true, L>(r, blocks, Q5K_BYTES, x, t),
            QData::Q4K { blocks } => self.k_row_dot::<false, L>(r, blocks, Q4K_BYTES, x, t),
        }
    }

    #[inline]
    fn k_row_dot<const Q5: bool, const L: usize>(
        &self,
        r: usize,
        blocks: &[u8],
        blk_bytes: usize,
        x: &QInput,
        t: [usize; L],
    ) -> [f32; LANES] {
        let n = self.cols;
        let row_bytes = (n / SUPER) * blk_bytes;
        let row = &blocks[r * row_bytes..][..row_bytes];
        let q: [&[i8]; L] = t.map(|ti| &x.q[ti * n..][..n]);
        let xs: [&[f32]; L] = t.map(|ti| &x.scales[ti * n / BLOCK..][..n / BLOCK]);
        let xsum: [&[f32]; L] = t.map(|ti| &x.scaled_sums[ti * n / BLOCK..][..n / BLOCK]);
        #[cfg(target_arch = "x86_64")]
        match *SIMD {
            // SAFETY: features detected; slices span `n` values and `n` is a multiple of 256.
            Simd::Avx512Vnni => {
                return pad_lanes(unsafe { x86::dot_k_vnni::<Q5, L>(row, q, xs, xsum) });
            }
            // SAFETY: as above.
            Simd::Avx2 => {
                return pad_lanes(unsafe { x86::dot_k_avx2::<Q5, L>(row, q, xs, xsum) });
            }
            Simd::Portable => {}
        }
        #[cfg(target_arch = "aarch64")]
        match *SIMD {
            // SAFETY: feature detected; slices span `n` values and `n` is a multiple of 256.
            Simd::NeonDotProd => {
                return pad_lanes(unsafe { arm::dot_k_dotprod::<Q5, L>(row, q, xs, xsum) });
            }
            // SAFETY: NEON is baseline on aarch64.
            Simd::Neon => {
                return pad_lanes(unsafe { arm::dot_k_neon::<Q5, L>(row, q, xs, xsum) });
            }
            _ => {}
        }
        pad_lanes(dot_k_portable::<Q5, L>(row, blk_bytes, q, xs, xsum))
    }
}

#[inline(always)]
fn pad_lanes<const L: usize>(v: [f32; L]) -> [f32; LANES] {
    let mut out = [0.0; LANES];
    out[..L].copy_from_slice(&v);
    out
}

fn dot_q8_portable<const L: usize>(
    w: &[i8],
    ws: &[f32],
    q: [&[i8]; L],
    xs: [&[f32]; L],
) -> [f32; L] {
    let mut out = [0.0; L];
    let wb = w.as_chunks::<BLOCK>().0;
    for l in 0..L {
        let qb = q[l].as_chunks::<BLOCK>().0;
        let xsl = xs[l];
        let mut o = 0.0f32;
        for (((w, q), &wsv), &xsv) in wb.iter().zip(qb).zip(ws).zip(xsl) {
            let sum: i32 = w
                .iter()
                .zip(q)
                .map(|(&wv, &qv)| wv as i32 * qv as i32)
                .sum();
            o += sum as f32 * (wsv * xsv);
        }
        out[l] = o;
    }
    out
}

fn dot_k_portable<const Q5: bool, const L: usize>(
    row: &[u8],
    blk_bytes: usize,
    q: [&[i8]; L],
    xs: [&[f32]; L],
    xsum: [&[f32]; L],
) -> [f32; L] {
    let mut out = [0.0f32; L];
    let mut w_even = [0i8; BLOCK];
    let mut w_odd = [0i8; BLOCK];
    for (bi, b) in row.chunks_exact(blk_bytes).enumerate() {
        let (d, dmin) = (half(b[0], b[1]), half(b[2], b[3]));
        let sm = scales_and_mins(&b[4..16]);
        let (high, low) = if Q5 {
            (&b[16..48], &b[48..])
        } else {
            (&[][..], &b[16..])
        };
        for g in 0..4 {
            let s0 = 2 * g;
            let s1 = s0 + 1;
            let nibbles = &low[g * 32..][..32];
            if Q5 {
                for ((we, wo), (&byte, &h)) in w_even
                    .iter_mut()
                    .zip(&mut w_odd)
                    .zip(nibbles.iter().zip(high))
                {
                    let hi = h >> s0;
                    *we = ((byte & 15) | ((hi & 1) << 4)) as i8;
                    *wo = ((byte >> 4) | (((hi >> 1) & 1) << 4)) as i8;
                }
            } else {
                for ((we, wo), &byte) in w_even.iter_mut().zip(&mut w_odd).zip(nibbles) {
                    *we = (byte & 15) as i8;
                    *wo = (byte >> 4) as i8;
                }
            }
            let (dsc0, dm0) = (d * sm[s0].0, dmin * sm[s0].1);
            let (dsc1, dm1) = (d * sm[s1].0, dmin * sm[s1].1);
            let sb0 = bi * 8 + s0;
            let sb1 = sb0 + 1;
            let off0 = sb0 * BLOCK;
            let off1 = sb1 * BLOCK;
            for l in 0..L {
                let dot0: i32 = w_even
                    .iter()
                    .zip(&q[l][off0..][..BLOCK])
                    .map(|(&wv, &qv)| wv as i32 * qv as i32)
                    .sum();
                let dot1: i32 = w_odd
                    .iter()
                    .zip(&q[l][off1..][..BLOCK])
                    .map(|(&wv, &qv)| wv as i32 * qv as i32)
                    .sum();
                out[l] += dsc0 * xs[l][sb0] * dot0 as f32 - dm0 * xsum[l][sb0]
                    + dsc1 * xs[l][sb1] * dot1 as f32
                    - dm1 * xsum[l][sb1];
            }
        }
    }
    out
}

#[cfg(target_arch = "aarch64")]
mod arm {
    use super::super::gguf::{half, scales_and_mins, Q4K_BYTES, Q5K_BYTES};
    use super::BLOCK;
    use std::arch::aarch64::*;

    #[target_feature(enable = "neon,dotprod")]
    #[inline]
    unsafe fn dot32_dotprod(w: int8x16_t, w2: int8x16_t, q_ptr: *const i8) -> i32 {
        let zero = vdupq_n_s32(0);
        let q0 = vld1q_s8(q_ptr);
        let q1 = vld1q_s8(q_ptr.add(16));
        let sum = vdotq_s32(vdotq_s32(zero, w, q0), w2, q1);
        vaddvq_s32(sum)
    }

    #[target_feature(enable = "neon")]
    #[inline]
    unsafe fn dot32_neon(w: int8x16_t, w2: int8x16_t, q_ptr: *const i8) -> i32 {
        let q0 = vld1q_s8(q_ptr);
        let q1 = vld1q_s8(q_ptr.add(16));
        // 2 * 127 * 127 = 32258 < 32767, so i16 accumulation cannot overflow.
        let p0 = vmlal_s8(
            vmull_s8(vget_low_s8(w), vget_low_s8(q0)),
            vget_high_s8(w),
            vget_high_s8(q0),
        );
        let p1 = vmlal_s8(
            vmull_s8(vget_low_s8(w2), vget_low_s8(q1)),
            vget_high_s8(w2),
            vget_high_s8(q1),
        );
        vaddvq_s32(vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1)))
    }

    #[target_feature(enable = "neon,dotprod")]
    pub unsafe fn dot_q8_dotprod<const L: usize>(
        w: &[i8],
        ws: &[f32],
        q: [&[i8]; L],
        xs: [&[f32]; L],
    ) -> [f32; L] {
        let mut out = [0.0f32; L];
        for (bi, &wsv) in ws.iter().enumerate() {
            let off = bi * BLOCK;
            let w0 = vld1q_s8(w.as_ptr().add(off));
            let w1 = vld1q_s8(w.as_ptr().add(off + 16));
            for l in 0..L {
                let s = dot32_dotprod(w0, w1, q[l].as_ptr().add(off));
                out[l] += s as f32 * (wsv * *xs[l].get_unchecked(bi));
            }
        }
        out
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn dot_q8_neon<const L: usize>(
        w: &[i8],
        ws: &[f32],
        q: [&[i8]; L],
        xs: [&[f32]; L],
    ) -> [f32; L] {
        let mut out = [0.0f32; L];
        for (bi, &wsv) in ws.iter().enumerate() {
            let off = bi * BLOCK;
            let w0 = vld1q_s8(w.as_ptr().add(off));
            let w1 = vld1q_s8(w.as_ptr().add(off + 16));
            for l in 0..L {
                let s = dot32_neon(w0, w1, q[l].as_ptr().add(off));
                out[l] += s as f32 * (wsv * *xs[l].get_unchecked(bi));
            }
        }
        out
    }

    #[target_feature(enable = "neon")]
    #[inline]
    unsafe fn unpack_k_16<const Q5: bool>(
        lo_ptr: *const u8,
        qh: uint8x16_t,
        s0: usize,
        mask_0f: uint8x16_t,
        mask_10: uint8x16_t,
    ) -> (int8x16_t, int8x16_t) {
        let lo = vld1q_u8(lo_ptr);
        let mut q0 = vandq_u8(lo, mask_0f);
        let mut q1 = vshrq_n_u8(lo, 4);
        if Q5 {
            let h0 = vandq_u8(vshlq_u8(qh, vdupq_n_s8(4 - s0 as i8)), mask_10);
            let h1 = vandq_u8(vshlq_u8(qh, vdupq_n_s8(3 - s0 as i8)), mask_10);
            q0 = vorrq_u8(q0, h0);
            q1 = vorrq_u8(q1, h1);
        }
        (vreinterpretq_s8_u8(q0), vreinterpretq_s8_u8(q1))
    }

    #[target_feature(enable = "neon,dotprod")]
    pub unsafe fn dot_k_dotprod<const Q5: bool, const L: usize>(
        row: &[u8],
        q: [&[i8]; L],
        xs: [&[f32]; L],
        xsum: [&[f32]; L],
    ) -> [f32; L] {
        dot_k_arm::<Q5, L, true>(row, q, xs, xsum)
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn dot_k_neon<const Q5: bool, const L: usize>(
        row: &[u8],
        q: [&[i8]; L],
        xs: [&[f32]; L],
        xsum: [&[f32]; L],
    ) -> [f32; L] {
        dot_k_arm::<Q5, L, false>(row, q, xs, xsum)
    }

    #[target_feature(enable = "neon")]
    unsafe fn dot_k_arm<const Q5: bool, const L: usize, const DOTPROD: bool>(
        row: &[u8],
        q: [&[i8]; L],
        xs: [&[f32]; L],
        xsum: [&[f32]; L],
    ) -> [f32; L] {
        let blk_bytes = if Q5 { Q5K_BYTES } else { Q4K_BYTES };
        let mask_0f = vdupq_n_u8(0x0f);
        let mask_10 = vdupq_n_u8(0x10);
        let mut out = [0.0f32; L];
        for (bi, b) in row.chunks_exact(blk_bytes).enumerate() {
            let (d, dmin) = (half(b[0], b[1]), half(b[2], b[3]));
            let sm = scales_and_mins(&b[4..16]);
            let (high, low) = if Q5 {
                (b.as_ptr().add(16), b.as_ptr().add(48))
            } else {
                (std::ptr::null(), b.as_ptr().add(16))
            };
            let (qh0, qh1) = if Q5 {
                (vld1q_u8(high), vld1q_u8(high.add(16)))
            } else {
                (vdupq_n_u8(0), vdupq_n_u8(0))
            };
            for g in 0..4 {
                let s0 = 2 * g;
                let s1 = s0 + 1;
                let (e0, o0) = unpack_k_16::<Q5>(low.add(g * 32), qh0, s0, mask_0f, mask_10);
                let (e1, o1) = unpack_k_16::<Q5>(low.add(g * 32 + 16), qh1, s0, mask_0f, mask_10);
                let (dsc0, dm0) = (d * sm[s0].0, dmin * sm[s0].1);
                let (dsc1, dm1) = (d * sm[s1].0, dmin * sm[s1].1);
                let sb0 = bi * 8 + s0;
                let sb1 = sb0 + 1;
                let off0 = sb0 * BLOCK;
                let off1 = sb1 * BLOCK;
                for l in 0..L {
                    let qp0 = q[l].as_ptr().add(off0);
                    let qp1 = q[l].as_ptr().add(off1);
                    let (dot0, dot1) = if DOTPROD {
                        (dot32_dotprod(e0, e1, qp0), dot32_dotprod(o0, o1, qp1))
                    } else {
                        (dot32_neon(e0, e1, qp0), dot32_neon(o0, o1, qp1))
                    };
                    out[l] += dsc0 * *xs[l].get_unchecked(sb0) * dot0 as f32
                        - dm0 * *xsum[l].get_unchecked(sb0)
                        + dsc1 * *xs[l].get_unchecked(sb1) * dot1 as f32
                        - dm1 * *xsum[l].get_unchecked(sb1);
                }
            }
        }
        out
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::super::gguf::{half, scales_and_mins, Q4K_BYTES, Q5K_BYTES};
    use super::BLOCK;
    use std::arch::x86_64::*;

    /// Unpack 64 weights (sub-blocks `2*g` and `2*g+1`) from a Q5_K or Q4_K block
    /// into two unsigned-byte AVX2 vectors (`0..=31` or `0..=15`).
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn unpack_k_pair<const Q5: bool>(
        low: *const u8,
        qh: __m256i,
        g: usize,
        mask_0f: __m256i,
        mask_10: __m256i,
    ) -> (__m256i, __m256i) {
        let lo32 = _mm256_loadu_si256(low.add(g * 32).cast());
        let mut q0 = _mm256_and_si256(lo32, mask_0f);
        let mut q1 = _mm256_and_si256(_mm256_srli_epi16(lo32, 4), mask_0f);
        if Q5 {
            let (h0, h1) = match g {
                0 => (_mm256_slli_epi16(qh, 4), _mm256_slli_epi16(qh, 3)),
                1 => (_mm256_slli_epi16(qh, 2), _mm256_slli_epi16(qh, 1)),
                2 => (qh, _mm256_srli_epi16(qh, 1)),
                _ => (_mm256_srli_epi16(qh, 2), _mm256_srli_epi16(qh, 3)),
            };
            q0 = _mm256_or_si256(q0, _mm256_and_si256(h0, mask_10));
            q1 = _mm256_or_si256(q1, _mm256_and_si256(h1, mask_10));
        }
        (q0, q1)
    }

    /// Safety: needs AVX-512 F, BW and VNNI; `row` holds `n / 256` K-quant blocks,
    /// `q[t]` spans `n` signed bytes, `xs[t]` and `xsum[t]` span `n / 32` entries.
    #[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vnni")]
    pub unsafe fn dot_k_vnni<const Q5: bool, const L: usize>(
        row: &[u8],
        q: [&[i8]; L],
        xs: [&[f32]; L],
        xsum: [&[f32]; L],
    ) -> [f32; L] {
        let blk_bytes = if Q5 { Q5K_BYTES } else { Q4K_BYTES };
        let halves = _mm512_set_epi32(1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0);
        let zero = _mm512_setzero_si512();
        let mask_0f = _mm256_set1_epi8(0x0f);
        let mask_10 = _mm256_set1_epi8(0x10);
        let mut acc = [_mm512_setzero_ps(); L];
        let mut corr = [0.0f32; L];
        for (bi, b) in row.chunks_exact(blk_bytes).enumerate() {
            let (d, dmin) = (half(b[0], b[1]), half(b[2], b[3]));
            let sm = scales_and_mins(&b[4..16]);
            let (qh, low) = if Q5 {
                (
                    _mm256_loadu_si256(b.as_ptr().add(16).cast()),
                    b.as_ptr().add(48),
                )
            } else {
                (_mm256_setzero_si256(), b.as_ptr().add(16))
            };
            for g in 0..4 {
                let (s0, s1) = (2 * g, 2 * g + 1);
                let (q0, q1) = unpack_k_pair::<Q5>(low, qh, g, mask_0f, mask_10);
                let w512 = _mm512_inserti64x4(_mm512_castsi256_si512(q0), q1, 1);
                let dsc0 = d * sm[s0].0;
                let dsc1 = d * sm[s1].0;
                let dm0 = dmin * sm[s0].1;
                let dm1 = dmin * sm[s1].1;
                let wsv = _mm_set_ps(0.0, 0.0, dsc1, dsc0);
                let sb0 = bi * 8 + s0;
                let sb1 = sb0 + 1;
                let off = bi * 256 + g * 64;
                for t in 0..L {
                    let qv = _mm512_loadu_si512(q[t].as_ptr().add(off).cast());
                    let sums = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, w512, qv));
                    let xsv = _mm_castsi128_ps(_mm_loadl_epi64(xs[t].as_ptr().add(sb0).cast()));
                    let s = _mm512_castps128_ps512(_mm_mul_ps(wsv, xsv));
                    acc[t] = _mm512_fmadd_ps(sums, _mm512_permutexvar_ps(halves, s), acc[t]);
                    corr[t] -=
                        dm0 * *xsum[t].get_unchecked(sb0) + dm1 * *xsum[t].get_unchecked(sb1);
                }
            }
        }
        std::array::from_fn(|t| _mm512_reduce_add_ps(acc[t]) + corr[t])
    }

    /// Safety: needs AVX2 and FMA; slices as for `dot_k_vnni`.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_k_avx2<const Q5: bool, const L: usize>(
        row: &[u8],
        q: [&[i8]; L],
        xs: [&[f32]; L],
        xsum: [&[f32]; L],
    ) -> [f32; L] {
        let blk_bytes = if Q5 { Q5K_BYTES } else { Q4K_BYTES };
        let ones = _mm256_set1_epi16(1);
        let mask_0f = _mm256_set1_epi8(0x0f);
        let mask_10 = _mm256_set1_epi8(0x10);
        let mut acc = [_mm256_setzero_ps(); L];
        let mut corr = [0.0f32; L];
        for (bi, b) in row.chunks_exact(blk_bytes).enumerate() {
            let (d, dmin) = (half(b[0], b[1]), half(b[2], b[3]));
            let sm = scales_and_mins(&b[4..16]);
            let (qh, low) = if Q5 {
                (
                    _mm256_loadu_si256(b.as_ptr().add(16).cast()),
                    b.as_ptr().add(48),
                )
            } else {
                (_mm256_setzero_si256(), b.as_ptr().add(16))
            };
            for g in 0..4 {
                let (s0, s1) = (2 * g, 2 * g + 1);
                let (q0, q1) = unpack_k_pair::<Q5>(low, qh, g, mask_0f, mask_10);
                let (dsc0, dm0) = (d * sm[s0].0, dmin * sm[s0].1);
                let (dsc1, dm1) = (d * sm[s1].0, dmin * sm[s1].1);
                let sb0 = bi * 8 + s0;
                let sb1 = sb0 + 1;
                let off0 = bi * 256 + s0 * 32;
                let off1 = off0 + 32;
                for t in 0..L {
                    let qv0 = _mm256_loadu_si256(q[t].as_ptr().add(off0).cast());
                    let p0 = _mm256_maddubs_epi16(q0, qv0);
                    let sum0 = _mm256_cvtepi32_ps(_mm256_madd_epi16(p0, ones));
                    let xs0 = *xs[t].get_unchecked(sb0);
                    acc[t] = _mm256_fmadd_ps(sum0, _mm256_set1_ps(dsc0 * xs0), acc[t]);

                    let qv1 = _mm256_loadu_si256(q[t].as_ptr().add(off1).cast());
                    let p1 = _mm256_maddubs_epi16(q1, qv1);
                    let sum1 = _mm256_cvtepi32_ps(_mm256_madd_epi16(p1, ones));
                    let xs1 = *xs[t].get_unchecked(sb1);
                    acc[t] = _mm256_fmadd_ps(sum1, _mm256_set1_ps(dsc1 * xs1), acc[t]);

                    corr[t] -=
                        dm0 * *xsum[t].get_unchecked(sb0) + dm1 * *xsum[t].get_unchecked(sb1);
                }
            }
        }
        std::array::from_fn(|t| {
            let mut v = [0f32; 8];
            _mm256_storeu_ps(v.as_mut_ptr(), acc[t]);
            v.iter().sum::<f32>() + corr[t]
        })
    }

    /// Safety: needs AVX-512 F, BW and VNNI; `w`, `q[i]` and `abs[i]` of equal
    /// length, a multiple of 64; `ws` and `xs[i]` one scale per 32 values.
    #[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vnni")]
    pub unsafe fn dot_vnni<const L: usize>(
        w: &[i8],
        ws: &[f32],
        q: [&[i8]; L],
        abs: [&[u8]; L],
        xs: [&[f32]; L],
    ) -> [f32; L] {
        // Picks scale 0 for the first eight sums and scale 1 for the rest.
        let halves = _mm512_set_epi32(1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0);
        let zero = _mm512_setzero_si512();
        let mut acc = [_mm512_setzero_ps(); L];
        for i in 0..w.len() / 64 {
            // SAFETY: i * 64 + 64 <= len and i * 2 + 2 <= number of scales.
            unsafe {
                let wv = _mm512_loadu_si512(w.as_ptr().add(i * 64).cast());
                let wsv = _mm_castsi128_ps(_mm_loadl_epi64(ws.as_ptr().add(i * 2).cast()));
                for t in 0..L {
                    let qv = _mm512_loadu_si512(q[t].as_ptr().add(i * 64).cast());
                    let av = _mm512_loadu_si512(abs[t].as_ptr().add(i * 64).cast());
                    let signed = _mm512_mask_sub_epi8(wv, _mm512_movepi8_mask(qv), zero, wv);
                    let sums = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, av, signed));
                    let xsv = _mm_castsi128_ps(_mm_loadl_epi64(xs[t].as_ptr().add(i * 2).cast()));
                    let s = _mm512_castps128_ps512(_mm_mul_ps(wsv, xsv));
                    acc[t] = _mm512_fmadd_ps(sums, _mm512_permutexvar_ps(halves, s), acc[t]);
                }
            }
        }
        acc.map(|a| _mm512_reduce_add_ps(a))
    }

    /// Safety: needs AVX2 and FMA; slices as for `dot_vnni`, with a length
    /// that is a multiple of 32.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_avx2<const L: usize>(
        w: &[i8],
        ws: &[f32],
        q: [&[i8]; L],
        abs: [&[u8]; L],
        xs: [&[f32]; L],
    ) -> [f32; L] {
        let ones = _mm256_set1_epi16(1);
        let mut acc = [_mm256_setzero_ps(); L];
        for i in 0..w.len() / BLOCK {
            // SAFETY: i * 32 + 32 <= len and i < number of scales.
            unsafe {
                let wv = _mm256_loadu_si256(w.as_ptr().add(i * BLOCK).cast());
                let wsv = *ws.get_unchecked(i);
                for t in 0..L {
                    let qv = _mm256_loadu_si256(q[t].as_ptr().add(i * BLOCK).cast());
                    let av = _mm256_loadu_si256(abs[t].as_ptr().add(i * BLOCK).cast());
                    // 2 * 127 * 127 < 32768, so the 16-bit sums cannot clip.
                    let pairs = _mm256_maddubs_epi16(av, _mm256_sign_epi8(wv, qv));
                    let sums = _mm256_cvtepi32_ps(_mm256_madd_epi16(pairs, ones));
                    let s = _mm256_set1_ps(wsv * *xs[t].get_unchecked(i));
                    acc[t] = _mm256_fmadd_ps(sums, s, acc[t]);
                }
            }
        }
        acc.map(|a| {
            let mut v = [0f32; 8];
            // SAFETY: `v` holds exactly eight floats.
            unsafe { _mm256_storeu_ps(v.as_mut_ptr(), a) };
            v.iter().sum()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (s >> 8) as f32 / 8_388_608.0 - 1.0
            })
            .collect()
    }

    #[test]
    fn matrix_product_matches_plain_floats() {
        // 96 columns exercises the odd-block path, 5 frames the partial lane.
        for (rows, cols, frames) in [(33, 64, 5), (17, 96, 4), (40, 1024, 1)] {
            let (w, x) = (noise(rows * cols, 1), noise(frames * cols, 2));
            // Rounding to 1/127 on both sides adds independent errors of about
            // 0.0019 per column; allow five standard deviations of their sum.
            let slack = 5.0 * 0.0019 * (cols as f32).sqrt();
            let m = QMat::quantize(rows, cols, &w);
            for threads in [1, 3] {
                let mut out = Vec::new();
                m.mul(
                    &mut Pool::new(threads),
                    &x,
                    &mut out,
                    &mut QInput::default(),
                );
                for t in 0..frames {
                    for r in 0..rows {
                        let want: f32 = (0..cols).map(|c| w[r * cols + c] * x[t * cols + c]).sum();
                        let got = out[t * rows + r];
                        assert!((got - want).abs() < slack, "{got} vs {want} at {t},{r}");
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn every_instruction_set_gives_the_same_product() {
        let n = 256;
        let m = QMat::quantize(1, n, &noise(n, 3));
        let mut x = QInput::default();
        x.set(&noise(4 * n, 4));
        let q = std::array::from_fn(|t| &x.q[t * n..][..n]);
        let abs = std::array::from_fn(|t| &x.abs[t * n..][..n]);
        let xs = std::array::from_fn(|t| &x.scales[t * n / 32..][..n / 32]);
        let QData::Q8_0 { w, scales } = &m.data else {
            unreachable!()
        };
        let want: [f32; 4] = std::array::from_fn(|t| {
            (0..n)
                .map(|i| w[i] as f32 * scales[i / 32] * (q[t][i] as f32 * xs[t][i / 32]))
                .sum()
        });
        let check = |name: &str, got: [f32; 4]| {
            for t in 0..4 {
                assert!((got[t] - want[t]).abs() < 1e-3, "{name}: {got:?} {want:?}");
            }
        };
        if detect() >= Simd::Avx2 {
            // SAFETY: feature detected, slices all span 256 values.
            check("avx2", unsafe { x86::dot_avx2::<4>(w, scales, q, abs, xs) });
        }
        if detect() == Simd::Avx512Vnni {
            // SAFETY: as above.
            check("vnni", unsafe { x86::dot_vnni::<4>(w, scales, q, abs, xs) });
        }
    }

    #[test]
    fn k_quant_kernels_match_plain_floats() {
        for (q5, blk_bytes) in [(true, Q5K_BYTES), (false, Q4K_BYTES)] {
            let mut blocks = vec![0u8; blk_bytes * 2];
            for (bi, b) in blocks.chunks_exact_mut(blk_bytes).enumerate() {
                for (i, byte) in b.iter_mut().enumerate() {
                    *byte = ((i * 167 + bi * 31 + 13) * (i + 7) / 3 % 256) as u8;
                }
                // Sensible small f16 scales (d, dmin).
                b[0..2].copy_from_slice(&[0x00, 0x2e]);
                b[2..4].copy_from_slice(&[0x00, 0x2a]);
            }
            let n = 2 * SUPER;
            let mut w = Vec::with_capacity(n);
            for b in blocks.chunks_exact(blk_bytes) {
                if q5 {
                    super::super::gguf::decode_q5k_block(b, &mut w);
                } else {
                    super::super::gguf::decode_q4k_block(b, &mut w);
                }
            }
            let mut x = QInput::default();
            x.set(&noise(4 * n, 11));
            let q = std::array::from_fn(|t| &x.q[t * n..][..n]);
            let xs = std::array::from_fn(|t| &x.scales[t * n / BLOCK..][..n / BLOCK]);
            let xsum = std::array::from_fn(|t| &x.scaled_sums[t * n / BLOCK..][..n / BLOCK]);
            let want: [f32; 4] = std::array::from_fn(|t| {
                (0..n)
                    .map(|i| w[i] * (q[t][i] as f32 * xs[t][i / BLOCK]))
                    .sum()
            });
            let check = |name: &str, got: [f32; 4]| {
                for t in 0..4 {
                    assert!(
                        (got[t] - want[t]).abs() < 1e-2,
                        "q5={q5} {name} t={t}: {} vs {}",
                        got[t],
                        want[t]
                    );
                }
            };
            let got_p = if q5 {
                dot_k_portable::<true, 4>(&blocks, blk_bytes, q, xs, xsum)
            } else {
                dot_k_portable::<false, 4>(&blocks, blk_bytes, q, xs, xsum)
            };
            check("portable", got_p);
            #[cfg(target_arch = "x86_64")]
            {
                if detect() >= Simd::Avx2 {
                    let got = unsafe {
                        if q5 {
                            x86::dot_k_avx2::<true, 4>(&blocks, q, xs, xsum)
                        } else {
                            x86::dot_k_avx2::<false, 4>(&blocks, q, xs, xsum)
                        }
                    };
                    check("avx2", got);
                }
                if detect() == Simd::Avx512Vnni {
                    let got = unsafe {
                        if q5 {
                            x86::dot_k_vnni::<true, 4>(&blocks, q, xs, xsum)
                        } else {
                            x86::dot_k_vnni::<false, 4>(&blocks, q, xs, xsum)
                        }
                    };
                    check("vnni", got);
                }
            }
        }
    }

    #[test]
    fn fast_exp_is_accurate() {
        for i in -800..=800 {
            let x = i as f32 / 10.0;
            let (got, want) = (exp::<false>(x), x.exp());
            assert!(((got - want) / want).abs() < 1e-6, "exp({x}) {got} {want}");
        }
    }

    #[test]
    fn softmax_and_layer_norm_basics() {
        let mut s = vec![1.0, 2.0, 3.0, 1000.0];
        softmax(&mut s);
        assert!((s[3] - 1.0).abs() < 1e-6 && s.iter().all(|v| v.is_finite()));

        let logits: Vec<f32> = noise(100, 5);
        let mut p = logits.clone();
        softmax(&mut p);
        let (at, log) = log_softmax_max(&logits);
        assert!(p.iter().all(|&v| v <= p[at]) && (log - p[at].ln()).abs() < 1e-4);

        let x = noise(64, 9);
        let mut y = vec![0.0; 64];
        layer_norm(&x, &[1.0; 64], &[0.0; 64], &mut y);
        let mean = y.iter().sum::<f32>() / 64.0;
        let var = y.iter().map(|v| v * v).sum::<f32>() / 64.0;
        assert!(mean.abs() < 1e-5 && (var - 1.0).abs() < 1e-3);

        for len in [19usize, 37] {
            let x = noise(len, len as u32);
            let gain = vec![1.0; len];
            let bias = vec![0.0; len];
            let mut y = vec![0.0; len];
            layer_norm(&x, &gain, &bias, &mut y);
            let mean = y.iter().sum::<f32>() / len as f32;
            let var = y.iter().map(|v| v * v).sum::<f32>() / len as f32;
            assert!(mean.abs() < 1e-5, "len={len} mean={mean}");
            assert!((var - 1.0).abs() < 1e-3, "len={len} var={var}");
        }
    }
}
