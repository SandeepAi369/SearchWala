// ============================================================================
// SearchWala — Voice typing: sound to features
//
// Turns 16 kHz samples into 128-band log-mel frames, one per 10 ms, the way
// the model was trained: pre-emphasis 0.97, a 25 ms Hann window centred on the
// frame, 512-point FFT, Slaney mel bands, natural log. Audio arrives in pieces
// of any size; the result does not depend on where the cuts fall.
// ============================================================================

use std::f64::consts::PI;

pub const BANDS: usize = 128;
const HOP: usize = 160;
const WINDOW: usize = 400;
const FFT: usize = 512;
const BINS: usize = FFT / 2 + 1;
const PRE_EMPHASIS: f32 = 0.97;
/// 2^-24, added before the log.
const FLOOR: f32 = 5.960_464_5e-8;

/// A mel band as its first FFT bin and the weights from there on.
struct Band {
    first: usize,
    weights: Vec<f32>,
}

/// Fixed tables, shared by all recordings.
pub struct MelTables {
    window: Vec<f32>,
    bands: Vec<Band>,
    twiddle: Vec<(f32, f32)>,
}

fn hz_to_mel(hz: f64) -> f64 {
    if hz < 1000.0 {
        hz * 3.0 / 200.0
    } else {
        15.0 + (hz / 1000.0).ln() * 27.0 / 6.4f64.ln()
    }
}

fn mel_to_hz(mel: f64) -> f64 {
    if mel < 15.0 {
        mel * 200.0 / 3.0
    } else {
        1000.0 * ((mel - 15.0) * 6.4f64.ln() / 27.0).exp()
    }
}

impl Default for MelTables {
    fn default() -> Self {
        let window = (0..WINDOW)
            .map(|i| (0.5 - 0.5 * (2.0 * PI * i as f64 / (WINDOW - 1) as f64).cos()) as f32)
            .collect();
        let top = hz_to_mel(8000.0);
        let edges: Vec<f64> = (0..BANDS + 2)
            .map(|i| mel_to_hz(top * i as f64 / (BANDS + 1) as f64))
            .collect();
        let bands = edges
            .windows(3)
            .map(|e| {
                let (lo, mid, hi) = (e[0], e[1], e[2]);
                let weight = |bin: usize| {
                    let hz = bin as f64 * 16_000.0 / FFT as f64;
                    let tri = ((hz - lo) / (mid - lo)).min((hi - hz) / (hi - mid));
                    (tri.max(0.0) * 2.0 / (hi - lo)) as f32
                };
                let first = (0..BINS).find(|&b| weight(b) > 0.0).unwrap_or(0);
                let weights = (first..BINS).map(weight).take_while(|&w| w > 0.0);
                Band {
                    first,
                    weights: weights.collect(),
                }
            })
            .collect();
        let twiddle = (0..FFT / 2)
            .map(|k| {
                let a = -2.0 * PI * k as f64 / FFT as f64;
                (a.cos() as f32, a.sin() as f32)
            })
            .collect();
        Self {
            window,
            bands,
            twiddle,
        }
    }
}

impl MelTables {
    /// In-place radix-2 FFT.
    fn fft(&self, re: &mut [f32; FFT], im: &mut [f32; FFT]) {
        let shift = usize::BITS - FFT.trailing_zeros();
        for i in 0..FFT {
            let j = i.reverse_bits() >> shift;
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let mut half = 1;
        while half < FFT {
            let step = FFT / (2 * half);
            for start in (0..FFT).step_by(2 * half) {
                for k in 0..half {
                    let (wr, wi) = self.twiddle[k * step];
                    let (a, b) = (start + k, start + k + half);
                    let (tr, ti) = (re[b] * wr - im[b] * wi, re[b] * wi + im[b] * wr);
                    (re[b], im[b]) = (re[a] - tr, im[a] - ti);
                    re[a] += tr;
                    im[a] += ti;
                }
            }
            half *= 2;
        }
    }

    /// `x` is the 400 pre-emphasized samples around the frame centre.
    fn frame(&self, x: &[f32], out: &mut Vec<f32>) {
        let (mut re, mut im) = ([0f32; FFT], [0f32; FFT]);
        for ((r, x), w) in re.iter_mut().zip(x).zip(&self.window) {
            *r = x * w;
        }
        self.fft(&mut re, &mut im);
        let mut power = [0f32; BINS];
        for (p, (r, i)) in power.iter_mut().zip(re.iter().zip(&im)) {
            *p = r * r + i * i;
        }
        out.extend(self.bands.iter().map(|b| {
            let e: f32 = b
                .weights
                .iter()
                .zip(&power[b.first..])
                .map(|(w, p)| w * p)
                .sum();
            (e + FLOOR).ln()
        }));
    }
}

/// Feature extraction for one recording.
pub struct MelStream {
    /// Pre-emphasized samples not yet fully used.
    buf: Vec<f32>,
    last: f32,
}

impl Default for MelStream {
    fn default() -> Self {
        Self {
            // The first frame is centred on the first sample, so half its
            // window lies before the recording and is silent.
            buf: vec![0.0; WINDOW / 2],
            last: 0.0,
        }
    }
}

impl MelStream {
    /// Append every frame completed by `samples` to `out`.
    pub fn push(&mut self, tables: &MelTables, samples: &[f32], out: &mut Vec<f32>) {
        for &s in samples {
            self.buf.push(s - PRE_EMPHASIS * self.last);
            self.last = s;
        }
        let mut at = 0;
        while at + WINDOW <= self.buf.len() {
            tables.frame(&self.buf[at..at + WINDOW], out);
            at += HOP;
        }
        self.buf.drain(..at);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(hz: f32, n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| (i as f32 * hz * std::f32::consts::TAU / 16_000.0).sin() * 0.5)
            .collect()
    }

    #[test]
    fn cutting_the_audio_differently_changes_nothing() {
        let (t, x) = (MelTables::default(), tone(440.0, 5000));
        let mut whole = Vec::new();
        MelStream::default().push(&t, &x, &mut whole);
        for size in [1, 37, 160, 1601] {
            let (mut s, mut cut) = (MelStream::default(), Vec::new());
            x.chunks(size).for_each(|c| s.push(&t, c, &mut cut));
            assert_eq!(cut, whole, "piece size {size}");
        }
        assert_eq!(whole.len(), ((5000 + 200 - 400) / 160 + 1) * BANDS);
    }

    #[test]
    fn a_tone_lands_in_its_mel_band() {
        let t = MelTables::default();
        for hz in [300.0, 1000.0, 4000.0] {
            let mut out = Vec::new();
            MelStream::default().push(&t, &tone(hz, 4000), &mut out);
            let frame = &out[10 * BANDS..11 * BANDS];
            let loudest = (0..BANDS).max_by(|&a, &b| frame[a].total_cmp(&frame[b]));
            let expect = hz_to_mel(hz as f64) / hz_to_mel(8000.0) * (BANDS + 1) as f64 - 1.0;
            let got = loudest.unwrap() as f64;
            assert!((got - expect).abs() <= 1.5, "{hz} Hz: {got} vs {expect}");
        }
    }
}
