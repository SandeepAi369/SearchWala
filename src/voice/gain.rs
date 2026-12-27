// ============================================================================
// SearchWala — Voice typing: automatic gain control
//
// The model was trained on normal speech levels and has no volume
// normalization of its own; very quiet speech sinks into its silence floor and
// words go missing. This raises quiet speech to a normal level. It never turns
// audio down, and it follows only the parts louder than the background, so a
// silent room is not amplified into noise.
// ============================================================================

/// 10 ms at 16 kHz.
const BLOCK: usize = 160;
/// Level loud syllables are raised to (RMS, full scale = 1).
const TARGET: f32 = 0.06;
const MAX_GAIN: f32 = 30.0;
/// Speech must be this much louder than the background to be followed.
const OVER_NOISE: f32 = 3.0;
/// Quieter than this is electrical noise, never speech.
const MIN_SPEECH: f32 = 2e-4;

pub struct Gain {
    pending: Vec<f32>,
    noise: f32,
    /// Level of recent loud syllables; `None` until speech is heard.
    level: Option<f32>,
    gain: f32,
    /// Samples since the last speech; `None` before any was heard.
    silence: Option<usize>,
}

impl Default for Gain {
    fn default() -> Self {
        Self {
            pending: Vec::with_capacity(BLOCK),
            noise: 1e-3,
            level: None,
            gain: 1.0,
            silence: None,
        }
    }
}

impl Gain {
    /// Append the adjusted samples to `out`. Up to 10 ms may be held back
    /// for the next call; the result does not depend on the piece size.
    pub fn push(&mut self, samples: &[f32], out: &mut Vec<f32>) {
        self.pending.extend_from_slice(samples);
        let ready = self.pending.len() / BLOCK * BLOCK;
        let pending = std::mem::take(&mut self.pending);
        for block in pending[..ready].chunks(BLOCK) {
            self.block(block, out);
        }
        self.pending.extend_from_slice(&pending[ready..]);
    }

    pub fn since_speech(&self) -> Option<usize> {
        self.silence
    }

    /// Wait for speech again, for the next sentence.
    pub fn forget_speech(&mut self) {
        self.silence = None;
    }

    fn block(&mut self, x: &[f32], out: &mut Vec<f32>) {
        let rms = (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt();
        // The background follows dips at once and rises about 20% a second.
        self.noise = (self.noise * 1.002).min(rms.max(1e-6));

        self.silence = self.silence.map(|n| n + x.len());
        if rms > MIN_SPEECH && rms > OVER_NOISE * self.noise {
            self.silence = Some(0);
            self.level = Some(match self.level {
                None => rms,
                Some(l) if rms > l => l + 0.3 * (rms - l),
                Some(l) => l + 0.01 * (rms - l),
            });
        }
        let wanted = self
            .level
            .map_or(1.0, |l| (TARGET / l).clamp(1.0, MAX_GAIN));
        let peak = x.iter().fold(0f32, |m, v| m.max(v.abs()));
        let from = self.gain;
        let speed = if wanted < from { 0.3 } else { 0.1 };
        // Never drive a peak past full scale, but never cut below unity.
        let room = (0.95 / peak.max(1e-6)).max(1.0);
        self.gain = (from + speed * (wanted - from)).min(room);
        let from = from.min(room);
        let step = (self.gain - from) / x.len() as f32;
        out.extend(
            x.iter()
                .enumerate()
                .map(|(i, v)| v * (from + step * (i + 1) as f32)),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Syllable-like bursts at `level` over faint noise.
    fn speech(level: f32, seconds: usize) -> Vec<f32> {
        let mut seed = 1u32;
        (0..seconds * 16_000)
            .map(|i| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let noise = (seed >> 8) as f32 / 8_388_608.0 - 1.0;
                let on = i / 3200 % 2 == 1;
                let tone = (i as f32 * 0.09).sin() * std::f32::consts::SQRT_2;
                (if on { tone } else { 0.0 } + noise * 0.02) * level
            })
            .collect()
    }

    fn run(x: &[f32]) -> Vec<f32> {
        let mut out = Vec::new();
        Gain::default().push(x, &mut out);
        out
    }

    fn peak(x: &[f32]) -> f32 {
        x.iter().fold(0.0, |m, v| m.max(v.abs()))
    }

    #[test]
    fn quiet_speech_is_raised_and_normal_speech_is_untouched() {
        let quiet = speech(0.004, 3);
        let loud = run(&quiet);
        let late = 16_000..;
        let ratio = peak(&loud[late.clone()]) / peak(&quiet[late]);
        assert!((10.0..20.0).contains(&ratio), "gain was {ratio}");

        let normal = speech(0.1, 3);
        assert_eq!(run(&normal), normal);
    }

    #[test]
    fn silence_and_steady_noise_are_not_amplified() {
        assert_eq!(peak(&run(&vec![0.0; 16_000])), 0.0);
        // Steady hiss with no speech in it.
        let mut seed = 7u32;
        let hiss: Vec<f32> = (0..160_000)
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((seed >> 8) as f32 / 8_388_608.0 - 1.0) * 0.001
            })
            .collect();
        assert_eq!(run(&hiss), hiss);
    }

    #[test]
    fn output_stays_in_range_and_ignores_piece_size() {
        // Quiet, then suddenly loud: the worst case for clipping.
        let mut x = speech(0.003, 2);
        x.extend(speech(0.6, 1));
        let whole = run(&x);
        assert!(peak(&whole) <= 1.0, "peak {}", peak(&whole));
        for size in [7, 160, 1000] {
            let (mut g, mut out) = (Gain::default(), Vec::new());
            x.chunks(size).for_each(|p| g.push(p, &mut out));
            assert_eq!(out, whole, "piece size {size}");
        }
    }
}
