// ============================================================================
// SearchWala — Voice typing: one language, or Hindi and English side by side
//
// The language is an input of the decoder, not of the encoder, so in automatic
// mode the same encoded sound is decoded twice, as Hindi and as English. The
// decoder that is surer of its text wins, sentence by sentence. The model's own
// automatic mode is not used: after one Hindi sentence it keeps writing
// English in Devanagari.
// ============================================================================

use super::backend::{Transcript, VoiceError};
use super::decoder::{Decoder, DecoderState};
use super::pool::Pool;

/// The languages told apart by `auto`, Hindi first.
const AUTO: [&str; 2] = ["hi-IN", "en-US"];
/// Silence that ends a sentence, in 80 ms frames.
const PAUSE: usize = 10;
/// How much surer the other language must be to replace the current one.
const MARGIN: f32 = 1.0;
/// English words no Hindi sentence contains. In Devanagari they mean the Hindi
/// decoder is spelling out English.
const ENGLISH_CLUES: &[&str] = &[
    "द",
    "इज",
    "ऑफ",
    "एंड",
    "फॉर",
    "यू",
    "हाउ",
    "व्हाट",
    "व्हेन",
    "व्हेयर",
    "अबाउट",
    "विथ",
];

pub struct Listener {
    /// One decoder, or one per language in `AUTO`.
    decoders: Vec<DecoderState>,
    current: usize,
    /// Finished sentences; only used in automatic mode.
    done: String,
}

impl Listener {
    pub fn new(d: &Decoder, pool: &mut Pool, language: &str) -> Result<Self, VoiceError> {
        let mut tags = vec![language];
        if language == "auto" {
            // A model made for one language may lack Hindi or English.
            let known: Vec<&str> = d.languages().collect();
            tags = AUTO.into_iter().filter(|t| known.contains(t)).collect();
            if tags.is_empty() {
                tags.extend(known.first());
            }
        }
        Ok(Self {
            decoders: tags
                .iter()
                .map(|t| d.start(pool, t))
                .collect::<Result<_, _>>()?,
            current: 0,
            done: String::new(),
        })
    }

    pub fn push(&mut self, d: &Decoder, pool: &mut Pool, encoded: &[f32]) {
        if let [hindi, english] = &mut self.decoders[..] {
            d.push_pair(pool, hindi, english, encoded);
            self.current = choose(
                self.current,
                (hindi.text(), hindi.score()),
                (english.text(), english.score()),
            );
            let spoke = self.decoders.iter().any(|s| !s.text().is_empty());
            if spoke && self.decoders.iter().all(|s| s.quiet_frames() >= PAUSE) {
                self.end_sentence();
            }
        } else {
            for s in &mut self.decoders {
                d.push(pool, s, encoded);
            }
        }
    }

    /// Settle the current sentence in the language that won.
    fn end_sentence(&mut self) {
        for (i, s) in self.decoders.iter_mut().enumerate() {
            let text = s.next_sentence();
            if i == self.current {
                self.done.push_str(&text);
            }
        }
    }

    /// With one language nothing is ever revised. In automatic mode the
    /// current sentence may still change language.
    pub fn transcript(&self) -> Transcript {
        let now = self.decoders[self.current].text();
        let (committed, tail) = match self.decoders.len() {
            1 => (now, ""),
            _ => (self.done.as_str(), now),
        };
        if committed.trim().is_empty() {
            return Transcript {
                committed: if tail.is_empty() { "" } else { committed }.into(),
                tail: tail.trim_start().into(),
            };
        }
        Transcript {
            committed: committed.trim_start().into(),
            tail: tail.into(),
        }
    }
}

/// Picks 0 for Hindi or 1 for English from each decoder's text and score.
fn choose(current: usize, hindi: (&str, f32), english: (&str, f32)) -> usize {
    // Staying silent costs a decoder almost nothing, so silence never wins
    // against words.
    match (hindi.0.trim().is_empty(), english.0.trim().is_empty()) {
        (true, true) => return current,
        (true, false) => return 1,
        (false, true) => return 0,
        _ => {}
    }
    let clues = hindi
        .0
        .split_whitespace()
        .filter(|w| ENGLISH_CLUES.contains(w))
        .count();
    let lead = hindi.1 - 2.0 * clues as f32 - english.1;
    match current {
        0 if lead < -MARGIN => 1,
        1 if lead > MARGIN => 0,
        _ => current,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_surer_decoder_wins_and_silence_never_does() {
        // Scores measured on recorded questions.
        for (hindi, english, want) in [
            (
                ("दिल्ली में कल का मौसम", -1.4),
                ("dhilhi me kelca mexa", -9.6),
                0,
            ),
            (
                ("व्हाट इज द बेस्ट लैपटॉप", -9.2),
                ("what is the best laptop", -4.4),
                1,
            ),
            (
                ("वो वन द क्रिकेट मैच", -3.3),
                ("who won the cricket match", -3.9),
                1,
            ),
            (("भारत के प्रधानमंत्री कौन", -5.4), ("", -1.3), 0),
            (("", -0.2), ("hello", -3.0), 1),
        ] {
            for current in [0, 1] {
                assert_eq!(choose(current, hindi, english), want, "{}", hindi.0);
            }
        }
        // Too close to call: keep the language in use.
        for current in [0, 1] {
            assert_eq!(choose(current, ("हेलो", -2.0), ("hello", -2.2)), current);
            assert_eq!(choose(current, ("", 0.0), ("", 0.0)), current);
        }
    }
}
