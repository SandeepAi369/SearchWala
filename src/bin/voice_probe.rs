// Transcribes WAV files with the local speech engine, fed in 100 ms pieces as
// a microphone would, and reports accuracy and speed.
//
//   cargo run --release --bin voice_probe -- MODEL.gguf hi-IN clip.wav...
//   cargo run --release --bin voice_probe -- MODEL.gguf hi-IN --tsv list.tsv --dir wavs
//
// The list has tab-separated columns: id, file name, expected text.
// Options: --clips N, --threads N, --lookahead 0|1|3|6|13, --volume PERCENT,
// --show
use searchwala::voice::engine::{default_threads, Engine, DEFAULT_LOOKAHEAD};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::time::Instant;

fn fail(msg: &str) -> ! {
    eprintln!("{msg}");
    std::process::exit(2)
}

/// Samples of a 16 kHz mono 16-bit WAV file.
fn read_wav(path: &Path) -> Vec<f32> {
    let b = std::fs::read(path).unwrap_or_else(|e| fail(&format!("{}: {e}", path.display())));
    let u32_at = |i: usize| {
        b.get(i..i + 4)
            .map_or(0, |s| u32::from_le_bytes([s[0], s[1], s[2], s[3]])) as usize
    };
    let mut at = 12;
    let mut format_ok = false;
    while at + 8 <= b.len() {
        let (id, len) = (&b[at..at + 4], u32_at(at + 4));
        let body = at + 8;
        if id == b"fmt " {
            // PCM or extensible, one channel, 16 kHz, 16 bits.
            format_ok = u32_at(body) >> 16 == 1
                && u32_at(body + 4) == 16_000
                && u32_at(body + 12) >> 16 == 16;
        } else if id == b"data" && format_ok {
            let end = (body + len).min(b.len());
            return b[body..end]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|s| i16::from_le_bytes(*s) as f32 / 32768.0)
                .collect();
        }
        at = body + len + len % 2;
    }
    fail(&format!("{}: not 16 kHz mono 16-bit WAV", path.display()))
}

/// Lowercase words without punctuation; combining vowel signs are kept.
fn words(s: &str) -> Vec<String> {
    let mark = |c: char| matches!(c, '\u{900}'..='\u{963}' | '\u{200c}' | '\u{200d}');
    s.to_lowercase()
        .split(|c: char| !(c.is_alphanumeric() || mark(c)))
        .filter(|w| !w.is_empty())
        .map(str::to_string)
        .collect()
}

/// Substitutions, insertions and deletions between two word lists.
fn word_errors(want: &[String], got: &[String]) -> usize {
    let mut row: Vec<usize> = (0..=got.len()).collect();
    for (i, w) in want.iter().enumerate() {
        let mut diagonal = std::mem::replace(&mut row[0], i + 1);
        for (j, g) in got.iter().enumerate() {
            let cost = (diagonal + usize::from(w != g)).min(row[j].min(row[j + 1]) + 1);
            diagonal = std::mem::replace(&mut row[j + 1], cost);
        }
    }
    row[got.len()]
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut plain = Vec::new();
    let (mut tsv, mut dir, mut clips) = (None, PathBuf::new(), usize::MAX);
    let (mut threads, mut lookahead, mut show) = (default_threads(), DEFAULT_LOOKAHEAD, false);
    let mut volume = 1.0;
    let mut it = args.into_iter();
    while let Some(a) = it.next() {
        let mut value = || it.next().unwrap_or_else(|| fail("missing option value"));
        let number = |v: String| v.parse().unwrap_or_else(|_| fail("not a number"));
        match a.as_str() {
            "--tsv" => tsv = Some(value()),
            "--dir" => dir = value().into(),
            "--clips" => clips = number(value()),
            "--threads" => threads = number(value()),
            "--lookahead" => lookahead = number(value()),
            "--volume" => volume = number(value()) as f32 / 100.0,
            "--show" => show = true,
            _ => plain.push(a),
        }
    }
    if plain.len() < 2 {
        fail("usage: voice_probe MODEL.gguf LANGUAGE [clip.wav... | --tsv LIST --dir WAVS]");
    }
    let (model, language) = (PathBuf::from(&plain[0]), plain[1].clone());
    let mut list: Vec<(PathBuf, Option<String>)> =
        plain[2..].iter().map(|p| (p.into(), None)).collect();
    if let Some(tsv) = tsv {
        let text = std::fs::read_to_string(&tsv).unwrap_or_else(|e| fail(&e.to_string()));
        // FLEURS lists several readings per sentence; use one of each.
        let mut seen = HashSet::new();
        for line in text.lines() {
            let c: Vec<&str> = line.split('\t').collect();
            if c.len() >= 3 && dir.join(c[1]).exists() && seen.insert(c[0].to_string()) {
                list.push((dir.join(c[1]), Some(c[2].to_string())));
            }
        }
    }
    list.truncate(clips);

    let started = Instant::now();
    let engine = Engine::load(&model, lookahead).unwrap_or_else(|e| fail(&e.to_string()));
    let load = started.elapsed().as_secs_f64();

    let (mut errors, mut total, mut audio, mut busy) = (0, 0, 0.0, 0.0);
    let (mut steps, mut finals) = (Vec::new(), Vec::new());
    for (path, want) in &list {
        let mut samples = read_wav(path);
        samples.iter_mut().for_each(|s| *s *= volume);
        let mut rec = engine
            .record(&language, threads)
            .unwrap_or_else(|e| fail(&e.to_string()));
        for piece in samples.chunks(1600) {
            let t = Instant::now();
            let n = rec.push(piece);
            let ms = t.elapsed().as_secs_f64() * 1e3;
            busy += ms;
            if n > 0 {
                steps.push(ms / n as f64);
            }
        }
        let t = Instant::now();
        let got = rec.finish().to_string();
        finals.push(t.elapsed().as_secs_f64() * 1e3);
        audio += samples.len() as f64 / 16.0;
        if let Some(want) = want {
            let (w, g) = (words(want), words(&got));
            errors += word_errors(&w, &g);
            total += w.len();
            if show {
                println!("WANT {want}");
            }
        }
        if show || want.is_none() {
            println!("GOT  {got}\n");
        }
    }
    steps.sort_by(f64::total_cmp);
    finals.sort_by(f64::total_cmp);
    let at = |v: &[f64], q: f64| v.get((v.len() as f64 * q) as usize).copied().unwrap_or(0.0);
    println!(
        "{} {language} simd={:?} threads={threads} clips={} audio={:.0}s WER={:.1}% ({errors}/{total}) \
         step p50={:.1}ms p95={:.1}ms load={load:.1}s cpu={:.1}% of real time finish={:.0}ms",
        model.file_stem().unwrap_or_default().to_string_lossy(),
        *searchwala::voice::SIMD,
        list.len(),
        audio / 1e3,
        errors as f64 / total.max(1) as f64 * 100.0,
        at(&steps, 0.5),
        at(&steps, 0.95),
        busy / audio * 100.0,
        at(&finals, 0.5),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn word_errors_counts_edits() {
        let e = |a: &str, b: &str| word_errors(&words(a), &words(b));
        assert_eq!(e("a b c", "a b c"), 0);
        assert_eq!(e("a b c", "a x c d"), 2);
        assert_eq!(e("a b c", ""), 3);
        assert_eq!(e("नमस्ते, दुनिया।", "नमस्ते दुनिया"), 0);
    }
}
