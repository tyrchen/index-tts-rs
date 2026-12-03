//! Recognizes recordings with one recognizer in one process and prints one JSON line per file:
//! the recognized units, tags, and the warm recognition time of every run.
//!
//! `cargo run --release -p index-tts-rs-asr --example asr_bench -- --runtime mlx --model
//! sense-voice --runs 5 a.wav b.wav` (the `asr-bench` Makefile target). `--tagged` recognizes
//! each file as one `itts scan` segment; `--batch` recognizes all files as one batch of scan
//! segments; `--segments scan.jsonl` recognizes each segment of an `itts scan` (the segmented
//! baseline of `make scan-eval`).

use std::{
    env,
    path::{Path, PathBuf},
    str::FromStr,
};

use anyhow::{Context, Result, bail};
use index_tts_rs_asr::{ASR_SAMPLE_RATE, AsrEngine, AsrModel, AsrRuntime, Recognizer, heard_text};
use index_tts_rs_core::dsp::{
    audio::{DecodeLimits, decode_audio_file, decode_audio_file_with},
    resample_sinc_hann,
};
use serde_json::{Value, json};

struct Options {
    recognizer: Recognizer,
    /// Recognize as one `itts scan` segment (MLX, with `SenseVoice` tags and alignment).
    tagged: bool,
    /// Recognize all files as one batch of `itts scan` segments.
    batch: bool,
    /// Recognize the segments of an `itts scan` JSON Lines file one by one (a segmented
    /// baseline for the scan).
    segments: Option<PathBuf>,
    runs: usize,
    files: Vec<PathBuf>,
}

fn options() -> Result<Options> {
    let mut runtime = AsrRuntime::Onnx;
    let mut model = AsrModel::SenseVoice;
    let mut runs = 1;
    let mut tagged = false;
    let mut batch = false;
    let mut segments = None;
    let mut files = Vec::new();
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--runtime" => {
                runtime = AsrRuntime::from_str(&args.next().context("--runtime value")?)?;
            }
            "--model" => model = AsrModel::from_str(&args.next().context("--model value")?)?,
            "--runs" => runs = args.next().context("--runs value")?.parse()?,
            "--tagged" => tagged = true,
            "--batch" => batch = true,
            "--segments" => {
                segments = Some(PathBuf::from(args.next().context("--segments value")?));
            }
            flag if flag.starts_with("--") => bail!("unknown flag `{flag}`"),
            path => files.push(PathBuf::from(path)),
        }
    }
    Ok(Options {
        recognizer: Recognizer::new(model, runtime)?,
        tagged,
        batch,
        segments,
        runs: runs.max(1),
        files,
    })
}

#[tokio::main]
async fn main() -> Result<()> {
    let options = options()?;
    let engine = AsrEngine::start()?;
    if options.batch {
        return batch(&engine, &options).await;
    }
    if let Some(scan) = &options.segments {
        return segments(&engine, options.recognizer, scan).await;
    }
    for path in &options.files {
        let decoded = decode_audio_file(path)?;
        let samples = resample_sinc_hann(&decoded.samples, decoded.sample_rate, ASR_SAMPLE_RATE)?;
        let mut times = Vec::with_capacity(options.runs);
        let mut last = None;
        for _ in 0..options.runs {
            let transcript = if options.tagged {
                engine
                    .scan_segments(options.recognizer.model, vec![samples.clone()])
                    .await?
                    .pop()
                    .context("no transcript")?
            } else {
                engine
                    .transcribe(options.recognizer, samples.clone())
                    .await?
            };
            times.push(transcript.recognize_ms);
            last = Some(transcript);
        }
        let Some(transcript) = last else { continue };
        let tag = |t: &Option<index_tts_rs_asr::Tag>| {
            t.as_ref()
                .map(|t| json!({"label": t.label, "score": t.score}))
        };
        #[allow(clippy::cast_precision_loss, reason = "sample counts are small")]
        let duration = samples.len() as f64 / f64::from(ASR_SAMPLE_RATE);
        println!(
            "{}",
            json!({
                "file": path,
                "recognizer": options.recognizer.to_string(),
                "durationSecs": duration,
                "text": heard_text(&transcript.tokens),
                "tokens": transcript.tokens.iter().map(|t| json!({"text": t.text, "start": t.start, "end": t.end})).collect::<Vec<_>>(),
                "language": tag(&transcript.language),
                "emotion": tag(&transcript.emotion),
                "event": tag(&transcript.event),
                "recognizeMs": times,
            })
        );
    }
    engine.stop()?;
    Ok(())
}

/// Recognizes every file as one batch of scan segments, `runs` times, and prints the batch
/// times and each file's text.
async fn batch(engine: &AsrEngine, options: &Options) -> Result<()> {
    let mut segments = Vec::with_capacity(options.files.len());
    for path in &options.files {
        let decoded = decode_audio_file(path)?;
        segments.push(resample_sinc_hann(
            &decoded.samples,
            decoded.sample_rate,
            ASR_SAMPLE_RATE,
        )?);
    }
    let mut times = Vec::with_capacity(options.runs);
    let mut last = Vec::new();
    for _ in 0..options.runs {
        last = engine
            .scan_segments(options.recognizer.model, segments.clone())
            .await?;
        times.push(last.first().map_or(0.0, |t| t.recognize_ms));
    }
    println!(
        "{}",
        json!({
            "batch": options.files.len(),
            "recognizeMs": times,
            "texts": last.iter().map(|t| heard_text(&t.tokens)).collect::<Vec<_>>(),
        })
    );
    engine.stop()?;
    Ok(())
}

/// Recognizes each segment of an `itts scan` JSON Lines file with `recognizer` and prints one
/// JSON line per segment (`id`, `start`, `end`, `text`, `recognizeMs`).
async fn segments(engine: &AsrEngine, recognizer: Recognizer, scan: &Path) -> Result<()> {
    let text = tokio::fs::read_to_string(scan).await?;
    let events: Vec<Value> = text
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(serde_json::from_str)
        .collect::<serde_json::Result<_>>()?;
    let audio = events
        .iter()
        .find(|e| e["type"] == "scan")
        .and_then(|e| e["audio"].as_str())
        .context("the scan has no header")?;
    let decoded = decode_audio_file_with(audio, DecodeLimits::long_form(4 * 3600 + 60))?;
    let samples = resample_sinc_hann(&decoded.samples, decoded.sample_rate, ASR_SAMPLE_RATE)?;
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "non-negative times of at most hours"
    )]
    let index = |secs: f64| (secs * f64::from(ASR_SAMPLE_RATE)).round() as usize;
    for event in events.iter().filter(|e| e["type"] == "segment") {
        let (start, end) = (
            event["start"].as_f64().unwrap_or(0.0),
            event["end"].as_f64().unwrap_or(0.0),
        );
        let slice = samples
            .get(index(start)..index(end).min(samples.len()))
            .unwrap_or_default();
        let transcript = engine.transcribe(recognizer, slice.to_vec()).await?;
        println!(
            "{}",
            json!({
                "id": event["id"],
                "start": start,
                "end": end,
                "text": heard_text(&transcript.tokens),
                "recognizeMs": transcript.recognize_ms,
            })
        );
    }
    engine.stop()?;
    Ok(())
}
