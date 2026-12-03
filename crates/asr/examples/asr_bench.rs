//! Recognizes recordings with one recognizer in one process and prints one JSON line per file:
//! the recognized units, tags, and the warm recognition time of every run.
//!
//! `cargo run --release -p index-tts-rs-asr --example asr_bench -- --runtime mlx --model
//! sense-voice --runs 5 a.wav b.wav` (the `asr-bench` Makefile target).

use std::{env, path::PathBuf, str::FromStr};

use anyhow::{Context, Result, bail};
use index_tts_rs_asr::{ASR_SAMPLE_RATE, AsrEngine, AsrModel, AsrRuntime, Recognizer, heard_text};
use index_tts_rs_core::dsp::{audio::decode_audio_file, resample_sinc_hann};
use serde_json::json;

struct Options {
    recognizer: Recognizer,
    runs: usize,
    files: Vec<PathBuf>,
}

fn options() -> Result<Options> {
    let mut runtime = AsrRuntime::Onnx;
    let mut model = AsrModel::SenseVoice;
    let mut runs = 1;
    let mut files = Vec::new();
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--runtime" => {
                runtime = AsrRuntime::from_str(&args.next().context("--runtime value")?)?;
            }
            "--model" => model = AsrModel::from_str(&args.next().context("--model value")?)?,
            "--runs" => runs = args.next().context("--runs value")?.parse()?,
            flag if flag.starts_with("--") => bail!("unknown flag `{flag}`"),
            path => files.push(PathBuf::from(path)),
        }
    }
    Ok(Options {
        recognizer: Recognizer::new(model, runtime)?,
        runs: runs.max(1),
        files,
    })
}

#[tokio::main]
async fn main() -> Result<()> {
    let options = options()?;
    let engine = AsrEngine::start()?;
    for path in &options.files {
        let decoded = decode_audio_file(path)?;
        let samples = resample_sinc_hann(&decoded.samples, decoded.sample_rate, ASR_SAMPLE_RATE)?;
        let mut times = Vec::with_capacity(options.runs);
        let mut last = None;
        for _ in 0..options.runs {
            let transcript = engine
                .transcribe(options.recognizer, samples.clone())
                .await?;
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
