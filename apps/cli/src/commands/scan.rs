//! `itts scan`: transcription of a long recording on the Apple GPU — speech segments with
//! timed characters and words, language, emotion and audio event — as JSON Lines
//! (`ScanEvent`s). Runs in-process: it loads only the MLX recognizers and the voice activity
//! detector.

use std::{
    env,
    io::{self, Write},
    path::PathBuf,
};

use anyhow::{Context, Result};
use clap::Args;
use index_tts_rs_asr::AsrEngine;
use index_tts_rs_core::config::EngineConfig;
use index_tts_rs_service::{
    PathPolicy, ScanEvent, ScanHeader, ScanJob, ScanSegment, ScanSummary, ServiceError, run_scan,
};
use serde::Serialize;
use serde_json::to_string;

use crate::output::OutputMode;

/// `itts scan` arguments.
#[derive(Debug, Args)]
pub struct ScanArgs {
    /// Recording to transcribe (`.wav`, `.mp3`, `.flac`, `.m4a`; any sample rate; at most 4 h).
    audio: PathBuf,
    /// Spoken language (`zh`, `zh/en`, `yue`, `ja`, `en`; default from config).
    #[arg(long, short = 'l')]
    lang: Option<String>,
    /// Text recognizer: `paraformer` (Mandarin default) or `sense-voice` (default for yue, ja
    /// and en). Both run on the Apple GPU.
    #[arg(long, short = 'm')]
    model: Option<String>,
    /// Longest segment in seconds (5 to 25, default 25).
    #[arg(long)]
    max_segment_secs: Option<f32>,
    /// Write the JSON Lines scan to this file instead of standard output.
    #[arg(long, short = 'o')]
    out: Option<PathBuf>,
}

/// `--output json` document.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct ScanDocument {
    status: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    out: Option<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    scan: Option<ScanHeader>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    segments: Vec<ScanSegment>,
    summary: ScanSummary,
}

/// Runs `itts scan`.
///
/// # Errors
///
/// Returns the classified scan failure.
pub async fn run(config: EngineConfig, args: ScanArgs, output: OutputMode) -> Result<()> {
    let cwd = env::current_dir().context("cannot read current directory")?;
    let mut job = ScanJob::builder().audio(args.audio.clone()).build();
    job.lang.clone_from(&args.lang);
    job.model.clone_from(&args.model);
    job.max_segment_secs = args.max_segment_secs;
    job.resolve_paths(&cwd)?;
    let prepared = job.prepare(&config, PathPolicy::LocalAbsolute)?;
    let out = args.out.as_ref().map(|path| cwd.join(path));
    let mut lines = String::new();
    let mut header = None;
    let mut segments = Vec::new();
    let asr = AsrEngine::start().map_err(ServiceError::from)?;
    let result = run_scan(&asr, prepared, |event| {
        if out.is_some() {
            lines.push_str(&line(event)?);
            lines.push('\n');
            return Ok(());
        }
        match output {
            OutputMode::Jsonl => print(&line(event)?),
            OutputMode::Json => {
                match event {
                    ScanEvent::Scan(h) => header = Some(h.clone()),
                    ScanEvent::Segment(s) => segments.push(s.clone()),
                    _ => {}
                }
                Ok(())
            }
            OutputMode::Text => print(&render(event)),
        }
    })
    .await;
    asr.stop().map_err(ServiceError::from)?;
    let summary = result?;
    if let Some(path) = &out {
        tokio::fs::write(path, lines.as_bytes())
            .await
            .with_context(|| format!("cannot write `{}`", path.display()))?;
    }
    match (output, &out) {
        (OutputMode::Jsonl | OutputMode::Text, None) => Ok(()),
        (OutputMode::Text, Some(path)) => {
            print(&format!(
                "✔ wrote {}\n{}",
                path.display(),
                render_summary(&summary)
            ))?;
            Ok(())
        }
        _ => output.emit(
            &ScanDocument {
                status: "ok",
                out,
                scan: header,
                segments,
                summary,
            },
            |_| Ok(()),
        ),
    }
}

fn line(event: &ScanEvent) -> Result<String, ServiceError> {
    to_string(event)
        .map_err(|err| ServiceError::internal(format!("cannot encode a scan event: {err}")))
}

fn print(text: &str) -> Result<(), ServiceError> {
    let mut stdout = io::stdout().lock();
    writeln!(stdout, "{text}")
        .and_then(|()| stdout.flush())
        .map_err(|err| ServiceError::internal(format!("cannot write to standard output: {err}")))
}

/// Human-readable rendering of one event.
fn render(event: &ScanEvent) -> String {
    match event {
        ScanEvent::Scan(header) => format!(
            "scanning {} ({}, {} on {} with {} tags)",
            header.audio.display(),
            clock(header.duration_secs),
            header.recognizer.model,
            header.recognizer.name,
            header.tagger.model
        ),
        ScanEvent::Segment(segment) => {
            let tags: Vec<&str> = [&segment.emotion, &segment.event]
                .into_iter()
                .flatten()
                .map(|t| t.label.as_str())
                .filter(|label| !matches!(*label, "neutral" | "speech" | "unknown"))
                .collect();
            let tags = if tags.is_empty() {
                String::new()
            } else {
                format!("  [{}]", tags.join(", "))
            };
            format!(
                "[{} – {}] {}{tags}",
                clock(segment.start),
                clock(segment.end),
                segment.text
            )
        }
        ScanEvent::Done(summary) => render_summary(summary),
        _ => String::new(),
    }
}

fn render_summary(summary: &ScanSummary) -> String {
    format!(
        "✔ {} segments, {} units, {:.0} s of speech in {} scanned in {:.1} s{}",
        summary.segments,
        summary.units,
        summary.speech_secs,
        clock(summary.duration_secs),
        summary.scan_secs,
        if summary.model_downloaded {
            " (models downloaded)"
        } else {
            ""
        }
    )
}

/// `h:mm:ss.s` or `mm:ss.s`.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "non-negative times of at most hours"
)]
fn clock(secs: f32) -> String {
    let tenths = (secs.max(0.0) * 10.0).round() as u64;
    let (h, m, s, t) = (
        tenths / 36_000,
        tenths / 600 % 60,
        tenths / 10 % 60,
        tenths % 10,
    );
    if h > 0 {
        format!("{h}:{m:02}:{s:02}.{t}")
    } else {
        format!("{m:02}:{s:02}.{t}")
    }
}

#[cfg(test)]
mod tests {
    use super::clock;

    #[test]
    fn test_should_format_clock_times() {
        assert_eq!(clock(5.25), "00:05.3");
        assert_eq!(clock(3_725.0), "1:02:05.0");
    }
}
