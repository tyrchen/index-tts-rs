//! Subcommand implementations.

pub mod align;
pub mod daemon;
pub mod doctor;
#[cfg(feature = "asr")]
pub mod listen;
pub mod models;
#[cfg(feature = "asr")]
pub mod scan;
pub mod synth;
#[cfg(feature = "asr")]
pub mod verify;
pub mod voice;

use std::{
    io::{self, Write},
    path::PathBuf,
};

use anyhow::Result;
use clap::{Args, ValueEnum};
use index_tts_rs_director::{Director, DirectorConfig};
use index_tts_rs_service::{AnnotateJob, SchemaKind, ServiceError, catalog, json_schema};
use serde_json::{from_str, json, to_value};

use crate::output::OutputMode;

/// Bytes of an `AnnotateJob` document read from stdin at most (the daemon's 256 KiB line limit,
/// plus one byte to detect overflow).
const MAX_UNITS_JSON_BYTES: u64 = 256 * 1024 + 1;

/// `itts annotate` arguments.
#[derive(Debug, Args)]
pub struct AnnotateArgs {
    /// Text to annotate (or use --stdin).
    #[arg(long, short = 't', conflicts_with = "stdin")]
    text: Option<String>,
    /// Read the source text from standard input.
    #[arg(long)]
    stdin: bool,
    /// Use poetry pacing instead of conversational pacing.
    #[arg(long, conflicts_with = "units")]
    poetry: bool,
    /// Treat the input as an `AnnotateJob` JSON document (`{"units":[{"id","text"}],...}`, see
    /// `itts schema annotate-job`) and print one delivery per unit instead of a script.
    #[arg(long)]
    units: bool,
    /// YAML configuration for the `DeepSeek` provider.
    #[arg(long)]
    director_config: Option<PathBuf>,
}

/// Tells the user on stderr that the daemon cannot be used and what happens instead.
pub(crate) fn warn_daemon_unusable(error: &ServiceError, fallback: &str) {
    let mut err = io::stderr().lock();
    let _ = writeln!(
        err,
        "⚠ daemon unusable [{}]: {}; {fallback}",
        error.code.as_str(),
        error.message
    );
    if let Some(hint) = &error.hint {
        let _ = writeln!(err, "  hint: {hint}");
    }
}

/// Documents published by `itts schema`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum SchemaTarget {
    /// JSON Schema of the speech request (`SpeechJob`).
    SpeechJob,
    /// JSON Schema of `synth --output jsonl` / daemon events.
    Events,
    /// JSON Schema of structured errors.
    Error,
    /// Inline controls, emotions, languages, ranges, and error codes.
    Controls,
    /// JSON Schema of `itts annotate --units` input (`AnnotateJob`).
    AnnotateJob,
    /// JSON Schema of `itts annotate --units` output (`AnnotateResult`).
    AnnotateResult,
    /// JSON Schema of the alignment request (`AlignJob`).
    AlignJob,
    /// JSON Schema of `itts align --output json` (`AlignResult`).
    AlignResult,
    /// JSON Schema of the recognition request (`ListenJob`).
    ListenJob,
    /// JSON Schema of `itts listen --output json` (`ListenResult`).
    ListenResult,
    /// JSON Schema of the verification request (`VerifyJob`).
    VerifyJob,
    /// JSON Schema of `itts verify --output json` (`VerifyResult`).
    VerifyResult,
    /// JSON Schema of the scan request (`ScanJob`).
    ScanJob,
    /// JSON Schema of one `itts scan` JSON Lines event (`ScanEvent`).
    ScanEvent,
}

/// Runs `itts annotate`.
///
/// # Errors
///
/// Returns the classified annotation failure.
pub async fn annotate(args: AnnotateArgs, output: OutputMode) -> Result<()> {
    // A units document carries up to 16 KiB of text plus IDs, a brief, and JSON escaping; the
    // director enforces the decoded limits.
    let max_stdin = if args.units {
        MAX_UNITS_JSON_BYTES
    } else {
        synth::MAX_STDIN_TEXT_BYTES
    };
    let text = synth::read_text(args.text.as_deref(), args.stdin, max_stdin)?;
    if args.units && text.len() as u64 >= MAX_UNITS_JSON_BYTES {
        return Err(ServiceError::invalid(format!(
            "AnnotateJob documents are limited to {} bytes",
            MAX_UNITS_JSON_BYTES - 1
        ))
        .into());
    }
    let config = match args.director_config {
        Some(path) => DirectorConfig::from_yaml_file(path).await?,
        None => DirectorConfig::default(),
    };
    if args.units {
        let job: AnnotateJob = from_str(&text).map_err(|err| {
            ServiceError::invalid(format!("input is not an AnnotateJob document: {err}"))
                .with_hint("see `itts schema annotate-job`")
        })?;
        let result = job.run(config, None).await?;
        return output.emit(
            &json!({ "status": "ok", "deliveries": result.deliveries }),
            |out| {
                for delivery in &result.deliveries {
                    writeln!(
                        out,
                        "{:<16} {} pause {} ms",
                        delivery.id, delivery.controls, delivery.pause_after_ms
                    )?;
                }
                Ok(())
            },
        );
    }
    let director = Director::from_env(config).map_err(ServiceError::from)?;
    let script = director.annotate(&text, args.poetry).await?;
    output.emit(&json!({ "status": "ok", "script": script }), |out| {
        writeln!(out, "{script}")
    })
}

/// Runs `itts schema`.
///
/// # Errors
///
/// Returns an output failure.
pub fn schema(target: SchemaTarget) -> Result<()> {
    let value = match target {
        SchemaTarget::SpeechJob => json_schema(SchemaKind::SpeechJob),
        SchemaTarget::Events => json_schema(SchemaKind::Events),
        SchemaTarget::Error => json_schema(SchemaKind::Error),
        SchemaTarget::AnnotateJob => json_schema(SchemaKind::AnnotateJob),
        SchemaTarget::AnnotateResult => json_schema(SchemaKind::AnnotateResult),
        SchemaTarget::AlignJob => json_schema(SchemaKind::AlignJob),
        SchemaTarget::AlignResult => json_schema(SchemaKind::AlignResult),
        SchemaTarget::ListenJob => json_schema(SchemaKind::ListenJob),
        SchemaTarget::ListenResult => json_schema(SchemaKind::ListenResult),
        SchemaTarget::VerifyJob => json_schema(SchemaKind::VerifyJob),
        SchemaTarget::VerifyResult => json_schema(SchemaKind::VerifyResult),
        SchemaTarget::ScanJob => json_schema(SchemaKind::ScanJob),
        SchemaTarget::ScanEvent => json_schema(SchemaKind::ScanEvent),
        SchemaTarget::Controls => to_value(catalog())?,
    };
    OutputMode::Json.emit(&value, |_| Ok(()))
}
