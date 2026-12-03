//! Local verbatim speech recognition and script verification for `itts`.
//!
//! - [`AsrModel`] / [`Recognizer`] / [`models`]: the models itts runs (SenseVoice-Small,
//!   Paraformer-large, Parakeet-TDT) on ONNX Runtime (pinned sherpa-onnx exports) or MLX (pinned
//!   `FunASR` GGUF builds), where they are cached, and first-use downloads.
//! - [`AsrEngine`] (feature `recognizer`): the recognizer actor. It owns the loaded recognizers on
//!   its own thread (MLX work in its own GPU stream, independent of the synthesis engine) and loads
//!   each one the first time it is used.
//! - [`heard_tokens`]: recognizer tokens → one unit per CJK character or Latin word, timed.
//! - [`compare`](compare::compare): script vs heard units → findings (repeat, insertion, omission,
//!   substitution, number), graded with forced-alignment evidence.
//!
//! The recognizers are non-autoregressive (CTC / CIF / transducer), so they keep the stutters
//! and repeats that an autoregressive recognizer such as Whisper smooths away.

#![forbid(unsafe_code)]
#![warn(rust_2024_compatibility, missing_docs, missing_debug_implementations)]

pub mod compare;
#[cfg(feature = "recognizer")]
mod engine;
mod error;
#[cfg(feature = "recognizer")]
mod mlx;
pub mod models;
mod tokens;

#[cfg(feature = "recognizer")]
pub use engine::{ASR_THREADS, AsrEngine, Transcript};
pub use error::{AsrError, Result};
#[cfg(feature = "recognizer")]
pub use mlx::{Tag, VadOptions};
pub use models::{
    AsrModel, AsrRuntime, ModelFile, ModelFiles, ModelSource, Recognizer, SpokenLanguage,
};
pub use tokens::{HeardToken, MAX_TOKEN_SECS, RawToken, heard_text, heard_tokens, is_cjk};

/// Sample rate the recognizers take.
pub const ASR_SAMPLE_RATE: u32 = 16_000;
