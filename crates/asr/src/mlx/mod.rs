//! The MLX runtime: `FunASR` models ported to Apple-GPU kernels, loaded from the GGUF builds the
//! `FunASR` authors publish.
//!
//! Every computation runs on the recognizer worker thread inside its own GPU stream, so it never
//! shares a command queue with the synthesis engine's MLX thread.

mod frontend;
mod gguf;
mod layers;
mod sense_voice;

use mlx_rs::{Device, Stream, with_stream};
use sense_voice::SenseVoice;
pub use sense_voice::Tag;

use crate::{
    error::{AsrError, Result},
    models::{AsrModel, ModelFiles},
    tokens::RawToken,
};

/// One MLX recognition, before token post-processing.
#[derive(Debug, Clone, PartialEq)]
pub struct MlxRecognition {
    /// Recognizer tokens with start times.
    pub tokens: Vec<RawToken>,
    /// Spoken language (`SenseVoice`).
    pub language: Option<Tag>,
    /// Speech emotion (`SenseVoice`).
    pub emotion: Option<Tag>,
    /// Audio event (`SenseVoice`).
    pub event: Option<Tag>,
}

/// A loaded MLX model.
#[derive(Debug)]
pub enum MlxModel {
    /// `SenseVoice`-Small.
    SenseVoice(Box<SenseVoice>),
}

/// The GPU stream every MLX recognizer computation of a worker runs in.
#[derive(Debug)]
pub struct MlxStream(Stream);

impl MlxStream {
    /// A new stream on the default GPU.
    #[must_use]
    pub fn new() -> Self {
        Self(Stream::new_with_device(&Device::gpu()))
    }

    /// Runs `f` with this stream as the thread's default.
    pub fn run<T>(&self, f: impl FnOnce() -> T) -> T {
        with_stream(&self.0, f)
    }
}

impl Default for MlxStream {
    fn default() -> Self {
        Self::new()
    }
}

impl MlxModel {
    /// Loads the model of `files`.
    ///
    /// # Errors
    ///
    /// Returns [`AsrError::ModelUnavailable`] when the files do not load or the model has no MLX
    /// port.
    pub fn load(files: &ModelFiles) -> Result<Self> {
        match files.recognizer.model {
            AsrModel::SenseVoice => Ok(Self::SenseVoice(Box::new(SenseVoice::load(
                &files.file("sensevoice-small-f16.gguf")?,
                &files.file("am.mvn")?,
            )?))),
            other => Err(AsrError::model(other.as_str(), "no MLX port")),
        }
    }

    /// Recognizes 16 kHz mono `samples`.
    ///
    /// # Errors
    ///
    /// Returns [`AsrError::Inference`] when the computation fails.
    pub fn recognize(&self, samples: &[f32]) -> Result<MlxRecognition> {
        match self {
            Self::SenseVoice(model) => {
                let out = model.recognize(samples)?;
                Ok(MlxRecognition {
                    tokens: out.tokens,
                    language: out.language,
                    emotion: out.emotion,
                    event: out.event,
                })
            }
        }
    }
}
