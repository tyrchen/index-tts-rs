//! The MLX runtime: `FunASR` models ported to Apple-GPU kernels, loaded from the GGUF builds the
//! `FunASR` authors publish.
//!
//! Every computation runs on the recognizer worker thread inside its own GPU stream, so it never
//! shares a command queue with the synthesis engine's MLX thread.

mod ctc;
mod frontend;
mod gguf;
mod layers;
mod paraformer;
mod sense_voice;
mod vad;

use std::path::Path;

use mlx_rs::{Device, Stream, with_stream};
use paraformer::Paraformer;
use sense_voice::SenseVoice;
pub use sense_voice::Tag;
pub use vad::VadOptions;
use vad::{VAD_FRAME_SECS, speech_spans};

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
    /// Paraformer-large.
    Paraformer(Box<Paraformer>),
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
            AsrModel::Paraformer => Ok(Self::Paraformer(Box::new(Paraformer::load(
                &files.file("paraformer-f16.gguf")?,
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
            Self::Paraformer(model) => Ok(MlxRecognition {
                tokens: model.recognize(samples)?,
                language: None,
                emotion: None,
                event: None,
            }),
        }
    }
}

/// Recognizes a batch of recordings with `text` and tags each (language, emotion, event) with
/// `tagger` (`SenseVoice`), one GPU pass per model. Paraformer tokens are timed by forced
/// alignment on the tagger's CTC output where the tagger's vocabulary spells them; the rest keep
/// their own times.
///
/// # Errors
///
/// Returns [`AsrError::InvalidArgument`] when `tagger` is not `SenseVoice`, or
/// [`AsrError::Inference`] when a computation fails.
pub fn recognize_tagged(
    text: &MlxModel,
    tagger: &MlxModel,
    items: &[&[f32]],
) -> Result<Vec<MlxRecognition>> {
    let MlxModel::SenseVoice(tagger) = tagger else {
        return Err(AsrError::invalid("the tagging model must be SenseVoice"));
    };
    let texts = match text {
        MlxModel::Paraformer(model) => Some(model.recognize_batch(items)?),
        MlxModel::SenseVoice(_) => None,
    };
    let pieces: Vec<Vec<String>> = texts.as_ref().map_or_else(
        || vec![Vec::new(); items.len()],
        |texts| {
            texts
                .iter()
                .map(|tokens| tokens.iter().map(|t| t.text.clone()).collect())
                .collect()
        },
    );
    let requests: Vec<(&[f32], &[String])> = items
        .iter()
        .zip(&pieces)
        .map(|(samples, pieces)| (*samples, pieces.as_slice()))
        .collect();
    let labelled = tagger.recognize_batch(&requests)?;
    let mut texts = texts.map(Vec::into_iter);
    Ok(labelled
        .into_iter()
        .map(|(tags, starts)| {
            let tokens = match texts.as_mut().and_then(Iterator::next) {
                Some(mut tokens) => {
                    let mut floor = 0.0_f32;
                    for (token, start) in tokens.iter_mut().zip(starts) {
                        if let Some(start) = start {
                            token.start = start;
                            token.duration = None;
                        }
                        token.start = token.start.max(floor);
                        floor = token.start;
                    }
                    tokens
                }
                None => tags.tokens,
            };
            MlxRecognition {
                tokens,
                language: tags.language,
                emotion: tags.emotion,
                event: tags.event,
            }
        })
        .collect())
}

/// The loaded voice activity detector.
#[derive(Debug)]
pub struct Vad(vad::FsmnVad);

impl Vad {
    /// Loads the FSMN-VAD weights.
    ///
    /// # Errors
    ///
    /// Returns [`AsrError::ModelUnavailable`] for a missing or malformed file.
    pub fn load(path: &Path) -> Result<Self> {
        vad::FsmnVad::load(path).map(Self)
    }

    /// Speech spans of 16 kHz mono `samples` in seconds, each at most
    /// `options.max_segment_frames` long.
    ///
    /// # Errors
    ///
    /// Returns [`AsrError::Inference`] when the computation fails.
    pub fn detect(&self, samples: &[f32], options: &VadOptions) -> Result<Vec<(f32, f32)>> {
        let (fbank, frames) = frontend::fbank(samples)?;
        let probs = self.0.speech_probs(&fbank, frames)?;
        #[allow(clippy::cast_precision_loss, reason = "frame counts are small")]
        Ok(speech_spans(&probs, options)
            .into_iter()
            .map(|(start, end)| (start as f32 * VAD_FRAME_SECS, end as f32 * VAD_FRAME_SECS))
            .collect())
    }
}
