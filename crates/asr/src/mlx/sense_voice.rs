//! `SenseVoice`-Small on MLX: four query embeddings (language, event, emotion, text
//! normalization) ahead of the features, a 50 + 20 layer SAN-M encoder, and a CTC head whose
//! first four frames are the language, emotion, event and normalization tags.

use std::path::Path;

use mlx_rs::{
    Array,
    ops::indexing::{IndexOp, argmax_axis},
    transforms::eval,
};

use super::{
    frontend::{Cmvn, features},
    gguf::Gguf,
    layers::{
        COMPUTE_DTYPE, LayerNorm, Linear, SanmEncoderLayer, concat_time, embed_positions, tensor,
    },
};
use crate::{
    error::{AsrError, Result},
    tokens::RawToken,
};

/// Seconds per encoder frame (10 ms hop × LFR stride 6).
pub const FRAME_SECS: f32 = 0.06;
const LFR_M: usize = 7;
const LFR_N: usize = 6;
/// Query rows: language (`auto`), the two event / emotion queries, text normalization
/// (`woitn`: numbers stay as spoken).
const QUERY_IDS: [i32; 4] = [0, 1, 2, 15];
const TAG_FRAMES: usize = 4;
const BLANK_ID: i32 = 0;

/// A tag the model predicted, with its probability among the tags of its kind.
#[derive(Debug, Clone, PartialEq)]
pub struct Tag {
    /// Label (`zh`, `neutral`, `speech`, …).
    pub label: String,
    /// Probability within the tag's kind.
    pub score: f32,
}

/// One `SenseVoice` recognition.
#[derive(Debug, Clone, PartialEq)]
pub struct SenseVoiceOutput {
    /// Text tokens with their start times.
    pub tokens: Vec<RawToken>,
    /// Spoken language (or `nospeech`).
    pub language: Option<Tag>,
    /// Speech emotion.
    pub emotion: Option<Tag>,
    /// Audio event (`speech`, `bgm`, `laughter`, `applause`, …).
    pub event: Option<Tag>,
}

/// Which vocabulary ids form each tag kind.
#[derive(Debug, Clone)]
struct TagIds {
    language: Vec<(i32, String)>,
    emotion: Vec<(i32, String)>,
    event: Vec<(i32, String)>,
}

impl TagIds {
    fn new(vocab: &[String]) -> Self {
        let mut ids = Self {
            language: Vec::new(),
            emotion: Vec::new(),
            event: Vec::new(),
        };
        for (id, piece) in vocab.iter().enumerate() {
            let Some(inner) = piece.strip_prefix("<|").and_then(|p| p.strip_suffix("|>")) else {
                continue;
            };
            let Ok(id) = i32::try_from(id) else { continue };
            let label = inner.to_ascii_lowercase();
            match inner {
                "HAPPY" | "SAD" | "ANGRY" | "NEUTRAL" | "FEARFUL" | "DISGUSTED" | "SURPRISED"
                | "OTHER" => ids.emotion.push((id, label)),
                "EMO_UNKNOWN" => ids.emotion.push((id, "unknown".to_owned())),
                "Speech" | "BGM" | "Laughter" | "Applause" | "Cry" | "Sneeze" | "Breath"
                | "Cough" | "Sing" | "Speech_Noise" => ids.event.push((id, label)),
                "Event_UNK" => ids.event.push((id, "unknown".to_owned())),
                "withitn" | "woitn" => {}
                _ if inner.len() <= 8
                    && inner.chars().all(|c| c.is_ascii_lowercase() || c == '/') =>
                {
                    ids.language.push((id, label));
                }
                _ => {}
            }
        }
        ids
    }
}

/// The loaded model.
#[derive(Debug)]
pub struct SenseVoice {
    queries: Array,
    first: SanmEncoderLayer,
    encoders: Vec<SanmEncoderLayer>,
    after_norm: LayerNorm,
    tp_encoders: Vec<SanmEncoderLayer>,
    tp_norm: LayerNorm,
    ctc: Linear,
    cmvn: Cmvn,
    vocab: Vec<String>,
    tags: TagIds,
    width: i32,
}

impl SenseVoice {
    /// Loads the GGUF weights and the `am.mvn` normalization.
    ///
    /// # Errors
    ///
    /// Returns [`AsrError::ModelUnavailable`] for missing or malformed files.
    pub fn load(gguf_path: &Path, mvn_path: &Path) -> Result<Self> {
        let gguf = Gguf::open(gguf_path)?;
        let heads = dim(&gguf, "sv.attention_heads")?;
        let width = dim(&gguf, "sv.output_size")?;
        let blocks = gguf.usize("sv.num_blocks")?;
        let tp_blocks = gguf.usize("sv.tp_blocks")?;
        let vocab = gguf.strings("sv.vocab")?;
        let embed = tensor(&gguf, "embed.weight", COMPUTE_DTYPE)?;
        let ids = Array::from_slice(&QUERY_IDS, &[4]);
        let queries = embed.take_axis(&ids, 0)?.expand_dims(0)?;
        let layer = |prefix: String, residual: bool| {
            SanmEncoderLayer::load(&gguf, &prefix, heads, width, residual)
        };
        let model = Self {
            queries,
            first: layer("encoder.encoders0.0".to_owned(), false)?,
            encoders: (0..blocks.saturating_sub(1))
                .map(|i| layer(format!("encoder.encoders.{i}"), true))
                .collect::<Result<_>>()?,
            after_norm: LayerNorm::load(&gguf, "encoder.after_norm")?,
            tp_encoders: (0..tp_blocks)
                .map(|i| layer(format!("encoder.tp_encoders.{i}"), true))
                .collect::<Result<_>>()?,
            tp_norm: LayerNorm::load(&gguf, "encoder.tp_norm")?,
            ctc: Linear::load(&gguf, "ctc.ctc_lo", true)?,
            cmvn: Cmvn::from_am_mvn(mvn_path)?,
            tags: TagIds::new(&vocab),
            vocab,
            width,
        };
        model.warm_up()?;
        Ok(model)
    }

    /// Materializes every weight and compiles the kernels once.
    fn warm_up(&self) -> Result<()> {
        let silence = vec![0.0_f32; 16_000];
        self.recognize(&silence).map(|_| ())
    }

    /// Recognizes 16 kHz mono `samples`.
    ///
    /// # Errors
    ///
    /// Returns [`AsrError::Inference`] when the computation fails.
    pub fn recognize(&self, samples: &[f32]) -> Result<SenseVoiceOutput> {
        let feats = features(samples, LFR_M, LFR_N, &self.cmvn)?;
        if feats.frames == 0 {
            return Ok(SenseVoiceOutput {
                tokens: Vec::new(),
                language: None,
                emotion: None,
                event: None,
            });
        }
        let frames = i32::try_from(feats.frames)
            .map_err(|_| AsrError::TooLong("too many feature frames".to_owned()))?;
        let dim = i32::try_from(feats.dim).unwrap_or(i32::MAX);
        let x = Array::from_slice(&feats.data, &[1, frames, dim]).as_dtype(COMPUTE_DTYPE)?;
        let x = concat_time(&[self.queries.clone(), x])?;
        let mut h = embed_positions(&x, self.width)?;
        h = self.first.forward(&h)?;
        for layer in &self.encoders {
            h = layer.forward(&h)?;
        }
        h = self.after_norm.forward(&h)?;
        for layer in &self.tp_encoders {
            h = layer.forward(&h)?;
        }
        h = self.tp_norm.forward(&h)?;
        let logits = self.ctc.forward(&h)?.index(0);
        let best = argmax_axis(&logits, -1, false)?;
        let tag_logits = logits.index(..3).as_dtype(mlx_rs::Dtype::Float32)?;
        eval([&best, &tag_logits])?;
        let sliced = |err: mlx_rs::error::AsSliceError| AsrError::Inference(err.to_string());
        let best: &[u32] = best.try_as_slice().map_err(sliced)?;
        let tag_logits: &[f32] = tag_logits.try_as_slice().map_err(sliced)?;
        let vocab = self.vocab.len();
        let row = |r: usize| {
            tag_logits
                .get(r * vocab..(r + 1) * vocab)
                .unwrap_or_default()
        };
        Ok(SenseVoiceOutput {
            tokens: self.text_tokens(best),
            language: pick(row(0), &self.tags.language),
            emotion: pick(row(1), &self.tags.emotion),
            event: pick(row(2), &self.tags.event),
        })
    }

    /// Greedy CTC over the frames after the tags: one token per run of a non-blank id, timed at
    /// the run's first frame.
    fn text_tokens(&self, best: &[u32]) -> Vec<RawToken> {
        let mut out = Vec::new();
        let mut previous = BLANK_ID;
        for (frame, &id) in best.iter().enumerate().skip(TAG_FRAMES) {
            let id = i32::try_from(id).unwrap_or(BLANK_ID);
            if id != previous
                && id != BLANK_ID
                && let Some(piece) = usize::try_from(id).ok().and_then(|i| self.vocab.get(i))
            {
                #[allow(clippy::cast_precision_loss, reason = "frame counts are small")]
                let start = (frame - TAG_FRAMES) as f32 * FRAME_SECS;
                out.push(RawToken {
                    text: piece.clone(),
                    start,
                    duration: None,
                });
            }
            previous = id;
        }
        out
    }
}

/// The most likely tag of a kind, with its probability among that kind's tags.
fn pick(logits: &[f32], kind: &[(i32, String)]) -> Option<Tag> {
    let scored: Vec<(f32, &String)> = kind
        .iter()
        .filter_map(|(id, label)| {
            let logit = usize::try_from(*id).ok().and_then(|i| logits.get(i))?;
            Some((*logit, label))
        })
        .collect();
    let max = scored
        .iter()
        .map(|(l, _)| *l)
        .fold(f32::NEG_INFINITY, f32::max);
    let total: f32 = scored.iter().map(|(l, _)| (l - max).exp()).sum();
    let (logit, label) = scored.iter().max_by(|a, b| a.0.total_cmp(&b.0))?;
    Some(Tag {
        label: (*label).clone(),
        score: (logit - max).exp() / total,
    })
}

fn dim(gguf: &Gguf, key: &str) -> Result<i32> {
    i32::try_from(gguf.usize(key)?)
        .map_err(|_| AsrError::model("gguf", format!("`{key}` is too large")))
}

#[cfg(test)]
mod tests {
    use super::{TagIds, pick};

    #[test]
    fn test_should_classify_tag_tokens() {
        let vocab: Vec<String> = [
            "<unk>",
            "<|zh|>",
            "<|zh/en|>",
            "<|nospeech|>",
            "<|HAPPY|>",
            "<|EMO_UNKNOWN|>",
            "<|BGM|>",
            "<|Speech|>",
            "<|woitn|>",
            "<|SPECIAL_TOKEN_1|>",
            "的",
        ]
        .map(str::to_owned)
        .to_vec();
        let ids = TagIds::new(&vocab);
        let labels =
            |kind: &[(i32, String)]| kind.iter().map(|(_, l)| l.clone()).collect::<Vec<_>>();
        assert_eq!(labels(&ids.language), ["zh", "zh/en", "nospeech"]);
        assert_eq!(labels(&ids.emotion), ["happy", "unknown"]);
        assert_eq!(labels(&ids.event), ["bgm", "speech"]);
    }

    #[test]
    fn test_should_pick_the_best_tag_with_a_normalized_score() {
        let logits = [0.0, 3.0, 1.0, 9.0];
        let kind = vec![(1, "a".to_owned()), (2, "b".to_owned())];
        let tag = pick(&logits, &kind);
        assert!(
            tag.as_ref()
                .is_some_and(|t| t.label == "a" && (t.score - 0.880_797).abs() < 1e-4),
            "{tag:?}"
        );
    }
}
