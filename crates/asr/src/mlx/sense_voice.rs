//! `SenseVoice`-Small on MLX: four query embeddings (language, event, emotion, text
//! normalization) ahead of the features, a 50 + 20 layer SAN-M encoder, and a CTC head whose
//! first four frames are the language, emotion, event and normalization tags.

use std::{collections::HashMap, path::Path};

use mlx_rs::{
    Array, Dtype,
    ops::{
        broadcast_to,
        indexing::{IndexOp, argmax_axis},
        logsumexp_axis,
    },
    transforms::eval,
};

use super::{
    ctc::align,
    frontend::{Cmvn, batch_features},
    gguf::Gguf,
    layers::{
        COMPUTE_DTYPE, LayerNorm, Linear, Padding, SanmEncoder, SanmEncoderLayer, concat_time,
        tensor,
    },
};
use crate::{
    error::{AsrError, Result},
    tokens::{RawToken, is_cjk},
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
/// `SentencePiece`'s word-start mark.
const WORD_MARK: &str = "\u{2581}";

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

impl SenseVoiceOutput {
    const fn empty() -> Self {
        Self {
            tokens: Vec::new(),
            language: None,
            emotion: None,
            event: None,
        }
    }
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
    encoder: SanmEncoder,
    tp_encoders: Vec<SanmEncoderLayer>,
    tp_norm: LayerNorm,
    ctc: Linear,
    cmvn: Cmvn,
    vocab: Vec<String>,
    /// Vocabulary id of every piece.
    index: HashMap<String, i32>,
    tags: TagIds,
}

impl SenseVoice {
    /// Loads the GGUF weights and the `am.mvn` normalization.
    ///
    /// # Errors
    ///
    /// Returns [`AsrError::ModelUnavailable`] for missing or malformed files.
    pub fn load(gguf_path: &Path, mvn_path: &Path) -> Result<Self> {
        let gguf = Gguf::open(gguf_path)?;
        let heads = gguf.dim("sv.attention_heads")?;
        let width = gguf.dim("sv.output_size")?;
        let blocks = gguf.usize("sv.num_blocks")?;
        let tp_blocks = gguf.usize("sv.tp_blocks")?;
        let vocab = gguf.strings("sv.vocab")?;
        let embed = tensor(&gguf, "embed.weight", COMPUTE_DTYPE)?;
        let ids = Array::from_slice(&QUERY_IDS, &[4]);
        let queries = embed.take_axis(&ids, 0)?.expand_dims(0)?;
        let model = Self {
            queries,
            encoder: SanmEncoder::load(&gguf, "encoder", blocks, heads, width)?,
            tp_encoders: (0..tp_blocks)
                .map(|i| {
                    SanmEncoderLayer::load(
                        &gguf,
                        &format!("encoder.tp_encoders.{i}"),
                        heads,
                        width,
                        true,
                    )
                })
                .collect::<Result<_>>()?,
            tp_norm: LayerNorm::load(&gguf, "encoder.tp_norm")?,
            ctc: Linear::load(&gguf, "ctc.ctc_lo", true)?,
            cmvn: Cmvn::from_am_mvn(mvn_path)?,
            tags: TagIds::new(&vocab),
            index: vocab
                .iter()
                .enumerate()
                .filter_map(|(id, piece)| Some((piece.clone(), i32::try_from(id).ok()?)))
                .collect(),
            vocab,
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
        let mut out = self.recognize_batch(&[(samples, &[])])?;
        Ok(out
            .pop()
            .map_or_else(SenseVoiceOutput::empty, |(output, _)| output))
    }

    /// Recognizes a batch of recordings in one pass. Each item also gets the start (seconds) of
    /// each of its `pieces` (another recognizer's transcript of the same audio, Paraformer
    /// pieces with `@@` continuations) from CTC forced alignment on this model's output. A piece
    /// the vocabulary cannot spell, or every piece when the alignment is impossible, has no
    /// start.
    ///
    /// # Errors
    ///
    /// Returns [`AsrError::Inference`] when the computation fails.
    pub fn recognize_batch(
        &self,
        items: &[(&[f32], &[String])],
    ) -> Result<Vec<(SenseVoiceOutput, Vec<Option<f32>>)>> {
        let samples: Vec<&[f32]> = items.iter().map(|(s, _)| *s).collect();
        let feats = batch_features(&samples, LFR_M, LFR_N, &self.cmvn)?;
        if feats.frames == 0 {
            return Ok(items
                .iter()
                .map(|(_, pieces)| (SenseVoiceOutput::empty(), vec![None; pieces.len()]))
                .collect());
        }
        let batch = i32::try_from(items.len()).unwrap_or(i32::MAX);
        let frames = i32::try_from(feats.frames)
            .map_err(|_| AsrError::TooLong("too many feature frames".to_owned()))?;
        let dim = i32::try_from(feats.dim).unwrap_or(i32::MAX);
        let x = Array::from_slice(&feats.data, &[batch, frames, dim]).as_dtype(COMPUTE_DTYPE)?;
        let queries = broadcast_to(&self.queries, &[batch, 4, dim])?;
        let x = concat_time(&[queries, x])?;
        let total = feats.frames + TAG_FRAMES;
        let padding = if items.len() > 1 {
            let lengths: Vec<usize> = feats.lengths.iter().map(|l| l + TAG_FRAMES).collect();
            Some(Padding::new(&lengths, total)?)
        } else {
            None
        };
        let mut h = self.encoder.forward(&x, padding.as_ref())?;
        for layer in &self.tp_encoders {
            h = layer.forward(&h, padding.as_ref())?;
        }
        let logits = self.ctc.forward(&self.tp_norm.forward(&h)?)?;
        let best = argmax_axis(&logits, -1, false)?;
        let tag_logits = logits
            .index((.., ..3, ..))
            .as_dtype(Dtype::Float32)?
            .contiguous()?;
        let targets: Vec<Vec<Option<Vec<i32>>>> =
            items.iter().map(|(_, pieces)| self.spell(pieces)).collect();
        let mut columns: Vec<i32> = vec![BLANK_ID];
        for id in targets.iter().flatten().flatten().flatten() {
            if !columns.contains(id) {
                columns.push(*id);
            }
        }
        let emissions = if columns.len() > 1 {
            // Log-probabilities of the needed ids only: their logits minus the log-sum-exp over
            // the vocabulary, without materializing every log-probability.
            let text = logits.index((.., i32::try_from(TAG_FRAMES).unwrap_or(4).., ..));
            let norm = logsumexp_axis(&text, -1, true)?;
            let ids = Array::from_slice(&columns, &[i32::try_from(columns.len()).unwrap_or(1)]);
            let picked = text.take_axis(&ids, 2)?.subtract(&norm)?;
            Some(picked.as_dtype(Dtype::Float32)?.contiguous()?)
        } else {
            None
        };
        match &emissions {
            Some(e) => eval([&best, &tag_logits, e])?,
            None => eval([&best, &tag_logits])?,
        }
        let sliced = |err: mlx_rs::error::AsSliceError| AsrError::Inference(err.to_string());
        let best: &[u32] = best.try_as_slice().map_err(sliced)?;
        let tag_logits: &[f32] = tag_logits.try_as_slice().map_err(sliced)?;
        let emissions: Option<&[f32]> = emissions
            .as_ref()
            .map(|e| e.try_as_slice().map_err(sliced))
            .transpose()?;
        let vocab = self.vocab.len();
        let mut out = Vec::with_capacity(items.len());
        for (b, ((_, pieces), &len)) in items.iter().zip(&feats.lengths).enumerate() {
            if len == 0 {
                out.push((SenseVoiceOutput::empty(), vec![None; pieces.len()]));
                continue;
            }
            let row = |r: usize| {
                let at = (b * 3 + r) * vocab;
                tag_logits.get(at..at + vocab).unwrap_or_default()
            };
            let best_b = best
                .get(b * total..b * total + TAG_FRAMES + len)
                .unwrap_or_default();
            let width = columns.len();
            let starts = match (emissions, targets.get(b)) {
                (Some(e), Some(t)) => {
                    let at = b * feats.frames * width;
                    let e_b = e.get(at..at + len * width).unwrap_or_default();
                    piece_starts(e_b, &columns, t)
                }
                _ => vec![None; pieces.len()],
            };
            out.push((
                SenseVoiceOutput {
                    tokens: self.text_tokens(best_b),
                    language: pick(row(0), &self.tags.language),
                    emotion: pick(row(1), &self.tags.emotion),
                    event: pick(row(2), &self.tags.event),
                },
                starts,
            ));
        }
        Ok(out)
    }

    /// The vocabulary ids spelling each piece: a CJK character as itself (or with a word-start
    /// mark), a Latin piece by greedy longest match, the first piece of a word with the mark.
    fn spell(&self, pieces: &[String]) -> Vec<Option<Vec<i32>>> {
        let mut starts_word = true;
        pieces
            .iter()
            .map(|piece| {
                let body = piece.trim_end_matches("@@");
                let starts = starts_word;
                starts_word = body.len() == piece.len();
                self.spell_one(body, starts)
            })
            .collect()
    }

    fn spell_one(&self, body: &str, starts_word: bool) -> Option<Vec<i32>> {
        if body.is_empty() || body.starts_with('<') {
            return None;
        }
        if body.chars().all(is_cjk) {
            return body
                .chars()
                .map(|c| {
                    let text = c.to_string();
                    self.index
                        .get(&text)
                        .or_else(|| self.index.get(&format!("{WORD_MARK}{text}")))
                        .copied()
                })
                .collect();
        }
        [body.to_owned(), body.to_lowercase(), body.to_uppercase()]
            .iter()
            .find_map(|variant| self.greedy(variant, starts_word))
    }

    /// Greedy longest-match spelling of `text` in vocabulary pieces.
    fn greedy(&self, text: &str, starts_word: bool) -> Option<Vec<i32>> {
        let chars: Vec<char> = text.chars().collect();
        let mut ids = Vec::new();
        let mut i = 0;
        while i < chars.len() {
            let mark = if i == 0 && starts_word { WORD_MARK } else { "" };
            let (end, id) = (i + 1..=chars.len()).rev().find_map(|j| {
                let candidate: String = chars.get(i..j)?.iter().collect();
                self.index
                    .get(&format!("{mark}{candidate}"))
                    .map(|&id| (j, id))
            })?;
            ids.push(id);
            i = end;
        }
        Some(ids)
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

/// Start of each piece from forced alignment of the spellable pieces' ids over `emissions`
/// (`[frames, columns]` log-probabilities of the ids in `columns`, blank first).
fn piece_starts(
    emissions: &[f32],
    columns: &[i32],
    targets: &[Option<Vec<i32>>],
) -> Vec<Option<f32>> {
    let column = |id: &i32| columns.iter().position(|c| c == id);
    let sequence: Vec<usize> = targets
        .iter()
        .flatten()
        .flatten()
        .filter_map(column)
        .collect();
    let Some(frames) = align(emissions, columns.len(), &sequence) else {
        return vec![None; targets.len()];
    };
    let mut next = 0;
    targets
        .iter()
        .map(|ids| {
            let ids = ids.as_ref()?;
            let first = frames.get(next).copied();
            next += ids.len();
            #[allow(clippy::cast_precision_loss, reason = "frame counts are small")]
            first.map(|f| f as f32 * FRAME_SECS)
        })
        .collect()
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
