//! `SenseVoice`-Small on native Apple Metal: four query embeddings (language, event, emotion,
//! text normalization) ahead of the features, a 50 + 20 layer SAN-M encoder, and a CTC head whose
//! first four frames are the language, emotion, event and normalization tags.

use std::{collections::HashMap, path::Path, sync::Arc};

use index_tts_metal_runtime::ScratchArena;

use super::{
    ctc::align,
    frontend::{Cmvn, batch_features},
    gguf::Gguf,
    layers::{
        AsrMetal, LayerNorm, Linear, Padding, SanmEncoder, SanmEncoderLayer, embed_positions_f32,
        view_to_f32,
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
const QUERY_IDS: [usize; 4] = [0, 1, 2, 15];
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

/// The loaded model on native Apple Metal.
#[derive(Debug)]
pub struct SenseVoice {
    rt: Arc<AsrMetal>,
    /// Pre-extracted `[4, dim]` query embeddings in FP32.
    queries: Vec<f32>,
    query_dim: usize,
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
        let rt = AsrMetal::shared()?;
        let gguf = Gguf::open(gguf_path)?;
        let heads = gguf.usize("sv.attention_heads")?;
        let width = gguf.usize("sv.output_size")?;
        let blocks = gguf.usize("sv.num_blocks")?;
        let tp_blocks = gguf.usize("sv.tp_blocks")?;
        let vocab = gguf.strings("sv.vocab")?;

        let embed_view = gguf.tensor("embed.weight")?;
        let &[embed_rows, query_dim] = embed_view.shape else {
            return Err(AsrError::model(
                "gguf",
                format!("`embed.weight` is not 2-D (shape {:?})", embed_view.shape),
            ));
        };
        let embed_vals = view_to_f32(embed_view);
        let mut queries = Vec::with_capacity(TAG_FRAMES * query_dim);
        for &qid in &QUERY_IDS {
            if qid >= embed_rows {
                return Err(AsrError::model(
                    "gguf",
                    format!("query id {qid} out of bounds for embed rows {embed_rows}"),
                ));
            }
            let start = qid * query_dim;
            queries.extend_from_slice(embed_vals.get(start..start + query_dim).unwrap_or_default());
        }

        let model = Self {
            queries,
            query_dim,
            encoder: SanmEncoder::load(&gguf, "encoder", blocks, heads, width, &rt)?,
            tp_encoders: (0..tp_blocks)
                .map(|i| {
                    SanmEncoderLayer::load(
                        &gguf,
                        &format!("encoder.tp_encoders.{i}"),
                        heads,
                        width,
                        true,
                        &rt,
                    )
                })
                .collect::<Result<_>>()?,
            tp_norm: LayerNorm::load(&gguf, "encoder.tp_norm", &rt)?,
            ctc: Linear::load(&gguf, "ctc.ctc_lo", true, &rt)?,
            cmvn: Cmvn::from_am_mvn(mvn_path)?,
            tags: TagIds::new(&vocab),
            index: vocab
                .iter()
                .enumerate()
                .filter_map(|(id, piece)| Some((piece.clone(), i32::try_from(id).ok()?)))
                .collect(),
            vocab,
            rt,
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

    /// Recognizes a batch of recordings in a single native Metal `CommandBatch`. Each item also
    /// gets the start (seconds) of each of its `pieces` (another recognizer's transcript of the
    /// same audio, Paraformer pieces with `@@` continuations) from CTC forced alignment on this
    /// model's output. A piece the vocabulary cannot spell, or every piece when the alignment is
    /// impossible, has no start.
    ///
    /// # Errors
    ///
    /// Returns [`AsrError::Inference`] when the computation fails.
    #[allow(clippy::too_many_lines)]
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
        if feats.dim != self.query_dim {
            return Err(AsrError::Inference(format!(
                "SenseVoice feature dim {} != query dim {}",
                feats.dim, self.query_dim
            )));
        }

        let b = items.len();
        let frames = feats.frames;
        let dim = feats.dim;
        let total = frames + TAG_FRAMES;
        let rows = b * total;
        let width = self.encoder.width();
        let vocab = self.vocab.len();

        // Prepend `[4, dim]` query embeddings ahead of each batch item's features, then fuse
        // `sqrt(width)` scaling + sinusoidal PE + FP16 conversion on host.
        let mut combined = Vec::with_capacity(rows * dim);
        for bi in 0..b {
            combined.extend_from_slice(&self.queries);
            let f_start = bi * frames * dim;
            combined.extend_from_slice(
                feats
                    .data
                    .get(f_start..f_start + frames * dim)
                    .unwrap_or_default(),
            );
        }
        let x_emb = embed_positions_f32(&combined, b, total, dim, width);
        let x_buf = self.rt.ctx.buffer_from_slice(&x_emb)?;

        let padding = if b > 1 {
            let lengths: Vec<usize> = feats.lengths.iter().map(|l| l + TAG_FRAMES).collect();
            Some(Padding::new(&lengths, total, &self.rt)?)
        } else {
            None
        };

        let targets: Vec<Vec<Option<Vec<i32>>>> =
            items.iter().map(|(_, pieces)| self.spell(pieces)).collect();
        let mut columns: Vec<i32> = vec![BLANK_ID];
        for id in targets.iter().flatten().flatten().flatten() {
            if !columns.contains(id) {
                columns.push(*id);
            }
        }
        let cols_u32: Option<Vec<u32>> = if columns.len() > 1 {
            Some(
                columns
                    .iter()
                    .map(|&id| u32::try_from(id).unwrap_or(0))
                    .collect(),
            )
        } else {
            None
        };
        let cols_buf = cols_u32
            .as_ref()
            .map(|c| self.rt.ctx.buffer_from_slice(c))
            .transpose()?;
        let emissions_buf = cols_u32
            .as_ref()
            .map(|c| self.rt.ctx.alloc_buffer(b * frames * c.len() * 4))
            .transpose()?;

        let logits_buf = self.rt.ctx.alloc_buffer(rows * vocab * 4)?;
        let best_buf = self.rt.ctx.alloc_buffer(rows * 4)?;
        let max_dim = width.max(dim);
        let arena_bytes = rows.saturating_mul(24 * max_dim).saturating_add(16 * 1024) * 4;
        let arena = ScratchArena::new(&self.rt.ctx, arena_bytes)?;
        let h_a = arena.alloc_f32(rows * width)?;
        let h_b = arena.alloc_f32(rows * width)?;

        let batch = self.rt.ctx.begin_batch()?;
        self.encoder.encode(
            &self.rt,
            &batch,
            &arena,
            x_buf.as_slice(),
            padding.as_ref(),
            h_a,
            b,
            total,
        )?;
        let mut cur_is_a = true;
        for layer in &self.tp_encoders {
            let (src, dst) = if cur_is_a { (h_a, h_b) } else { (h_b, h_a) };
            layer.encode(
                &self.rt,
                &batch,
                &arena,
                src,
                padding.as_ref(),
                dst,
                b,
                total,
            )?;
            cur_is_a = !cur_is_a;
        }
        let (final_src, norm_dst) = if cur_is_a { (h_a, h_b) } else { (h_b, h_a) };
        self.tp_norm
            .encode(&self.rt, &batch, final_src, norm_dst, rows);
        self.ctc
            .encode(&self.rt, &batch, norm_dst, logits_buf.as_slice(), rows);
        self.rt.asr.argmax_f32(
            &batch,
            logits_buf.as_slice(),
            best_buf.as_slice(),
            rows,
            vocab,
        );
        if let (Some(c_buf), Some(e_buf)) = (&cols_buf, &emissions_buf) {
            self.rt.asr.sensevoice_ctc_emissions_f32(
                &batch,
                logits_buf.as_slice(),
                c_buf.as_slice(),
                e_buf.as_slice(),
                b,
                total,
                TAG_FRAMES,
                vocab,
                columns.len(),
            );
        }
        batch.commit_and_wait()?;

        let best = best_buf.as_typed_slice::<u32>(rows)?;
        let logits_f32 = logits_buf.as_typed_slice::<f32>(rows * vocab)?;
        let emissions = emissions_buf
            .as_ref()
            .map(|e| e.as_typed_slice::<f32>(b * frames * columns.len()))
            .transpose()?;

        let mut out = Vec::with_capacity(items.len());
        for (bi, ((_, pieces), &len)) in items.iter().zip(&feats.lengths).enumerate() {
            if len == 0 {
                out.push((SenseVoiceOutput::empty(), vec![None; pieces.len()]));
                continue;
            }
            let row = |r: usize| {
                let at = (bi * total + r) * vocab;
                logits_f32.get(at..at + vocab).unwrap_or_default()
            };
            let best_b = best
                .get(bi * total..bi * total + TAG_FRAMES + len)
                .unwrap_or_default();
            let col_w = columns.len();
            let starts = match (emissions, targets.get(bi)) {
                (Some(e), Some(t)) => {
                    let at = bi * frames * col_w;
                    let e_b = e.get(at..at + len * col_w).unwrap_or_default();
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
