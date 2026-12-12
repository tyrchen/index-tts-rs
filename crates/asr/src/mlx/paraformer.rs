//! Paraformer-large on native Apple Metal: a 50-layer SAN-M encoder, a CIF predictor that
//! integrates frame weights into one acoustic embedding per token, and a 16-layer
//! non-autoregressive decoder.
//!
//! Token times come from where the predictor fires, laid out as `FunASR`'s
//! `ts_prediction_lfr6_standard` does. This build has no timestamp predictor, and its CIF
//! weights are peaked one token early, so the shift that rule applies is calibrated against the
//! timestamp-trained ONNX export (median error 0 ms, absolute median 60 ms, 90th percentile
//! 160 ms on 421 tokens). `itts scan` times tokens more precisely by forced alignment on
//! `SenseVoice`'s CTC output.

use std::{path::Path, sync::Arc};

use index_tts_metal_runtime::{
    MetalBuffer, ScratchArena,
    ops::{BinaryOp, UnaryAct},
};

use super::{
    frontend::{Cmvn, batch_features},
    gguf::Gguf,
    layers::{
        AsrMetal, LayerNorm, Linear, Padding, ParaformerDecoderLayer, SanmEncoder, buffer_f32,
        embed_positions_f32, host_f32, view_to_f32,
    },
};
use crate::{
    error::{AsrError, Result},
    tokens::RawToken,
};

const LFR_M: usize = 7;
const LFR_N: usize = 6;
/// Seconds per encoder frame.
const FRAME_SECS: f32 = 0.06;
/// Ids the decoder emits that are not text: blank, start and end of sentence.
const SPECIAL_IDS: [u32; 3] = [0, 1, 2];
/// Timestamp rules of `ts_prediction_lfr6_standard` (in encoder frames). The shift is `+1`
/// frame rather than `FunASR`'s `-1.5` (see the module documentation).
const FORCE_TIME_SHIFT: f32 = 1.0;
const START_END_THRESHOLD: f32 = 5.0;
const MAX_TOKEN_FRAMES: f32 = 12.0;
/// Firing threshold used when the predictor's peaks are re-derived for timestamps.
const TIMESTAMP_THRESHOLD: f32 = 1.0 - 1e-4;

/// The loaded model on native Apple Metal.
#[derive(Debug)]
pub struct Paraformer {
    rt: Arc<AsrMetal>,
    encoder: SanmEncoder,
    /// Predictor convolution transposed to `[width, 3 * width]` FP16 and FP32 bias `[width]`.
    cif_conv_weight: Arc<MetalBuffer>,
    cif_conv_bias: Arc<MetalBuffer>,
    cif_output: Linear,
    decoders: Vec<ParaformerDecoderLayer>,
    decoders3: Vec<ParaformerDecoderLayer>,
    after_norm: LayerNorm,
    output: Linear,
    cmvn: Cmvn,
    vocab: Vec<String>,
    threshold: f32,
    tail_threshold: f32,
}

impl Paraformer {
    /// Loads the GGUF weights (normalization included).
    ///
    /// # Errors
    ///
    /// Returns [`AsrError::ModelUnavailable`] for a missing or malformed file.
    pub fn load(path: &Path) -> Result<Self> {
        let rt = AsrMetal::shared()?;
        let gguf = Gguf::open(path)?;
        let width = gguf.usize("pf.enc.output_size")?;
        let heads = gguf.usize("pf.enc.attention_heads")?;
        let blocks = gguf.usize("pf.enc.num_blocks")?;
        let dec_heads = gguf.usize("pf.dec.attention_heads")?;
        let full_blocks = gguf.usize("pf.dec.num_blocks")?;
        let feed_forward_blocks = gguf.usize("pf.dec.decoders3")?;

        // PyTorch `[out, in, 3]` -> `[out, 3, in]` flattened to `[out, 3 * in]` FP16 for
        // `im2col_k3_f16` + `matmul_f16`.
        let conv_view = gguf.tensor("predictor.cif_conv1d.weight")?;
        let &[out_c, in_c, k_len] = conv_view.shape else {
            return Err(AsrError::model(
                "gguf",
                format!(
                    "`predictor.cif_conv1d.weight` expected 3-D [out, in, 3], got {:?}",
                    conv_view.shape
                ),
            ));
        };
        if k_len != 3 || out_c != width || in_c != width {
            return Err(AsrError::model(
                "gguf",
                format!(
                    "unexpected `predictor.cif_conv1d.weight` shape {:?}",
                    conv_view.shape
                ),
            ));
        }
        let conv_raw = view_to_f32(conv_view);
        let mut conv_t = vec![0.0_f32; out_c * 3 * in_c];
        for co in 0..out_c {
            for ci in 0..in_c {
                for k in 0..3 {
                    if let (Some(&v), Some(slot)) = (
                        conv_raw.get((co * in_c + ci) * 3 + k),
                        conv_t.get_mut((co * 3 + k) * in_c + ci),
                    ) {
                        *slot = v;
                    }
                }
            }
        }
        let cif_conv_weight = Arc::new(rt.ctx.buffer_from_slice(&conv_t)?);
        let (cif_conv_bias, _) = buffer_f32(&gguf, "predictor.cif_conv1d.bias", &rt)?;

        #[allow(
            clippy::cast_possible_truncation,
            reason = "thresholds are stored as f32"
        )]
        let (threshold, tail_threshold) = (
            gguf.float("pf.predictor.threshold")? as f32,
            gguf.float("pf.predictor.tail_threshold")? as f32,
        );
        let model = Self {
            encoder: SanmEncoder::load(&gguf, "encoder", blocks, heads, width, &rt)?,
            cif_conv_weight,
            cif_conv_bias,
            cif_output: Linear::load(&gguf, "predictor.cif_output", true, &rt)?,
            decoders: (0..full_blocks)
                .map(|i| {
                    ParaformerDecoderLayer::load(
                        &gguf,
                        &format!("decoder.decoders.{i}"),
                        dec_heads,
                        width,
                        &rt,
                    )
                })
                .collect::<Result<_>>()?,
            decoders3: (0..feed_forward_blocks)
                .map(|i| {
                    ParaformerDecoderLayer::load_feed_forward(
                        &gguf,
                        &format!("decoder.decoders3.{i}"),
                        width,
                        &rt,
                    )
                })
                .collect::<Result<_>>()?,
            after_norm: LayerNorm::load(&gguf, "decoder.after_norm", &rt)?,
            output: Linear::load(&gguf, "decoder.output_layer", true, &rt)?,
            cmvn: Cmvn::new(
                host_f32(&gguf, "cmvn.shift")?,
                host_f32(&gguf, "cmvn.scale")?,
            )?,
            vocab: gguf.strings("pf.vocab")?,
            threshold,
            tail_threshold,
            rt,
        };
        model.warm_up()?;
        Ok(model)
    }

    /// Materializes every weight and compiles the kernels once.
    fn warm_up(&self) -> Result<()> {
        let tone: Vec<f32> = (0..16_000_u16)
            .map(|i| 0.1 * (f32::from(i) * 0.086).sin())
            .collect();
        self.recognize(&tone).map(|_| ())
    }

    /// Recognizes 16 kHz mono `samples`: one token per decoder position, timed by the predictor.
    ///
    /// # Errors
    ///
    /// Returns [`AsrError::Inference`] when the computation fails.
    pub fn recognize(&self, samples: &[f32]) -> Result<Vec<RawToken>> {
        Ok(self.recognize_batch(&[samples])?.pop().unwrap_or_default())
    }

    /// Recognizes a batch of recordings in two native Metal `CommandBatch`es (encoder + CIF
    /// predictor, then batched decoder + argmax).
    ///
    /// # Errors
    ///
    /// Returns [`AsrError::Inference`] when the computation fails.
    #[allow(clippy::too_many_lines)]
    pub fn recognize_batch(&self, items: &[&[f32]]) -> Result<Vec<Vec<RawToken>>> {
        let feats = batch_features(items, LFR_M, LFR_N, &self.cmvn)?;
        let mut out = vec![Vec::new(); items.len()];
        if feats.frames == 0 {
            return Ok(out);
        }
        let b = items.len();
        let frames = feats.frames;
        let width = self.encoder.width();
        let enc_rows = b * frames;
        let max_dim = width.max(feats.dim);

        let x_emb = embed_positions_f32(&feats.data, b, frames, feats.dim, width);
        let x_buf = self.rt.ctx.buffer_from_slice(&x_emb)?;
        let padding = if b > 1 {
            Some(Padding::new(&feats.lengths, frames, &self.rt)?)
        } else {
            None
        };

        let encoded_buf = self.rt.ctx.alloc_buffer(enc_rows * width * 4)?;
        let alphas_f32_buf = self.rt.ctx.alloc_buffer(enc_rows * 4)?;
        let arena1_bytes = enc_rows
            .saturating_mul(24 * max_dim)
            .saturating_add(16 * 1024)
            * 4;
        let arena1 = ScratchArena::new(&self.rt.ctx, arena1_bytes)?;

        // Batch 1: 50-layer SAN-M encoder + CIF Conv1d + ReLU + cif_output + Sigmoid -> f32 alphas
        let batch1 = self.rt.ctx.begin_batch()?;
        self.encoder.encode(
            &self.rt,
            &batch1,
            &arena1,
            x_buf.as_slice(),
            padding.as_ref(),
            encoded_buf.as_slice(),
            b,
            frames,
        )?;
        if let Some(pad) = &padding {
            // The predictor convolution must see zeros past each item's end, as unpadded.
            self.rt.asr.mask_frames_f32(
                &batch1,
                encoded_buf.as_slice(),
                pad.mask_slice(),
                encoded_buf.as_slice(),
                enc_rows,
                width,
            );
        }
        let cols_buf = arena1.alloc_f32(enc_rows * 3 * width)?;
        let conv_out = arena1.alloc_f32(enc_rows * width)?;
        self.rt
            .asr
            .im2col_k3_f32(&batch1, encoded_buf.as_slice(), cols_buf, b, frames, width);
        self.rt.ops.matmul_f32(
            &batch1,
            cols_buf,
            self.cif_conv_weight.as_slice(),
            Some(self.cif_conv_bias.as_slice()),
            conv_out,
            enc_rows,
            3 * width,
            width,
        );
        self.rt.ops.binary_f32(
            &batch1,
            conv_out,
            encoded_buf.as_slice(),
            conv_out,
            enc_rows * width,
            BinaryOp::Add,
            1.0,
        );
        self.rt.ops.unary_act_f32(
            &batch1,
            conv_out,
            conv_out,
            enc_rows * width,
            UnaryAct::Relu,
        );
        self.cif_output.encode(
            &self.rt,
            &batch1,
            conv_out,
            alphas_f32_buf.as_slice(),
            enc_rows,
        );
        self.rt.ops.unary_act_f32(
            &batch1,
            alphas_f32_buf.as_slice(),
            alphas_f32_buf.as_slice(),
            enc_rows,
            UnaryAct::Sigmoid,
        );
        batch1.commit_and_wait()?;
        drop(arena1);

        let all = alphas_f32_buf.as_typed_slice::<f32>(enc_rows)?;
        // Per item: its frames' weights plus the tail weight, and where CIF fires.
        let per_item: Vec<(Vec<f32>, Integration)> = feats
            .lengths
            .iter()
            .enumerate()
            .map(|(bi, &len)| {
                let mut a: Vec<f32> = all
                    .get(bi * frames..bi * frames + len)
                    .unwrap_or_default()
                    .to_vec();
                if len > 0 {
                    a.push(self.tail_threshold);
                }
                let integration = integrate(&a, self.threshold);
                (a, integration)
            })
            .collect();
        let rows = per_item.iter().map(|(_, i)| i.rows).max().unwrap_or(0);
        if rows == 0 {
            return Ok(out);
        }

        // Acoustic embeddings: each token is the alpha-weighted sum of the frames it integrated
        // (the tail frame's hidden state is zero, so its column is dropped).
        let mut cif = vec![0.0_f32; b * rows * frames];
        for (bi, (a, integration)) in per_item.iter().enumerate() {
            let len = a.len().saturating_sub(1);
            for (r, row) in integration.weights.chunks_exact(a.len().max(1)).enumerate() {
                let at = (bi * rows + r) * frames;
                if let (Some(dst), Some(src)) = (cif.get_mut(at..at + len), row.get(..len)) {
                    dst.copy_from_slice(src);
                }
            }
        }
        let cif_buf = self.rt.ctx.buffer_from_slice(&cif)?;
        let tokens_pad = if b > 1 {
            let counts: Vec<usize> = per_item.iter().map(|(_, i)| i.rows).collect();
            Some(Padding::new(&counts, rows, &self.rt)?)
        } else {
            None
        };

        // Batch 2: batched CIF matmul + 16-layer Paraformer decoder + after_norm + output + argmax
        let dec_rows = b * rows;
        let vocab = self.output.out_features();
        let logits_buf = self.rt.ctx.alloc_buffer(dec_rows * vocab * 4)?;
        let ids_buf = self.rt.ctx.alloc_buffer(dec_rows * 4)?;
        let arena2_elems = dec_rows
            .saturating_mul(22 * width)
            .saturating_add(enc_rows.saturating_mul(6 * width))
            .saturating_add(16 * 1024);
        let arena2 = ScratchArena::new(&self.rt.ctx, arena2_elems * 4)?;
        let h_a = arena2.alloc_f32(dec_rows * width)?;
        let h_b = arena2.alloc_f32(dec_rows * width)?;

        let batch2 = self.rt.ctx.begin_batch()?;
        self.rt.asr.batched_bmm_nn_f32(
            &batch2,
            cif_buf.as_slice(),
            encoded_buf.as_slice(),
            h_a,
            b,
            rows,
            frames,
            width,
        );
        let mut cur_is_a = true;
        for layer in self.decoders.iter().chain(&self.decoders3) {
            let (src, dst) = if cur_is_a { (h_a, h_b) } else { (h_b, h_a) };
            layer.encode(
                &self.rt,
                &batch2,
                &arena2,
                src,
                encoded_buf.as_slice(),
                tokens_pad.as_ref(),
                padding.as_ref(),
                dst,
                b,
                rows,
                frames,
            )?;
            cur_is_a = !cur_is_a;
        }
        let (final_src, norm_dst) = if cur_is_a { (h_a, h_b) } else { (h_b, h_a) };
        self.after_norm
            .encode(&self.rt, &batch2, final_src, norm_dst, dec_rows);
        self.output
            .encode(&self.rt, &batch2, norm_dst, logits_buf.as_slice(), dec_rows);
        self.rt.asr.argmax_f32(
            &batch2,
            logits_buf.as_slice(),
            ids_buf.as_slice(),
            dec_rows,
            vocab,
        );
        batch2.commit_and_wait()?;

        let ids = ids_buf.as_typed_slice::<u32>(dec_rows)?;
        for (bi, ((a, integration), slot)) in per_item.iter().zip(&mut out).enumerate() {
            let item_ids = ids
                .get(bi * rows..bi * rows + integration.rows)
                .unwrap_or_default();
            let pieces: Vec<&String> = item_ids
                .iter()
                .filter(|id| !SPECIAL_IDS.contains(id))
                .filter_map(|&id| usize::try_from(id).ok().and_then(|i| self.vocab.get(i)))
                .collect();
            let times = token_times(a, pieces.len());
            *slot = pieces
                .into_iter()
                .zip(times)
                .map(|(piece, (start, end))| RawToken {
                    text: piece.clone(),
                    start,
                    duration: Some((end - start).max(0.0)),
                })
                .collect();
        }
        Ok(out)
    }
}

/// Where continuous integrate-and-fire splits the frames into tokens.
#[derive(Debug, Clone, PartialEq)]
struct Integration {
    /// Tokens fired (`floor(sum alphas)`).
    rows: usize,
    /// Row-major `[rows, frames]` contribution of each frame to each token.
    weights: Vec<f32>,
}

/// Integrates `alphas` until each `threshold` crossing: a token takes the part of the crossing
/// frame's weight that completes it, the rest starts the next token.
fn integrate(alphas: &[f32], threshold: f32) -> Integration {
    let total: f32 = alphas.iter().sum();
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "a non-negative token count"
    )]
    let rows = (total / threshold).floor().max(0.0) as usize;
    let frames = alphas.len();
    let mut weights = vec![0.0_f32; rows * frames];
    let mut row = 0;
    let mut acc = 0.0_f32;
    for (t, &alpha) in alphas.iter().enumerate() {
        if row >= rows {
            break;
        }
        if acc + alpha < threshold {
            if let Some(w) = weights.get_mut(row * frames + t) {
                *w += alpha;
            }
            acc += alpha;
        } else {
            if let Some(w) = weights.get_mut(row * frames + t) {
                *w += threshold - acc;
            }
            row += 1;
            acc = acc + alpha - threshold;
            if let Some(w) = weights.get_mut(row * frames + t) {
                *w += acc;
            }
        }
    }
    Integration { rows, weights }
}

/// Frames where the running sum of `alphas` crosses `threshold` (`FunASR`'s CIF peaks).
fn fire_frames(alphas: &[f32], threshold: f32) -> Vec<f32> {
    let mut acc = 0.0_f32;
    let mut fires = Vec::new();
    for (t, &alpha) in alphas.iter().enumerate() {
        acc += alpha;
        if acc >= threshold {
            #[allow(clippy::cast_precision_loss, reason = "frame counts are small")]
            fires.push(t as f32);
            acc -= threshold;
        }
    }
    fires
}

/// Start and end seconds of `count` tokens from the predictor weights (tail included), as
/// `FunASR`'s `ts_prediction_lfr6_standard` with upsample rate 1: a token spans from its
/// firing frame to the next (at most 12 frames, 0.72 s); trailing silence longer than 5 frames
/// is split off the last token.
fn token_times(alphas: &[f32], count: usize) -> Vec<(f32, f32)> {
    if count == 0 {
        return Vec::new();
    }
    let shift =
        |fires: Vec<f32>| -> Vec<f32> { fires.into_iter().map(|f| f + FORCE_TIME_SHIFT).collect() };
    let mut places = shift(fire_frames(alphas, 1.0));
    if places.len() != count + 1 {
        let total: f32 = alphas.iter().sum();
        #[allow(clippy::cast_precision_loss, reason = "token counts are small")]
        let scale = if total > 0.0 {
            (count + 1) as f32 / total
        } else {
            0.0
        };
        let scaled: Vec<f32> = alphas.iter().map(|a| a * scale).collect();
        places = shift(fire_frames(&scaled, TIMESTAMP_THRESHOLD));
    }
    #[allow(clippy::cast_precision_loss, reason = "frame counts are small")]
    let frames = alphas.len() as f32;
    // Spread fires the predictor still owes over the rest of the recording.
    let missing = (count + 1).saturating_sub(places.len());
    if missing > 0 {
        let last = places.last().copied().unwrap_or(0.0);
        #[allow(clippy::cast_precision_loss, reason = "token counts are small")]
        let step = (frames - last) / (missing as f32);
        for k in 1..=missing {
            #[allow(clippy::cast_precision_loss, reason = "token counts are small")]
            places.push(last + step * k as f32);
        }
    }
    let mut spans: Vec<(f32, f32, bool)> = Vec::with_capacity(count + 2);
    for pair in places.windows(2).take(count) {
        let [start, next] = [
            pair.first().copied().unwrap_or(0.0),
            pair.get(1).copied().unwrap_or(0.0),
        ];
        if next - start <= MAX_TOKEN_FRAMES {
            spans.push((start, next, true));
        } else {
            spans.push((start, start + MAX_TOKEN_FRAMES, true));
            spans.push((start + MAX_TOKEN_FRAMES, next, false));
        }
    }
    let last_fire = places.last().copied().unwrap_or(0.0);
    if let Some(last) = spans.last_mut() {
        last.1 = if frames - last_fire > START_END_THRESHOLD {
            f32::midpoint(frames, last_fire)
        } else {
            frames
        };
    }
    spans
        .into_iter()
        .filter(|&(_, _, token)| token)
        .map(|(start, end, _)| ((start * FRAME_SECS).max(0.0), (end * FRAME_SECS).max(0.0)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{integrate, token_times};

    #[test]
    fn test_should_split_integrated_weight_at_each_crossing() {
        let integration = integrate(&[0.6, 0.6, 0.6, 0.6, 0.0], 1.0);
        assert_eq!(integration.rows, 2);
        let rows: Vec<Vec<f32>> = integration
            .weights
            .as_chunks::<5>()
            .0
            .iter()
            .map(|r| r.iter().map(|w| (w * 10.0).round() / 10.0).collect())
            .collect();
        assert_eq!(
            rows,
            [vec![0.6, 0.4, 0.0, 0.0, 0.0], vec![0.0, 0.2, 0.6, 0.2, 0.0]]
        );
    }

    #[test]
    fn test_should_time_tokens_between_fires() {
        // Two tokens fire at frames 3 and 7, the tail at frame 9.
        let alphas = [0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.0, 0.45];
        let times = token_times(&alphas, 2);
        assert_eq!(times.len(), 2);
        assert!(times.iter().all(|&(s, e)| s <= e), "{times:?}");
        assert!(
            times
                .windows(2)
                .all(|w| w.first().map(|t| t.0) <= w.get(1).map(|t| t.0)),
            "{times:?}"
        );
        assert_eq!(token_times(&alphas, 0), Vec::new());
    }
}
