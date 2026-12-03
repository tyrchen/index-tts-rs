//! FSMN-VAD on MLX: a 4-block causal FSMN that scores every 10 ms frame as speech or silence,
//! the `FunASR` end-point state machine that turns frame scores into speech spans, and a
//! splitter that cuts spans longer than a limit at their quietest moment.

use std::path::Path;

use mlx_rs::{
    Array, Dtype,
    nn::relu,
    ops::{indexing::IndexOp, softmax_axis},
    transforms::eval,
};

use super::{
    frontend::{Cmvn, lfr_rows},
    gguf::Gguf,
    layers::{Fsmn, Linear, host_f32},
};
use crate::error::{AsrError, Result};

/// Seconds per VAD frame.
pub const VAD_FRAME_SECS: f32 = 0.01;
/// Frames scored per GPU pass, and the left context each pass recomputes (the four causal
/// blocks see 4 × 19 frames back).
const CHUNK_FRAMES: usize = 6_000;
const CONTEXT_FRAMES: usize = 96;
/// Dtype of the VAD computation (its scores are thresholded, so it stays in `float32`).
const VAD_DTYPE: Dtype = Dtype::Float32;

#[derive(Debug)]
struct VadLayer {
    linear: Linear,
    fsmn: Fsmn,
    affine: Linear,
}

/// The loaded FSMN-VAD model.
#[derive(Debug)]
pub struct FsmnVad {
    cmvn: Cmvn,
    in_linear1: Linear,
    in_linear2: Linear,
    layers: Vec<VadLayer>,
    out_linear1: Linear,
    out_linear2: Linear,
    lfr_m: usize,
    lfr_n: usize,
}

impl FsmnVad {
    /// Loads the GGUF weights (normalization included).
    ///
    /// # Errors
    ///
    /// Returns [`AsrError::ModelUnavailable`] for a missing or malformed file.
    pub fn load(path: &Path) -> Result<Self> {
        let gguf = Gguf::open(path)?;
        let linear = |name: &str, bias: bool| Linear::load_as(&gguf, name, bias, VAD_DTYPE);
        let layers = (0..gguf.usize("vad.fsmn_layers")?)
            .map(|i| {
                let prefix = format!("encoder.fsmn.{i}");
                Ok(VadLayer {
                    linear: linear(&format!("{prefix}.linear.linear"), false)?,
                    fsmn: Fsmn::load_as(
                        &gguf,
                        &format!("{prefix}.fsmn_block.conv_left.weight"),
                        VAD_DTYPE,
                        true,
                    )?,
                    affine: linear(&format!("{prefix}.affine.linear"), true)?,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            cmvn: Cmvn::new(
                host_f32(&gguf, "cmvn.shift")?,
                host_f32(&gguf, "cmvn.scale")?,
            )?,
            in_linear1: linear("encoder.in_linear1.linear", true)?,
            in_linear2: linear("encoder.in_linear2.linear", true)?,
            layers,
            out_linear1: linear("encoder.out_linear1.linear", true)?,
            out_linear2: linear("encoder.out_linear2.linear", true)?,
            lfr_m: gguf.usize("vad.lfr_m")?,
            lfr_n: gguf.usize("vad.lfr_n")?,
        })
    }

    /// Speech probability (one minus the silence class) of every 10 ms frame of a filterbank of
    /// `frames` rows.
    ///
    /// # Errors
    ///
    /// Returns [`AsrError::Inference`] when the computation fails.
    pub fn speech_probs(&self, fbank: &[f32], frames: usize) -> Result<Vec<f32>> {
        let rows = frames.div_ceil(self.lfr_n.max(1));
        let mut probs = Vec::with_capacity(rows);
        let mut start = 0;
        while start < rows {
            let end = (start + CHUNK_FRAMES).min(rows);
            let from = start.saturating_sub(CONTEXT_FRAMES);
            let mut feats = lfr_rows(fbank, frames, self.lfr_m, self.lfr_n, from..end);
            self.cmvn.apply(&mut feats);
            let len = i32::try_from(end - from).unwrap_or(i32::MAX);
            let dim = i32::try_from(self.cmvn.dim()).unwrap_or(i32::MAX);
            let x = Array::from_slice(&feats, &[1, len, dim]);
            let silence = self.silence(&x)?;
            eval([&silence])?;
            let silence: &[f32] = silence
                .try_as_slice()
                .map_err(|err| AsrError::Inference(err.to_string()))?;
            probs.extend(silence.iter().skip(start - from).map(|s| 1.0 - s));
            start = end;
        }
        Ok(probs)
    }

    /// Silence-class probability `[time]` of features `[1, time, 400]`.
    fn silence(&self, x: &Array) -> Result<Array> {
        let mut h = self.in_linear2.forward(&self.in_linear1.forward(x)?)?;
        h = relu(&h)?;
        for layer in &self.layers {
            let projected = layer.linear.forward(&h)?;
            h = relu(
                &layer
                    .affine
                    .forward(&layer.fsmn.forward(&projected, None)?)?,
            )?;
        }
        let logits = self.out_linear2.forward(&self.out_linear1.forward(&h)?)?;
        Ok(softmax_axis(&logits, -1, None)?
            .index((0, .., 0))
            .contiguous()?)
    }
}

/// End-point detection and segment length settings, in 10 ms frames. The defaults are the
/// `fsmn-vad` configuration of `FunASR` with segments capped at 25 s.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VadOptions {
    /// A frame is speech when `p(speech) >= p(silence) + speech_noise_thres`.
    pub speech_noise_thres: f32,
    /// Sliding window over frame decisions.
    pub window_frames: usize,
    /// Speech frames in the window that start speech.
    pub sil_to_speech_frames: usize,
    /// Speech frames in the window at or below which speech turns to silence.
    pub speech_to_sil_frames: usize,
    /// Silence that ends a segment (800 ms).
    pub max_end_silence_frames: usize,
    /// Frames kept before the detected start (200 ms).
    pub lookback_start_frames: usize,
    /// Frames kept after the last speech (100 ms).
    pub lookahead_end_frames: usize,
    /// Longest segment; longer spans are cut at their quietest moment.
    pub max_segment_frames: usize,
}

impl Default for VadOptions {
    fn default() -> Self {
        Self {
            speech_noise_thres: 0.6,
            window_frames: 20,
            sil_to_speech_frames: 15,
            speech_to_sil_frames: 15,
            max_end_silence_frames: 80,
            lookback_start_frames: 20,
            lookahead_end_frames: 10,
            max_segment_frames: 2_500,
        }
    }
}

/// Speech spans `[start, end)` in frames: the `FunASR` E2E-VAD state machine, then
/// [`split_long`].
#[must_use]
pub fn speech_spans(probs: &[f32], options: &VadOptions) -> Vec<(usize, usize)> {
    let frames = probs.len();
    let window = options.window_frames.max(1);
    let end_silence = options
        .max_end_silence_frames
        .saturating_sub(options.speech_to_sil_frames);
    let end_lookback = end_silence.saturating_sub(options.lookahead_end_frames + 1);
    let start_lookback = window + options.lookback_start_frames;
    let mut decisions = vec![false; window];
    let mut slot = 0;
    let mut in_window = 0_usize;
    let mut speaking = false;
    let mut segment_start: Option<usize> = None;
    let mut silence = 0_usize;
    let mut previous_end = 0;
    let mut spans = Vec::new();
    for (t, &p) in probs.iter().enumerate() {
        let speech = p >= (1.0 - p) + options.speech_noise_thres;
        if let Some(old) = decisions.get_mut(slot) {
            in_window = in_window + usize::from(speech) - usize::from(*old);
            *old = speech;
        }
        slot = (slot + 1) % window;
        let started = !speaking && in_window >= options.sil_to_speech_frames;
        let stopped = speaking && in_window <= options.speech_to_sil_frames;
        if started {
            speaking = true;
        } else if stopped {
            speaking = false;
        }
        if started || speaking || stopped {
            silence = 0;
            if started && segment_start.is_none() {
                segment_start = Some(t.saturating_sub(start_lookback).max(previous_end));
            }
            continue;
        }
        silence += 1;
        if let Some(start) = segment_start
            && silence >= end_silence
        {
            let end = t.saturating_sub(end_lookback).min(frames);
            if end > start {
                spans.push((start, end));
                previous_end = end;
            }
            segment_start = None;
            decisions.fill(false);
            in_window = 0;
            silence = 0;
        }
    }
    if let Some(start) = segment_start
        && frames > start
    {
        spans.push((start, frames));
    }
    split_long(&spans, probs, options.max_segment_frames)
}

/// Cuts every span longer than `max_frames` at the quietest 200 ms in the second half of each
/// `max_frames` window, so no piece is longer than `max_frames`.
#[must_use]
pub fn split_long(
    spans: &[(usize, usize)],
    probs: &[f32],
    max_frames: usize,
) -> Vec<(usize, usize)> {
    const SMOOTH: usize = 20;
    let max_frames = max_frames.max(2 * SMOOTH);
    let mut out = Vec::with_capacity(spans.len());
    for &(start, end) in spans {
        let mut from = start;
        while end - from > max_frames {
            let lo = from + max_frames / 2;
            let hi = from + max_frames;
            let cut = (lo..hi)
                .min_by(|&a, &b| {
                    let mean = |t: usize| -> f32 {
                        let window = probs
                            .get(t.saturating_sub(SMOOTH / 2)..(t + SMOOTH / 2).min(probs.len()));
                        window.map_or(1.0, |w| {
                            #[allow(clippy::cast_precision_loss, reason = "20 frames")]
                            let len = w.len().max(1) as f32;
                            w.iter().sum::<f32>() / len
                        })
                    };
                    mean(a).total_cmp(&mean(b))
                })
                .unwrap_or(hi);
            out.push((from, cut));
            from = cut;
        }
        out.push((from, end));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{VadOptions, speech_spans, split_long};

    fn probs(pattern: &[(f32, usize)]) -> Vec<f32> {
        pattern
            .iter()
            .flat_map(|&(p, n)| std::iter::repeat_n(p, n))
            .collect()
    }

    #[test]
    fn test_should_find_speech_between_silences() {
        let p = probs(&[(0.0, 300), (1.0, 500), (0.0, 300)]);
        let spans = speech_spans(&p, &VadOptions::default());
        assert_eq!(spans.len(), 1, "{spans:?}");
        assert!(
            spans.first().is_some_and(
                |&(start, end)| (260..=300).contains(&start) && (800..=830).contains(&end)
            ),
            "{spans:?}"
        );
    }

    #[test]
    fn test_should_keep_short_pauses_inside_a_segment() {
        let p = probs(&[(0.0, 100), (1.0, 300), (0.0, 40), (1.0, 300), (0.0, 200)]);
        assert_eq!(speech_spans(&p, &VadOptions::default()).len(), 1);
        let p = probs(&[(0.0, 100), (1.0, 300), (0.0, 150), (1.0, 300), (0.0, 200)]);
        assert_eq!(speech_spans(&p, &VadOptions::default()).len(), 2);
    }

    #[test]
    fn test_should_split_long_spans_at_the_quietest_moment() {
        let mut p = probs(&[(1.0, 4_000)]);
        for v in p.iter_mut().skip(1_800).take(30) {
            *v = 0.1;
        }
        let pieces = split_long(&[(0, 4_000)], &p, 2_500);
        assert_eq!(pieces.len(), 2, "{pieces:?}");
        assert!(
            pieces
                .first()
                .is_some_and(|p| (1_800..1_830).contains(&p.1)),
            "{pieces:?}"
        );
        assert!(pieces.iter().all(|(s, e)| e - s <= 2_500));
    }
}
