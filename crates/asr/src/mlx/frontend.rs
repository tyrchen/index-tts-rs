//! The `FunASR` acoustic front end: 80-bin Kaldi filterbank (Hamming window, 16-bit sample
//! scale), low-frame-rate stacking (LFR) and global mean / variance normalization (CMVN).

use std::{fs, ops::Range, path::Path};

use index_tts_rs_core::dsp::fbank::{FBANK_NUM_MELS, FbankWindow, kaldi_fbank_windowed};

use crate::error::{AsrError, Result};

/// Mean / variance normalization: `(x + shift) * scale` per feature.
#[derive(Debug, Clone, PartialEq)]
pub struct Cmvn {
    shift: Vec<f32>,
    scale: Vec<f32>,
}

impl Cmvn {
    /// Normalization from explicit vectors of equal length.
    ///
    /// # Errors
    ///
    /// Returns [`AsrError::ModelUnavailable`] when the lengths differ or are zero.
    pub fn new(shift: Vec<f32>, scale: Vec<f32>) -> Result<Self> {
        if shift.is_empty() || shift.len() != scale.len() {
            return Err(AsrError::model(
                "cmvn",
                format!("shift has {} values and scale {}", shift.len(), scale.len()),
            ));
        }
        Ok(Self { shift, scale })
    }

    /// Parses a Kaldi nnet `am.mvn` (`<AddShift>` then `<Rescale>` vectors).
    ///
    /// # Errors
    ///
    /// Returns [`AsrError::ModelUnavailable`] when the file cannot be read or parsed.
    #[allow(
        clippy::disallowed_methods,
        reason = "models load on the recognizer worker thread, outside the async runtime"
    )]
    pub fn from_am_mvn(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path).map_err(|err| {
            AsrError::model("cmvn", format!("cannot read `{}`: {err}", path.display()))
        })?;
        Self::parse(&text)
    }

    fn parse(text: &str) -> Result<Self> {
        let vector = |tag: &str| -> Result<Vec<f32>> {
            let after = text
                .split_once(tag)
                .map(|(_, rest)| rest)
                .ok_or_else(|| AsrError::model("cmvn", format!("`{tag}` is missing")))?;
            let body = after
                .split_once('[')
                .and_then(|(_, rest)| rest.split_once(']'))
                .map(|(body, _)| body)
                .ok_or_else(|| AsrError::model("cmvn", format!("`{tag}` has no vector")))?;
            body.split_whitespace()
                .map(|v| {
                    v.parse::<f32>()
                        .map_err(|_| AsrError::model("cmvn", format!("bad number `{v}`")))
                })
                .collect()
        };
        Self::new(vector("<AddShift>")?, vector("<Rescale>")?)
    }

    /// Feature dimension.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.shift.len()
    }

    /// Normalizes rows of [`Self::dim`] values in place.
    pub fn apply(&self, frames: &mut [f32]) {
        for row in frames.chunks_exact_mut(self.shift.len()) {
            for ((v, shift), scale) in row.iter_mut().zip(&self.shift).zip(&self.scale) {
                *v = (*v + shift) * scale;
            }
        }
    }
}

/// Features of one recording: `frames` rows of `dim` values.
#[derive(Debug, Clone, PartialEq)]
pub struct Features {
    /// Row-major values.
    pub data: Vec<f32>,
    /// Number of rows.
    pub frames: usize,
    /// Values per row.
    pub dim: usize,
}

/// Filterbank → LFR(`m`, `n`) → CMVN for 16 kHz samples in `[-1, 1]`. Returns no frames for
/// audio shorter than one 25 ms window.
///
/// # Errors
///
/// Returns [`AsrError::Inference`] when the filterbank fails, or
/// [`AsrError::ModelUnavailable`] when `cmvn` does not match `80 * m` features.
pub fn features(samples: &[f32], lfr_m: usize, lfr_n: usize, cmvn: &Cmvn) -> Result<Features> {
    let dim = FBANK_NUM_MELS * lfr_m;
    if cmvn.dim() != dim {
        return Err(AsrError::model(
            "cmvn",
            format!("normalizes {} features, the model takes {dim}", cmvn.dim()),
        ));
    }
    let (fbank, frames) = fbank(samples)?;
    if frames == 0 {
        return Ok(Features {
            data: Vec::new(),
            frames: 0,
            dim,
        });
    }
    let mut data = lfr(&fbank, frames, lfr_m, lfr_n);
    cmvn.apply(&mut data);
    let frames = data.len() / dim;
    Ok(Features { data, frames, dim })
}

/// Features of several recordings in one zero-padded batch.
#[derive(Debug, Clone, PartialEq)]
pub struct BatchFeatures {
    /// Row-major `[batch, frames, dim]` values.
    pub data: Vec<f32>,
    /// Valid rows of each item.
    pub lengths: Vec<usize>,
    /// Rows per item (the longest item).
    pub frames: usize,
    /// Values per row.
    pub dim: usize,
}

/// [`features`] of every item, zero-padded to the longest.
///
/// # Errors
///
/// As [`features`].
pub fn batch_features(
    items: &[&[f32]],
    lfr_m: usize,
    lfr_n: usize,
    cmvn: &Cmvn,
) -> Result<BatchFeatures> {
    let each = items
        .iter()
        .map(|samples| features(samples, lfr_m, lfr_n, cmvn))
        .collect::<Result<Vec<_>>>()?;
    let dim = FBANK_NUM_MELS * lfr_m;
    let frames = each.iter().map(|f| f.frames).max().unwrap_or(0);
    let mut data = vec![0.0_f32; each.len() * frames * dim];
    for (item, out) in each
        .iter()
        .zip(data.chunks_exact_mut((frames * dim).max(1)))
    {
        if let Some(head) = out.get_mut(..item.data.len()) {
            head.copy_from_slice(&item.data);
        }
    }
    Ok(BatchFeatures {
        data,
        lengths: each.iter().map(|f| f.frames).collect(),
        frames,
        dim,
    })
}

/// Stacks `m` frames every `n`, repeating the first frame `(m - 1) / 2` times on the left and
/// the last frame on the right as needed: `ceil(frames / n)` output rows.
fn lfr(fbank: &[f32], frames: usize, m: usize, n: usize) -> Vec<f32> {
    lfr_rows(fbank, frames, m, n, 0..frames.div_ceil(n))
}

/// Rows `rows` of [`lfr`] (each `80 * m` values).
pub(super) fn lfr_rows(
    fbank: &[f32],
    frames: usize,
    m: usize,
    n: usize,
    rows: Range<usize>,
) -> Vec<f32> {
    let mels = FBANK_NUM_MELS;
    let left = (m - 1) / 2;
    let last = frames.saturating_sub(1);
    let mut out = Vec::with_capacity(rows.len() * mels * m);
    for k in rows {
        for j in 0..m {
            let source = (k * n + j).saturating_sub(left).min(last);
            out.extend_from_slice(
                fbank
                    .get(source * mels..(source + 1) * mels)
                    .unwrap_or_default(),
            );
        }
    }
    out
}

/// The 80-bin filterbank of 16 kHz `samples` (Hamming window, 16-bit scale): values and frame
/// count; no frames for audio shorter than one 25 ms window.
///
/// # Errors
///
/// Returns [`AsrError::Inference`] when the filterbank fails.
pub fn fbank(samples: &[f32]) -> Result<(Vec<f32>, usize)> {
    if samples.len() < 400 {
        return Ok((Vec::new(), 0));
    }
    let fbank = kaldi_fbank_windowed(samples, true, FbankWindow::Hamming)
        .map_err(|err| AsrError::Inference(err.to_string()))?;
    Ok((fbank.data, fbank.num_frames))
}

#[cfg(test)]
mod tests {
    use super::{Cmvn, lfr};

    #[test]
    fn test_should_parse_am_mvn_vectors() {
        let text = "<Nnet>\n<Splice> 2 2\n[ 0 ]\n<AddShift> 2 2\n<LearnRateCoef> 0 [ -1.5 2 \
                    ]\n<Rescale> 2 2\n<LearnRateCoef> 0 [ 0.5 0.25 ]\n</Nnet>";
        let cmvn = Cmvn::parse(text);
        assert!(cmvn.as_ref().is_ok_and(|c| c.dim() == 2), "{cmvn:?}");
        let mut frame = [1.5_f32, 2.0];
        if let Ok(cmvn) = cmvn {
            cmvn.apply(&mut frame);
        }
        assert_eq!(frame, [0.0, 1.0]);
        assert!(Cmvn::parse("<AddShift> [ 1 ]").is_err());
    }

    #[test]
    fn test_should_stack_frames_with_edge_padding() {
        // 3 frames of 80 mels holding 0, 1, 2; m = 7, n = 6 → 1 output row of 7 frames:
        // [0, 0, 0, 0, 1, 2, 2].
        let fbank: Vec<f32> = [0.0_f32, 1.0, 2.0].iter().flat_map(|&f| [f; 80]).collect();
        let out = lfr(&fbank, 3, 7, 6);
        let firsts: Vec<f32> = out.as_chunks::<80>().0.iter().map(|c| c[0]).collect();
        assert_eq!(firsts, [0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 2.0]);
    }
}
