//! Building blocks shared by the `FunASR` models on native Apple Metal: GGUF tensor upload,
//! FP32 linear layers, layer norm, FSMN memory blocks, sinusoidal position encoding, the SAN-M
//! encoder, and the Paraformer decoder layers.
//!
//! All activations run in IEEE-754 FP32 (matching the implicit FP32 activation promotion of the
//! original MLX `embed_positions` path), preventing FP16 overflow in deep `Paraformer` layers
//! whose residual stream exceeds `65504`.

use std::sync::{Arc, OnceLock};

use half::f16;
use index_tts_metal_runtime::{
    AsrMetalOps, BufferSlice, CommandBatch, MetalBuffer, MetalContext, MetalOps, ScratchArena,
    ops::{BinaryOp, UnaryAct},
};

use super::gguf::{GgmlType, Gguf, Q8_BLOCK, TensorView};
use crate::error::{AsrError, Result};

/// Layer norm epsilon of every `FunASR` model.
const LN_EPS: f32 = 1e-5;
/// `Q8_0` block bytes: an `f16` scale and 32 signed values.
const Q8_BLOCK_BYTES: usize = 2 + Q8_BLOCK;

/// Dedicated native Apple Metal runtime for the ASR worker thread (separate command queue from
/// the TTS synthesis engine).
#[derive(Debug)]
pub struct AsrMetal {
    /// Metal device, library, and dedicated command queue.
    pub ctx: MetalContext,
    /// FP32 dense kernels (`matmul_f32` with NAX, `layernorm_f32`, `unary_act_f32`, `binary_f32`).
    pub ops: MetalOps,
    /// ASR kernels (`sdpa_full_f32`, `dw_conv1d_fsmn_f32`, `im2col_k3_f32`, `argmax_f32`, …).
    pub asr: AsrMetalOps,
}

impl AsrMetal {
    /// Returns the shared process-wide ASR Metal runtime handle.
    ///
    /// # Errors
    ///
    /// Returns [`AsrError::Inference`] if Metal device or pipeline initialization fails.
    pub fn shared() -> Result<Arc<Self>> {
        static INSTANCE: OnceLock<std::result::Result<Arc<AsrMetal>, String>> = OnceLock::new();
        let res = INSTANCE.get_or_init(|| {
            let ctx = MetalContext::new().map_err(|e| e.to_string())?;
            let ops = MetalOps::new(&ctx).map_err(|e| e.to_string())?;
            let asr = AsrMetalOps::new(&ctx).map_err(|e| e.to_string())?;
            Ok(Arc::new(Self { ctx, ops, asr }))
        });
        match res {
            Ok(rt) => Ok(Arc::clone(rt)),
            Err(msg) => Err(AsrError::Inference(msg.clone())),
        }
    }
}

/// A tensor by name as `f32` values on the host.
///
/// # Errors
///
/// Returns [`AsrError::ModelUnavailable`] when the tensor is missing or malformed.
pub fn host_f32(gguf: &Gguf, name: &str) -> Result<Vec<f32>> {
    Ok(view_to_f32(gguf.tensor(name)?))
}

/// Uploads a GGUF tensor as an FP32 Metal buffer, returning `(buffer, shape)`.
///
/// # Errors
///
/// Returns [`AsrError::ModelUnavailable`] or [`AsrError::Inference`] on failure.
pub fn buffer_f32(
    gguf: &Gguf,
    name: &str,
    rt: &AsrMetal,
) -> Result<(Arc<MetalBuffer>, Vec<usize>)> {
    let view = gguf.tensor(name)?;
    let shape = view.shape.to_vec();
    let buf = match view.kind {
        GgmlType::F32 => rt.ctx.buffer_from_bytes(view.data)?,
        GgmlType::F16 | GgmlType::Q8_0 => {
            let vals = view_to_f32(view);
            rt.ctx.buffer_from_slice(&vals)?
        }
    };
    Ok((Arc::new(buf), shape))
}

/// Converts a tensor view to `Vec<f32>` on the host.
pub fn view_to_f32(view: TensorView<'_>) -> Vec<f32> {
    match view.kind {
        GgmlType::F32 => f32s(view.data),
        GgmlType::F16 => u16s(view.data).into_iter().map(f16_to_f32).collect(),
        GgmlType::Q8_0 => dequantize_q8(view.data),
    }
}

fn f32s(data: &[u8]) -> Vec<f32> {
    data.as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

fn u16s(data: &[u8]) -> Vec<u16> {
    data.as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_le_bytes(*b))
        .collect()
}

/// IEEE 754 half → single precision.
fn f16_to_f32(bits: u16) -> f32 {
    f16::from_bits(bits).to_f32()
}

/// Splits a `Q8_0` block into its scale and values.
fn q8_block(block: &[u8; Q8_BLOCK_BYTES]) -> (f32, &[u8]) {
    let (scale, values) = block.split_at(2);
    let scale = scale
        .first_chunk::<2>()
        .map_or(0.0, |b| f16_to_f32(u16::from_le_bytes(*b)));
    (scale, values)
}

/// `Q8_0` blocks → `f32` values.
fn dequantize_q8(data: &[u8]) -> Vec<f32> {
    let blocks = data.as_chunks::<Q8_BLOCK_BYTES>().0;
    let mut out = Vec::with_capacity(blocks.len() * Q8_BLOCK);
    for block in blocks {
        let (scale, values) = q8_block(block);
        out.extend(values.iter().map(|&q| scale * f32::from(q.cast_signed())));
    }
    out
}

/// An FP32 linear layer `y = x Wᵀ + b` backed by Metal 4 NAX / `simdgroup_float8x8` GEMM.
#[derive(Debug, Clone)]
pub struct Linear {
    weight: Arc<MetalBuffer>,
    bias: Option<Arc<MetalBuffer>>,
    in_features: usize,
    out_features: usize,
}

impl Linear {
    /// Loads `{prefix}.weight` and optional `{prefix}.bias` in FP32.
    ///
    /// # Errors
    ///
    /// Returns [`AsrError::ModelUnavailable`] if tensors are missing or not 2-D.
    pub fn load(gguf: &Gguf, prefix: &str, with_bias: bool, rt: &AsrMetal) -> Result<Self> {
        let (weight, shape) = buffer_f32(gguf, &format!("{prefix}.weight"), rt)?;
        let &[out_features, in_features] = shape.as_slice() else {
            return Err(AsrError::model(
                "gguf",
                format!("`{prefix}.weight` is not a 2-D matrix (shape {shape:?})"),
            ));
        };
        let bias = if with_bias {
            let (b, _) = buffer_f32(gguf, &format!("{prefix}.bias"), rt)?;
            Some(b)
        } else {
            None
        };
        Ok(Self {
            weight,
            bias,
            in_features,
            out_features,
        })
    }

    /// Output dimension of this linear layer.
    #[must_use]
    pub const fn out_features(&self) -> usize {
        self.out_features
    }

    /// Encodes `y[rows, out] = x[rows, in] @ W^T + bias` into `batch`.
    pub fn encode(
        &self,
        rt: &AsrMetal,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        y: BufferSlice<'_>,
        rows: usize,
    ) {
        rt.ops.matmul_f32(
            batch,
            x,
            self.weight.as_slice(),
            self.bias.as_deref().map(MetalBuffer::as_slice),
            y,
            rows,
            self.in_features,
            self.out_features,
        );
    }
}

/// FP32 layer norm with learned scale and shift.
#[derive(Debug, Clone)]
pub struct LayerNorm {
    weight: Arc<MetalBuffer>,
    bias: Arc<MetalBuffer>,
    dim: usize,
}

impl LayerNorm {
    /// Loads `{prefix}.weight` and `{prefix}.bias` as FP32 buffers.
    ///
    /// # Errors
    ///
    /// Returns [`AsrError::ModelUnavailable`] if tensors are missing or not 1-D.
    pub fn load(gguf: &Gguf, prefix: &str, rt: &AsrMetal) -> Result<Self> {
        let (weight, shape) = buffer_f32(gguf, &format!("{prefix}.weight"), rt)?;
        let &[dim] = shape.as_slice() else {
            return Err(AsrError::model(
                "gguf",
                format!("`{prefix}.weight` is not 1-D (shape {shape:?})"),
            ));
        };
        let (bias, _) = buffer_f32(gguf, &format!("{prefix}.bias"), rt)?;
        Ok(Self { weight, bias, dim })
    }

    /// Normalized feature dimension.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Encodes `y = LayerNorm(x)` over FP32 `[rows, dim]`.
    pub fn encode(
        &self,
        rt: &AsrMetal,
        batch: &CommandBatch,
        x: BufferSlice<'_>,
        y: BufferSlice<'_>,
        rows: usize,
    ) {
        rt.ops.layernorm_f32(
            batch,
            x,
            Some(self.weight.as_slice()),
            Some(self.bias.as_slice()),
            y,
            rows,
            self.dim,
            LN_EPS,
        );
    }
}

/// Position-wise feed-forward `w_2(relu(w_1(x)))` in FP32.
#[derive(Debug, Clone)]
pub struct FeedForward {
    w_1: Linear,
    w_2: Linear,
}

impl FeedForward {
    /// Loads `{prefix}.w_1` and `{prefix}.w_2`.
    ///
    /// # Errors
    ///
    /// Returns [`AsrError::ModelUnavailable`] on load failure.
    pub fn load(gguf: &Gguf, prefix: &str, rt: &AsrMetal) -> Result<Self> {
        Ok(Self {
            w_1: Linear::load(gguf, &format!("{prefix}.w_1"), true, rt)?,
            w_2: Linear::load(gguf, &format!("{prefix}.w_2"), true, rt)?,
        })
    }

    /// Encodes `dst = w_2(relu(w_1(x)))`.
    ///
    /// # Errors
    ///
    /// Returns [`AsrError::Inference`] if scratch allocation overflows.
    pub fn encode(
        &self,
        rt: &AsrMetal,
        batch: &CommandBatch,
        arena: &ScratchArena,
        x: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        rows: usize,
    ) -> Result<()> {
        let mark = arena.mark();
        let mid_dim = self.w_1.out_features();
        let mid = arena.alloc_f32(rows * mid_dim)?;
        self.w_1.encode(rt, batch, x, mid, rows);
        rt.ops
            .unary_act_f32(batch, mid, mid, rows * mid_dim, UnaryAct::Relu);
        self.w_2.encode(rt, batch, mid, dst, rows);
        arena.restore(mark);
        Ok(())
    }
}

/// FP32 FSMN memory block (`x + depthwise_conv1d(x)`), symmetric (SAN-M / Paraformer) or causal
/// (FSMN-VAD).
#[derive(Debug, Clone)]
pub struct Fsmn {
    /// Depthwise kernel transposed to `[channels, kernel]` FP32.
    weight: Arc<MetalBuffer>,
    kernel: usize,
    pad_left: i32,
    channels: usize,
}

impl Fsmn {
    /// Loads a symmetric tap-major kernel (`[kernel, channels]`) in FP32.
    ///
    /// # Errors
    ///
    /// Returns [`AsrError::ModelUnavailable`] if the tensor is not 2-D.
    pub fn load(gguf: &Gguf, name: &str, rt: &AsrMetal) -> Result<Self> {
        Self::load_with_mode(gguf, name, false, rt)
    }

    /// Loads a causal tap-major kernel (`[kernel, channels]`) in FP32.
    ///
    /// # Errors
    ///
    /// Returns [`AsrError::ModelUnavailable`] if the tensor is not 2-D.
    pub fn load_causal(gguf: &Gguf, name: &str, rt: &AsrMetal) -> Result<Self> {
        Self::load_with_mode(gguf, name, true, rt)
    }

    fn load_with_mode(gguf: &Gguf, name: &str, causal: bool, rt: &AsrMetal) -> Result<Self> {
        let view = gguf.tensor(name)?;
        let &[kernel, channels] = view.shape else {
            return Err(AsrError::model(
                "gguf",
                format!("`{name}` is not a 2-D kernel"),
            ));
        };
        let vals = view_to_f32(view);
        let mut transposed = vec![0.0_f32; channels * kernel];
        for k in 0..kernel {
            for c in 0..channels {
                if let (Some(&v), Some(slot)) = (
                    vals.get(k * channels + c),
                    transposed.get_mut(c * kernel + k),
                ) {
                    *slot = v;
                }
            }
        }
        let weight = Arc::new(rt.ctx.buffer_from_slice(&transposed)?);
        let pad_left = if causal {
            i32::try_from(kernel.saturating_sub(1)).unwrap_or(0)
        } else {
            i32::try_from((kernel.saturating_sub(1)) / 2).unwrap_or(0)
        };
        Ok(Self {
            weight,
            kernel,
            pad_left,
            channels,
        })
    }

    /// Encodes `dst = mask(x + dw_conv(mask(x)))` for FP32 `[b, time, channels]`.
    ///
    /// # Errors
    ///
    /// Returns [`AsrError::Inference`] if scratch allocation overflows.
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &self,
        rt: &AsrMetal,
        batch: &CommandBatch,
        arena: &ScratchArena,
        x: BufferSlice<'_>,
        padding: Option<&Padding>,
        dst: BufferSlice<'_>,
        b: usize,
        time: usize,
    ) -> Result<()> {
        let rows = b * time;
        if let Some(pad) = padding {
            let mark = arena.mark();
            let masked = arena.alloc_f32(rows * self.channels)?;
            rt.asr
                .mask_frames_f32(batch, x, pad.mask_slice(), masked, rows, self.channels);
            rt.asr.dw_conv1d_fsmn_f32(
                batch,
                masked,
                self.weight.as_slice(),
                dst,
                b,
                time,
                self.channels,
                self.kernel,
                self.pad_left,
                true,
            );
            rt.asr
                .mask_frames_f32(batch, dst, pad.mask_slice(), dst, rows, self.channels);
            arena.restore(mark);
        } else {
            rt.asr.dw_conv1d_fsmn_f32(
                batch,
                x,
                self.weight.as_slice(),
                dst,
                b,
                time,
                self.channels,
                self.kernel,
                self.pad_left,
                true,
            );
        }
        Ok(())
    }
}

/// Valid-frame mask of a padded batch (`u8[batch * time]`: `1` on valid frames, `0` on padding),
/// shared directly by both `mask_frames_f32` and `sdpa_full_f32`.
#[derive(Debug)]
pub struct Padding {
    mask: MetalBuffer,
}

impl Padding {
    /// Uploads a `[batch, time]` byte mask for items of `lengths` frames padded to `time`.
    ///
    /// # Errors
    ///
    /// Returns [`AsrError::Inference`] on GPU allocation failure.
    pub fn new(lengths: &[usize], time: usize, rt: &AsrMetal) -> Result<Self> {
        let valid: Vec<u8> = lengths
            .iter()
            .flat_map(|&len| (0..time).map(move |t| u8::from(t < len)))
            .collect();
        let mask = rt.ctx.buffer_from_slice(&valid)?;
        Ok(Self { mask })
    }

    /// Underlying `u8` mask slice (`[batch * time]`).
    #[must_use]
    pub const fn mask_slice(&self) -> BufferSlice<'_> {
        self.mask.as_slice()
    }
}

/// SAN-M self-attention: fused `q|k|v` projection + multi-head SDPA + FSMN memory on `v`.
#[derive(Debug, Clone)]
pub struct SanmAttention {
    qkv: Linear,
    out: Linear,
    fsmn: Fsmn,
    heads: usize,
    width: usize,
}

impl SanmAttention {
    /// Loads `{prefix}.linear_q_k_v`, `{prefix}.linear_out`, and `{prefix}.fsmn_block`.
    ///
    /// # Errors
    ///
    /// Returns [`AsrError::ModelUnavailable`] on load failure.
    pub fn load(
        gguf: &Gguf,
        prefix: &str,
        heads: usize,
        width: usize,
        rt: &AsrMetal,
    ) -> Result<Self> {
        Ok(Self {
            qkv: Linear::load(gguf, &format!("{prefix}.linear_q_k_v"), true, rt)?,
            out: Linear::load(gguf, &format!("{prefix}.linear_out"), true, rt)?,
            fsmn: Fsmn::load(gguf, &format!("{prefix}.fsmn_block.weight"), rt)?,
            heads,
            width,
        })
    }

    /// Encodes SAN-M attention over FP32 `x[b, time, in]` -> `dst[b, time, width]`.
    ///
    /// # Errors
    ///
    /// Returns [`AsrError::Inference`] on scratch overflow.
    #[allow(clippy::too_many_arguments, clippy::many_single_char_names)]
    pub fn encode(
        &self,
        rt: &AsrMetal,
        batch: &CommandBatch,
        arena: &ScratchArena,
        x: BufferSlice<'_>,
        padding: Option<&Padding>,
        dst: BufferSlice<'_>,
        b: usize,
        time: usize,
    ) -> Result<()> {
        let rows = b * time;
        let head_dim = self.width / self.heads.max(1);
        #[allow(clippy::cast_precision_loss, reason = "head_dim is 128")]
        let scale = (head_dim as f32).powf(-0.5);

        let mark = arena.mark();
        let qkv_buf = arena.alloc_f32(rows * 3 * self.width)?;
        let q = arena.alloc_f32(rows * self.width)?;
        let k = arena.alloc_f32(rows * self.width)?;
        let v = arena.alloc_f32(rows * self.width)?;
        let mem = arena.alloc_f32(rows * self.width)?;
        let attn = arena.alloc_f32(rows * self.width)?;

        self.qkv.encode(rt, batch, x, qkv_buf, rows);
        rt.asr
            .split_3_f32(batch, qkv_buf, q, k, v, rows, self.width);
        self.fsmn
            .encode(rt, batch, arena, v, padding, mem, b, time)?;
        rt.asr.sdpa_full_f32(
            batch,
            q,
            k,
            v,
            padding.map(Padding::mask_slice),
            attn,
            b,
            time,
            time,
            self.heads,
            head_dim,
            scale,
        );
        self.out.encode(rt, batch, attn, dst, rows);
        rt.ops
            .binary_f32(batch, dst, mem, dst, rows * self.width, BinaryOp::Add, 1.0);
        arena.restore(mark);
        Ok(())
    }
}

/// A pre-norm SAN-M encoder layer in FP32.
#[derive(Debug, Clone)]
pub struct SanmEncoderLayer {
    norm1: LayerNorm,
    attention: SanmAttention,
    norm2: LayerNorm,
    feed_forward: FeedForward,
    residual: bool,
    width: usize,
}

impl SanmEncoderLayer {
    /// Loads the layer at `prefix` (`encoder.encoders.3`).
    ///
    /// # Errors
    ///
    /// Returns [`AsrError::ModelUnavailable`] on load failure.
    pub fn load(
        gguf: &Gguf,
        prefix: &str,
        heads: usize,
        width: usize,
        residual: bool,
        rt: &AsrMetal,
    ) -> Result<Self> {
        Ok(Self {
            norm1: LayerNorm::load(gguf, &format!("{prefix}.norm1"), rt)?,
            attention: SanmAttention::load(gguf, &format!("{prefix}.self_attn"), heads, width, rt)?,
            norm2: LayerNorm::load(gguf, &format!("{prefix}.norm2"), rt)?,
            feed_forward: FeedForward::load(gguf, &format!("{prefix}.feed_forward"), rt)?,
            residual,
            width,
        })
    }

    /// Encodes one SAN-M encoder layer: `x[b, time, in]` -> `dst[b, time, width]`.
    ///
    /// # Errors
    ///
    /// Returns [`AsrError::Inference`] on scratch overflow.
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &self,
        rt: &AsrMetal,
        batch: &CommandBatch,
        arena: &ScratchArena,
        x: BufferSlice<'_>,
        padding: Option<&Padding>,
        dst: BufferSlice<'_>,
        b: usize,
        time: usize,
    ) -> Result<()> {
        let rows = b * time;
        let mark = arena.mark();
        let n1 = arena.alloc_f32(rows * self.norm1.dim())?;
        let h = arena.alloc_f32(rows * self.width)?;
        let n2 = arena.alloc_f32(rows * self.width)?;
        let fed = arena.alloc_f32(rows * self.width)?;

        self.norm1.encode(rt, batch, x, n1, rows);
        self.attention
            .encode(rt, batch, arena, n1, padding, h, b, time)?;
        if self.residual {
            rt.ops
                .binary_f32(batch, x, h, h, rows * self.width, BinaryOp::Add, 1.0);
        }
        self.norm2.encode(rt, batch, h, n2, rows);
        self.feed_forward.encode(rt, batch, arena, n2, fed, rows)?;
        rt.ops
            .binary_f32(batch, h, fed, dst, rows * self.width, BinaryOp::Add, 1.0);
        arena.restore(mark);
        Ok(())
    }
}

/// Scales `x` (`[batch, time, dim]`) by `sqrt(width)` and adds the `FunASR` sinusoidal position
/// encoding (positions from 1, `sin` half then `cos` half) in FP32 on the host.
#[must_use]
pub fn embed_positions_f32(
    x: &[f32],
    batch: usize,
    time: usize,
    dim: usize,
    width: usize,
) -> Vec<f32> {
    let half = dim / 2;
    #[allow(clippy::cast_precision_loss, reason = "dim/2 <= 512")]
    let increment = 10_000_f64.ln() / ((half.saturating_sub(1)).max(1) as f64);
    #[allow(clippy::cast_precision_loss, reason = "width is 512")]
    let scale = (width as f32).sqrt();

    let mut pe = vec![0.0_f32; time * dim];
    for (t, row) in pe.chunks_exact_mut(dim).enumerate() {
        #[allow(clippy::cast_precision_loss, reason = "frame counts are small")]
        let position = (t + 1) as f64;
        let (sin, cos) = row.split_at_mut(half);
        for (i, (s, c)) in sin.iter_mut().zip(cos.iter_mut()).enumerate() {
            #[allow(clippy::cast_precision_loss, reason = "i < 512")]
            let angle = position * (-(i as f64) * increment).exp();
            #[allow(clippy::cast_possible_truncation, reason = "f32 precision suffices")]
            {
                *s = angle.sin() as f32;
                *c = angle.cos() as f32;
            }
        }
    }

    let mut out = vec![0.0_f32; batch * time * dim];
    for b in 0..batch {
        let base = b * time * dim;
        for idx in 0..(time * dim) {
            let v = x.get(base + idx).copied().unwrap_or(0.0);
            let p = pe.get(idx).copied().unwrap_or(0.0);
            if let Some(slot) = out.get_mut(base + idx) {
                *slot = v.mul_add(scale, p);
            }
        }
    }
    out
}

/// The SAN-M encoder: first layer widens input features (no residual), remaining layers keep
/// model width, followed by `after_norm`.
#[derive(Debug, Clone)]
pub struct SanmEncoder {
    first: SanmEncoderLayer,
    layers: Vec<SanmEncoderLayer>,
    after_norm: LayerNorm,
    width: usize,
}

impl SanmEncoder {
    /// Loads `{prefix}.encoders0.0`, `{prefix}.encoders.{0..blocks - 1}`, and
    /// `{prefix}.after_norm`.
    ///
    /// # Errors
    ///
    /// Returns [`AsrError::ModelUnavailable`] on load failure.
    pub fn load(
        gguf: &Gguf,
        prefix: &str,
        blocks: usize,
        heads: usize,
        width: usize,
        rt: &AsrMetal,
    ) -> Result<Self> {
        let layer = |name: String, residual: bool| {
            SanmEncoderLayer::load(gguf, &name, heads, width, residual, rt)
        };
        Ok(Self {
            first: layer(format!("{prefix}.encoders0.0"), false)?,
            layers: (0..blocks.saturating_sub(1))
                .map(|i| layer(format!("{prefix}.encoders.{i}"), true))
                .collect::<Result<_>>()?,
            after_norm: LayerNorm::load(gguf, &format!("{prefix}.after_norm"), rt)?,
            width,
        })
    }

    /// Model width (`512`).
    #[must_use]
    pub const fn width(&self) -> usize {
        self.width
    }

    /// Encodes already position-embedded FP32 features `x_emb[b, time, in_dim]` into
    /// `dst[b, time, width]`.
    ///
    /// # Errors
    ///
    /// Returns [`AsrError::Inference`] on scratch overflow.
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &self,
        rt: &AsrMetal,
        batch: &CommandBatch,
        arena: &ScratchArena,
        x_emb: BufferSlice<'_>,
        padding: Option<&Padding>,
        dst: BufferSlice<'_>,
        b: usize,
        time: usize,
    ) -> Result<()> {
        let rows = b * time;
        let mark = arena.mark();
        let h_a = arena.alloc_f32(rows * self.width)?;
        let h_b = arena.alloc_f32(rows * self.width)?;

        self.first
            .encode(rt, batch, arena, x_emb, padding, h_a, b, time)?;
        let mut cur_is_a = true;
        for layer in &self.layers {
            let (src, out) = if cur_is_a { (h_a, h_b) } else { (h_b, h_a) };
            layer.encode(rt, batch, arena, src, padding, out, b, time)?;
            cur_is_a = !cur_is_a;
        }
        let final_src = if cur_is_a { h_a } else { h_b };
        self.after_norm.encode(rt, batch, final_src, dst, rows);
        arena.restore(mark);
        Ok(())
    }
}

/// Paraformer decoder feed-forward: `w_2(norm(relu(w_1(x))))` (`w_2` without bias).
#[derive(Debug, Clone)]
pub struct DecoderFeedForward {
    w_1: Linear,
    norm: LayerNorm,
    w_2: Linear,
}

impl DecoderFeedForward {
    /// Loads `{prefix}.w_1`, `{prefix}.norm`, and `{prefix}.w_2`.
    ///
    /// # Errors
    ///
    /// Returns [`AsrError::ModelUnavailable`] on load failure.
    pub fn load(gguf: &Gguf, prefix: &str, rt: &AsrMetal) -> Result<Self> {
        Ok(Self {
            w_1: Linear::load(gguf, &format!("{prefix}.w_1"), true, rt)?,
            norm: LayerNorm::load(gguf, &format!("{prefix}.norm"), rt)?,
            w_2: Linear::load(gguf, &format!("{prefix}.w_2"), false, rt)?,
        })
    }

    /// Encodes `dst = w_2(norm(relu(w_1(x))))`.
    ///
    /// # Errors
    ///
    /// Returns [`AsrError::Inference`] on scratch overflow.
    pub fn encode(
        &self,
        rt: &AsrMetal,
        batch: &CommandBatch,
        arena: &ScratchArena,
        x: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        rows: usize,
    ) -> Result<()> {
        let mark = arena.mark();
        let mid_dim = self.w_1.out_features();
        let mid = arena.alloc_f32(rows * mid_dim)?;
        let normed = arena.alloc_f32(rows * mid_dim)?;
        self.w_1.encode(rt, batch, x, mid, rows);
        rt.ops
            .unary_act_f32(batch, mid, mid, rows * mid_dim, UnaryAct::Relu);
        self.norm.encode(rt, batch, mid, normed, rows);
        self.w_2.encode(rt, batch, normed, dst, rows);
        arena.restore(mark);
        Ok(())
    }
}

/// Multi-head cross-attention of decoder positions over encoder output.
#[derive(Debug, Clone)]
pub struct CrossAttention {
    q: Linear,
    kv: Linear,
    out: Linear,
    heads: usize,
    width: usize,
}

impl CrossAttention {
    /// Loads `{prefix}.linear_q`, `{prefix}.linear_k_v`, and `{prefix}.linear_out`.
    ///
    /// # Errors
    ///
    /// Returns [`AsrError::ModelUnavailable`] on load failure.
    pub fn load(
        gguf: &Gguf,
        prefix: &str,
        heads: usize,
        width: usize,
        rt: &AsrMetal,
    ) -> Result<Self> {
        Ok(Self {
            q: Linear::load(gguf, &format!("{prefix}.linear_q"), true, rt)?,
            kv: Linear::load(gguf, &format!("{prefix}.linear_k_v"), true, rt)?,
            out: Linear::load(gguf, &format!("{prefix}.linear_out"), true, rt)?,
            heads,
            width,
        })
    }

    /// Encodes cross-attention from `x[b, tokens, width]` over `memory[b, frames, width]`.
    ///
    /// # Errors
    ///
    /// Returns [`AsrError::Inference`] on scratch overflow.
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &self,
        rt: &AsrMetal,
        batch: &CommandBatch,
        arena: &ScratchArena,
        x: BufferSlice<'_>,
        memory: BufferSlice<'_>,
        frames_pad: Option<&Padding>,
        dst: BufferSlice<'_>,
        b: usize,
        tokens: usize,
        frames: usize,
    ) -> Result<()> {
        let q_rows = b * tokens;
        let kv_rows = b * frames;
        let head_dim = self.width / self.heads.max(1);
        #[allow(clippy::cast_precision_loss, reason = "head_dim is 128")]
        let scale = (head_dim as f32).powf(-0.5);

        let mark = arena.mark();
        let kv_buf = arena.alloc_f32(kv_rows * 2 * self.width)?;
        let k = arena.alloc_f32(kv_rows * self.width)?;
        let v = arena.alloc_f32(kv_rows * self.width)?;
        let q_buf = arena.alloc_f32(q_rows * self.width)?;
        let attn = arena.alloc_f32(q_rows * self.width)?;

        self.kv.encode(rt, batch, memory, kv_buf, kv_rows);
        rt.asr.split_2_f32(batch, kv_buf, k, v, kv_rows, self.width);
        self.q.encode(rt, batch, x, q_buf, q_rows);
        rt.asr.sdpa_full_f32(
            batch,
            q_buf,
            k,
            v,
            frames_pad.map(Padding::mask_slice),
            attn,
            b,
            tokens,
            frames,
            self.heads,
            head_dim,
            scale,
        );
        self.out.encode(rt, batch, attn, dst, q_rows);
        arena.restore(mark);
        Ok(())
    }
}

/// A Paraformer decoder layer: feed-forward, optional FSMN memory, optional cross-attention.
#[derive(Debug, Clone)]
pub struct ParaformerDecoderLayer {
    norm1: LayerNorm,
    feed_forward: DecoderFeedForward,
    memory: Option<(LayerNorm, Fsmn)>,
    source: Option<(LayerNorm, CrossAttention)>,
    width: usize,
}

impl ParaformerDecoderLayer {
    /// Loads a full layer (`decoder.decoders.3`).
    ///
    /// # Errors
    ///
    /// Returns [`AsrError::ModelUnavailable`] on load failure.
    pub fn load(
        gguf: &Gguf,
        prefix: &str,
        heads: usize,
        width: usize,
        rt: &AsrMetal,
    ) -> Result<Self> {
        Ok(Self {
            norm1: LayerNorm::load(gguf, &format!("{prefix}.norm1"), rt)?,
            feed_forward: DecoderFeedForward::load(gguf, &format!("{prefix}.feed_forward"), rt)?,
            memory: Some((
                LayerNorm::load(gguf, &format!("{prefix}.norm2"), rt)?,
                Fsmn::load(gguf, &format!("{prefix}.self_attn.fsmn_block.weight"), rt)?,
            )),
            source: Some((
                LayerNorm::load(gguf, &format!("{prefix}.norm3"), rt)?,
                CrossAttention::load(gguf, &format!("{prefix}.src_attn"), heads, width, rt)?,
            )),
            width,
        })
    }

    /// Loads a feed-forward-only layer (`decoder.decoders3.0`).
    ///
    /// # Errors
    ///
    /// Returns [`AsrError::ModelUnavailable`] on load failure.
    pub fn load_feed_forward(
        gguf: &Gguf,
        prefix: &str,
        width: usize,
        rt: &AsrMetal,
    ) -> Result<Self> {
        Ok(Self {
            norm1: LayerNorm::load(gguf, &format!("{prefix}.norm1"), rt)?,
            feed_forward: DecoderFeedForward::load(gguf, &format!("{prefix}.feed_forward"), rt)?,
            memory: None,
            source: None,
            width,
        })
    }

    /// Encodes one Paraformer decoder layer: `x[b, tokens, width]` -> `dst[b, tokens, width]`.
    ///
    /// # Errors
    ///
    /// Returns [`AsrError::Inference`] on scratch overflow.
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &self,
        rt: &AsrMetal,
        batch: &CommandBatch,
        arena: &ScratchArena,
        x: BufferSlice<'_>,
        encoded: BufferSlice<'_>,
        tokens_pad: Option<&Padding>,
        frames_pad: Option<&Padding>,
        dst: BufferSlice<'_>,
        b: usize,
        tokens: usize,
        frames: usize,
    ) -> Result<()> {
        let rows = b * tokens;
        let mark = arena.mark();
        let n1 = arena.alloc_f32(rows * self.width)?;
        self.norm1.encode(rt, batch, x, n1, rows);

        if self.memory.is_none() && self.source.is_none() {
            self.feed_forward.encode(rt, batch, arena, n1, dst, rows)?;
            arena.restore(mark);
            return Ok(());
        }

        let fed = arena.alloc_f32(rows * self.width)?;
        self.feed_forward.encode(rt, batch, arena, n1, fed, rows)?;

        let h = if let Some((norm2, fsmn)) = &self.memory {
            let n2 = arena.alloc_f32(rows * self.width)?;
            let mem = arena.alloc_f32(rows * self.width)?;
            norm2.encode(rt, batch, fed, n2, rows);
            fsmn.encode(rt, batch, arena, n2, tokens_pad, mem, b, tokens)?;
            rt.ops
                .binary_f32(batch, x, mem, mem, rows * self.width, BinaryOp::Add, 1.0);
            mem
        } else {
            fed
        };

        if let Some((norm3, attention)) = &self.source {
            let n3 = arena.alloc_f32(rows * self.width)?;
            let att = arena.alloc_f32(rows * self.width)?;
            norm3.encode(rt, batch, h, n3, rows);
            attention.encode(
                rt, batch, arena, n3, encoded, frames_pad, att, b, tokens, frames,
            )?;
            rt.ops
                .binary_f32(batch, h, att, dst, rows * self.width, BinaryOp::Add, 1.0);
        } else {
            rt.ops
                .affine_scalar_f32(batch, h, dst, rows * self.width, 1.0, 0.0);
        }
        arena.restore(mark);
        Ok(())
    }
}
