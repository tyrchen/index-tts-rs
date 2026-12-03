//! Building blocks shared by the `FunASR` models: weights from GGUF tensors, linear layers
//! (dense `float16` or 8-bit), layer norm, the sinusoidal position encoding, and the SAN-M
//! encoder layer (self-attention plus an FSMN memory block).

use half::f16;
use mlx_rs::{
    Array, Dtype,
    fast::{layer_norm, scaled_dot_product_attention},
    nn::relu,
    ops::{concatenate, conv1d, quantized_matmul},
};

use super::gguf::{GgmlType, Gguf, Q8_BLOCK, TensorView};
use crate::error::{AsrError, Result};

/// Layer norm epsilon of every `FunASR` model.
const LN_EPS: f32 = 1e-5;
/// Bits per quantized weight.
const Q8_BITS: i32 = 8;

/// Element type activations and weights are computed in.
pub const COMPUTE_DTYPE: Dtype = Dtype::Float16;

/// Converts a tensor to an MLX array of `dtype` (`Q8_0` tensors are dequantized).
///
/// # Errors
///
/// Returns [`AsrError::ModelUnavailable`] for a malformed tensor.
pub fn array(view: TensorView<'_>, dtype: Dtype) -> Result<Array> {
    let shape = shape_i32(view.shape)?;
    let raw = match view.kind {
        GgmlType::F32 => Array::from_slice(&f32s(view.data), &shape),
        GgmlType::F16 => Array::from_slice(&u16s(view.data), &shape).view::<f16>()?,
        GgmlType::Q8_0 => Array::from_slice(&dequantize_q8(view.data), &shape),
    };
    Ok(raw.as_dtype(dtype)?)
}

/// A tensor by name, as an MLX array of `dtype`.
pub fn tensor(gguf: &Gguf, name: &str, dtype: Dtype) -> Result<Array> {
    array(gguf.tensor(name)?, dtype)
}

fn shape_i32(shape: &[usize]) -> Result<Vec<i32>> {
    shape
        .iter()
        .map(|&d| i32::try_from(d))
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|_| AsrError::model("gguf", "a tensor dimension is too large"))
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
    let sign = u32::from(bits >> 15) << 31;
    let exponent = u32::from((bits >> 10) & 0x1f);
    let mantissa = u32::from(bits & 0x3ff);
    let value = match (exponent, mantissa) {
        (0, 0) => sign,
        (0, m) => {
            // Subnormal: normalize the mantissa.
            let shift = m.leading_zeros() - 21;
            sign | ((113 - shift) << 23) | ((m << (shift + 1)) & 0x3ff) << 13
        }
        (0x1f, m) => sign | 0x7f80_0000 | (m << 13),
        (e, m) => sign | ((e + 112) << 23) | (m << 13),
    };
    f32::from_bits(value)
}

/// `Q8_0` block bytes: an `f16` scale and 32 signed values.
const Q8_BLOCK_BYTES: usize = 2 + Q8_BLOCK;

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

/// `Q8_0` blocks → MLX affine 8-bit weights (`w = scale * u + bias` with `u = q + 128`,
/// `bias = -128 * scale`, group size 32): packed values, scales, biases.
fn pack_q8(data: &[u8], rows: usize, cols: usize) -> Result<(Array, Array, Array)> {
    let groups = cols / Q8_BLOCK;
    let mut packed = Vec::with_capacity(rows * cols / 4);
    let mut scales = Vec::with_capacity(rows * groups);
    for block in data.as_chunks::<Q8_BLOCK_BYTES>().0 {
        let (scale, values) = q8_block(block);
        scales.push(scale);
        for quad in values.as_chunks::<4>().0 {
            packed.push(u32::from_le_bytes(quad.map(|q| q ^ 0x80)));
        }
    }
    let dim = |n: usize, what: &str| {
        i32::try_from(n).map_err(|_| AsrError::model("gguf", format!("too many {what}")))
    };
    let (r, g, c4) = (
        dim(rows, "rows")?,
        dim(groups, "groups")?,
        dim(cols / 4, "columns")?,
    );
    let scales = Array::from_slice(&scales, &[r, g]).as_dtype(COMPUTE_DTYPE)?;
    let biases = scales.multiply(Array::from_f32(-128.0))?;
    Ok((Array::from_slice(&packed, &[r, c4]), scales, biases))
}

/// A linear layer `y = x Wᵀ + b`.
#[derive(Debug, Clone)]
pub enum Linear {
    /// Dense weights `[out, in]`.
    Dense {
        /// Weight `[out, in]`.
        weight: Array,
        /// Bias `[out]`.
        bias: Option<Array>,
    },
    /// 8-bit weights, group size 32.
    Quantized {
        /// Packed values `[out, in / 4]`.
        weight: Array,
        /// Scales `[out, in / 32]`.
        scales: Array,
        /// Biases `[out, in / 32]`.
        biases: Array,
        /// Bias `[out]`.
        bias: Option<Array>,
    },
}

impl Linear {
    /// Loads `{prefix}.weight` and, when `with_bias`, `{prefix}.bias`.
    pub fn load(gguf: &Gguf, prefix: &str, with_bias: bool) -> Result<Self> {
        let bias = if with_bias {
            Some(tensor(gguf, &format!("{prefix}.bias"), COMPUTE_DTYPE)?)
        } else {
            None
        };
        let view = gguf.tensor(&format!("{prefix}.weight"))?;
        match (view.kind, view.shape) {
            (GgmlType::Q8_0, &[rows, cols]) if cols % Q8_BLOCK == 0 => {
                let (weight, scales, biases) = pack_q8(view.data, rows, cols)?;
                Ok(Self::Quantized {
                    weight,
                    scales,
                    biases,
                    bias,
                })
            }
            _ => Ok(Self::Dense {
                weight: array(view, COMPUTE_DTYPE)?,
                bias,
            }),
        }
    }

    /// Applies the layer to `x` `[.., in]`.
    pub fn forward(&self, x: &Array) -> Result<Array> {
        let (y, bias) = match self {
            Self::Dense { weight, bias } => (x.matmul(weight.t())?, bias),
            Self::Quantized {
                weight,
                scales,
                biases,
                bias,
            } => (
                quantized_matmul(x, weight, scales, biases, true, 32, Q8_BITS)?,
                bias,
            ),
        };
        Ok(match bias {
            Some(b) => y.add(b)?,
            None => y,
        })
    }
}

/// Layer norm with learned scale and shift.
#[derive(Debug, Clone)]
pub struct LayerNorm {
    weight: Array,
    bias: Array,
}

impl LayerNorm {
    /// Loads `{prefix}.weight` and `{prefix}.bias`.
    pub fn load(gguf: &Gguf, prefix: &str) -> Result<Self> {
        Ok(Self {
            weight: tensor(gguf, &format!("{prefix}.weight"), COMPUTE_DTYPE)?,
            bias: tensor(gguf, &format!("{prefix}.bias"), COMPUTE_DTYPE)?,
        })
    }

    /// Normalizes the last axis of `x`.
    pub fn forward(&self, x: &Array) -> Result<Array> {
        Ok(layer_norm(x, &self.weight, &self.bias, LN_EPS)?)
    }
}

/// Position-wise feed-forward `w_2(relu(w_1(x)))`.
#[derive(Debug, Clone)]
pub struct FeedForward {
    w_1: Linear,
    w_2: Linear,
}

impl FeedForward {
    /// Loads `{prefix}.w_1` and `{prefix}.w_2`.
    pub fn load(gguf: &Gguf, prefix: &str) -> Result<Self> {
        Ok(Self {
            w_1: Linear::load(gguf, &format!("{prefix}.w_1"), true)?,
            w_2: Linear::load(gguf, &format!("{prefix}.w_2"), true)?,
        })
    }

    /// Applies the block.
    pub fn forward(&self, x: &Array) -> Result<Array> {
        self.w_2.forward(&relu(self.w_1.forward(x)?)?)
    }
}

/// FSMN memory block: a depthwise 1-D convolution over time plus its input, with
/// `(kernel - 1) / 2` frames of padding on each side.
#[derive(Debug, Clone)]
pub struct Fsmn {
    /// Depthwise kernel `[channels, kernel, 1]`.
    weight: Array,
    padding: i32,
    channels: i32,
}

impl Fsmn {
    /// Loads a kernel stored tap-major (`[kernel, channels]`).
    pub fn load(gguf: &Gguf, name: &str) -> Result<Self> {
        let weight = tensor(gguf, name, COMPUTE_DTYPE)?;
        let [kernel, channels] = weight.shape() else {
            return Err(AsrError::model(
                "gguf",
                format!("`{name}` is not a 2-D kernel"),
            ));
        };
        let (kernel, channels) = (*kernel, *channels);
        Ok(Self {
            weight: weight.t().reshape(&[channels, kernel, 1])?,
            padding: (kernel - 1) / 2,
            channels,
        })
    }

    /// `x + conv(x)` for `x` `[batch, time, channels]`.
    pub fn forward(&self, x: &Array) -> Result<Array> {
        let memory = conv1d(x, &self.weight, 1, self.padding, 1, self.channels)?;
        Ok(memory.add(x)?)
    }
}

/// SAN-M self-attention: multi-head attention over a fused `q|k|v` projection plus an FSMN
/// memory block on `v`.
#[derive(Debug, Clone)]
pub struct SanmAttention {
    qkv: Linear,
    out: Linear,
    fsmn: Fsmn,
    heads: i32,
    width: i32,
}

impl SanmAttention {
    /// Loads `{prefix}.linear_q_k_v`, `{prefix}.linear_out` and `{prefix}.fsmn_block`.
    pub fn load(gguf: &Gguf, prefix: &str, heads: i32, width: i32) -> Result<Self> {
        Ok(Self {
            qkv: Linear::load(gguf, &format!("{prefix}.linear_q_k_v"), true)?,
            out: Linear::load(gguf, &format!("{prefix}.linear_out"), true)?,
            fsmn: Fsmn::load(gguf, &format!("{prefix}.fsmn_block.weight"))?,
            heads,
            width,
        })
    }

    /// Attends over `x` `[batch, time, in]`, returning `[batch, time, width]`.
    pub fn forward(&self, x: &Array) -> Result<Array> {
        let &[batch, time, ..] = x.shape() else {
            return Err(AsrError::Inference(
                "attention input is not [batch, time, dim]".to_owned(),
            ));
        };
        let head_dim = self.width / self.heads;
        let qkv = self.qkv.forward(x)?.split_equal(3, -1)?;
        let [q, k, v] = qkv.as_slice() else {
            return Err(AsrError::Inference("q|k|v split".to_owned()));
        };
        let memory = self.fsmn.forward(v)?;
        let heads = |a: &Array| -> Result<Array> {
            Ok(a.reshape(&[batch, time, self.heads, head_dim])?
                .transpose_axes(&[0, 2, 1, 3])?)
        };
        #[allow(clippy::cast_precision_loss, reason = "head_dim is 128")]
        let scale = (head_dim as f32).powf(-0.5);
        let attended =
            scaled_dot_product_attention(heads(q)?, heads(k)?, heads(v)?, scale, None, None)?
                .transpose_axes(&[0, 2, 1, 3])?
                .reshape(&[batch, time, self.width])?;
        Ok(self.out.forward(&attended)?.add(&memory)?)
    }
}

/// A pre-norm SAN-M encoder layer.
#[derive(Debug, Clone)]
pub struct SanmEncoderLayer {
    norm1: LayerNorm,
    attention: SanmAttention,
    norm2: LayerNorm,
    feed_forward: FeedForward,
    /// Whether the attention output is added to the input (input and output widths match).
    residual: bool,
}

impl SanmEncoderLayer {
    /// Loads the layer at `prefix` (`encoder.encoders.3`).
    pub fn load(gguf: &Gguf, prefix: &str, heads: i32, width: i32, residual: bool) -> Result<Self> {
        Ok(Self {
            norm1: LayerNorm::load(gguf, &format!("{prefix}.norm1"))?,
            attention: SanmAttention::load(gguf, &format!("{prefix}.self_attn"), heads, width)?,
            norm2: LayerNorm::load(gguf, &format!("{prefix}.norm2"))?,
            feed_forward: FeedForward::load(gguf, &format!("{prefix}.feed_forward"))?,
            residual,
        })
    }

    /// Applies the layer to `x` `[batch, time, in]`.
    pub fn forward(&self, x: &Array) -> Result<Array> {
        let attended = self.attention.forward(&self.norm1.forward(x)?)?;
        let x = if self.residual {
            x.add(&attended)?
        } else {
            attended
        };
        let fed = self.feed_forward.forward(&self.norm2.forward(&x)?)?;
        Ok(x.add(&fed)?)
    }
}

/// Scales `x` `[batch, time, dim]` by `sqrt(width)` and adds the `FunASR` sinusoidal position
/// encoding (positions from 1, `sin` half then `cos` half).
pub fn embed_positions(x: &Array, width: i32) -> Result<Array> {
    let &[_, time, dim] = x.shape() else {
        return Err(AsrError::Inference(
            "encoder input is not [batch, time, dim]".to_owned(),
        ));
    };
    let half = dim / 2;
    let increment = 10_000_f64.ln() / f64::from(half - 1);
    let mut table = vec![0.0_f32; usize::try_from(time * dim).unwrap_or(0)];
    for (t, row) in table
        .chunks_exact_mut(usize::try_from(dim).unwrap_or(1))
        .enumerate()
    {
        #[allow(clippy::cast_precision_loss, reason = "frame counts are small")]
        let position = (t + 1) as f64;
        let (sin, cos) = row.split_at_mut(usize::try_from(half).unwrap_or(0));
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
    #[allow(clippy::cast_precision_loss, reason = "width is 512")]
    let scaled = x.multiply(Array::from_f32((width as f32).sqrt()))?;
    let table = Array::from_slice(&table, &[1, time, dim]).as_dtype(x.dtype())?;
    Ok(scaled.add(&table)?)
}

/// Joins arrays along the time axis.
pub fn concat_time(parts: &[Array]) -> Result<Array> {
    Ok(concatenate(parts, 1)?)
}
