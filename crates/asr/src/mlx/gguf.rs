//! A reader for GGUF files (version 2 and 3): metadata and `F32` / `F16` / `Q8_0` tensors.
//!
//! The whole file is read into memory once; tensors are views into it. Every count, length and
//! offset is checked against the file before use, so a truncated or hostile file is an error,
//! never a panic.

use std::{collections::HashMap, fs, path::Path};

use crate::error::{AsrError, Result};

const MAGIC: &[u8; 4] = b"GGUF";
/// Largest number of tensors or metadata entries accepted.
const MAX_ENTRIES: u64 = 1 << 16;
/// Largest string accepted (the vocabularies hold short pieces; keys are short).
const MAX_STRING_BYTES: u64 = 1 << 16;
/// Largest array accepted (a vocabulary of a few tens of thousands of pieces).
const MAX_ARRAY_LEN: u64 = 1 << 20;
/// Default data alignment (`general.alignment`).
const DEFAULT_ALIGNMENT: u64 = 32;
/// Elements per `Q8_0` block.
pub const Q8_BLOCK: usize = 32;
/// Bytes per `Q8_0` block: an `f16` scale and 32 signed bytes.
const Q8_BLOCK_BYTES: usize = 34;

/// Element type of a tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlType {
    /// 32-bit float.
    F32,
    /// 16-bit float.
    F16,
    /// Blocks of 32 signed bytes sharing an `f16` scale.
    Q8_0,
}

impl GgmlType {
    fn from_id(id: u32) -> Option<Self> {
        match id {
            0 => Some(Self::F32),
            1 => Some(Self::F16),
            8 => Some(Self::Q8_0),
            _ => None,
        }
    }

    /// Bytes holding `elements` values (a multiple of the block size for `Q8_0`).
    fn bytes(self, elements: usize) -> Option<usize> {
        match self {
            Self::F32 => elements.checked_mul(4),
            Self::F16 => elements.checked_mul(2),
            Self::Q8_0 => elements
                .is_multiple_of(Q8_BLOCK)
                .then(|| (elements / Q8_BLOCK).checked_mul(Q8_BLOCK_BYTES))
                .flatten(),
        }
    }
}

/// A metadata value.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    /// Any unsigned or signed integer.
    Int(i64),
    /// `f32` or `f64`.
    Float(f64),
    /// Boolean.
    Bool(bool),
    /// UTF-8 string.
    Str(String),
    /// Array of values.
    Array(Vec<Value>),
}

/// A tensor of the file: name, shape (outermost first, as in `PyTorch`), type and bytes.
#[derive(Debug, Clone, Copy)]
pub struct TensorView<'a> {
    /// Shape, outermost dimension first.
    pub shape: &'a [usize],
    /// Element type.
    pub kind: GgmlType,
    /// Raw little-endian data.
    pub data: &'a [u8],
}

#[derive(Debug, Clone)]
struct TensorInfo {
    shape: Vec<usize>,
    kind: GgmlType,
    offset: usize,
    bytes: usize,
}

/// A parsed GGUF file.
#[derive(Debug)]
pub struct Gguf {
    bytes: Vec<u8>,
    metadata: HashMap<String, Value>,
    tensors: HashMap<String, TensorInfo>,
}

impl Gguf {
    /// Reads and parses `path`.
    ///
    /// # Errors
    ///
    /// Returns [`AsrError::ModelUnavailable`] when the file cannot be read or is not a valid
    /// GGUF file with supported tensor types.
    #[allow(
        clippy::disallowed_methods,
        reason = "models load on the recognizer worker thread, outside the async runtime"
    )]
    pub fn open(path: &Path) -> Result<Self> {
        let bytes = fs::read(path).map_err(|err| {
            AsrError::model("gguf", format!("cannot read `{}`: {err}", path.display()))
        })?;
        Self::parse(bytes)
            .map_err(|message| AsrError::model("gguf", format!("`{}`: {message}", path.display())))
    }

    fn parse(bytes: Vec<u8>) -> std::result::Result<Self, String> {
        let mut cursor = Cursor {
            bytes: &bytes,
            at: 0,
        };
        if cursor.take(4)? != MAGIC {
            return Err("not a GGUF file".to_owned());
        }
        let version = cursor.u32()?;
        if !(2..=3).contains(&version) {
            return Err(format!("unsupported GGUF version {version}"));
        }
        let tensor_count = cursor.count()?;
        let kv_count = cursor.count()?;
        let mut metadata = HashMap::new();
        for _ in 0..kv_count {
            let key = cursor.string()?;
            let kind = cursor.u32()?;
            let value = cursor.value(kind, 0)?;
            metadata.insert(key, value);
        }
        let mut infos = Vec::new();
        for _ in 0..tensor_count {
            let name = cursor.string()?;
            let dims = cursor.u32()?;
            if dims == 0 || dims > 4 {
                return Err(format!("tensor `{name}` has {dims} dimensions"));
            }
            let mut shape = Vec::new();
            for _ in 0..dims {
                shape.push(to_usize(cursor.u64()?)?);
            }
            shape.reverse();
            let type_id = cursor.u32()?;
            let kind = GgmlType::from_id(type_id)
                .ok_or_else(|| format!("tensor `{name}` has unsupported type {type_id}"))?;
            let elements = shape
                .iter()
                .try_fold(1_usize, |n, &d| n.checked_mul(d))
                .ok_or_else(|| format!("tensor `{name}` is too large"))?;
            let bytes = kind
                .bytes(elements)
                .ok_or_else(|| format!("tensor `{name}` has an invalid size"))?;
            let offset = to_usize(cursor.u64()?)?;
            infos.push((
                name,
                TensorInfo {
                    shape,
                    kind,
                    offset,
                    bytes,
                },
            ));
        }
        let alignment = match metadata.get("general.alignment") {
            Some(Value::Int(a)) if *a > 0 => u64::try_from(*a).unwrap_or(DEFAULT_ALIGNMENT),
            _ => DEFAULT_ALIGNMENT,
        };
        let alignment = to_usize(alignment)?;
        let data_start = cursor.at.div_ceil(alignment).saturating_mul(alignment);
        let mut tensors = HashMap::with_capacity(infos.len());
        for (name, mut info) in infos {
            let start = data_start
                .checked_add(info.offset)
                .filter(|start| {
                    start
                        .checked_add(info.bytes)
                        .is_some_and(|end| end <= bytes.len())
                })
                .ok_or_else(|| format!("tensor `{name}` lies outside the file"))?;
            info.offset = start;
            tensors.insert(name, info);
        }
        Ok(Self {
            bytes,
            metadata,
            tensors,
        })
    }

    /// An unsigned integer metadata value.
    ///
    /// # Errors
    ///
    /// Returns [`AsrError::ModelUnavailable`] when the key is missing or not a non-negative
    /// integer.
    pub fn usize(&self, key: &str) -> Result<usize> {
        match self.metadata.get(key) {
            Some(Value::Int(v)) => usize::try_from(*v).ok(),
            _ => None,
        }
        .ok_or_else(|| AsrError::model("gguf", format!("metadata `{key}` is missing")))
    }

    /// A model dimension (an unsigned integer that fits `i32`, as MLX shapes take).
    ///
    /// # Errors
    ///
    /// Returns [`AsrError::ModelUnavailable`] when the key is missing or out of range.
    pub fn dim(&self, key: &str) -> Result<i32> {
        i32::try_from(self.usize(key)?)
            .map_err(|_| AsrError::model("gguf", format!("metadata `{key}` is too large")))
    }

    /// A floating-point metadata value.
    ///
    /// # Errors
    ///
    /// Returns [`AsrError::ModelUnavailable`] when the key is missing or not a number.
    pub fn float(&self, key: &str) -> Result<f64> {
        match self.metadata.get(key) {
            Some(Value::Float(v)) => Some(*v),
            #[allow(clippy::cast_precision_loss, reason = "metadata integers are small")]
            Some(Value::Int(v)) => Some(*v as f64),
            _ => None,
        }
        .ok_or_else(|| AsrError::model("gguf", format!("metadata `{key}` is missing")))
    }

    /// A string-array metadata value (a vocabulary).
    ///
    /// # Errors
    ///
    /// Returns [`AsrError::ModelUnavailable`] when the key is missing or not an array of
    /// strings.
    pub fn strings(&self, key: &str) -> Result<Vec<String>> {
        let missing = || AsrError::model("gguf", format!("metadata `{key}` is not a string list"));
        let Some(Value::Array(items)) = self.metadata.get(key) else {
            return Err(missing());
        };
        items
            .iter()
            .map(|item| match item {
                Value::Str(s) => Ok(s.clone()),
                _ => Err(missing()),
            })
            .collect()
    }

    /// A tensor by name.
    ///
    /// # Errors
    ///
    /// Returns [`AsrError::ModelUnavailable`] when the file has no such tensor.
    pub fn tensor(&self, name: &str) -> Result<TensorView<'_>> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| AsrError::model("gguf", format!("tensor `{name}` is missing")))?;
        let data = self
            .bytes
            .get(info.offset..info.offset + info.bytes)
            .ok_or_else(|| AsrError::model("gguf", format!("tensor `{name}` is truncated")))?;
        Ok(TensorView {
            shape: &info.shape,
            kind: info.kind,
            data,
        })
    }
}

fn to_usize(value: u64) -> std::result::Result<usize, String> {
    usize::try_from(value).map_err(|_| format!("value {value} does not fit in memory"))
}

struct Cursor<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> std::result::Result<&'a [u8], String> {
        let end = self.at.checked_add(n).ok_or("offset overflow")?;
        let slice = self
            .bytes
            .get(self.at..end)
            .ok_or_else(|| format!("unexpected end of file at byte {}", self.at))?;
        self.at = end;
        Ok(slice)
    }

    fn array<const N: usize>(&mut self) -> std::result::Result<[u8; N], String> {
        let mut out = [0_u8; N];
        out.copy_from_slice(self.take(N)?);
        Ok(out)
    }

    fn u32(&mut self) -> std::result::Result<u32, String> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    fn u64(&mut self) -> std::result::Result<u64, String> {
        Ok(u64::from_le_bytes(self.array()?))
    }

    fn count(&mut self) -> std::result::Result<u64, String> {
        let n = self.u64()?;
        if n > MAX_ENTRIES {
            return Err(format!(
                "{n} entries is more than the {MAX_ENTRIES} accepted"
            ));
        }
        Ok(n)
    }

    fn string(&mut self) -> std::result::Result<String, String> {
        let len = self.u64()?;
        if len > MAX_STRING_BYTES {
            return Err(format!("a {len}-byte string is too long"));
        }
        let raw = self.take(to_usize(len)?)?;
        String::from_utf8(raw.to_vec()).map_err(|_| "a string is not UTF-8".to_owned())
    }

    fn value(&mut self, kind: u32, depth: u8) -> std::result::Result<Value, String> {
        Ok(match kind {
            0 => Value::Int(i64::from(self.array::<1>()?[0])),
            1 => Value::Int(i64::from(i8::from_le_bytes(self.array()?))),
            2 => Value::Int(i64::from(u16::from_le_bytes(self.array()?))),
            3 => Value::Int(i64::from(i16::from_le_bytes(self.array()?))),
            4 => Value::Int(i64::from(self.u32()?)),
            5 => Value::Int(i64::from(i32::from_le_bytes(self.array()?))),
            6 => Value::Float(f64::from(f32::from_le_bytes(self.array()?))),
            7 => Value::Bool(self.array::<1>()?[0] != 0),
            8 => Value::Str(self.string()?),
            9 => {
                if depth > 0 {
                    return Err("nested metadata arrays are not supported".to_owned());
                }
                let item_kind = self.u32()?;
                let len = self.u64()?;
                if len > MAX_ARRAY_LEN {
                    return Err(format!("a {len}-item array is too long"));
                }
                let mut items = Vec::with_capacity(to_usize(len)?.min(1 << 16));
                for _ in 0..len {
                    items.push(self.value(item_kind, depth + 1)?);
                }
                Value::Array(items)
            }
            10 => Value::Int(i64::try_from(self.u64()?).map_err(|_| "u64 out of range")?),
            11 => Value::Int(i64::from_le_bytes(self.array()?)),
            12 => Value::Float(f64::from_le_bytes(self.array()?)),
            other => return Err(format!("unknown metadata type {other}")),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{GgmlType, Gguf};

    fn string(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    /// A GGUF file with `n.count = 7`, `n.vocab = [a, b]` and one `[2, 3]` F32 tensor.
    fn sample(truncate: usize) -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        out.extend_from_slice(&3_u32.to_le_bytes());
        out.extend_from_slice(&1_u64.to_le_bytes());
        out.extend_from_slice(&2_u64.to_le_bytes());
        string(&mut out, "n.count");
        out.extend_from_slice(&4_u32.to_le_bytes());
        out.extend_from_slice(&7_u32.to_le_bytes());
        string(&mut out, "n.vocab");
        out.extend_from_slice(&9_u32.to_le_bytes());
        out.extend_from_slice(&8_u32.to_le_bytes());
        out.extend_from_slice(&2_u64.to_le_bytes());
        string(&mut out, "a");
        string(&mut out, "b");
        string(&mut out, "w");
        out.extend_from_slice(&2_u32.to_le_bytes());
        out.extend_from_slice(&3_u64.to_le_bytes());
        out.extend_from_slice(&2_u64.to_le_bytes());
        out.extend_from_slice(&0_u32.to_le_bytes());
        out.extend_from_slice(&0_u64.to_le_bytes());
        while !out.len().is_multiple_of(32) {
            out.push(0);
        }
        for v in 0..6_u8 {
            out.extend_from_slice(&f32::from(v).to_le_bytes());
        }
        out.truncate(out.len() - truncate);
        out
    }

    #[test]
    fn test_should_parse_metadata_and_tensors() {
        let gguf = Gguf::parse(sample(0));
        assert!(gguf.is_ok(), "{:?}", gguf.err());
        let Ok(gguf) = gguf else { return };
        assert_eq!(gguf.usize("n.count").ok(), Some(7));
        assert_eq!(
            gguf.strings("n.vocab").ok(),
            Some(vec!["a".to_owned(), "b".to_owned()])
        );
        assert!(gguf.usize("missing").is_err());
        let w = gguf.tensor("w");
        assert!(
            w.as_ref()
                .is_ok_and(|w| w.shape == [2, 3] && w.kind == GgmlType::F32)
        );
        assert!(w.is_ok_and(|w| w.data.len() == 24));
    }

    #[test]
    fn test_should_reject_truncated_and_foreign_files() {
        assert!(Gguf::parse(sample(4)).is_err());
        assert!(Gguf::parse(b"GGML".to_vec()).is_err());
        assert!(Gguf::parse(Vec::new()).is_err());
    }
}
