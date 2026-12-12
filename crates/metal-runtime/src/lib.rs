//! Zero-MLX native Apple Metal 2/3/4 AOT compute runtime for `index-tts-rs` (`clade:DES-437`).
//!
//! This crate isolates all `objc2-metal` FFI and unified-memory pointer operations behind a safe,
//! bounds-checked Rust API so `index-tts-rs-core`, `index-tts-rs-asr`, `index-tts-rs-service`, and
//! `index-tts-rs-cli` remain `#![forbid(unsafe_code)]`.
#![allow(unsafe_code)]

pub mod asr_ops;
pub mod audio_ops;
pub mod context;
pub mod loader;
pub mod ops;

use thiserror::Error;

/// Legacy-compatible AOT-compiled Apple Metal 2.4/3.0 shader library (`itts_metal2.metallib`),
/// targeting macOS 12.0+ with `simdgroup_matrix` FP32/FP16 GEMM/QMM.
pub const EMBEDDED_METALLIB_METAL2: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/itts_metal2.metallib"));

/// Portable AOT-compiled Apple Metal 3.1/3.2 shader library (`itts_metal3.metallib`),
/// targeting macOS 14.0+ with `simdgroup_matrix` across Apple M1–M5.
pub const EMBEDDED_METALLIB_METAL3: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/itts_metal3.metallib"));

/// Optional AOT-compiled Apple Metal 4 NAX shader library (`itts_metal4.metallib`),
/// targeting macOS 26.0+ on M5+ when built with a Metal 4 SDK.
#[cfg(has_metal4_metallib)]
pub const EMBEDDED_METALLIB_METAL4: Option<&[u8]> = Some(include_bytes!(concat!(
    env!("OUT_DIR"),
    "/itts_metal4.metallib"
)));

/// Optional AOT-compiled Apple Metal 4 NAX shader library (unavailable when built without Metal 4
/// SDK).
#[cfg(not(has_metal4_metallib))]
pub const EMBEDDED_METALLIB_METAL4: Option<&[u8]> = None;

/// Errors produced by the native Apple Metal runtime and safetensors loader.
#[derive(Debug, Error)]
pub enum MetalError {
    /// No Metal GPU device was found on this host.
    #[error("no Apple Metal GPU device found")]
    NoDevice,
    /// Metal object creation or pipeline compilation failed.
    #[error("Metal initialization failed: {0}")]
    Init(String),
    /// Requested compute kernel function was not found in the embedded `.metallib`.
    #[error("missing Metal kernel '{0}'")]
    MissingKernel(String),
    /// GPU command buffer reported an execution error.
    #[error("Metal command buffer execution failed: {0}")]
    CommandBuffer(String),
    /// Safetensors header, key lookup, or dtype error.
    #[error("safetensors error: {0}")]
    Safetensors(String),
    /// Buffer bounds, alignment, or tensor shape mismatch.
    #[error("invalid buffer/tensor shape: {0}")]
    Shape(String),
    /// Underlying filesystem I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

pub use asr_ops::AsrMetalOps;
pub use audio_ops::AudioMetalOps;
pub use context::{
    BufferSlice, CommandBatch, MetalBuffer, MetalContext, MetalResidencySet, MetalTier, PodElement,
    ScratchArena, with_autoreleasepool,
};
pub use loader::{LinearWeightF32, QuantizedLinearF32, SafetensorsReader, TensorInfo};
pub use ops::MetalOps;

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;

    fn parse_metallib_os_version(bytes: &[u8]) -> (u16, u16) {
        assert!(bytes.len() >= 16, "metallib too short: {}", bytes.len());
        assert_eq!(
            bytes.get(0..4),
            Some(b"MTLB".as_slice()),
            "missing MTLB magic header"
        );
        let major = u16::from_le_bytes([
            bytes.get(12).copied().unwrap_or(0),
            bytes.get(13).copied().unwrap_or(0),
        ]);
        let minor = u16::from_le_bytes([
            bytes.get(14).copied().unwrap_or(0),
            bytes.get(15).copied().unwrap_or(0),
        ]);
        (major, minor)
    }

    #[test]
    fn test_should_stamp_portable_macos_deployment_targets_in_embedded_metallibs() {
        let (m2_major, m2_minor) = parse_metallib_os_version(EMBEDDED_METALLIB_METAL2);
        assert!(
            m2_major <= 13,
            "Metal 2.4 compat metallib deployment target too high: macOS {m2_major}.{m2_minor}"
        );

        let (m3_major, m3_minor) = parse_metallib_os_version(EMBEDDED_METALLIB_METAL3);
        assert!(
            m3_major <= 15,
            "Metal 3 metallib deployment target too high: macOS {m3_major}.{m3_minor}"
        );

        if let Some(m4_bytes) = EMBEDDED_METALLIB_METAL4 {
            let (m4_major, m4_minor) = parse_metallib_os_version(m4_bytes);
            assert_eq!(
                (m4_major, m4_minor),
                (26, 0),
                "Metal 4 metallib must target macOS 26.0, got macOS {m4_major}.{m4_minor}"
            );
        }
    }

    #[test]
    fn test_should_initialize_all_embedded_metal_tiers() {
        let m2 = MetalContext::new_metal2().expect("Metal 2.4 compat tier must load");
        assert_eq!(m2.tier(), MetalTier::Metal2Compat);
        assert!(!m2.supports_nax());

        let m3 = MetalContext::new_metal3().expect("Metal 3 tier must load");
        assert_eq!(m3.tier(), MetalTier::Metal3);
        assert!(!m3.supports_nax());

        let default_ctx = MetalContext::new().expect("default Metal tier must load");
        assert!(default_ctx.aot_metallib_kb() > 0);
    }
}
