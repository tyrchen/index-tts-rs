# Changelog

All notable changes to this project are documented here.

## 0.7.0

- Replaced `mlx-rs` / `mlx-sys` completely with a zero-MLX native Apple Metal
  compute runtime (`crates/metal-runtime`, built on `objc2-metal` and
  `dispatch2`), eliminating C++ / CMake builds, the external `mlx.metallib`
  runtime dependency, and the `paste` (`RUSTSEC-2024-0436`) advisory exception
  (`clade:DES-437`, `clade:PLAN-102`).
- Embedded multi-tier AOT-compiled Metal shader libraries (`metal2`, `metal3`,
  and `metal4` with Apple M5 Neural Accelerator `matmul2d` kernels) with
  automatic runtime hardware selection and `ITTS_METAL_TIER` override.
- Migrated all 9 TTS models (`SemanticModel`, `EmoVec`, `CampPlus`,
  `LengthRegulator`, `Gpt` 8-bit quantized autoregressive decoder, `Sampler`,
  `SemanticCodec` / `SemanticEncoder`, `CfmDit` 25-step Euler solver, `BigVgan`
  with fused Kaiser-Sinc SnakeBeta, plus `BandwidthExtender`) and all 3 GPU ASR
  models (`SenseVoice`, `Paraformer`, `FsmnVad`) to single-`CommandBatch`
  `ScratchArena` execution while keeping `#![forbid(unsafe_code)]` across
  `core`, `asr`, `director`, `service`, `server`, and `cli`.
- Upgraded `serde_json` to `1.0.157` (`RUSTSEC-2026-0649`, `RUSTSEC-2026-0650`,
  `RUSTSEC-2026-0659`).

## 0.6.3

- Fixed `itts align` failing on Apple Silicon when MLX's JIT metallib omits the
  `steel_attention_float32_bq64_bk32_bd64_wm4_wn1_maskfloat32` kernel specialization
  (`clade:IDEA-439`). Both `SemanticModel` (`w2v-bert-2.0`) and `EmoVec` Perceiver
  now compute `Float32` additive-mask attention with explicit `matmul + softmax_axis + matmul`
  using standard Metal GEMM/softmax kernels, matching `RelPosMultiHeadAttention`.

## 0.6.2

- `itts models pull` no longer requires `config.yaml` and `glossary.yaml`, which the
  `yunfengwang/IndexTTS-2.5-mlx` repository does not have. It downloads the engine's
  required files (`REQUIRED_MODEL_FILES`, now public in `index-tts-rs-core`) plus the
  remaining weight artifacts, and derives the snapshot directory from a downloaded
  required file, so a lost model cache can be restored with the official command.

## 0.6.1

- Updated `rmcp` to 3.12 (RUSTSEC-2026-0462: unbounded response body buffering in
  Streamable HTTP clients) and `url` to 2.5.9 (RUSTSEC-2026-0592: stack overflow in
  `Url::origin()` on nested `blob:` URLs).
- Updated the Hugging Face Xet client to 1.8.1 and recorded maintenance-only audit
  exceptions for `chrono` and `humantime`, which only that client pulls in.

## 0.6.0

- Added `itts scan` (clade:RFC-51 P1): transcribes a long recording (up to
  4 hours) on the Apple GPU into JSON Lines — a `scan` header, one `segment`
  per speech segment (at most 25 s) with per-character or per-word `units`
  and the segment's language, emotion and audio event, then `done`. An hour
  of Mandarin takes about 25 s on a free GPU with the same CER as ONNX
  Paraformer on the same segments (4.97%). `itts schema scan-job` and
  `scan-event` print the schemas.
- Added FSMN-VAD on MLX with FunASR's end-point rules, cutting speech longer
  than `--max-segment-secs` at its quietest moment.
- `--runtime mlx` now runs Paraformer-large too (official FunASR GGUF f16
  weights, downloaded on first use, pinned and BLAKE3-checked). Recognition
  runs batches of padded segments with masks that keep each result identical
  to recognizing it alone.
- Long recordings decode as a stream from the file instead of being read into
  memory first.
- Added `make scan-eval` (CER against a reference and timed runs with the
  GPU load recorded).

## 0.5.0

- Added an MLX runtime for speech recognition (clade:RFC-51 P0): `itts listen`
  and `itts verify` take `--runtime onnx|mlx` (`runtime` in the job), and
  `--model sense-voice --runtime mlx` runs SenseVoice-Small on the Apple GPU
  from the official FunASR GGUF weights (downloaded on first use, pinned and
  BLAKE3-checked). A 10 s recording takes about 25–30 ms instead of about
  290 ms; on the 353-line evaluation it finds exactly what ONNX finds. The
  MLX recognizer also reports the recording's `language`, `emotion` and
  audio `event`. ONNX stays the default runtime.
- `recognizer.name` is now the runtime engine (`sherpa-onnx` or `mlx`);
  `itts daemon status` lists loaded recognizers as `model (runtime)`. The
  daemon protocol is now 6; restart a running daemon after upgrading.
- The Kaldi filterbank projects onto each Mel filter's non-zero bins only
  (about 9× faster), and accepts a Hamming window.
- Added `make asr-eval-mlx` (token agreement and detection of both runtimes)
  and `make asr-bench` (warm recognition time per file).

## 0.4.0

- Added `itts align`: force-align any recording (another TTS provider or a
  human speaker) to its text, returning the `synth` per-character timing shape,
  an alignment quality score, and optional pinyin / ARPAbet phones.
- Added local verbatim ASR on sherpa-onnx (`index-tts-rs-asr`, cargo feature
  `asr`, on by default): `itts listen` transcribes with per-token timestamps
  (Paraformer for Mandarin, SenseVoice for Cantonese / Japanese, Parakeet for
  English), and `itts verify` combines alignment and recognition to report
  stutters, omissions, insertions, substitutions and misread numbers against
  the script. Models download on first use with pinned revisions.
- The daemon protocol is now 5 (`align`, `listen`, `verify`); restart a
  running daemon after upgrading. MCP gains `align`, `listen` and `verify`.

## 0.3.1

- Changed the default `top_k` from 10 to 3. Sampling wider candidate sets
  occasionally picks tone-shifted codes that whisper-based checks miss (e.g.
  困境 read as 捆近 in 3 of 8 seeds at 10, none at 3); listening tests found no
  loss of naturalness and long text does not loop.

## 0.3.0

- Added per-character and per-sentence timestamps from GPT attention alignment
  (`--timestamps`, `POST /v1/audio/speech/timestamps`), and report the seed of
  every synthesis for reproducible output.
- Added optional 48 kHz output through LavaSR bandwidth extension.
- Added per-line annotation (`AnnotateJob`, daemon `annotate`, `POST /v1/annotate`,
  MCP `annotate_units`) with per-request DeepSeek keys; the daemon protocol is now 3.
- Added opt-in cross-sentence continuity (`continuity`, `previousText`).
- HTTP synthesis now queues for up to 60 s instead of returning `BUSY` at once.
- Changed defaults: `top_k` 10 (fewer Mandarin tone errors) and speed 1.2; inline
  `[[speed=X]]` is relative to the job speed. Removed the unused
  `max_ref_seconds` setting.

## 0.2.0

- Added a shared speech-job service layer, stable runtime errors, JSON / JSONL
  output, environment diagnostics, and machine-readable schemas.
- Added daemon lifecycle management and MCP tools that share a resident model.
- Added editable emotion, temperature, speed, voice, pronunciation, and pause
  controls, with optional DeepSeek annotation and poetry pacing.
- Added the browser speech studio, sentence streaming, and HTTP speech routes.
- Added English and Chinese usage, product rationale, architecture, and qualified
  historical benchmark documentation.
- Prepared versioned workspace source packages, self-contained core configuration,
  upstream model-asset notices, and a checked draft-release workflow.

## Earlier development

The initial implementation introduced the Rust / MLX inference pipeline, DSP and
multilingual frontend, reusable speaker snapshots, and golden parity checkpoints.
Historical measurements are in the [benchmark report](docs/benchmarks/indextts-rust-verification-and-benchmark-report.md).
