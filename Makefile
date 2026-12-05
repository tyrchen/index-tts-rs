PYTHON_BIN ?= python3
PACKAGE_TARGET_DIR ?= $(CURDIR)/target/package-check
PACKAGE_ARGS ?=
DIST_DIR ?= $(CURDIR)/dist
RELEASE_VERSION = $(shell sed -n 's/^version = "\([^"]*\)"/\1/p' Cargo.toml)
FIXTURE_DIR := crates/core/fixtures
CMUDICT_COMMIT ?= 74790861f652b15e4ac49015a90074ad62a27690
CMUDICT_URL = https://raw.githubusercontent.com/cmusphinx/cmudict/$(CMUDICT_COMMIT)
CORE_ASSETS := crates/core/assets

build:
	@cargo build --workspace --all-targets --locked

install: install-skill
	@cargo install --path apps/cli --locked --force

# With the clade CLI: register the skill of the default branch as itts@<version>; Clade writes it into the user skill
# directories of every machine. Without it: copy the skill into those directories.
install-skill:
	@if command -v clade >/dev/null 2>&1; then \
		clade skill publish --repo "$(CURDIR)" --release "itts@$(RELEASE_VERSION)"; \
	else \
		mkdir -p ~/.agents/skills ~/.claude/skills ~/.gemini/config/skills; \
		rm -rf ~/.agents/skills/itts ~/.claude/skills/itts ~/.gemini/config/skills/itts; \
		cp -R .agents/skills/itts ~/.agents/skills/itts; \
		cp -R .claude/skills/itts ~/.claude/skills/itts; \
		cp -R .agents/skills/itts ~/.gemini/config/skills/itts; \
	fi

serve:
	@cargo run --release --locked -p index-tts-rs-server -- $(SERVER_ARGS)

test:
	@cargo test --workspace --all-features --locked

test-nextest:
	@cargo nextest run --workspace --all-features --locked
	@cargo test --workspace --all-features --doc --locked

lint:
	@cargo +nightly fmt --all -- --check
	@cargo clippy --workspace --all-targets --all-features --locked -- -D warnings -W clippy::pedantic \
		-W clippy::unwrap_used -W clippy::expect_used -W clippy::indexing_slicing -W clippy::panic

fmt:
	@cargo +nightly fmt --all

audit:
	@cargo audit
	@cargo deny check

bench:
	@cargo bench -p index-tts-rs-core --bench core_benchmarks --locked

generate-fixtures:
	@mkdir -p $(FIXTURE_DIR)
	@$(PYTHON_BIN) -c '\
import hashlib, json, os, numpy as np; \
import mlx.core as mx; \
from index_tts_2_5_mlx.download import ensure_model; \
from index_tts_2_5_mlx.engine import load_engines; \
from index_tts_2_5_mlx.core import cfm_solver, dsp, gpt_sampler; \
from index_tts_2_5_mlx.core.features import W2VFeatures; \
from index_tts_2_5_mlx.core.frontend import Frontend, lang_to_token; \
model_dir = ensure_model(); \
eng = load_engines(model_dir); \
fe = Frontend(model_dir, use_normalization=True); \
w2v = W2VFeatures(model_dir); \
proj = np.load(os.path.join(model_dir, "spk_proj.npz")); \
spk_proj_w = proj["weight"].astype(np.float32); \
spk_proj_b = proj["bias"].astype(np.float32); \
rng = np.random.default_rng(42); \
t = np.linspace(0.0, 2.0, 48000, endpoint=False, dtype=np.float32); \
raw_audio_24k = np.zeros_like(t); \
[raw_audio_24k.__iadd__((0.15 / k) * np.sin(2.0 * np.pi * 180.0 * k * t + 0.3 * k)) for k in range(1, 45)]; \
raw_audio_24k += 0.01 * rng.standard_normal(t.shape, dtype=np.float32); \
env = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(48000, dtype=np.float32) / 48000.0)).astype(np.float32); \
raw_audio_24k = (raw_audio_24k * env).astype(np.float32); \
audio_22k = dsp.resample_sinc_hann(raw_audio_24k, 24000, 22050); \
audio_16k = dsp.resample_sinc_hann(audio_22k, 22050, 16000); \
ref_mel = dsp.mel_spectrogram(audio_22k)[None].astype(np.float32); \
camp_fbank = dsp.campplus_fbank(audio_16k).astype(np.float32); \
w2v_feat, w2v_mask = w2v(audio_16k); \
spk_cond_emb = eng.semantic_model.run(w2v_feat, w2v_mask).astype(np.float32); \
ilens = np.array([spk_cond_emb.shape[1]], dtype=np.int64); \
emovec = eng.emo_vec.run(spk_cond_emb, ilens).astype(np.float32); \
style = eng.campplus.run(camp_fbank).astype(np.float32); \
spk_cond = (style @ spk_proj_w.T + spk_proj_b).astype(np.float32); \
conds = np.concatenate([(spk_cond + emovec)[:, None, :], np.zeros((1, 2, 1280), dtype=np.float32)], axis=1); \
prompt_condition = eng.length_regulator.run(spk_cond_emb, ref_mel.shape[-1]).astype(np.float32); \
samples = [ \
    ("zh", "大家好，欢迎使用 IndexTTS-2.5 语音合成引擎！"), \
    ("zh", "请把<行|hang2>业报告发给<行|xing2>长，并检查<居|ju1>民区的<曲|qu3>线。"), \
    ("en", "Hello world! We have 3 apples and 25% improvement, surprise!"), \
    ("ja", "<明日|あした>は<東京|トウキョウ>へ行きます。"), \
    ("yue", "今日天气真系好正，我哋一齐去饮茶啦！"), \
    ("zh/en", "我们在 Apple Silicon 上阅读 <read|R EH1 D> 文档并实现了高性能推理。"), \
]; \
tok_ids = [fe.prepare(txt, lang)[0] for lang, txt in samples]; \
tok_tensors = {f"token_ids_{idx}": mx.array(np.asarray(ids, dtype=np.int32)) for idx, ids in enumerate(tok_ids)}; \
tok_meta = {k: v for idx, (lang, txt) in enumerate(samples) for k, v in ((f"sample_{idx}_lang", lang), (f"sample_{idx}_text", txt))}; \
text_ids = np.asarray(fe.prepare(samples[0][1], samples[0][0])[0], dtype=np.int64)[None]; \
lang_id = lang_to_token(samples[0][0]); \
prefill_logits, _ = eng.gpt.prefill(text_ids, conds, lang_id); \
greedy_codes = gpt_sampler.generate_codes(eng.gpt, text_ids, conds, lang_id, greedy=True, max_mel_tokens=32); \
s_infer = eng.codec_decode.run(greedy_codes[None]).astype(np.float32); \
target_len = int(s_infer.shape[1] * 1.72 * 1.0); \
cond = eng.length_regulator.run(s_infer, target_len).astype(np.float32); \
cat_condition = np.concatenate([prompt_condition, cond], axis=1).astype(np.float32); \
cfm_rng = np.random.default_rng(12345); \
cfm_noise_z = cfm_rng.standard_normal((1, 80, cat_condition.shape[1]), dtype=np.float32); \
generated_mel = cfm_solver.solve(eng.cfm, cat_condition, ref_mel, style, n_timesteps=25, cfg_rate=0.7, z=cfm_noise_z).astype(np.float32); \
wav_f32 = eng.bigvgan.run(generated_mel).astype(np.float32); \
ref_tensors = { \
    "raw_audio_24k": mx.array(raw_audio_24k), \
    "audio_22k": mx.array(audio_22k), \
    "audio_16k": mx.array(audio_16k), \
    "ref_mel": mx.array(ref_mel), \
    "campplus_fbank": mx.array(camp_fbank), \
    "w2v_input_features": mx.array(w2v_feat.astype(np.float32)), \
    "w2v_attention_mask": mx.array(w2v_mask.astype(np.int32)), \
    "spk_cond_emb": mx.array(spk_cond_emb), \
    "emovec": mx.array(emovec), \
    "style": mx.array(style), \
    "conds": mx.array(conds), \
    "prompt_condition": mx.array(prompt_condition), \
    "prefill_logits": mx.array(prefill_logits.astype(np.float32)), \
    "greedy_codes": mx.array(greedy_codes.astype(np.int32)), \
    "s_infer": mx.array(s_infer), \
    "cat_condition": mx.array(cat_condition), \
    "cfm_noise_z": mx.array(cfm_noise_z), \
    "generated_mel": mx.array(generated_mel), \
    "wav_f32": mx.array(wav_f32), \
    **tok_tensors, \
}; \
mx.save_safetensors("$(FIXTURE_DIR)/golden_ref.safetensors", ref_tensors, metadata={"format_version": "1", **tok_meta}); \
voice_tensors = { \
    "conds": mx.array(conds), \
    "prompt_condition": mx.array(prompt_condition), \
    "ref_mel": mx.array(ref_mel), \
    "style": mx.array(style), \
}; \
voice_meta = { \
    "format_version": "1", \
    "model_id": "yunfengwang/IndexTTS-2.5-mlx", \
    "source_audio_blake3": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef", \
    "emo_alpha": "1.0", \
}; \
mx.save_safetensors("$(FIXTURE_DIR)/golden_speaker.itts_voice", voice_tensors, metadata=voice_meta); \
os.path.exists("$(FIXTURE_DIR)/golden_speaker.itts_voice.safetensors") and os.replace("$(FIXTURE_DIR)/golden_speaker.itts_voice.safetensors", "$(FIXTURE_DIR)/golden_speaker.itts_voice"); \
print("Generated golden fixtures successfully in $(FIXTURE_DIR)"); \
'

# CMU Pronouncing Dictionary for `itts align --phones`: first pronunciation of each word, comments
# and stress digits removed (word<space>PHONES per line).
update-cmudict:
	@curl -fsSL "$(CMUDICT_URL)/LICENSE" -o "$(CORE_ASSETS)/CMUDICT-LICENSE"
	@curl -fsSL "$(CMUDICT_URL)/cmudict.dict" | awk '{ sub(/ *#.*$$/, ""); if ($$1 ~ /\([0-9]+\)$$/) next; w = $$1; $$1 = ""; gsub(/[0-9]/, ""); sub(/^ /, ""); print w " " $$0 }' > "$(CORE_ASSETS)/cmudict.dict"
	@wc -l "$(CORE_ASSETS)/cmudict.dict"

# `itts align` evaluation (docs/research/itts-align-evaluation-research.md). ALIGN_EVAL_MANIFEST is a
# JSONL of {id, set, audio, text, lang, native?, mismatch?}; results land next to it. The MMS_FA
# reference downloads ~1.2 GB once and is for evaluation only (CC-BY-NC).
ALIGN_EVAL_MANIFEST ?= target/align-eval/manifest.jsonl
ALIGN_EVAL_DIR = $(dir $(ALIGN_EVAL_MANIFEST))
ALIGN_EVAL_UV = uv run -q --python 3.12 --no-project --with torch==2.8.0 --with torchaudio==2.8.0 --with pypinyin==0.55.0 --with numpy python -I tools/align_eval.py

align-eval:
	@$(ALIGN_EVAL_UV) mms "$(ALIGN_EVAL_MANIFEST)" "$(ALIGN_EVAL_DIR)mms.json"
	@$(ALIGN_EVAL_UV) itts "$(ALIGN_EVAL_MANIFEST)" "$(ALIGN_EVAL_DIR)itts.json" $(ALIGN_EVAL_ARGS)
	@$(ALIGN_EVAL_UV) report "$(ALIGN_EVAL_MANIFEST)" --itts "$(ALIGN_EVAL_DIR)itts.json" --mms "$(ALIGN_EVAL_DIR)mms.json" --out "$(ALIGN_EVAL_DIR)report.json"

# `itts listen` / `itts verify` evaluation (docs/research/itts-asr-evaluation.md). ASR_EVAL_MANIFEST is
# a JSONL of {id, set, audio, text, lang, kind, scribe?} (`asr_eval.py synth` writes the synthetic
# part). Needs the daemon and whisper-cli; never calls a paid recognizer.
ASR_EVAL_MANIFEST ?= target/asr-eval/manifest.jsonl
ASR_EVAL_DIR = $(dir $(ASR_EVAL_MANIFEST))
ASR_EVAL_UV = uv run -q --python 3.12 --no-project --with pypinyin==0.55.0 --with numpy --with soundfile python -I tools/asr_eval.py

asr-eval:
	@$(ASR_EVAL_UV) whisper "$(ASR_EVAL_MANIFEST)" "$(ASR_EVAL_DIR)whisper.json"
	@$(ASR_EVAL_UV) itts "$(ASR_EVAL_MANIFEST)" "$(ASR_EVAL_DIR)verify.json" $(ASR_EVAL_ARGS)
	@$(ASR_EVAL_UV) itts "$(ASR_EVAL_MANIFEST)" "$(ASR_EVAL_DIR)verify-sense-voice.json" --model sense-voice $(ASR_EVAL_ARGS)
	@$(ASR_EVAL_UV) report "$(ASR_EVAL_MANIFEST)" --verify "$(ASR_EVAL_DIR)verify.json" --alt "$(ASR_EVAL_DIR)verify-sense-voice.json" --alt-label "verify (sense-voice)" --whisper "$(ASR_EVAL_DIR)whisper.json" --out "$(ASR_EVAL_DIR)asr-report.json"

# MLX vs ONNX SenseVoice on the same manifest: token agreement of the recognized units and the
# detection rate of each runtime (clade:RFC-51 P0 gate: agreement >= 99%, detection not lower).
asr-eval-mlx:
	@$(ASR_EVAL_UV) itts "$(ASR_EVAL_MANIFEST)" "$(ASR_EVAL_DIR)verify-sv-onnx.json" --model sense-voice --runtime onnx $(ASR_EVAL_ARGS)
	@$(ASR_EVAL_UV) itts "$(ASR_EVAL_MANIFEST)" "$(ASR_EVAL_DIR)verify-sv-mlx.json" --model sense-voice --runtime mlx $(ASR_EVAL_ARGS)
	@$(ASR_EVAL_UV) agree "$(ASR_EVAL_MANIFEST)" "$(ASR_EVAL_DIR)verify-sv-onnx.json" "$(ASR_EVAL_DIR)verify-sv-mlx.json" --a-label onnx --b-label mlx --out "$(ASR_EVAL_DIR)agreement.json"

# Warm recognition time per file in one process: make asr-bench ASR_BENCH_ARGS="--runtime mlx
# --model sense-voice --runs 10 a.wav".
asr-bench:
	@cargo run --release --locked -q -p index-tts-rs-asr --example asr_bench -- $(ASR_BENCH_ARGS)

# `itts scan` on a long recording (clade:RFC-51 P1): scan it, recognize the same segments with
# ONNX Paraformer one by one, and compare both with the reference (CER per chapter), then time
# three scans. SCAN_EVAL_DIR holds podcast-60min.wav and reference.jsonl (sources in SOURCES.md).
# The scan shares the Apple GPU lease and the timed scans take it exclusively, after waiting for the GPU to idle
# (`gpu-slot`, `cargo install --registry chromatin gpu-slot`): other MLX work on this Mac stretches a scan by a third.
# gpu-slot.json records the lease wait and the GPU utilization before and during the timed scans. Without gpu-slot
# the steps run unleased after a warning.
SCAN_EVAL_DIR ?= target/scan-eval/
SCAN_EVAL_UV = uv run -q --python 3.12 --no-project --with rapidfuzz python -I tools/scan_eval.py
ITTS_BIN ?= itts
GPU_SLOT ?= $(shell command -v gpu-slot 2>/dev/null)
GPU_SLOT_MISSING = printf 'gpu-slot not installed; running without a GPU lease (cargo install --registry chromatin gpu-slot)\n' >&2;
# $(call gpu-slot,<--exclusive|--shared>,<purpose>[,<record file>])
gpu-slot = $(if $(GPU_SLOT),$(GPU_SLOT) run $(1) --project index-tts-rs --purpose '$(2)'$(if $(3), --record '$(3)') --,$(GPU_SLOT_MISSING))

scan-eval:
	@$(call gpu-slot,--shared,scan-eval scan) $(ITTS_BIN) scan "$(SCAN_EVAL_DIR)podcast-60min.wav" --lang zh --out "$(SCAN_EVAL_DIR)scan.jsonl"
	@cargo run --release --locked -q -p index-tts-rs-asr --example asr_bench -- --runtime onnx --model paraformer --segments "$(SCAN_EVAL_DIR)scan.jsonl" > "$(SCAN_EVAL_DIR)onnx-segments.jsonl"
	@$(SCAN_EVAL_UV) cer "$(SCAN_EVAL_DIR)scan.jsonl" "$(SCAN_EVAL_DIR)onnx-segments.jsonl" "$(SCAN_EVAL_DIR)reference.jsonl" | tee "$(SCAN_EVAL_DIR)cer.json"
	@$(call gpu-slot,--exclusive,scan-eval time,$(SCAN_EVAL_DIR)gpu-slot.json) $(SCAN_EVAL_UV) time "$(SCAN_EVAL_DIR)podcast-60min.wav" --runs 3 --bin "$(ITTS_BIN)" | tee "$(SCAN_EVAL_DIR)time.json"

check-agent-sync:
	@cmp -s CLAUDE.md AGENTS.md || { \
		echo "AGENTS.md must stay in sync with CLAUDE.md"; \
		echo "Update both files with the same shared project instructions."; \
		exit 1; \
	}
	@tmp_dir=$$(mktemp -d); \
	trap 'rm -rf "$$tmp_dir"' EXIT; \
	cp -R .claude/skills "$$tmp_dir/expected-skills"; \
	find "$$tmp_dir/expected-skills" -name SKILL.md -exec perl -0pi -e 's/CLAUDE\.md/AGENTS.md/g; s/Claude/Codex/g; s/claude/codex/g' {} +; \
	diff -ru --exclude agents "$$tmp_dir/expected-skills" .agents/skills || { \
		echo "Codex skills must stay in sync with Claude skills after Claude-to-Codex renaming."; \
		echo "Update .claude/skills first, then mirror the shared content into .agents/skills."; \
		exit 1; \
	}

doc:
	@RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --locked

smoke:
	@cargo run --locked -p index-tts-rs-cli -- --version
	@cargo run --locked -p index-tts-rs-cli -- schema speech-job
	@cargo run --locked -p index-tts-rs-cli -- schema align-result
	@cargo run --locked -p index-tts-rs-server -- --help

# A release must not mistake silently skipped golden tests for model verification.
verify-models:
	@test -s "$(FIXTURE_DIR)/golden_ref.safetensors"
	@test -s "$(FIXTURE_DIR)/golden_speaker.itts_voice"
	@cargo run --locked -p index-tts-rs-cli -- models info --output json
	@cargo test -p index-tts-rs-core --locked test_should_match_python_reference -- --include-ignored --test-threads=1
	@cargo test --workspace --locked -- --ignored --test-threads=1

check-release-tag:
	@cargo metadata --no-deps --format-version 1 | python3 -c 'import json, os, sys; versions = {p["version"] for p in json.load(sys.stdin)["packages"]}; tag = os.environ.get("RELEASE_TAG", ""); sys.exit(0 if tag.startswith("v") and versions == {tag.removeprefix("v")} else f"Tag {tag!r} does not match package versions {versions}")'

# PACKAGE_ARGS=--allow-dirty permits a local pre-commit check without uploading.
package:
	@cargo package --workspace --locked --target-dir "$(PACKAGE_TARGET_DIR)" $(PACKAGE_ARGS)

release-check:
	@$(MAKE) build
	@$(MAKE) test
	@$(MAKE) verify-models
	@$(MAKE) lint
	@$(MAKE) audit
	@$(MAKE) check-agent-sync
	@$(MAKE) doc
	@$(MAKE) smoke
	@$(MAKE) package

# Source archives only: MLX Metal resources make a bare executable insufficient.
release-artifacts: package
	@mkdir -p "$(DIST_DIR)"
	@cp "$(PACKAGE_TARGET_DIR)"/package/index-tts-rs-*-$(RELEASE_VERSION).crate "$(DIST_DIR)/"
	@cd "$(DIST_DIR)" && shasum -a 256 index-tts-rs-*-$(RELEASE_VERSION).crate > SHA256SUMS

# Explicit upload target; never run by release-check or CI.
publish: release-check
	@cargo publish --workspace --locked

release: release-check
	@echo "Release checks passed. See docs/usage/releasing.md for publishing and tagging."

update-submodule:
	@git submodule update --init --recursive --remote

.PHONY: build install install-skill serve test test-nextest lint fmt audit bench generate-fixtures update-cmudict align-eval asr-eval asr-eval-mlx asr-bench scan-eval check-agent-sync doc smoke verify-models check-release-tag package release-check release-artifacts publish release update-submodule
