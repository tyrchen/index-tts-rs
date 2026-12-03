# `itts scan` 长录音 GPU 转写与片段时间轴设计

> 状态：已实现（index-tts-rs 0.6.0，clade:RFC-51 P1）。上游：clade:RFC-51（MLX 识别后端）。下游契约：Motif P2（`kind: clip`、`transcript.json`、剪切点吸附）与 clade:RFC-56 M4（`motif listen`、`cue("clip:name:word")`）。

## 1. 目标与边界

- **目标**：一小时普通话播客在本机（Apple Silicon，MLX）30 秒内转写完，输出带字 / 词级起止时间、情绪、音频事件的语音片段流，CER 与按同样片段切分后跑 ONNX Paraformer 的结果相差不超过 0.5 个百分点。
- **形态**：`itts scan <audio>` 进程内运行（只加载 FSMN-VAD、MLX Paraformer、MLX SenseVoice，约 0.9 GB 权重，不加载 IndexTTS），输出 JSON Lines。
- **非目标**：daemon / MCP 暴露（长任务、单行 256 KiB 协议上限，Motif 以子进程调用即可）；说话人分离；标点与逆文本规整（与 `listen` 一致，数字按读音输出）。

## 2. 流水线

```
音频文件 ──流式解码(≤4 h)──► 16 kHz 单声道
   │
   ├─► FSMN-VAD (MLX, f32) ── 每 10 ms 语音概率 ── E2E 端点状态机 ── >25 s 的段在最安静处切开
   │
   └─► 按 48 段一窗、窗内按时长排序拼批（≤16 段、≤240 s 填充后音频）
          ├─► Paraformer-large (MLX, f16)：文本 token
          └─► SenseVoice-Small (MLX, f16)：语言 / 情绪 / 事件标签 + CTC 后验
                  └─► CTC 强制对齐：把 Paraformer 的每个 token 放到 SenseVoice 的帧上 → 字级时间
   ▼
scan 头 ─► segment × N（按时间顺序，逐窗输出）─► done 汇总
```

### 2.1 解码

`decode_audio_file_with(path, DecodeLimits::long_form(secs))`：直接以文件为 `MediaSource` 流式解码（不先整读入内存），上限 4 GiB 文件、`secs × 48 kHz` 采样。原 `decode_audio_file`（50 MiB / 576 万采样）保持不变，用于参考音频与 `listen`。

### 2.2 FSMN-VAD

- 权重：`FunAudioLLM/fsmn-vad-GGUF@6840bae4`（`fsmn-vad.gguf`，1.7 MB，全 F32，Apache-2.0 打包），首次使用下载并 BLAKE3 校验。
- 前端：Kaldi fbank（Hamming，16 bit 幅度）→ LFR(5,1) → GGUF 内的 CMVN。网络：两层输入线性 → 4 个 FSMN 块（线性投影 128 → 因果深度卷积 20 抽头 → 仿射 250 → ReLU）→ 两层输出线性 → softmax，第 0 类为静音。以 6000 帧为一块在 GPU 上算，每块向左多算 96 帧上下文（4 × 19 帧因果感受野）以消除块边界。
- 端点状态机（移植自 FunASR `funasr_vad.h`，参数为 `fsmn-vad` 默认配置）：帧判定 `p(speech) ≥ p(sil) + 0.6`；20 帧滑窗内 ≥15 帧语音进入语音、≤15 帧离开；800 ms 结束静音（减去 150 ms 判定延迟）；起点回看 200 ms，终点保留 100 ms。
- 段长上限：默认 25 s（`--max-segment-secs 5..25`）。超长段在每个上限窗口后半段内 200 ms 平均语音概率最低处切开，保证不超过上限且尽量落在停顿上。

### 2.3 MLX Paraformer-large

- 权重：`FunAudioLLM/Paraformer-GGUF@1a5063b3`（`paraformer-f16.gguf`，415 MiB，Apache-2.0 打包；源模型 `funasr/paraformer-zh`，FunASR 模型许可）。
- 编码器与 SenseVoice 共用 `SanmEncoder`（50 层 SAN-M，第一层 560→512 无注意力残差）。
- CIF 预测器：`sigmoid(cif_output(relu(conv1d_k3(h) + h)))`。FunASR Python 的 `CifPredictorV2` 没有 `+ h`，GGUF 官方运行时（`funasr-paraformer.cpp`）有；两种写法在评测样本上 alpha 都饱和到 0/1、文本一致，按运行时实现。尾部补 `tail_threshold = 0.45` 与一帧零隐状态，`floor(Σα)` 个 token；积分权重写成 `[tokens, frames]` 矩阵，一次 matmul 得声学嵌入。
- 解码器：16 层（前馈 → FSMN 记忆块 → 对编码器的交叉注意力）+ `decoders3` 一层（只有前馈、无残差）→ `after_norm` → 输出层 → argmax，丢弃 id 0/1/2。
- 时间戳：此 GGUF 不含 BiCif 时间戳预测器（`upsample_cnn` / `blstm` / `cif_output2`），主预测器的 alpha 峰值比 token 早一个 token。`listen --runtime mlx --model paraformer` 按 `ts_prediction_lfr6_standard` 的规则排时间，但把 `-1.5` 帧平移校准为 `+1` 帧（相对 ONNX 时间戳模型：中位误差 0 ms，绝对误差中位 60 ms、P90 160 ms，421 个 token）。`scan` 改用 2.4 的强制对齐。

### 2.4 SenseVoice 标签与 CTC 强制对齐

- 每段同时跑 MLX SenseVoice：前三个查询帧给出 `language` / `emotion` / `event`（各自在同类标签内 softmax 的概率）。
- Paraformer token → SenseVoice 词表：CJK 字直接查（或带 `▁`），拉丁 BPE 片段按词首加 `▁` 贪心最长匹配（原样 / 小写 / 大写依次尝试）；拼不出的 token 保留 CIF 时间。
- 只取需要的列：`logits[:, 4:, ids] − logsumexp(logits)`，避免物化整张 `[batch, frames, 25055]` 的 f32 log-softmax。主机侧 Viterbi（`blank, l0, blank, l1, …`，允许跳过不同标签间的 blank），取每个标签首帧 × 60 ms 为起点；终点沿用 `listen` 的规则（下一个起点，最多 0.5 s）。
- 精度（40 句合成样本，与 ONNX Paraformer 时间戳模型对比）：起点绝对误差中位 20 ms、P90 60 ms（CIF 校准方案为 60 / 160 ms）。

### 2.5 批处理

- 同一批的段补零到最长段，`Padding` 给出 `[batch, time, 1]` 帧掩码与 `[batch, 1, 1, time]` 注意力键掩码：FSMN 卷积前后乘掩码（与未补零时的零填充一致），自注意力 / 交叉注意力屏蔽填充键；Paraformer 预测器卷积前把填充帧的编码器输出清零，解码器对 token 维同样掩码。因此每段的有效位置与单独推理逐元素相同（单测 `test_should_scan_segments_in_batches_like_one_at_a_time`）。
- 16 段 2–3.5 s 的短句一批 145 ms，逐段 553 ms；20 s 段一批每段约 90 ms，逐段约 130 ms。
- 窗口：48 段为一窗，窗内按时长排序拼批（≤16 段、填充后 ≤240 s），窗内全部完成后按时间顺序输出该窗的 segment 行，兼顾流式与填充浪费。

## 3. 输出格式（Motif 契约，`version: 1`）

每行一个 JSON 对象，`type` 区分三种事件，字段 camelCase，时间单位为秒、相对录音开头、精确到毫秒。`itts schema scan-event` 输出 JSON Schema，`itts schema scan-job` 输出请求 Schema。

| 事件 | 出现 | 字段 |
|---|---|---|
| `scan` | 第一行 | `version`、`audio`（绝对路径）、`durationSecs`、`lang`、`recognizer` / `tagger`（`name`、`version`、`model`、`repo`、`revision`）、`detector`（`model`、`repo`、`revision`、`maxSegmentSecs`） |
| `segment` | 每个语音段一行，按时间顺序 | `id`（从 0 连续）、`start`、`end`、`text`（CJK 连写、拉丁词空格分隔，可为空串）、`units`、`language` / `emotion` / `event`（`{label, score}`，可缺省） |
| `done` | 最后一行 | `segments`、`units`、`speechSecs`、`durationSecs`、`scanSecs`、`modelDownloaded`（仅为真时出现）、`timings`（`audioMs`、`detectMs`、`loadMs`、`recognizeMs`、`totalMs`） |

`units` 每项 `{text, kind, start, end}`：`kind` 为 `char`（一个 CJK 字 / 假名 / 谚文）或 `word`（一个拉丁词或数字）；`start` 单调不减；`end` 为下一个单元的起点，最多比本单元起点晚 0.5 s，不超出所在段。

兼容规则：只增字段不改语义时 `version` 不变；删除字段或改变含义时递增 `version`。消费者应忽略未知字段与未知 `type`。

### 3.1 Motif 用法

- **`kind: clip` 与 `transcript.json`**：一行 `segment` 对应一个可选片段候选；`transcript.json` 可直接保存 `segment` 数组（或整份 JSONL）。
- **剪切点吸附**：候选切点为段边界与段内相邻单元之间的间隙 `(units[i].end, units[i+1].start)`；把用户给的时间吸附到最近的间隙中点或段边界，可避免切在字中间。段边界由 VAD 决定，前后各留 200 / 100 ms。
- **`cue("clip:name:word")`**：在片段的 `units` 中按 `text` 查找（中文可匹配连续多个 `char` 的拼接），取第 k 次出现的首单元 `start` 作为提示点。
- **情绪 / 事件**：`event.label` 为 `laughter`、`applause`、`bgm` 等非 `speech` 时可作为素材标记；`text` 为空的段通常是此类非语音片段。

## 4. 接口

- CLI：`itts scan AUDIO [--lang zh] [--model paraformer|sense-voice] [--max-segment-secs 25] [--out scan.jsonl]`。`--output jsonl` 逐行写 stdout；`--output json` 输出一个文档 `{status, scan, segments, summary}`；文本模式逐段打印人类可读行；给出 `--out` 时 JSONL 写文件，stdout 只输出汇总。
- 服务层：`ScanJob` / `PreparedScan` / `run_scan(asr, prepared, emit)`，事件类型 `ScanEvent`。
- ASR crate：`AsrEngine::detect_speech(samples, VadOptions)`、`AsrEngine::scan_segments(model, Vec<Vec<f32>>)`；`Recognizer::new(Paraformer, Mlx)` 现在可用于 `listen`。
- 默认模型：`zh` / `zh/en` 用 Paraformer，其余语言用 SenseVoice（Parakeet 没有 MLX 移植）。

## 5. 评测（Apple M5 Pro，GPU 同时被其他会话占用）

素材：LibriVox《呐喊》前四篇（李菁朗读，公有领域），3713 s，参考文本取自维基文库（来源与许可见 `SOURCES.md` 与 clade 研究文档）。`make scan-eval` 复现。

| 指标 | MLX scan | ONNX Paraformer（同样 384 段逐段） |
|---|---|---|
| CER（含片头片尾，12886 字） | 4.97% | 4.97% |
| 两者文本差异 | 0.33% | — |
| 识别耗时 | 23–68 s（随 GPU 争用波动） | 122 s（CPU） |

时间：整段 scan 墙钟见 clade 研究文档（附 GPU 占用率采样）；无争用时约 25 s，GPU 被其他任务占满 90% 以上时会翻倍。

## 6. 偏差与风险

- Paraformer 时间戳靠 SenseVoice 强制对齐而非官方时间戳预测器（GGUF 不含其权重）；SenseVoice 拼不出的 token 退回 CIF 时间。
- 30 s 目标在 GPU 空闲时达成；与其他 MLX / Metal 任务共享 GPU 时会超时，`done.timings` 与 `tools/scan_eval.py time` 记录每次运行前的 GPU 占用率。
- 25 s 切分点在语音概率最低处，若讲话无停顿可能切在词中；Motif 吸附切点应优先使用段内间隙。
