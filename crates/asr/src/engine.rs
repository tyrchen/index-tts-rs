//! The recognizer actor: ONNX Runtime (via sherpa-onnx) and MLX on one worker thread.
//!
//! The worker owns every loaded recognizer (sherpa-onnx `OfflineRecognizer`s and MLX models) and
//! creates each one the first time it is used; they stay resident until [`AsrEngine::evict`] or
//! shutdown. MLX work runs in the worker's own GPU stream. Model files are resolved (and
//! downloaded on first use) on the caller's async task, so a download never blocks recognition
//! with another model.

use std::{
    collections::{BTreeMap, btree_map::Entry},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
    time::Instant,
};

use arc_swap::ArcSwap;
use flume::{Receiver, Sender};
use sherpa_onnx::{
    OfflineParaformerModelConfig, OfflineRecognizer, OfflineRecognizerConfig,
    OfflineSenseVoiceModelConfig, OfflineTransducerModelConfig,
};
use tokio::sync::Semaphore;
use tracing::{debug, info};

use crate::{
    ASR_SAMPLE_RATE,
    error::{AsrError, Result},
    mlx::{MlxModel, MlxStream, Tag, Vad, VadOptions, recognize_tagged},
    models::{
        AsrModel, AsrRuntime, ModelFiles, Recognizer, ensure, ensure_vad, resolve, resolve_vad,
    },
    tokens::{HeardToken, RawToken, heard_tokens},
};

/// ONNX Runtime intra-op threads per recognizer (4 is 1.6× faster than 2; more does not help).
pub const ASR_THREADS: i32 = 4;
/// Queued commands before senders wait.
const CHANNEL_CAPACITY: usize = 32;

/// One recognition.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Transcript {
    /// Recognizer that recognized the audio.
    pub recognizer: Recognizer,
    /// Recognized units in order.
    pub tokens: Vec<HeardToken>,
    /// Spoken language the model detected (MLX `SenseVoice`).
    pub language: Option<Tag>,
    /// Speech emotion (MLX `SenseVoice`).
    pub emotion: Option<Tag>,
    /// Audio event (MLX `SenseVoice`).
    pub event: Option<Tag>,
    /// Whether the model files were downloaded for this request.
    pub downloaded: bool,
    /// Milliseconds spent loading the model (0 when resident).
    pub load_ms: f64,
    /// Milliseconds spent recognizing.
    pub recognize_ms: f64,
}

enum Command {
    Transcribe {
        files: ModelFiles,
        samples: Vec<f32>,
        reply: Sender<Result<Transcript>>,
    },
    Scan {
        text: ModelFiles,
        tagger: ModelFiles,
        segments: Vec<Vec<f32>>,
        reply: Sender<Result<Vec<Transcript>>>,
    },
    DetectSpeech {
        path: PathBuf,
        samples: Arc<[f32]>,
        options: VadOptions,
        reply: Sender<Result<Vec<(f32, f32)>>>,
    },
    Evict {
        reply: Sender<usize>,
    },
    Shutdown {
        reply: Sender<()>,
    },
}

/// Handle to the recognizer actor. Cloning shares the same worker.
#[derive(Debug, Clone)]
pub struct AsrEngine {
    cmd_tx: Sender<Command>,
    running: Arc<AtomicBool>,
    loaded: Arc<ArcSwap<Vec<Recognizer>>>,
    downloads: Arc<Semaphore>,
    worker: Arc<Mutex<Option<JoinHandle<()>>>>,
}

impl AsrEngine {
    /// Starts the worker thread. No model is loaded until it is first used.
    ///
    /// # Errors
    ///
    /// Returns [`AsrError::Actor`] when the thread cannot be spawned.
    ///
    /// # Examples
    ///
    /// ```
    /// use index_tts_rs_asr::AsrEngine;
    ///
    /// let engine = AsrEngine::start()?;
    /// assert!(engine.is_running());
    /// assert!(engine.loaded().is_empty());
    /// engine.stop()?;
    /// # Ok::<(), index_tts_rs_asr::AsrError>(())
    /// ```
    pub fn start() -> Result<Self> {
        let loaded = Arc::new(ArcSwap::from_pointee(Vec::new()));
        let (cmd_tx, running, handle) = spawn_worker(Arc::clone(&loaded))?;
        Ok(Self {
            cmd_tx,
            running,
            loaded,
            downloads: Arc::new(Semaphore::new(1)),
            worker: Arc::new(Mutex::new(Some(handle))),
        })
    }

    /// Whether the worker accepts commands.
    #[must_use]
    pub fn is_running(&self) -> bool {
        self.running.load(Ordering::Acquire) && !self.cmd_tx.is_disconnected()
    }

    /// Recognizers currently resident in the worker.
    #[must_use]
    pub fn loaded(&self) -> Vec<Recognizer> {
        self.loaded.load().as_ref().clone()
    }

    /// Recognizes 16 kHz mono `samples` with `recognizer`, downloading its files first when
    /// they are not cached.
    ///
    /// # Errors
    ///
    /// Returns [`AsrError::ModelUnavailable`] when the model cannot be downloaded or loaded,
    /// [`AsrError::Inference`] when an MLX computation fails, or [`AsrError::Actor`] when the
    /// worker has stopped.
    pub async fn transcribe(
        &self,
        recognizer: Recognizer,
        samples: Vec<f32>,
    ) -> Result<Transcript> {
        let (files, downloaded) = self.files(recognizer).await?;
        let (reply, reply_rx) = flume::bounded(1);
        self.cmd_tx
            .send_async(Command::Transcribe {
                files,
                samples,
                reply,
            })
            .await
            .map_err(|_| AsrError::actor("the recognizer worker has stopped"))?;
        let mut transcript = reply_rx
            .recv_async()
            .await
            .map_err(|_| AsrError::actor("the recognizer worker dropped the request"))??;
        transcript.downloaded = downloaded;
        Ok(transcript)
    }

    /// Cached files of `recognizer`; one download at a time, rechecking the cache after
    /// waiting.
    async fn files(&self, recognizer: Recognizer) -> Result<(ModelFiles, bool)> {
        if let Ok(files) = resolve(recognizer) {
            return Ok((files, false));
        }
        let _permit = self
            .downloads
            .acquire()
            .await
            .map_err(|_| AsrError::actor("model downloads are closed"))?;
        ensure(recognizer).await
    }

    /// Recognizes a batch of scan segments on MLX in one pass per model: `model` (`Paraformer`
    /// or `SenseVoice`) for the text, `SenseVoice` for each segment's language, emotion and audio
    /// event. `Paraformer` tokens are timed by forced alignment on `SenseVoice`'s CTC output.
    /// Load and recognition times are those of the whole batch.
    ///
    /// # Errors
    ///
    /// Returns [`AsrError::InvalidArgument`] when `model` has no MLX port,
    /// [`AsrError::ModelUnavailable`] when a model cannot be downloaded or loaded,
    /// [`AsrError::Inference`] when a computation fails, or [`AsrError::Actor`] when the worker
    /// has stopped.
    pub async fn scan_segments(
        &self,
        model: AsrModel,
        segments: Vec<Vec<f32>>,
    ) -> Result<Vec<Transcript>> {
        let (text, text_downloaded) = self.files(Recognizer::new(model, AsrRuntime::Mlx)?).await?;
        let (tagger, tagger_downloaded) = self
            .files(Recognizer::new(AsrModel::SenseVoice, AsrRuntime::Mlx)?)
            .await?;
        let (reply, reply_rx) = flume::bounded(1);
        self.cmd_tx
            .send_async(Command::Scan {
                text,
                tagger,
                segments,
                reply,
            })
            .await
            .map_err(|_| AsrError::actor("the recognizer worker has stopped"))?;
        let mut transcripts = reply_rx
            .recv_async()
            .await
            .map_err(|_| AsrError::actor("the recognizer worker dropped the request"))??;
        for transcript in &mut transcripts {
            transcript.downloaded = text_downloaded || tagger_downloaded;
        }
        Ok(transcripts)
    }

    /// Speech spans `(start, end)` in seconds of 16 kHz mono `samples` (FSMN-VAD on MLX), each
    /// at most `options.max_segment_frames` long; downloads the detector first when it is not
    /// cached.
    ///
    /// # Errors
    ///
    /// Returns [`AsrError::ModelUnavailable`] when the detector cannot be downloaded or loaded,
    /// [`AsrError::Inference`] when the computation fails, or [`AsrError::Actor`] when the worker
    /// has stopped.
    pub async fn detect_speech(
        &self,
        samples: Arc<[f32]>,
        options: VadOptions,
    ) -> Result<Vec<(f32, f32)>> {
        let path = if let Ok(path) = resolve_vad() {
            path
        } else {
            let _permit = self
                .downloads
                .acquire()
                .await
                .map_err(|_| AsrError::actor("model downloads are closed"))?;
            ensure_vad().await?.0
        };
        let (reply, reply_rx) = flume::bounded(1);
        self.cmd_tx
            .send_async(Command::DetectSpeech {
                path,
                samples,
                options,
                reply,
            })
            .await
            .map_err(|_| AsrError::actor("the recognizer worker has stopped"))?;
        reply_rx
            .recv_async()
            .await
            .map_err(|_| AsrError::actor("the recognizer worker dropped the request"))?
    }

    /// Unloads every resident recognizer; returns how many were loaded.
    ///
    /// # Errors
    ///
    /// Returns [`AsrError::Actor`] when the worker has stopped.
    pub async fn evict(&self) -> Result<usize> {
        let (reply, reply_rx) = flume::bounded(1);
        self.cmd_tx
            .send_async(Command::Evict { reply })
            .await
            .map_err(|_| AsrError::actor("the recognizer worker has stopped"))?;
        reply_rx
            .recv_async()
            .await
            .map_err(|_| AsrError::actor("the recognizer worker dropped the request"))
    }

    /// Stops the worker after the request in progress and joins its thread.
    ///
    /// # Errors
    ///
    /// Returns [`AsrError::Actor`] when the worker thread panicked.
    pub fn stop(&self) -> Result<()> {
        self.running.store(false, Ordering::Release);
        let (reply, reply_rx) = flume::bounded(1);
        if self.cmd_tx.send(Command::Shutdown { reply }).is_ok() {
            let _ = reply_rx.recv();
        }
        if let Ok(mut guard) = self.worker.lock()
            && let Some(handle) = guard.take()
        {
            handle
                .join()
                .map_err(|_| AsrError::actor("the recognizer worker panicked"))?;
        }
        Ok(())
    }

    /// Stops the worker (if running) and starts a fresh one with no models loaded.
    ///
    /// # Errors
    ///
    /// Returns [`AsrError::Actor`] when the new thread cannot be spawned.
    pub fn restart(&mut self) -> Result<()> {
        let _ = self.stop();
        let (cmd_tx, running, handle) = spawn_worker(Arc::clone(&self.loaded))?;
        self.cmd_tx = cmd_tx;
        self.running = running;
        if let Ok(mut guard) = self.worker.lock() {
            *guard = Some(handle);
        }
        Ok(())
    }
}

impl Drop for AsrEngine {
    fn drop(&mut self) {
        if Arc::strong_count(&self.worker) == 1 {
            let _ = self.stop();
        }
    }
}

#[allow(clippy::type_complexity)]
fn spawn_worker(
    loaded: Arc<ArcSwap<Vec<Recognizer>>>,
) -> Result<(Sender<Command>, Arc<AtomicBool>, JoinHandle<()>)> {
    let (cmd_tx, cmd_rx) = flume::bounded(CHANNEL_CAPACITY);
    let running = Arc::new(AtomicBool::new(true));
    let flag = Arc::clone(&running);
    let handle = thread::Builder::new()
        .name("index-tts-asr-worker".to_owned())
        .spawn(move || {
            Worker {
                onnx: BTreeMap::new(),
                mlx: BTreeMap::new(),
                vad: None,
                stream: None,
                loaded,
            }
            .run(&cmd_rx);
            flag.store(false, Ordering::Release);
        })
        .map_err(|err| AsrError::actor(format!("cannot spawn the recognizer worker: {err}")))?;
    Ok((cmd_tx, running, handle))
}

struct Worker {
    onnx: BTreeMap<AsrModel, OfflineRecognizer>,
    mlx: BTreeMap<AsrModel, MlxModel>,
    /// The voice activity detector, loaded on first use.
    vad: Option<Vad>,
    /// GPU stream of every MLX computation, created on first MLX use.
    stream: Option<MlxStream>,
    loaded: Arc<ArcSwap<Vec<Recognizer>>>,
}

/// One recognition before token post-processing.
struct Recognition {
    raw: Vec<RawToken>,
    language: Option<Tag>,
    emotion: Option<Tag>,
    event: Option<Tag>,
}

impl Worker {
    fn run(mut self, cmd_rx: &Receiver<Command>) {
        while let Ok(cmd) = cmd_rx.recv() {
            let mut should_break = false;
            index_tts_metal_runtime::with_autoreleasepool(|| match cmd {
                Command::Transcribe {
                    files,
                    samples,
                    reply,
                } => {
                    let _ = reply.send(self.transcribe(&files, &samples));
                }
                Command::Scan {
                    text,
                    tagger,
                    segments,
                    reply,
                } => {
                    let _ = reply.send(self.scan(&text, &tagger, &segments));
                }
                Command::DetectSpeech {
                    path,
                    samples,
                    options,
                    reply,
                } => {
                    let _ = reply.send(self.detect_speech(&path, &samples, &options));
                }
                Command::Evict { reply } => {
                    let count = self.onnx.len() + self.mlx.len();
                    self.onnx.clear();
                    self.mlx.clear();
                    self.vad = None;
                    self.publish();
                    let _ = reply.send(count);
                }
                Command::Shutdown { reply } => {
                    let _ = reply.send(());
                    should_break = true;
                }
            });
            if should_break {
                break;
            }
        }
    }

    fn publish(&self) {
        let onnx = self.onnx.keys().map(|&model| Recognizer {
            model,
            runtime: AsrRuntime::Onnx,
        });
        let mlx = self.mlx.keys().map(|&model| Recognizer {
            model,
            runtime: AsrRuntime::Mlx,
        });
        self.loaded.store(Arc::new(onnx.chain(mlx).collect()));
    }

    #[allow(
        clippy::cast_precision_loss,
        reason = "sample counts stay far below f32 precision limits"
    )]
    fn transcribe(&mut self, files: &ModelFiles, samples: &[f32]) -> Result<Transcript> {
        let recognizer = files.recognizer;
        let started = Instant::now();
        let loaded_now = self.ensure_loaded(files)?;
        let load_ms = if loaded_now {
            let ms = started.elapsed().as_secs_f64() * 1000.0;
            info!(
                model = recognizer.model.as_str(),
                runtime = recognizer.runtime.as_str(),
                load_ms = ms,
                "Loaded speech recognizer"
            );
            ms
        } else {
            0.0
        };
        let t_recognize = Instant::now();
        let recognition = match recognizer.runtime {
            AsrRuntime::Onnx => self.recognize_onnx(recognizer.model, samples)?,
            AsrRuntime::Mlx => self.recognize_mlx(recognizer.model, samples)?,
        };
        Ok(Self::finish(
            recognizer,
            recognition,
            samples,
            load_ms,
            t_recognize,
        ))
    }

    /// A batch of scan segments: text from `text`, tags (and alignment) from `tagger`, on MLX.
    fn scan(
        &mut self,
        text: &ModelFiles,
        tagger: &ModelFiles,
        segments: &[Vec<f32>],
    ) -> Result<Vec<Transcript>> {
        let started = Instant::now();
        let loaded_now = self.ensure_loaded(text)? | self.ensure_loaded(tagger)?;
        let load_ms = if loaded_now {
            started.elapsed().as_secs_f64() * 1000.0
        } else {
            0.0
        };
        let t_recognize = Instant::now();
        let missing = || AsrError::actor("recognizer missing after load");
        let text_model = self.mlx.get(&text.recognizer.model).ok_or_else(missing)?;
        let tag_model = self.mlx.get(&tagger.recognizer.model).ok_or_else(missing)?;
        let stream = self.stream.as_ref().ok_or_else(missing)?;
        let items: Vec<&[f32]> = segments.iter().map(Vec::as_slice).collect();
        let out = stream.run(|| recognize_tagged(text_model, tag_model, &items))?;
        Ok(out
            .into_iter()
            .zip(segments)
            .map(|(out, samples)| {
                let recognition = Recognition {
                    raw: out.tokens,
                    language: out.language,
                    emotion: out.emotion,
                    event: out.event,
                };
                Self::finish(text.recognizer, recognition, samples, load_ms, t_recognize)
            })
            .collect())
    }

    #[allow(
        clippy::cast_precision_loss,
        reason = "sample counts stay far below f32 precision limits"
    )]
    fn finish(
        recognizer: Recognizer,
        recognition: Recognition,
        samples: &[f32],
        load_ms: f64,
        t_recognize: Instant,
    ) -> Transcript {
        let recognize_ms = t_recognize.elapsed().as_secs_f64() * 1000.0;
        let duration = samples.len() as f32 / ASR_SAMPLE_RATE as f32;
        debug!(
            model = recognizer.model.as_str(),
            runtime = recognizer.runtime.as_str(),
            tokens = recognition.raw.len(),
            recognize_ms,
            "Recognized audio"
        );
        Transcript {
            recognizer,
            tokens: heard_tokens(recognizer.model, &recognition.raw, duration),
            language: recognition.language,
            emotion: recognition.emotion,
            event: recognition.event,
            downloaded: false,
            load_ms,
            recognize_ms,
        }
    }

    fn detect_speech(
        &mut self,
        path: &Path,
        samples: &[f32],
        options: &VadOptions,
    ) -> Result<Vec<(f32, f32)>> {
        let stream = self.stream.get_or_insert_with(MlxStream::new);
        stream.run(|| {
            if self.vad.is_none() {
                self.vad = Some(Vad::load(path)?);
            }
            self.vad
                .as_ref()
                .ok_or_else(|| AsrError::actor("detector missing after load"))?
                .detect(samples, options)
        })
    }

    /// Loads the recognizer of `files` unless resident; returns whether it was loaded now.
    fn ensure_loaded(&mut self, files: &ModelFiles) -> Result<bool> {
        let model = files.recognizer.model;
        let loaded = match files.recognizer.runtime {
            AsrRuntime::Onnx => match self.onnx.entry(model) {
                Entry::Occupied(_) => false,
                Entry::Vacant(slot) => {
                    let recognizer = OfflineRecognizer::create(&recognizer_config(files)?)
                        .ok_or_else(|| {
                            AsrError::model(model.as_str(), "sherpa-onnx failed to load it")
                        })?;
                    slot.insert(recognizer);
                    true
                }
            },
            AsrRuntime::Mlx => {
                let stream = self.stream.get_or_insert_with(MlxStream::new);
                match self.mlx.entry(model) {
                    Entry::Occupied(_) => false,
                    Entry::Vacant(slot) => {
                        slot.insert(stream.run(|| MlxModel::load(files))?);
                        true
                    }
                }
            }
        };
        if loaded {
            self.publish();
        }
        Ok(loaded)
    }

    fn recognize_onnx(&self, model: AsrModel, samples: &[f32]) -> Result<Recognition> {
        let recognizer = self
            .onnx
            .get(&model)
            .ok_or_else(|| AsrError::actor("recognizer missing after load"))?;
        let stream = recognizer.create_stream();
        stream.accept_waveform(i32::try_from(ASR_SAMPLE_RATE).unwrap_or(i32::MAX), samples);
        recognizer.decode(&stream);
        let result = stream
            .get_result()
            .ok_or_else(|| AsrError::model(model.as_str(), "the recognizer returned no result"))?;
        let timestamps = result.timestamps.unwrap_or_default();
        let durations = result.durations.unwrap_or_default();
        let raw = result
            .tokens
            .into_iter()
            .enumerate()
            .map(|(i, text)| RawToken {
                text,
                start: timestamps.get(i).copied().unwrap_or_default(),
                duration: durations.get(i).copied(),
            })
            .collect();
        Ok(Recognition {
            raw,
            language: None,
            emotion: None,
            event: None,
        })
    }

    fn recognize_mlx(&self, model: AsrModel, samples: &[f32]) -> Result<Recognition> {
        let recognizer = self
            .mlx
            .get(&model)
            .ok_or_else(|| AsrError::actor("recognizer missing after load"))?;
        let stream = self
            .stream
            .as_ref()
            .ok_or_else(|| AsrError::actor("MLX stream missing after load"))?;
        let out = stream.run(|| recognizer.recognize(samples))?;
        Ok(Recognition {
            raw: out.tokens,
            language: out.language,
            emotion: out.emotion,
            event: out.event,
        })
    }
}

/// sherpa-onnx configuration of a resolved model: no inverse text normalization (numbers stay
/// as spoken), automatic language for `SenseVoice`.
fn recognizer_config(files: &ModelFiles) -> Result<OfflineRecognizerConfig> {
    let mut config = OfflineRecognizerConfig::default();
    let model = &mut config.model_config;
    model.num_threads = ASR_THREADS;
    model.provider = Some("cpu".to_owned());
    model.tokens = Some(files.path("tokens.txt")?);
    match files.recognizer.model {
        AsrModel::SenseVoice => {
            model.sense_voice = OfflineSenseVoiceModelConfig {
                model: Some(files.path("model.int8.onnx")?),
                language: Some("auto".to_owned()),
                use_itn: false,
            };
        }
        AsrModel::Paraformer => {
            model.paraformer = OfflineParaformerModelConfig {
                model: Some(files.path("model.int8.onnx")?),
            };
        }
        AsrModel::Parakeet => {
            model.transducer = OfflineTransducerModelConfig {
                encoder: Some(files.path("encoder.int8.onnx")?),
                decoder: Some(files.path("decoder.int8.onnx")?),
                joiner: Some(files.path("joiner.int8.onnx")?),
            };
            model.model_type = Some("nemo_transducer".to_owned());
        }
    }
    Ok(config)
}

#[cfg(test)]
mod tests {
    use std::f32::consts::TAU;

    use super::{AsrEngine, Transcript};
    use crate::{
        ASR_SAMPLE_RATE,
        mlx::VadOptions,
        models::{AsrModel, AsrRuntime, Recognizer, resolve, resolve_vad},
    };

    #[test]
    fn test_should_start_and_restart_without_loading_models() -> crate::Result<()> {
        let mut engine = AsrEngine::start()?;
        assert!(engine.is_running());
        engine.restart()?;
        assert!(engine.is_running() && engine.loaded().is_empty());
        engine.stop()?;
        assert!(!engine.is_running());
        Ok(())
    }

    /// Runs when the `SenseVoice` files of `runtime` are cached: a tone yields monotonic tokens
    /// inside the recording.
    #[allow(clippy::cast_precision_loss)]
    async fn recognize_a_tone(runtime: AsrRuntime) -> crate::Result<()> {
        let recognizer = Recognizer::new(AsrModel::SenseVoice, runtime)?;
        if resolve(recognizer).is_err() {
            return Ok(());
        }
        let engine = AsrEngine::start()?;
        let samples: Vec<f32> = (0..ASR_SAMPLE_RATE)
            .map(|i| 0.1 * (TAU * 220.0 * i as f32 / ASR_SAMPLE_RATE as f32).sin())
            .collect();
        let transcript = engine.transcribe(recognizer, samples).await?;
        assert!(transcript.load_ms > 0.0);
        assert!(transcript.tokens.is_sorted_by(|a, b| a.start <= b.start));
        assert!(transcript.tokens.iter().all(|t| t.end <= 1.0));
        assert_eq!(engine.loaded(), [recognizer]);
        assert_eq!(engine.evict().await?, 1);
        assert_eq!(engine.loaded(), []);
        Ok(())
    }

    #[tokio::test]
    async fn test_should_recognize_with_a_cached_onnx_model() -> crate::Result<()> {
        recognize_a_tone(AsrRuntime::Onnx).await
    }

    #[tokio::test]
    async fn test_should_recognize_with_a_cached_mlx_model() -> crate::Result<()> {
        recognize_a_tone(AsrRuntime::Mlx).await
    }

    /// Runs when the MLX `Paraformer`, `SenseVoice` and FSMN-VAD files are cached: speech spans
    /// stay inside the recording, and a batch of scan segments matches the segments recognized
    /// one at a time.
    #[tokio::test]
    #[allow(clippy::cast_precision_loss)]
    async fn test_should_scan_segments_in_batches_like_one_at_a_time() -> crate::Result<()> {
        let text = Recognizer::new(AsrModel::Paraformer, AsrRuntime::Mlx)?;
        let tagger = Recognizer::new(AsrModel::SenseVoice, AsrRuntime::Mlx)?;
        if resolve(text).is_err() || resolve(tagger).is_err() || resolve_vad().is_err() {
            return Ok(());
        }
        let engine = AsrEngine::start()?;
        let tone = |secs: u32, hz: f32| -> Vec<f32> {
            (0..ASR_SAMPLE_RATE * secs)
                .map(|i| 0.1 * (TAU * hz * i as f32 / ASR_SAMPLE_RATE as f32).sin())
                .collect()
        };
        let mut recording = vec![0.0_f32; ASR_SAMPLE_RATE as usize];
        recording.extend(tone(2, 300.0));
        recording.extend(vec![0.0_f32; ASR_SAMPLE_RATE as usize]);
        let spans = engine
            .detect_speech(recording.into(), VadOptions::default())
            .await?;
        assert!(
            spans.iter().all(|&(s, e)| 0.0 <= s && s < e && e <= 4.0),
            "{spans:?}"
        );
        let segments = vec![tone(1, 220.0), tone(3, 440.0)];
        let batch = engine
            .scan_segments(AsrModel::Paraformer, segments.clone())
            .await?;
        assert_eq!(batch.len(), 2);
        for (segment, batched) in segments.into_iter().zip(&batch) {
            let alone = engine
                .scan_segments(AsrModel::Paraformer, vec![segment])
                .await?;
            let texts = |t: &[Transcript]| -> Vec<Vec<String>> {
                t.iter()
                    .map(|t| t.tokens.iter().map(|u| u.text.clone()).collect())
                    .collect()
            };
            assert_eq!(texts(&alone), texts(std::slice::from_ref(batched)));
            assert!(batched.tokens.is_sorted_by(|a, b| a.start <= b.start));
        }
        assert_eq!(engine.loaded(), [tagger, text]);
        Ok(())
    }
}
