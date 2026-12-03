//! [`ScanJob`]: transcription of a long recording on the Apple GPU (`itts scan`). Voice
//! activity detection splits the recording into speech segments of at most 25 s; each segment
//! is recognized (Paraformer or `SenseVoice` on MLX) and tagged with its language, emotion and
//! audio event (`SenseVoice`), and every character or word gets a start and end in the
//! recording.
//!
//! A scan is a stream of [`ScanEvent`]s: one `scan` header, one `segment` per speech segment
//! in time order, then `done`. `itts scan` writes them as JSON Lines; this stream is the
//! transcript format Motif clips read (`specs/itts-scan-design.md`). Running a scan needs the
//! `asr` feature; the job and event types are always available.

use std::{
    path::{Path, PathBuf},
    str::FromStr,
};

use index_tts_rs_asr::{
    AsrModel, AsrRuntime, Recognizer, SpokenLanguage,
    models::{VAD_NAME, VAD_SOURCES},
};
use index_tts_rs_core::config::{EngineConfig, Language};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use typed_builder::TypedBuilder;

use crate::{
    error::ServiceError,
    listen::{RecognizedTag, RecognizerInfo, check_audio_path, spoken_language},
    request::{PathPolicy, resolve_input_path},
};

/// Version of the scan stream format; changes when a field changes meaning or is removed.
pub const SCAN_FORMAT_VERSION: u32 = 1;
/// Longest recording one scan accepts, in seconds (4 hours).
pub const MAX_SCAN_SECS: f32 = 4.0 * 3600.0;
/// Default and largest segment length, in seconds.
pub const MAX_SEGMENT_SECS: f32 = 25.0;
/// Smallest segment length limit accepted, in seconds.
pub const MIN_SEGMENT_SECS: f32 = 5.0;

/// A scan request.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema, TypedBuilder)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
#[builder(field_defaults(default, setter(strip_option)))]
#[non_exhaustive]
pub struct ScanJob {
    /// Recording (`.wav`/`.mp3`/`.flac`/`.m4a`, any sample rate, at most 4 hours).
    #[builder(!default, setter(!strip_option, into))]
    pub audio: PathBuf,
    /// Spoken language: `zh`, `zh/en`, `yue`, `ja`, `en` (default from config).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[builder(setter(into))]
    pub lang: Option<String>,
    /// Text recognizer: `paraformer` (Mandarin; default for `zh` and `zh/en`) or `sense-voice`
    /// (zh, yue, ja, en; default otherwise). Both run on MLX.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[builder(setter(into))]
    pub model: Option<String>,
    /// Longest segment in seconds (5 to 25, default 25); longer speech is cut at its quietest
    /// moment.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_segment_secs: Option<f32>,
}

/// A validated [`ScanJob`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct PreparedScan {
    /// Absolute recording path.
    pub audio: PathBuf,
    /// Spoken language.
    pub language: SpokenLanguage,
    /// Text recognizer (MLX).
    pub recognizer: Recognizer,
    /// Tagging recognizer (`SenseVoice` on MLX).
    pub tagger: Recognizer,
    /// Longest segment in seconds.
    pub max_segment_secs: f32,
}

impl ScanJob {
    /// Makes `audio` absolute against `base` (it must exist).
    ///
    /// # Errors
    ///
    /// Returns [`ServiceError`] with `INVALID_ARGUMENT` when the path is not readable.
    pub fn resolve_paths(&mut self, base: &Path) -> Result<(), ServiceError> {
        self.audio = resolve_input_path(base, &self.audio, "audio")?;
        Ok(())
    }

    /// Validates the job.
    ///
    /// # Errors
    ///
    /// Returns `INVALID_ARGUMENT` for an unknown language or model, a model without an MLX
    /// port or that does not recognize the language, a segment limit outside 5–25 s, or a path
    /// that is relative or forbidden by `policy`.
    ///
    /// # Examples
    ///
    /// ```
    /// use index_tts_rs_core::config::EngineConfig;
    /// use index_tts_rs_service::{PathPolicy, ScanJob};
    ///
    /// let job = ScanJob::builder().audio("/tmp/podcast.mp3").lang("zh").build();
    /// let prepared = job.prepare(&EngineConfig::default(), PathPolicy::LocalAbsolute)?;
    /// assert_eq!(prepared.recognizer.to_string(), "paraformer (mlx)");
    /// let job = ScanJob::builder().audio("/tmp/talk.mp3").lang("en").build();
    /// let prepared = job.prepare(&EngineConfig::default(), PathPolicy::LocalAbsolute)?;
    /// assert_eq!(prepared.recognizer.to_string(), "sense-voice (mlx)");
    /// # Ok::<(), index_tts_rs_service::ServiceError>(())
    /// ```
    pub fn prepare(
        &self,
        config: &EngineConfig,
        policy: PathPolicy,
    ) -> Result<PreparedScan, ServiceError> {
        check_audio_path(&self.audio, policy)?;
        let language = match self.lang.as_deref() {
            Some(code) => Language::from_str(code)?,
            None => config.default_language,
        };
        let language = spoken_language(language)?;
        let model = match self.model.as_deref().map(AsrModel::from_str).transpose()? {
            Some(model) => AsrModel::choose(Some(model), language)?,
            None if AsrModel::Paraformer.supports(language) => AsrModel::Paraformer,
            None => AsrModel::SenseVoice,
        };
        let max_segment_secs = self.max_segment_secs.unwrap_or(MAX_SEGMENT_SECS);
        if !(MIN_SEGMENT_SECS..=MAX_SEGMENT_SECS).contains(&max_segment_secs) {
            return Err(ServiceError::invalid(format!(
                "maxSegmentSecs must be between {MIN_SEGMENT_SECS} and {MAX_SEGMENT_SECS}, got \
                 {max_segment_secs}"
            )));
        }
        Ok(PreparedScan {
            audio: self.audio.clone(),
            language,
            recognizer: Recognizer::new(model, AsrRuntime::Mlx)?,
            tagger: Recognizer::new(AsrModel::SenseVoice, AsrRuntime::Mlx)?,
            max_segment_secs,
        })
    }
}

/// The voice activity detector of a scan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub struct DetectorInfo {
    /// Model: `fsmn-vad`.
    pub model: String,
    /// Hugging Face repository of the weights.
    pub repo: String,
    /// Pinned repository revision.
    pub revision: String,
    /// Longest segment in seconds.
    pub max_segment_secs: f32,
}

impl DetectorInfo {
    fn new(max_segment_secs: f32) -> Self {
        let source = VAD_SOURCES.first();
        Self {
            model: VAD_NAME.to_owned(),
            repo: source.map(|s| s.repo).unwrap_or_default().to_owned(),
            revision: source.map(|s| s.revision).unwrap_or_default().to_owned(),
            max_segment_secs,
        }
    }
}

/// The first line of a scan: what was scanned and with which models.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub struct ScanHeader {
    /// Format version ([`SCAN_FORMAT_VERSION`]).
    pub version: u32,
    /// Absolute recording path.
    pub audio: PathBuf,
    /// Recording duration in seconds.
    pub duration_secs: f32,
    /// Spoken language requested (`zh`, `zh/en`, `yue`, `ja`, `en`).
    pub lang: String,
    /// Text recognizer.
    pub recognizer: RecognizerInfo,
    /// Recognizer of the language, emotion and event tags.
    pub tagger: RecognizerInfo,
    /// Voice activity detector.
    pub detector: DetectorInfo,
}

/// Kind of a [`ScanUnit`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub enum UnitKind {
    /// One CJK character (or kana, hangul).
    Char,
    /// One Latin word or number.
    Word,
}

/// One recognized character or word, timed in the recording.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub struct ScanUnit {
    /// Text as recognized.
    pub text: String,
    /// Character or word.
    pub kind: UnitKind,
    /// Start in seconds from the start of the recording.
    pub start: f32,
    /// End in seconds (the next unit's start, at most 0.5 s after this start, within the
    /// segment).
    pub end: f32,
}

/// One speech segment.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub struct ScanSegment {
    /// Index in the scan, from 0.
    pub id: usize,
    /// Start in seconds from the start of the recording.
    pub start: f32,
    /// End in seconds.
    pub end: f32,
    /// Recognized text: CJK characters run together, Latin words separated by spaces (empty for
    /// a segment without words, such as laughter or music).
    pub text: String,
    /// Characters and words in order.
    pub units: Vec<ScanUnit>,
    /// Spoken language (`zh`, `en`, `yue`, `ja`, `ko`, `nospeech`, …).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language: Option<RecognizedTag>,
    /// Speech emotion (`neutral`, `happy`, `sad`, `angry`, …).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub emotion: Option<RecognizedTag>,
    /// Dominant audio event (`speech`, `bgm`, `laughter`, `applause`, …).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub event: Option<RecognizedTag>,
}

/// Milliseconds spent in each stage of a scan.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub struct ScanTimings {
    /// Reading, decoding, and resampling the audio.
    pub audio_ms: f64,
    /// Voice activity detection (detector loading included).
    pub detect_ms: f64,
    /// Loading the recognizers (first use; downloads not included).
    pub load_ms: f64,
    /// Recognition and tagging of every segment.
    pub recognize_ms: f64,
    /// Total, including first-use downloads.
    pub total_ms: f64,
}

/// The last line of a scan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub struct ScanSummary {
    /// Segments emitted.
    pub segments: usize,
    /// Characters and words recognized.
    pub units: usize,
    /// Seconds of the recording inside segments.
    pub speech_secs: f32,
    /// Recording duration in seconds.
    pub duration_secs: f32,
    /// Wall-clock seconds spent.
    pub scan_secs: f64,
    /// Whether a model was downloaded for this scan.
    #[serde(default, skip_serializing_if = "is_false")]
    pub model_downloaded: bool,
    /// Per-stage milliseconds.
    pub timings: ScanTimings,
}

/// One line of a scan stream.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "type", rename_all = "camelCase")]
#[non_exhaustive]
pub enum ScanEvent {
    /// The header, first.
    Scan(ScanHeader),
    /// One speech segment, in time order.
    Segment(ScanSegment),
    /// The summary, last.
    Done(ScanSummary),
}

#[allow(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde skip_serializing_if signature"
)]
const fn is_false(value: &bool) -> bool {
    !*value
}

#[cfg(feature = "asr")]
pub use run::run_scan;

#[cfg(feature = "asr")]
mod run {
    use std::{path::PathBuf, sync::Arc, time::Instant};

    use index_tts_rs_asr::{
        ASR_SAMPLE_RATE, AsrEngine, AsrModel, Transcript, VadOptions, heard_text, is_cjk,
    };
    use index_tts_rs_core::dsp::{
        audio::{DecodeLimits, decode_audio_file_with},
        resample_sinc_hann,
    };
    use tokio::task::spawn_blocking;

    use super::{
        DetectorInfo, MAX_SCAN_SECS, PreparedScan, SCAN_FORMAT_VERSION, ScanEvent, ScanHeader,
        ScanSegment, ScanSummary, ScanTimings, ScanUnit, UnitKind,
    };
    use crate::{
        error::{ErrorCode, ServiceError},
        listen::{MIN_LISTEN_SECS, RecognizerInfo, tag},
    };

    /// VAD frames per second.
    const VAD_FRAMES_PER_SEC: f32 = 100.0;
    /// Consecutive segments recognized before their events are emitted.
    const WINDOW_SEGMENTS: usize = 48;
    /// Segments recognized in one GPU pass at most.
    const BATCH_SEGMENTS: usize = 16;
    /// Padded seconds of audio in one GPU pass at most (items × longest item).
    const BATCH_PADDED_SECS: f32 = 240.0;

    /// Scans a prepared job on `asr`, handing each event to `emit` as soon as it is known.
    /// Returns the summary (also emitted last).
    ///
    /// # Errors
    ///
    /// Returns `AUDIO_DECODE_FAILED` for unreadable audio, `INVALID_ARGUMENT` for a recording
    /// shorter than 0.1 s, `TOO_LONG` beyond 4 hours, `MODEL_UNAVAILABLE` when a model cannot be
    /// downloaded or loaded, or the error `emit` returns.
    pub async fn run_scan(
        asr: &AsrEngine,
        prepared: PreparedScan,
        mut emit: impl FnMut(&ScanEvent) -> Result<(), ServiceError>,
    ) -> Result<ScanSummary, ServiceError> {
        let started = Instant::now();
        let samples: Arc<[f32]> = load_long(prepared.audio.clone()).await?.into();
        #[allow(clippy::cast_precision_loss, reason = "at most hours of samples")]
        let duration_secs = samples.len() as f32 / ASR_SAMPLE_RATE as f32;
        if duration_secs < MIN_LISTEN_SECS {
            return Err(ServiceError::invalid(format!(
                "the recording is {duration_secs:.2} s long; at least {MIN_LISTEN_SECS} s is \
                 needed"
            )));
        }
        if duration_secs > MAX_SCAN_SECS {
            return Err(ServiceError::new(
                ErrorCode::TooLong,
                format!(
                    "the recording is {:.1} h long; one scan takes at most {:.0} h",
                    duration_secs / 3600.0,
                    MAX_SCAN_SECS / 3600.0
                ),
            )
            .with_hint("split the recording into parts of at most 4 hours"));
        }
        let audio_ms = started.elapsed().as_secs_f64() * 1000.0;
        emit(&ScanEvent::Scan(ScanHeader {
            version: SCAN_FORMAT_VERSION,
            audio: prepared.audio.clone(),
            duration_secs,
            lang: language_code(prepared.language).to_owned(),
            recognizer: RecognizerInfo::new(prepared.recognizer),
            tagger: RecognizerInfo::new(prepared.tagger),
            detector: DetectorInfo::new(prepared.max_segment_secs),
        }))?;
        let t_detect = Instant::now();
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "at most 2,500 frames"
        )]
        let options = VadOptions {
            max_segment_frames: (prepared.max_segment_secs * VAD_FRAMES_PER_SEC) as usize,
            ..VadOptions::default()
        };
        let spans = asr.detect_speech(Arc::clone(&samples), options).await?;
        let detect_ms = t_detect.elapsed().as_secs_f64() * 1000.0;
        let mut timings = ScanTimings {
            audio_ms,
            detect_ms,
            ..ScanTimings::default()
        };
        let mut summary = ScanSummary {
            segments: 0,
            units: 0,
            speech_secs: 0.0,
            duration_secs,
            scan_secs: 0.0,
            model_downloaded: false,
            timings,
        };
        for (window_index, window) in spans.chunks(WINDOW_SEGMENTS).enumerate() {
            let first_id = window_index * WINDOW_SEGMENTS;
            let transcripts = recognize_window(
                asr,
                prepared.recognizer.model,
                &samples,
                window,
                &mut timings,
                &mut summary,
            )
            .await?;
            for (offset, (&(start, end), transcript)) in window.iter().zip(transcripts).enumerate()
            {
                let Some(transcript) = transcript else {
                    continue;
                };
                let segment = segment(first_id + offset, start, end, transcript);
                summary.segments += 1;
                summary.units += segment.units.len();
                summary.speech_secs += end - start;
                emit(&ScanEvent::Segment(segment))?;
            }
        }
        summary.scan_secs = started.elapsed().as_secs_f64();
        timings.total_ms = summary.scan_secs * 1000.0;
        summary.timings = timings;
        emit(&ScanEvent::Done(summary.clone()))?;
        Ok(summary)
    }

    /// Recognizes the segments of a window in batches; one transcript per segment, in window
    /// order.
    async fn recognize_window(
        asr: &AsrEngine,
        model: AsrModel,
        samples: &[f32],
        window: &[(f32, f32)],
        timings: &mut ScanTimings,
        summary: &mut ScanSummary,
    ) -> Result<Vec<Option<Transcript>>, ServiceError> {
        let mut transcripts: Vec<Option<Transcript>> = vec![None; window.len()];
        for batch in batches(window) {
            let segments: Vec<Vec<f32>> = batch
                .iter()
                .map(|&i| {
                    let (start, end) = window.get(i).copied().unwrap_or_default();
                    let range = sample_index(start)..sample_index(end).min(samples.len());
                    samples.get(range).unwrap_or_default().to_vec()
                })
                .collect();
            let out = asr.scan_segments(model, segments).await?;
            if let Some(first) = out.first() {
                timings.load_ms += first.load_ms;
                timings.recognize_ms += first.recognize_ms;
                summary.model_downloaded |= first.downloaded;
            }
            for (i, transcript) in batch.into_iter().zip(out) {
                if let Some(slot) = transcripts.get_mut(i) {
                    *slot = Some(transcript);
                }
            }
        }
        Ok(transcripts)
    }

    /// The event of segment `id` spanning `start..end` seconds of the recording.
    fn segment(id: usize, start: f32, end: f32, transcript: Transcript) -> ScanSegment {
        let units = transcript
            .tokens
            .iter()
            .map(|token| ScanUnit {
                text: token.text.clone(),
                kind: if token.text.chars().next().is_some_and(is_cjk) {
                    UnitKind::Char
                } else {
                    UnitKind::Word
                },
                start: round_ms(start + token.start),
                end: round_ms(start + token.end),
            })
            .collect();
        ScanSegment {
            id,
            start: round_ms(start),
            end: round_ms(end),
            text: heard_text(&transcript.tokens),
            units,
            language: transcript.language.map(tag),
            emotion: transcript.emotion.map(tag),
            event: transcript.event.map(tag),
        }
    }

    /// Groups the segments of a window (indices into it) into GPU passes: sorted by length so
    /// items of a pass are padded little, at most [`BATCH_SEGMENTS`] items and
    /// [`BATCH_PADDED_SECS`] padded seconds per pass.
    fn batches(window: &[(f32, f32)]) -> Vec<Vec<usize>> {
        let mut order: Vec<usize> = (0..window.len()).collect();
        let length = |i: &usize| window.get(*i).map_or(0.0, |(s, e)| e - s);
        order.sort_by(|a, b| length(a).total_cmp(&length(b)));
        let mut out: Vec<Vec<usize>> = Vec::new();
        for i in order {
            let fits = out.last().is_some_and(|batch| {
                #[allow(clippy::cast_precision_loss, reason = "at most 16 items")]
                let padded = (batch.len() + 1) as f32 * length(&i);
                batch.len() < BATCH_SEGMENTS && padded <= BATCH_PADDED_SECS
            });
            match out.last_mut() {
                Some(batch) if fits => batch.push(i),
                _ => out.push(vec![i]),
            }
        }
        out
    }

    /// Decodes `path` (at most a little over [`MAX_SCAN_SECS`] at 48 kHz) to mono 16 kHz on a
    /// blocking thread.
    async fn load_long(path: PathBuf) -> Result<Vec<f32>, ServiceError> {
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "a fixed number of hours"
        )]
        let limits = DecodeLimits::long_form(MAX_SCAN_SECS as usize + 60);
        spawn_blocking(move || {
            let decoded = decode_audio_file_with(&path, limits).map_err(ServiceError::from)?;
            resample_sinc_hann(&decoded.samples, decoded.sample_rate, ASR_SAMPLE_RATE)
                .map_err(ServiceError::from)
        })
        .await
        .map_err(|err| ServiceError::internal(format!("audio decoding task failed: {err}")))?
    }

    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss,
        reason = "non-negative times of at most hours"
    )]
    fn sample_index(secs: f32) -> usize {
        (secs.max(0.0) * ASR_SAMPLE_RATE as f32).round() as usize
    }

    /// Rounds seconds to whole milliseconds (the precision the times carry).
    fn round_ms(secs: f32) -> f32 {
        (secs * 1000.0).round() / 1000.0
    }

    const fn language_code(language: index_tts_rs_asr::SpokenLanguage) -> &'static str {
        use index_tts_rs_asr::SpokenLanguage;
        match language {
            SpokenLanguage::Zh => "zh",
            SpokenLanguage::ZhEn => "zh/en",
            SpokenLanguage::Yue => "yue",
            SpokenLanguage::Ja => "ja",
            _ => "en",
        }
    }

    #[cfg(test)]
    mod tests {
        use super::batches;

        #[test]
        fn test_should_batch_segments_of_similar_length() {
            let window = [
                (0.0, 20.0),
                (21.0, 23.0),
                (24.0, 44.0),
                (45.0, 46.0),
                (47.0, 60.0),
            ];
            let got = batches(&window);
            assert_eq!(got, vec![vec![3, 1, 4, 0, 2]]);
            let long: Vec<(f32, f32)> = (0..20_u16)
                .map(|i| (f32::from(i) * 30.0, f32::from(i) * 30.0 + 25.0))
                .collect();
            let got = batches(&long);
            assert!(got.iter().all(|b| b.len() * 25 <= 240), "{got:?}");
            assert_eq!(got.iter().map(Vec::len).sum::<usize>(), 20);
        }
    }
}

#[cfg(test)]
mod tests {
    use index_tts_rs_core::config::EngineConfig;
    use serde_json::{json, to_value};

    use super::{ScanEvent, ScanJob, ScanUnit, UnitKind};
    use crate::{ErrorCode, PathPolicy};

    fn prepare(lang: &str, model: Option<&str>, max: Option<f32>) -> Result<String, ErrorCode> {
        let mut job = ScanJob::builder()
            .audio("/tmp/podcast.wav")
            .lang(lang)
            .build();
        job.model = model.map(str::to_owned);
        job.max_segment_secs = max;
        job.prepare(&EngineConfig::default(), PathPolicy::LocalAbsolute)
            .map(|p| p.recognizer.to_string())
            .map_err(|e| e.code)
    }

    #[test]
    fn test_should_choose_an_mlx_recognizer_per_language() {
        assert_eq!(prepare("zh", None, None).as_deref(), Ok("paraformer (mlx)"));
        assert_eq!(
            prepare("zh/en", None, None).as_deref(),
            Ok("paraformer (mlx)")
        );
        assert_eq!(
            prepare("ja", None, None).as_deref(),
            Ok("sense-voice (mlx)")
        );
        assert_eq!(
            prepare("en", None, None).as_deref(),
            Ok("sense-voice (mlx)")
        );
        assert_eq!(
            prepare("zh", Some("sense-voice"), None).as_deref(),
            Ok("sense-voice (mlx)")
        );
    }

    #[test]
    fn test_should_reject_unsupported_scans() {
        assert_eq!(
            prepare("en", Some("parakeet"), None),
            Err(ErrorCode::InvalidArgument)
        );
        assert_eq!(
            prepare("ja", Some("paraformer"), None),
            Err(ErrorCode::InvalidArgument)
        );
        assert_eq!(
            prepare("zh", None, Some(60.0)),
            Err(ErrorCode::InvalidArgument)
        );
        assert_eq!(
            prepare("zh", None, Some(2.0)),
            Err(ErrorCode::InvalidArgument)
        );
        assert!(prepare("zh", None, Some(10.0)).is_ok());
    }

    #[test]
    fn test_should_tag_events_with_their_type() -> serde_json::Result<()> {
        let unit = ScanUnit {
            text: "从".to_owned(),
            kind: UnitKind::Char,
            start: 1.25,
            end: 1.5,
        };
        assert_eq!(
            to_value(&unit)?,
            json!({"text": "从", "kind": "char", "start": 1.25, "end": 1.5})
        );
        let done: ScanEvent = serde_json::from_value(json!({
            "type": "done", "segments": 1, "units": 2, "speechSecs": 3.0, "durationSecs": 4.0,
            "scanSecs": 0.5, "timings": {"audioMs": 1.0, "detectMs": 2.0, "loadMs": 0.0,
            "recognizeMs": 3.0, "totalMs": 6.0}
        }))?;
        assert!(matches!(done, ScanEvent::Done(s) if s.units == 2));
        Ok(())
    }
}
