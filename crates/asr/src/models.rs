//! The recognizer models itts can run, on which runtime, where their files live, and first-use
//! downloads.
//!
//! A [`Recognizer`] is a model on a runtime: ONNX Runtime (pinned sherpa-onnx exports) or MLX
//! (pinned GGUF builds published by the `FunASR` authors). Every file is a pinned revision of a
//! Hugging Face Hub repository. Files are looked up in the Hub cache (`HF_HUB_CACHE`,
//! `$HF_HOME/hub`, `~/.cache/huggingface/hub`) and must have their recorded sizes; a fresh
//! download is also checked against its BLAKE3 digest.

use std::{
    env, fmt,
    path::{Path, PathBuf},
    str::FromStr,
};

use crate::error::{AsrError, Result};

/// The language a recording is spoken in, as far as recognizer choice is concerned.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum SpokenLanguage {
    /// Mandarin Chinese.
    Zh,
    /// Mandarin mixed with English words.
    ZhEn,
    /// Cantonese.
    Yue,
    /// Japanese.
    Ja,
    /// English.
    En,
}

/// A local speech recognizer model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[non_exhaustive]
pub enum AsrModel {
    /// SenseVoice-Small (non-autoregressive CTC; zh, yue, ja, en, mixed zh/en).
    SenseVoice,
    /// Paraformer-large (non-autoregressive CIF; zh and mixed zh/en).
    Paraformer,
    /// Parakeet-TDT 0.6B v2 (transducer; English).
    Parakeet,
}

/// The runtime a recognizer runs on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
#[non_exhaustive]
pub enum AsrRuntime {
    /// ONNX Runtime on the CPU (sherpa-onnx, int8 exports).
    #[default]
    Onnx,
    /// MLX on the Apple GPU (float16 GGUF weights).
    Mlx,
}

impl AsrRuntime {
    /// Every runtime.
    pub const ALL: [Self; 2] = [Self::Onnx, Self::Mlx];

    /// Wire name (`onnx`, `mlx`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Onnx => "onnx",
            Self::Mlx => "mlx",
        }
    }

    /// Name reported as the recognizer's `name` (`sherpa-onnx`, `mlx`).
    #[must_use]
    pub const fn engine_name(self) -> &'static str {
        match self {
            Self::Onnx => "sherpa-onnx",
            Self::Mlx => "mlx",
        }
    }
}

impl fmt::Display for AsrRuntime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for AsrRuntime {
    type Err = AsrError;

    fn from_str(value: &str) -> Result<Self> {
        Self::ALL
            .into_iter()
            .find(|runtime| runtime.as_str() == value)
            .ok_or_else(|| {
                AsrError::invalid(format!(
                    "unknown speech recognition runtime `{value}`; expected onnx or mlx"
                ))
            })
    }
}

/// One file of a model snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelFile {
    /// Path inside the repository.
    pub name: &'static str,
    /// Size in bytes.
    pub size: u64,
    /// BLAKE3 digest (hex) checked after a download.
    pub blake3: &'static str,
}

/// Files of one pinned Hugging Face Hub repository revision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelSource {
    /// Repository id (`owner/name`).
    pub repo: &'static str,
    /// Pinned revision (commit).
    pub revision: &'static str,
    /// Files used from it.
    pub files: &'static [ModelFile],
}

const SENSE_VOICE_FILES: &[ModelFile] = &[
    ModelFile {
        name: "model.int8.onnx",
        size: 239_233_841,
        blake3: "3171a61e94132c6270584b5a0f2f100289d5958c28795695a4d43ef23660ab8e",
    },
    ModelFile {
        name: "tokens.txt",
        size: 315_894,
        blake3: "dc65b6ac2b8bab079278769054812b6972114f2f515983491dfd7750e20987e1",
    },
];

const PARAFORMER_FILES: &[ModelFile] = &[
    ModelFile {
        name: "model.int8.onnx",
        size: 243_371_218,
        blake3: "fd0662a68b9b38c3c8771f74ccc8beb0a8fad117a62fb7eb0bb7972c2f2609a0",
    },
    ModelFile {
        name: "tokens.txt",
        size: 75_756,
        blake3: "9c19ad99b316b3a07d1cf08d4baea01a29fa70549b6845d94966d7222bc14d7d",
    },
];

const PARAKEET_FILES: &[ModelFile] = &[
    ModelFile {
        name: "encoder.int8.onnx",
        size: 652_184_296,
        blake3: "6c6819389f60b03c7ece6d7252482872d5a7cb3a56912c55f04da1fe48a42f98",
    },
    ModelFile {
        name: "decoder.int8.onnx",
        size: 7_257_753,
        blake3: "a6918fd115a447954740266f9574893a70d689f65ee46e0c36f41839f9000163",
    },
    ModelFile {
        name: "joiner.int8.onnx",
        size: 1_739_080,
        blake3: "3d82238adbbeac2d7d1e1f2cfc384914fb0815b36d2f6664b990c397e2545092",
    },
    ModelFile {
        name: "tokens.txt",
        size: 9_384,
        blake3: "2f9d32dbe3d0cd0e299a5c4764c56d841f5dc8625b6dfe65c3d4940938beac8d",
    },
];

const SENSE_VOICE_GGUF_FILES: &[ModelFile] = &[ModelFile {
    name: "sensevoice-small-f16.gguf",
    size: 470_197_600,
    blake3: "1b7431e799fd736b86dfb3b2d798f0da577b886024cb8aa47fdd3a76c206bd2c",
}];

/// The feature normalization of `SenseVoice` (the GGUF build stores it incorrectly).
const SENSE_VOICE_MVN_FILES: &[ModelFile] = &[ModelFile {
    name: "am.mvn",
    size: 11_203,
    blake3: "c4130da8b4faba1d6bb2f4040d48cb7dee7c93553a58cbb6e4fb43b6f06ddb7e",
}];

const SENSE_VOICE_ONNX_SOURCES: &[ModelSource] = &[ModelSource {
    repo: "csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17",
    revision: "2365baeacb507f821a0c8120fcee3d484dba7a07",
    files: SENSE_VOICE_FILES,
}];

const PARAFORMER_ONNX_SOURCES: &[ModelSource] = &[ModelSource {
    repo: "csukuangfj/sherpa-onnx-paraformer-zh-2023-09-14",
    revision: "def027084691107096b5ebba69785756d63de6c5",
    files: PARAFORMER_FILES,
}];

const PARAKEET_ONNX_SOURCES: &[ModelSource] = &[ModelSource {
    repo: "csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8",
    revision: "1ab9323565ddb038682214b292f588070a538ce2",
    files: PARAKEET_FILES,
}];

const SENSE_VOICE_MLX_SOURCES: &[ModelSource] = &[
    ModelSource {
        repo: "FunAudioLLM/SenseVoiceSmall-GGUF",
        revision: "90c1c61912018b70ada0fcc024ea24aca62f2e63",
        files: SENSE_VOICE_GGUF_FILES,
    },
    ModelSource {
        repo: "FunAudioLLM/SenseVoiceSmall",
        revision: "3847d57b6bdf2dd8875cb1508d2af43d80a16bf7",
        files: SENSE_VOICE_MVN_FILES,
    },
];

const PARAFORMER_GGUF_FILES: &[ModelFile] = &[ModelFile {
    name: "paraformer-f16.gguf",
    size: 435_113_344,
    blake3: "5695f14cc67e4ddacc32d52ebb316d112b66a79290b6acdaad7b8b5a448bb805",
}];

const PARAFORMER_MLX_SOURCES: &[ModelSource] = &[ModelSource {
    repo: "FunAudioLLM/Paraformer-GGUF",
    revision: "1a5063b305a2b4e418ccffaf7be2c02a3cac6c89",
    files: PARAFORMER_GGUF_FILES,
}];

/// File of the FSMN voice activity detector (MLX runtime).
pub const VAD_FILE: &str = "fsmn-vad.gguf";

/// The pinned FSMN-VAD build `itts scan` splits recordings with.
pub const VAD_SOURCES: &[ModelSource] = &[ModelSource {
    repo: "FunAudioLLM/fsmn-vad-GGUF",
    revision: "6840bae4c5c92ee8c04faaf4db23dd0105098d7f",
    files: &[ModelFile {
        name: VAD_FILE,
        size: 1_720_512,
        blake3: "c8d914ff8c28b36290b90290e6f97426cfea5b0733c8c253136721191411bb16",
    }],
}];

impl AsrModel {
    /// Every model, in documentation order.
    pub const ALL: [Self; 3] = [Self::SenseVoice, Self::Paraformer, Self::Parakeet];

    /// Wire name (`sense-voice`, `paraformer`, `parakeet`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SenseVoice => "sense-voice",
            Self::Paraformer => "paraformer",
            Self::Parakeet => "parakeet",
        }
    }

    /// Runtimes this model runs on (`Parakeet` has no MLX port).
    #[must_use]
    pub const fn runs_on(self, runtime: AsrRuntime) -> bool {
        match runtime {
            AsrRuntime::Onnx => true,
            AsrRuntime::Mlx => matches!(self, Self::SenseVoice | Self::Paraformer),
        }
    }

    /// Whether this model recognizes `language`.
    #[must_use]
    pub const fn supports(self, language: SpokenLanguage) -> bool {
        match self {
            Self::SenseVoice => true,
            Self::Paraformer => matches!(language, SpokenLanguage::Zh | SpokenLanguage::ZhEn),
            Self::Parakeet => matches!(language, SpokenLanguage::En),
        }
    }

    /// The model used when a request does not name one: `Paraformer` for Mandarin (as accurate
    /// as `SenseVoice` on the evaluation, with fewer one-character mishearings), `SenseVoice` for
    /// Cantonese and Japanese, `Parakeet` for English.
    ///
    /// ```
    /// use index_tts_rs_asr::{AsrModel, SpokenLanguage};
    /// assert_eq!(AsrModel::default_for(SpokenLanguage::Zh), AsrModel::Paraformer);
    /// assert_eq!(AsrModel::default_for(SpokenLanguage::Yue), AsrModel::SenseVoice);
    /// assert_eq!(AsrModel::default_for(SpokenLanguage::En), AsrModel::Parakeet);
    /// ```
    #[must_use]
    pub const fn default_for(language: SpokenLanguage) -> Self {
        match language {
            SpokenLanguage::Zh | SpokenLanguage::ZhEn => Self::Paraformer,
            SpokenLanguage::En => Self::Parakeet,
            _ => Self::SenseVoice,
        }
    }

    /// `model` if given (it must support `language`), else [`Self::default_for`].
    ///
    /// # Errors
    ///
    /// Returns [`AsrError::InvalidArgument`] when the model does not recognize the language.
    pub fn choose(model: Option<Self>, language: SpokenLanguage) -> Result<Self> {
        match model {
            None => Ok(Self::default_for(language)),
            Some(model) if model.supports(language) => Ok(model),
            Some(model) => Err(AsrError::invalid(format!(
                "model `{model}` does not recognize {language:?} speech"
            ))),
        }
    }
}

/// A model on a runtime: what recognizes a recording, and what identifies its output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Recognizer {
    /// The model.
    pub model: AsrModel,
    /// The runtime.
    pub runtime: AsrRuntime,
}

impl Recognizer {
    /// `model` on `runtime`.
    ///
    /// # Errors
    ///
    /// Returns [`AsrError::InvalidArgument`] when the model has no port to the runtime.
    ///
    /// ```
    /// use index_tts_rs_asr::{AsrModel, AsrRuntime, Recognizer};
    /// assert!(Recognizer::new(AsrModel::SenseVoice, AsrRuntime::Mlx).is_ok());
    /// assert!(Recognizer::new(AsrModel::Parakeet, AsrRuntime::Mlx).is_err());
    /// ```
    pub fn new(model: AsrModel, runtime: AsrRuntime) -> Result<Self> {
        if model.runs_on(runtime) {
            Ok(Self { model, runtime })
        } else {
            Err(AsrError::invalid(format!(
                "model `{model}` does not run on the `{runtime}` runtime"
            )))
        }
    }

    /// The pinned repositories and files the recognizer loads.
    #[must_use]
    pub const fn sources(self) -> &'static [ModelSource] {
        match (self.runtime, self.model) {
            (AsrRuntime::Onnx, AsrModel::SenseVoice) => SENSE_VOICE_ONNX_SOURCES,
            (AsrRuntime::Onnx, AsrModel::Paraformer) => PARAFORMER_ONNX_SOURCES,
            (AsrRuntime::Onnx, AsrModel::Parakeet) => PARAKEET_ONNX_SOURCES,
            (AsrRuntime::Mlx, AsrModel::SenseVoice) => SENSE_VOICE_MLX_SOURCES,
            (AsrRuntime::Mlx, AsrModel::Paraformer) => PARAFORMER_MLX_SOURCES,
            (AsrRuntime::Mlx, AsrModel::Parakeet) => &[],
        }
    }

    /// The repository holding the weights (the first source).
    #[must_use]
    pub fn primary(self) -> ModelSource {
        self.sources().first().copied().unwrap_or(ModelSource {
            repo: "",
            revision: "",
            files: &[],
        })
    }

    /// Download size in bytes.
    ///
    /// ```
    /// use index_tts_rs_asr::{AsrModel, AsrRuntime, Recognizer};
    /// let onnx = Recognizer::new(AsrModel::SenseVoice, AsrRuntime::Onnx)?;
    /// assert!(onnx.total_bytes() > 200 * 1024 * 1024);
    /// # Ok::<(), index_tts_rs_asr::AsrError>(())
    /// ```
    #[must_use]
    pub fn total_bytes(self) -> u64 {
        self.sources()
            .iter()
            .flat_map(|source| source.files)
            .map(|file| file.size)
            .sum()
    }
}

impl fmt::Display for Recognizer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} ({})", self.model, self.runtime)
    }
}

impl fmt::Display for AsrModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for AsrModel {
    type Err = AsrError;

    fn from_str(value: &str) -> Result<Self> {
        Self::ALL
            .into_iter()
            .find(|model| model.as_str() == value)
            .ok_or_else(|| {
                AsrError::invalid(format!(
                    "unknown speech recognition model `{value}`; expected one of sense-voice, \
                     paraformer, parakeet"
                ))
            })
    }
}

/// A resolved recognizer whose files all exist with their recorded sizes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelFiles {
    /// The recognizer.
    pub recognizer: Recognizer,
    /// Snapshot directory of each source, in [`Recognizer::sources`] order.
    pub dirs: Vec<PathBuf>,
}

impl ModelFiles {
    /// Path of file `name` in whichever source holds it.
    ///
    /// # Errors
    ///
    /// Returns [`AsrError::ModelUnavailable`] when no source of the recognizer has the file.
    pub fn file(&self, name: &str) -> Result<PathBuf> {
        self.recognizer
            .sources()
            .iter()
            .zip(&self.dirs)
            .find(|(source, _)| source.files.iter().any(|file| file.name == name))
            .map(|(_, dir)| dir.join(name))
            .ok_or_else(|| {
                AsrError::model(
                    self.recognizer.model.as_str(),
                    format!("`{name}` is not one of its files"),
                )
            })
    }

    /// [`Self::file`] as UTF-8 (sherpa-onnx takes strings).
    ///
    /// # Errors
    ///
    /// Returns [`AsrError::ModelUnavailable`] for an unknown file or a path that is not UTF-8.
    pub fn path(&self, name: &str) -> Result<String> {
        let path = self.file(name)?;
        path.to_str().map(str::to_owned).ok_or_else(|| {
            AsrError::model(
                self.recognizer.model.as_str(),
                format!("path `{}` is not valid UTF-8", path.display()),
            )
        })
    }
}

/// Hub cache directories searched for snapshots, in priority order.
#[must_use]
pub fn hub_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Ok(hub_cache) = env::var("HF_HUB_CACHE")
        && !hub_cache.trim().is_empty()
    {
        roots.push(PathBuf::from(hub_cache));
    }
    if let Ok(hf_home) = env::var("HF_HOME")
        && !hf_home.trim().is_empty()
    {
        roots.push(PathBuf::from(hf_home).join("hub"));
    }
    if let Ok(home) = env::var("HOME")
        && !home.trim().is_empty()
    {
        roots.push(
            PathBuf::from(home)
                .join(".cache")
                .join("huggingface")
                .join("hub"),
        );
    }
    roots
}

/// Snapshot directory of `source` under one Hub cache root.
#[must_use]
pub fn snapshot_dir(root: &Path, source: &ModelSource) -> PathBuf {
    root.join(format!("models--{}", source.repo.replace('/', "--")))
        .join("snapshots")
        .join(source.revision)
}

/// Whether every file of `source` exists in `dir` with its recorded size.
#[must_use]
pub fn is_complete(dir: &Path, source: &ModelSource) -> bool {
    source.files.iter().all(|file| {
        dir.join(file.name)
            .metadata()
            .is_ok_and(|meta| meta.len() == file.size)
    })
}

/// Finds a complete cached snapshot of every source of `recognizer`.
///
/// # Errors
///
/// Returns [`AsrError::ModelUnavailable`] when some source is missing from every Hub cache root.
pub fn resolve(recognizer: Recognizer) -> Result<ModelFiles> {
    let dirs = resolve_sources(recognizer.model.as_str(), recognizer.sources())?;
    Ok(ModelFiles { recognizer, dirs })
}

/// Snapshot directories of `sources`, each complete in some Hub cache root.
///
/// # Errors
///
/// Returns [`AsrError::ModelUnavailable`] (naming `name`) when a source is not cached.
pub fn resolve_sources(name: &'static str, sources: &[ModelSource]) -> Result<Vec<PathBuf>> {
    let roots = hub_roots();
    sources
        .iter()
        .map(|source| {
            roots
                .iter()
                .map(|root| snapshot_dir(root, source))
                .find(|dir| is_complete(dir, source))
        })
        .collect::<Option<Vec<_>>>()
        .filter(|dirs| !dirs.is_empty())
        .ok_or_else(|| AsrError::model(name, "not downloaded"))
}

/// Name the voice activity detector is reported under.
pub const VAD_NAME: &str = "fsmn-vad";

/// The cached voice activity detector weights.
///
/// # Errors
///
/// Returns [`AsrError::ModelUnavailable`] when they are not downloaded.
pub fn resolve_vad() -> Result<PathBuf> {
    resolve_sources(VAD_NAME, VAD_SOURCES)?
        .first()
        .map(|dir| dir.join(VAD_FILE))
        .ok_or_else(|| AsrError::model(VAD_NAME, "not downloaded"))
}

#[cfg(feature = "recognizer")]
pub use download::{ensure, ensure_vad};

#[cfg(feature = "recognizer")]
mod download {
    use std::{io, path::Path};

    use blake3::Hasher;
    use hf_hub::{HFClient, split_id};
    use tokio::{fs::File, io::AsyncReadExt};
    use tracing::info;

    use super::{
        ModelFile, ModelFiles, ModelSource, Recognizer, VAD_NAME, VAD_SOURCES, resolve, resolve_vad,
    };
    use crate::error::{AsrError, Result};

    /// Bytes hashed per read when checking a download.
    const DIGEST_CHUNK_BYTES: usize = 4 << 20;

    /// Resolves `recognizer` from the cache, downloading its pinned files first when missing.
    /// Returns the files and whether they were downloaded now.
    ///
    /// # Errors
    ///
    /// Returns [`AsrError::ModelUnavailable`] when the download fails or a downloaded file does
    /// not match its recorded size and digest.
    pub async fn ensure(recognizer: Recognizer) -> Result<(ModelFiles, bool)> {
        if let Ok(files) = resolve(recognizer) {
            return Ok((files, false));
        }
        info!(
            model = recognizer.model.as_str(),
            runtime = recognizer.runtime.as_str(),
            bytes = recognizer.total_bytes(),
            "Downloading speech recognition model"
        );
        download(recognizer.model.as_str(), recognizer.sources()).await?;
        Ok((resolve(recognizer)?, true))
    }

    /// The voice activity detector weights, downloaded first when missing; and whether they
    /// were downloaded now.
    ///
    /// # Errors
    ///
    /// Returns [`AsrError::ModelUnavailable`] when the download fails or does not verify.
    pub async fn ensure_vad() -> Result<(std::path::PathBuf, bool)> {
        if let Ok(path) = resolve_vad() {
            return Ok((path, false));
        }
        info!(model = VAD_NAME, "Downloading voice activity detector");
        download(VAD_NAME, VAD_SOURCES).await?;
        Ok((resolve_vad()?, true))
    }

    async fn download(name: &'static str, sources: &[ModelSource]) -> Result<()> {
        let client = HFClient::new()
            .map_err(|err| AsrError::model(name, format!("Hugging Face client: {err}")))?;
        for source in sources {
            let (owner, repo) = split_id(source.repo);
            let hub = client.model(owner, repo);
            for file in source.files {
                let path = hub
                    .download_file()
                    .filename(file.name)
                    .revision(source.revision)
                    .send()
                    .await
                    .map_err(|err| {
                        AsrError::model(
                            name,
                            format!("download of `{}` from `{}`: {err}", file.name, source.repo),
                        )
                    })?;
                verify(name, *file, &path).await?;
            }
        }
        Ok(())
    }

    async fn verify(model: &'static str, file: ModelFile, path: &Path) -> Result<()> {
        let shown = path.display().to_string();
        let unreadable =
            |err: io::Error| AsrError::model(model, format!("cannot read `{shown}`: {err}"));
        let mut reader = File::open(path).await.map_err(unreadable)?;
        let mut hasher = Hasher::new();
        let mut buf = vec![0u8; DIGEST_CHUNK_BYTES];
        loop {
            let read = reader.read(&mut buf).await.map_err(unreadable)?;
            let Some(chunk) = buf.get(..read).filter(|chunk| !chunk.is_empty()) else {
                break;
            };
            hasher.update(chunk);
        }
        let digest = hasher.finalize().to_hex();
        if digest.as_str() == file.blake3 {
            return Ok(());
        }
        Err(AsrError::model(
            model,
            format!(
                "`{shown}` does not match its recorded digest; delete the model's directory in \
                 the Hugging Face cache and retry"
            ),
        ))
    }
}

#[cfg(test)]
mod tests {
    use std::{fs, io};

    use rstest::rstest;
    use tempfile::tempdir;

    use super::{AsrModel, AsrRuntime, Recognizer, SpokenLanguage, is_complete, snapshot_dir};

    #[rstest]
    #[case(SpokenLanguage::Zh, AsrModel::Paraformer)]
    #[case(SpokenLanguage::ZhEn, AsrModel::Paraformer)]
    #[case(SpokenLanguage::Yue, AsrModel::SenseVoice)]
    #[case(SpokenLanguage::Ja, AsrModel::SenseVoice)]
    #[case(SpokenLanguage::En, AsrModel::Parakeet)]
    fn test_should_default_to_a_model_supporting_the_language(
        #[case] language: SpokenLanguage,
        #[case] model: AsrModel,
    ) {
        assert_eq!(AsrModel::default_for(language), model);
        assert!(model.supports(language));
    }

    #[test]
    fn test_should_reject_a_model_for_another_language() {
        assert!(AsrModel::choose(Some(AsrModel::Parakeet), SpokenLanguage::Zh).is_err());
        assert!(AsrModel::choose(Some(AsrModel::Paraformer), SpokenLanguage::Ja).is_err());
        assert!(
            AsrModel::choose(Some(AsrModel::Paraformer), SpokenLanguage::ZhEn)
                .is_ok_and(|m| m == AsrModel::Paraformer)
        );
    }

    #[test]
    fn test_should_parse_wire_names() {
        for model in AsrModel::ALL {
            assert_eq!(model.as_str().parse::<AsrModel>().ok(), Some(model));
        }
        assert!("whisper".parse::<AsrModel>().is_err());
    }

    #[test]
    #[allow(clippy::disallowed_methods)]
    fn test_should_treat_a_size_mismatch_as_missing() -> io::Result<()> {
        let root = tempdir()?;
        let source = Recognizer::new(AsrModel::Parakeet, AsrRuntime::Onnx)
            .map_err(io::Error::other)?
            .primary();
        let dir = snapshot_dir(root.path(), &source);
        fs::create_dir_all(&dir)?;
        for file in source.files {
            fs::write(dir.join(file.name), b"short")?;
        }
        assert!(!is_complete(&dir, &source));
        Ok(())
    }

    #[test]
    fn test_should_list_mlx_sources_only_for_ported_models() {
        let mlx = Recognizer::new(AsrModel::SenseVoice, AsrRuntime::Mlx);
        assert!(mlx.is_ok_and(|r| r.sources().len() == 2 && r.total_bytes() > 400_000_000));
        assert!(
            Recognizer::new(AsrModel::Paraformer, AsrRuntime::Mlx)
                .is_ok_and(|r| r.sources().len() == 1)
        );
        assert!(Recognizer::new(AsrModel::Parakeet, AsrRuntime::Mlx).is_err());
        assert_eq!("mlx".parse::<AsrRuntime>().ok(), Some(AsrRuntime::Mlx));
        assert!("cuda".parse::<AsrRuntime>().is_err());
    }
}
