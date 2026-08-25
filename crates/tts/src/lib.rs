mod chunker;
mod config;
mod normalize;
pub mod openrouter;
mod text;
mod voice_style;

use std::path::Path;
use std::sync::{Arc, Mutex};

use ndarray::{Array, Array3};
use ort::session::builder::SessionBuilder;
use ort::session::Session;
use ort::value::Value;
use rand::thread_rng;
use rand_distr::{Distribution, Normal};

pub use chunker::SentenceChunker;
pub use openrouter::{OpenRouterTts, Synthesized, OPENAI_COMPATIBLE_VOICES, SUGGESTED_TTS_MODELS};
pub use config::Config;
pub use text::{is_valid_lang, AVAILABLE_LANGS};
pub use voice_style::{load_voice_style, Style};

/// Prefers the CUDA execution provider (GPU) for this session, falling back
/// to CPU automatically for anything CUDA doesn't support. Deliberately
/// non-fatal: this crate should keep working (just slower) on a machine
/// without the CUDA-enabled ONNX Runtime build this Jetson deployment uses.
/// True when this process must keep ONNX on the CPU regardless of the
/// per-stage setting — `run.sh`'s `cpu` onnx-mode argument. Kept as an
/// override so the existing launcher flag still wins over stored config.
fn onnx_cpu_forced() -> bool {
    std::env::var_os("ROBOT_ONNX_CPU_ONLY").is_some()
}

/// Ceiling on GPU memory ONNX Runtime's CUDA arena may hold, per process.
///
/// This board shares one 7.4GB pool between CPU and GPU, and llama.cpp is
/// already holding ~2.5GB of it (weights + KV cache). ORT's `BFCArena`
/// grows greedily and never returns memory, so left unbounded it took
/// `robot-server`'s RSS from 3.3GB to 4.6GB and left only ~260MB free —
/// at which point a concurrent LLM generation aborted the whole process
/// with `CUDA error: operation failed due to a previous error during
/// capture` (llama.cpp's graph capture surfacing a failed allocation).
/// 512MB is comfortably above what the four Supertonic sessions actually
/// need while leaving llama.cpp its headroom.
const CUDA_ARENA_LIMIT_BYTES: usize = 512 * 1024 * 1024;

fn prefer_cuda(builder: SessionBuilder) -> SessionBuilder {
    if onnx_cpu_forced() {
        return builder;
    }
    builder
        .with_execution_providers([ort::ep::CUDA::default()
            .with_memory_limit(CUDA_ARENA_LIMIT_BYTES)
            // Grow by exactly what a request needs rather than doubling —
            // the default doubling strategy is what makes the arena
            // overshoot so badly on a shared-memory board.
            .with_arena_extend_strategy(ort::ep::ArenaExtendStrategy::SameAsRequested)
            // cuDNN otherwise reserves a large scratch workspace so it can
            // pick the fastest convolution algorithm. The vocoder is
            // convolution-heavy, and on this board that reservation is a
            // meaningful slice of the very memory that decides whether TTS
            // gets the GPU at all. A slightly slower conv algorithm on the
            // GPU still beats the ~12x penalty of falling back to the CPU.
            .with_conv_max_workspace(false)
            .build()])
        .unwrap_or_else(|e| {
            tracing::warn!(error = %e.message(), "CUDA execution provider unavailable, using CPU");
            e.recover()
        })
}

#[derive(Debug, thiserror::Error)]
pub enum TtsError {
    #[error("failed to load tts config: {0}")]
    ConfigLoad(String),
    #[error("failed to load voice style: {0}")]
    VoiceStyleLoad(String),
    #[error("failed to load tokenizer: {0}")]
    TokenizerLoad(String),
    #[error("failed to load onnx model: {0}")]
    ModelLoad(String),
    #[error("invalid language: {0}")]
    InvalidLanguage(String),
    #[error("inference error: {0}")]
    Inference(String),
    /// A failure from the optional cloud backend. Distinct from
    /// [`Self::Inference`] so a network/API problem isn't reported as a local
    /// ONNX fault.
    #[error("{0}")]
    Cloud(String),
}

/// Which engine synthesizes speech.
///
/// `Local` (Supertonic on this device) is the default and the only one that
/// needs no network. Selecting the cloud backend sends reply text off the
/// device — see [`crate::openrouter`].
#[derive(Debug, Clone)]
pub enum Backend {
    Local,
    OpenRouter {
        api_key: String,
        model: String,
        voice: String,
    },
}

impl Backend {
    /// Resolves stored `/config` values, falling back to `Local` (with a
    /// warning) when the cloud backend is selected but not fully configured —
    /// a half-configured setup should leave the robot able to speak.
    pub fn from_config(kind: &str, api_key: &str, model: &str, voice: &str) -> Self {
        if !kind.eq_ignore_ascii_case("openrouter") {
            return Backend::Local;
        }
        if api_key.trim().is_empty() || model.trim().is_empty() {
            tracing::warn!(
                has_key = !api_key.trim().is_empty(),
                has_model = !model.trim().is_empty(),
                "tts_backend is set to openrouter but the API key or model is missing — \
                 falling back to local speech. Fix this in /config."
            );
            return Backend::Local;
        }
        Backend::OpenRouter {
            api_key: api_key.to_string(),
            model: model.to_string(),
            // Providers reject an empty voice; "alloy" is the OpenAI-
            // compatible default.
            voice: if voice.trim().is_empty() {
                "alloy".to_string()
            } else {
                voice.to_string()
            },
        }
    }

    pub fn is_cloud(&self) -> bool {
        matches!(self, Backend::OpenRouter { .. })
    }

    /// Short label for logs; never includes the key.
    pub fn label(&self) -> String {
        match self {
            Backend::Local => "local".to_string(),
            Backend::OpenRouter { model, voice, .. } => format!("openrouter:{model}/{voice}"),
        }
    }
}

pub struct TtsEngine {
    cfgs: Config,
    text_processor: text::UnicodeProcessor,
    dp_session: Session,
    text_enc_session: Session,
    vector_est_session: Session,
    vocoder_session: Session,
    pub sample_rate: i32,
}

impl TtsEngine {
    /// Loads with the CUDA execution provider (falling back to CPU if it's
    /// unavailable), matching the historical behaviour.
    pub fn load(onnx_dir: &Path) -> Result<Self, TtsError> {
        Self::load_on(onnx_dir, true)
    }

    /// Loads on an explicit device. `use_gpu = false` keeps every session on
    /// the CPU execution provider — `/config`'s "Compute device" for
    /// text-to-speech. `ROBOT_ONNX_CPU_ONLY` still forces CPU either way.
    pub fn load_on(onnx_dir: &Path, use_gpu: bool) -> Result<Self, TtsError> {
        let prefer_cuda = |b: SessionBuilder| -> SessionBuilder {
            if use_gpu {
                prefer_cuda(b)
            } else {
                b
            }
        };
        let cfgs_path = onnx_dir.join("tts.json");
        let cfgs_raw = std::fs::read_to_string(&cfgs_path)
            .map_err(|e| TtsError::ConfigLoad(e.to_string()))?;
        let cfgs: Config =
            serde_json::from_str(&cfgs_raw).map_err(|e| TtsError::ConfigLoad(e.to_string()))?;

        let text_processor = text::UnicodeProcessor::load(&onnx_dir.join("unicode_indexer.json"))?;

        let dp_session = prefer_cuda(
            Session::builder().map_err(|e| TtsError::ModelLoad(e.to_string()))?,
        )
        .commit_from_file(onnx_dir.join("duration_predictor.onnx"))
        .map_err(|e| TtsError::ModelLoad(e.to_string()))?;
        let text_enc_session = prefer_cuda(
            Session::builder().map_err(|e| TtsError::ModelLoad(e.to_string()))?,
        )
        .commit_from_file(onnx_dir.join("text_encoder.onnx"))
        .map_err(|e| TtsError::ModelLoad(e.to_string()))?;
        let vector_est_session = prefer_cuda(
            Session::builder().map_err(|e| TtsError::ModelLoad(e.to_string()))?,
        )
        .commit_from_file(onnx_dir.join("vector_estimator.onnx"))
        .map_err(|e| TtsError::ModelLoad(e.to_string()))?;
        let vocoder_session = prefer_cuda(
            Session::builder().map_err(|e| TtsError::ModelLoad(e.to_string()))?,
        )
        .commit_from_file(onnx_dir.join("vocoder.onnx"))
        .map_err(|e| TtsError::ModelLoad(e.to_string()))?;

        let sample_rate = cfgs.ae.sample_rate;

        Ok(Self {
            cfgs,
            text_processor,
            dp_session,
            text_enc_session,
            vector_est_session,
            vocoder_session,
            sample_rate,
        })
    }

    /// Synthesizes a single chunk of text (batch size 1). Returns PCM f32
    /// samples at `self.sample_rate`, already trimmed to the predicted
    /// duration.
    pub fn synthesize(
        &mut self,
        text: &str,
        lang: &str,
        style: &Style,
        total_step: usize,
        speed: f32,
    ) -> Result<Vec<f32>, TtsError> {
        let processed = text::preprocess_text(text, lang)?;
        let (ids, text_mask) = self.text_processor.encode(&processed);
        let text_ids = Array::from_shape_vec((1, ids.len()), ids)
            .map_err(|e| TtsError::Inference(e.to_string()))?;

        let text_ids_value =
            Value::from_array(text_ids).map_err(|e| TtsError::Inference(e.to_string()))?;
        let text_mask_value =
            Value::from_array(text_mask.clone()).map_err(|e| TtsError::Inference(e.to_string()))?;
        let style_dp_value = Value::from_array(style.dp.clone())
            .map_err(|e| TtsError::Inference(e.to_string()))?;

        let dp_outputs = self
            .dp_session
            .run(ort::inputs! {
                "text_ids" => &text_ids_value,
                "style_dp" => &style_dp_value,
                "text_mask" => &text_mask_value
            })
            .map_err(|e| TtsError::Inference(e.to_string()))?;
        let (_, duration_data) = dp_outputs["duration"]
            .try_extract_tensor::<f32>()
            .map_err(|e| TtsError::Inference(e.to_string()))?;
        let duration: Vec<f32> = duration_data.iter().map(|d| d / speed).collect();

        let style_ttl_value = Value::from_array(style.ttl.clone())
            .map_err(|e| TtsError::Inference(e.to_string()))?;
        let text_enc_outputs = self
            .text_enc_session
            .run(ort::inputs! {
                "text_ids" => &text_ids_value,
                "style_ttl" => &style_ttl_value,
                "text_mask" => &text_mask_value
            })
            .map_err(|e| TtsError::Inference(e.to_string()))?;
        let (text_emb_shape, text_emb_data) = text_enc_outputs["text_emb"]
            .try_extract_tensor::<f32>()
            .map_err(|e| TtsError::Inference(e.to_string()))?;
        let text_emb = Array3::from_shape_vec(
            (
                text_emb_shape[0] as usize,
                text_emb_shape[1] as usize,
                text_emb_shape[2] as usize,
            ),
            text_emb_data.to_vec(),
        )
        .map_err(|e| TtsError::Inference(e.to_string()))?;

        let (mut xt, latent_mask) = sample_noisy_latent(
            &duration,
            self.sample_rate,
            self.cfgs.ae.base_chunk_size,
            self.cfgs.ttl.chunk_compress_factor,
            self.cfgs.ttl.latent_dim,
        )?;

        // Everything the denoising loop does not mutate is built once, out
        // here, alongside `style_ttl_value`. These used to be deep-cloned and
        // re-uploaded on every single step: at 8 steps that was ~24 redundant
        // whole-array clones plus host-to-device transfers per chunk, for
        // tensors whose contents never change. `text_emb` in particular is the
        // full (1, T, D) encoder output. Only `xt` (the latent being denoised)
        // and `current_step` genuinely vary per iteration.
        let text_emb_value =
            Value::from_array(text_emb).map_err(|e| TtsError::Inference(e.to_string()))?;
        let latent_mask_value =
            Value::from_array(latent_mask).map_err(|e| TtsError::Inference(e.to_string()))?;
        let text_mask_value2 =
            Value::from_array(text_mask).map_err(|e| TtsError::Inference(e.to_string()))?;
        let total_step_value = Value::from_array(Array::from_elem(1, total_step as f32))
            .map_err(|e| TtsError::Inference(e.to_string()))?;

        for step in 0..total_step {
            let current_step_array = Array::from_elem(1, step as f32);

            let xt_value =
                Value::from_array(xt.clone()).map_err(|e| TtsError::Inference(e.to_string()))?;
            let current_step_value = Value::from_array(current_step_array)
                .map_err(|e| TtsError::Inference(e.to_string()))?;

            let vector_est_outputs = self
                .vector_est_session
                .run(ort::inputs! {
                    "noisy_latent" => &xt_value,
                    "text_emb" => &text_emb_value,
                    "style_ttl" => &style_ttl_value,
                    "latent_mask" => &latent_mask_value,
                    "text_mask" => &text_mask_value2,
                    "current_step" => &current_step_value,
                    "total_step" => &total_step_value
                })
                .map_err(|e| TtsError::Inference(e.to_string()))?;

            let (denoised_shape, denoised_data) = vector_est_outputs["denoised_latent"]
                .try_extract_tensor::<f32>()
                .map_err(|e| TtsError::Inference(e.to_string()))?;
            xt = Array3::from_shape_vec(
                (
                    denoised_shape[0] as usize,
                    denoised_shape[1] as usize,
                    denoised_shape[2] as usize,
                ),
                denoised_data.to_vec(),
            )
            .map_err(|e| TtsError::Inference(e.to_string()))?;
        }

        let final_latent_value =
            Value::from_array(xt).map_err(|e| TtsError::Inference(e.to_string()))?;
        let vocoder_outputs = self
            .vocoder_session
            .run(ort::inputs! { "latent" => &final_latent_value })
            .map_err(|e| TtsError::Inference(e.to_string()))?;
        let (_, wav_data) = vocoder_outputs["wav_tts"]
            .try_extract_tensor::<f32>()
            .map_err(|e| TtsError::Inference(e.to_string()))?;

        let actual_len = (self.sample_rate as f32 * duration[0]) as usize;
        let raw = &wav_data[..actual_len.min(wav_data.len())];
        Ok(pace_chunk(raw, self.sample_rate, text))
    }
}

/// Amplitude below which a sample counts as silence, relative to the loudest
/// sample in the same chunk. Relative rather than absolute so a quiet voice
/// style isn't trimmed to nothing.
const SILENCE_FLOOR_RATIO: f32 = 0.02;

/// Pause appended after a chunk that ends a sentence (`.` `!` `?` `…`).
const SENTENCE_PAUSE_MS: usize = 300;
/// Pause after a chunk ending mid-thought on a clause mark (`,` `;` `:` `-`).
/// Shorter, because the voice should still sound like it is continuing.
const CLAUSE_PAUSE_MS: usize = 120;
/// Pause after a chunk that ends with no punctuation at all — a fragment cut
/// off by the chunker. Just enough to avoid two words colliding.
const FRAGMENT_PAUSE_MS: usize = 60;

/// Strips the near-silence the vocoder pads onto both ends of every chunk and
/// replaces it with a deliberate, punctuation-appropriate pause.
///
/// Supertonic emits roughly **0.34s of leading and 0.52s of trailing silence**
/// per call regardless of content (measured on this deployment). That is fine
/// for a single utterance and wrong for a streamed reply: chunks are played
/// back-to-back, so every chunk boundary became ~0.86s of dead air — even
/// mid-sentence, where the chunker had split on a comma. The result reads as
/// halting and unnatural, and the leading silence also delays the first
/// audible word by a third of a second on every single turn.
///
/// Trimming both ends and re-adding a pause sized by how the chunk *ends*
/// restores ordinary phrasing: a comma gets a brief hesitation, a full stop
/// gets a real beat, and a mid-word fragment gets almost nothing.
fn pace_chunk(samples: &[f32], sample_rate: i32, text: &str) -> Vec<f32> {
    let pause_ms = match text.trim_end().chars().last() {
        Some('.') | Some('!') | Some('?') | Some('\u{2026}') => SENTENCE_PAUSE_MS,
        Some(',') | Some(';') | Some(':') | Some('-') | Some('\u{2014}') | Some('\u{2013}') => {
            CLAUSE_PAUSE_MS
        }
        _ => FRAGMENT_PAUSE_MS,
    };
    let pause_samples = sample_rate as usize * pause_ms / 1000;

    let peak = samples.iter().fold(0.0f32, |m, s| m.max(s.abs()));
    // An all-silent chunk has no speech to keep; emit just the pause rather
    // than dividing by a zero peak.
    if peak <= f32::EPSILON {
        return vec![0.0; pause_samples];
    }
    let floor = peak * SILENCE_FLOOR_RATIO;
    let first = samples.iter().position(|s| s.abs() > floor);
    let Some(first) = first else {
        return vec![0.0; pause_samples];
    };
    let last = samples
        .iter()
        .rposition(|s| s.abs() > floor)
        .unwrap_or(samples.len() - 1);

    let mut out = Vec::with_capacity(last - first + 1 + pause_samples);
    out.extend_from_slice(&samples[first..=last]);
    out.resize(out.len() + pause_samples, 0.0);
    out
}

/// Thread-safe wrapper around [`TtsEngine`] for use from async handlers.
/// ONNX Runtime sessions require `&mut self` to run, so concurrent callers
/// serialize through a mutex; synthesis runs on a blocking task so it never
/// stalls the async runtime.
pub struct SharedTtsEngine {
    inner: Mutex<TtsEngine>,
    pub sample_rate: i32,
}

impl SharedTtsEngine {
    pub fn new(engine: TtsEngine) -> Self {
        let sample_rate = engine.sample_rate;
        Self {
            inner: Mutex::new(engine),
            sample_rate,
        }
    }

    pub async fn synthesize(
        self: &Arc<Self>,
        text: String,
        lang: String,
        style: Arc<Style>,
        total_step: usize,
        speed: f32,
    ) -> Result<Vec<f32>, TtsError> {
        let shared = Arc::clone(self);
        tokio::task::spawn_blocking(move || {
            let mut engine = shared
                .inner
                .lock()
                .map_err(|_| TtsError::Inference("tts engine mutex poisoned".to_string()))?;
            engine.synthesize(&text, &lang, &style, total_step, speed)
        })
        .await
        .map_err(|e| TtsError::Inference(e.to_string()))?
    }
}

/// Dispatches synthesis to the local Supertonic engine or to OpenRouter, per
/// `/config`'s "Text-to-speech backend".
///
/// Returns [`Synthesized`] rather than a bare `Vec<f32>` because the sample
/// rate is no longer a constant of the engine: Supertonic emits 44.1 kHz,
/// cloud providers commonly 24 kHz. Handing the playback queue a rate that
/// doesn't match its samples is what makes speech come out chipmunked, so
/// the rate travels *with* the audio instead of being read from a field.
pub struct SpeechEngine {
    local: Arc<SharedTtsEngine>,
    cloud: OpenRouterTts,
}

impl SpeechEngine {
    pub fn new(local: Arc<SharedTtsEngine>) -> Self {
        Self {
            local,
            cloud: OpenRouterTts::new(),
        }
    }

    pub fn local(&self) -> &Arc<SharedTtsEngine> {
        &self.local
    }

    pub fn openrouter(&self) -> &OpenRouterTts {
        &self.cloud
    }

    /// The local engine's native rate, for callers that still need a rate
    /// without synthesizing (e.g. encoding a WAV header for a preview).
    pub fn local_sample_rate(&self) -> u32 {
        self.local.sample_rate as u32
    }

    /// Synthesizes one chunk of text with the selected backend.
    ///
    /// A cloud failure falls back to local synthesis rather than dropping the
    /// reply — the answer already exists, and speaking it in the local voice
    /// beats silence. Logged at `warn` so it isn't invisible.
    pub async fn synthesize(
        &self,
        backend: &Backend,
        text: String,
        lang: String,
        style: Arc<Style>,
        total_step: usize,
        speed: f32,
    ) -> Result<Synthesized, TtsError> {
        match backend {
            Backend::Local => self.synthesize_local(text, lang, style, total_step, speed).await,
            Backend::OpenRouter {
                api_key,
                model,
                voice,
            } => match self.cloud.synthesize(api_key, model, voice, &text).await {
                Ok(out) => Ok(out),
                Err(e) => {
                    tracing::warn!(
                        error = %e,
                        "cloud speech failed; falling back to the local voice for this chunk"
                    );
                    self.synthesize_local(text, lang, style, total_step, speed).await
                }
            },
        }
    }

    async fn synthesize_local(
        &self,
        text: String,
        lang: String,
        style: Arc<Style>,
        total_step: usize,
        speed: f32,
    ) -> Result<Synthesized, TtsError> {
        let samples = self
            .local
            .synthesize(text, lang, style, total_step, speed)
            .await?;
        Ok(Synthesized {
            samples,
            sample_rate: self.local.sample_rate as u32,
        })
    }
}

fn length_to_mask(lengths: &[usize], max_len: usize) -> Array3<f32> {
    let bsz = lengths.len();
    let mut mask = Array3::<f32>::zeros((bsz, 1, max_len));
    for (i, &len) in lengths.iter().enumerate() {
        for j in 0..len.min(max_len) {
            mask[[i, 0, j]] = 1.0;
        }
    }
    mask
}

fn sample_noisy_latent(
    duration: &[f32],
    sample_rate: i32,
    base_chunk_size: i32,
    chunk_compress: i32,
    latent_dim: i32,
) -> Result<(Array3<f32>, Array3<f32>), TtsError> {
    let bsz = duration.len();
    let max_dur = duration.iter().fold(0.0f32, |a, &b| a.max(b));

    let wav_len_max = (max_dur * sample_rate as f32) as usize;
    let wav_lengths: Vec<usize> = duration
        .iter()
        .map(|&d| (d * sample_rate as f32) as usize)
        .collect();

    let chunk_size = (base_chunk_size * chunk_compress) as usize;
    let latent_len = wav_len_max.div_ceil(chunk_size);
    let latent_dim_val = (latent_dim * chunk_compress) as usize;

    let mut noisy_latent = Array3::<f32>::zeros((bsz, latent_dim_val, latent_len));

    let normal = Normal::new(0.0f32, 1.0).map_err(|e| TtsError::Inference(e.to_string()))?;
    let mut rng = thread_rng();

    for b in 0..bsz {
        for d in 0..latent_dim_val {
            for t in 0..latent_len {
                noisy_latent[[b, d, t]] = normal.sample(&mut rng);
            }
        }
    }

    let latent_lengths: Vec<usize> = wav_lengths
        .iter()
        .map(|&len| len.div_ceil(chunk_size))
        .collect();

    let latent_mask = length_to_mask(&latent_lengths, latent_len);

    for b in 0..bsz {
        for d in 0..latent_dim_val {
            for t in 0..latent_len {
                noisy_latent[[b, d, t]] *= latent_mask[[b, 0, t]];
            }
        }
    }

    Ok((noisy_latent, latent_mask))
}
