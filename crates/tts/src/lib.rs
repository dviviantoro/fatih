mod chunker;
mod config;
mod text;
mod voice_style;

use std::path::Path;
use std::sync::{Arc, Mutex};

use ndarray::{Array, Array3};
use ort::session::Session;
use ort::value::Value;
use rand::thread_rng;
use rand_distr::{Distribution, Normal};

pub use chunker::SentenceChunker;
pub use config::Config;
pub use text::{is_valid_lang, AVAILABLE_LANGS};
pub use voice_style::{load_voice_style, Style};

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
    pub fn load(onnx_dir: &Path) -> Result<Self, TtsError> {
        let cfgs_path = onnx_dir.join("tts.json");
        let cfgs_raw = std::fs::read_to_string(&cfgs_path)
            .map_err(|e| TtsError::ConfigLoad(e.to_string()))?;
        let cfgs: Config =
            serde_json::from_str(&cfgs_raw).map_err(|e| TtsError::ConfigLoad(e.to_string()))?;

        let text_processor = text::UnicodeProcessor::load(&onnx_dir.join("unicode_indexer.json"))?;

        let dp_session = Session::builder()
            .map_err(|e| TtsError::ModelLoad(e.to_string()))?
            .commit_from_file(onnx_dir.join("duration_predictor.onnx"))
            .map_err(|e| TtsError::ModelLoad(e.to_string()))?;
        let text_enc_session = Session::builder()
            .map_err(|e| TtsError::ModelLoad(e.to_string()))?
            .commit_from_file(onnx_dir.join("text_encoder.onnx"))
            .map_err(|e| TtsError::ModelLoad(e.to_string()))?;
        let vector_est_session = Session::builder()
            .map_err(|e| TtsError::ModelLoad(e.to_string()))?
            .commit_from_file(onnx_dir.join("vector_estimator.onnx"))
            .map_err(|e| TtsError::ModelLoad(e.to_string()))?;
        let vocoder_session = Session::builder()
            .map_err(|e| TtsError::ModelLoad(e.to_string()))?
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

        let total_step_array = Array::from_elem(1, total_step as f32);

        for step in 0..total_step {
            let current_step_array = Array::from_elem(1, step as f32);

            let xt_value =
                Value::from_array(xt.clone()).map_err(|e| TtsError::Inference(e.to_string()))?;
            let text_emb_value = Value::from_array(text_emb.clone())
                .map_err(|e| TtsError::Inference(e.to_string()))?;
            let latent_mask_value = Value::from_array(latent_mask.clone())
                .map_err(|e| TtsError::Inference(e.to_string()))?;
            let text_mask_value2 = Value::from_array(text_mask.clone())
                .map_err(|e| TtsError::Inference(e.to_string()))?;
            let current_step_value = Value::from_array(current_step_array)
                .map_err(|e| TtsError::Inference(e.to_string()))?;
            let total_step_value = Value::from_array(total_step_array.clone())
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
        Ok(wav_data[..actual_len.min(wav_data.len())].to_vec())
    }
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
