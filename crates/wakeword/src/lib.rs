//! openWakeWord ONNX inference pipeline: rolling mic buffer → melspectrogram
//! → embedding → custom wake-word classifier head, per `architecture.md` §4.
//!
//! This is a from-scratch Rust port of openWakeWord's Python
//! `AudioFeatures`/`Model` streaming inference path (melspec transform,
//! window/stride constants, buffer bookkeeping), verified against the
//! reference Python implementation running the same shared ONNX assets on
//! the same audio (see `crates/wakeword/src/bin/console_test.rs`).

use std::collections::VecDeque;
use std::path::Path;

use ndarray::{s, Array2, Array4, Axis};
use ort::session::builder::SessionBuilder;
use ort::session::{Session, SessionInputValue};
use ort::value::{Tensor, ValueType};
use rand::Rng;

#[derive(Debug, thiserror::Error)]
pub enum WakewordError {
    #[error("failed to load onnx model: {0}")]
    ModelLoad(String),
    #[error("inference error: {0}")]
    Inference(String),
}

/// Prefers the CUDA execution provider (GPU) for this session, falling back
/// to CPU automatically for anything CUDA doesn't support. Deliberately
/// non-fatal: this crate should keep working (just slower) on a machine
/// without the CUDA-enabled ONNX Runtime build this Jetson deployment uses.
fn prefer_cuda(builder: SessionBuilder) -> SessionBuilder {
    // Set by `run.sh`'s `cpu` onnx-mode argument, for comparing against the
    // GPU path or as a fallback if the CUDA build ever misbehaves — see
    // CLAUDE.md's GPU acceleration section.
    if std::env::var_os("ROBOT_ONNX_CPU_ONLY").is_some() {
        return builder;
    }
    builder
        .with_execution_providers([ort::ep::CUDA::default()
            // These three models are tiny, but ORT's CUDA arena grows
            // greedily and never gives memory back — on this shared 7.4GB
            // CPU/GPU pool that starves llama.cpp. See `tts`'s
            // `CUDA_ARENA_LIMIT_BYTES` for the crash this prevents.
            .with_memory_limit(128 * 1024 * 1024)
            .with_arena_extend_strategy(ort::ep::ArenaExtendStrategy::SameAsRequested)
            .build()])
        .unwrap_or_else(|e| {
            tracing::warn!(error = %e.message(), "CUDA execution provider unavailable, using CPU");
            e.recover()
        })
}

/// Raw audio chunk size openWakeWord's melspectrogram model is tuned for
/// (80ms @ 16kHz). Streaming input is buffered internally until this many
/// new samples have accumulated, matching the reference implementation.
const CHUNK_SAMPLES: usize = 1280;
/// Extra historical samples included as left-context when computing the
/// melspectrogram for a new chunk (160 samples/mel-frame * 3 frames).
const MELSPEC_CONTEXT_SAMPLES: usize = 480;
const MEL_BINS: usize = 32;
const EMBED_WINDOW: usize = 76;
const EMBED_STEP: usize = 8;
const EMBED_DIM: usize = 96;
/// ~10s of history at the melspec frame rate (97 frames/sec).
const MELSPEC_MAX_LEN: usize = 970;
/// ~10s of history at the embedding rate (1 embedding per 80ms).
const FEATURE_MAX_LEN: usize = 120;
/// 10s of raw audio history, matching the reference's `deque(maxlen=sr*10)`.
const RAW_BUFFER_MAX: usize = 160_000;

/// Streaming wake-word detector: melspectrogram → speech-embedding →
/// classifier head. Feed it raw int16-range mono 16kHz PCM (as `f32`, i.e.
/// *not* normalized to `[-1.0, 1.0]` — openWakeWord's models expect the raw
/// PCM16 numeric range) in arbitrarily-sized chunks via [`Self::process`].
pub struct WakewordEngine {
    melspec_session: Session,
    embedding_session: Session,
    classifier_session: Session,
    classifier_input_name: String,
    classifier_window: usize,

    raw_data_buffer: VecDeque<f32>,
    melspectrogram_buffer: Array2<f32>,
    accumulated_samples: usize,
    raw_data_remainder: Vec<f32>,
    feature_buffer: Array2<f32>,
    last_score: f32,
    /// The noise-primed feature buffer [`Self::reset`] starts every session
    /// from, computed on first use and reused thereafter — see `reset`.
    primed_feature_buffer: Option<Array2<f32>>,
}

impl WakewordEngine {
    /// Loads on the CPU, which is the right default — see [`Self::load_on`].
    pub fn load(
        melspec_path: &Path,
        embedding_path: &Path,
        classifier_path: &Path,
    ) -> Result<Self, WakewordError> {
        Self::load_on(melspec_path, embedding_path, classifier_path, false)
    }

    /// Loads on an explicit device.
    ///
    /// **`use_gpu = false` is the sane choice and the default.** These three
    /// models total ~2.7MB, but asking for the CUDA execution provider makes
    /// ORT lazily create cuBLAS *and* cuDNN handles on first inference, and
    /// those handles reserve far more memory than the models themselves. On
    /// this board's shared 7.4GB pool — with llama.cpp and Supertonic already
    /// resident — that allocation was observed failing outright with
    /// `CUDNN failure 4000: CUDNN_STATUS_INTERNAL_ERROR` from `cudnnCreate`,
    /// which killed the entire hands-free loop: the robot stopped responding
    /// to its wake word at all.
    ///
    /// Models this small have nothing to gain from the GPU anyway — per-frame
    /// kernel-launch overhead dominates the arithmetic — so the GPU path costs
    /// a large fixed reservation, buys no speed, and adds a failure mode.
    pub fn load_on(
        melspec_path: &Path,
        embedding_path: &Path,
        classifier_path: &Path,
        use_gpu: bool,
    ) -> Result<Self, WakewordError> {
        let maybe_cuda = |b: SessionBuilder| if use_gpu { prefer_cuda(b) } else { b };
        let melspec_session = maybe_cuda(
            Session::builder().map_err(|e| WakewordError::ModelLoad(e.to_string()))?,
        )
        .commit_from_file(melspec_path)
        .map_err(|e| WakewordError::ModelLoad(e.to_string()))?;
        let embedding_session = maybe_cuda(
            Session::builder().map_err(|e| WakewordError::ModelLoad(e.to_string()))?,
        )
        .commit_from_file(embedding_path)
        .map_err(|e| WakewordError::ModelLoad(e.to_string()))?;
        let classifier_session = maybe_cuda(
            Session::builder().map_err(|e| WakewordError::ModelLoad(e.to_string()))?,
        )
        .commit_from_file(classifier_path)
        .map_err(|e| WakewordError::ModelLoad(e.to_string()))?;

        let classifier_input = &classifier_session.inputs()[0];
        let classifier_input_name = classifier_input.name().to_string();
        let classifier_window = match classifier_input.dtype() {
            ValueType::Tensor { shape, .. } if shape.len() >= 2 => shape[1] as usize,
            other => {
                return Err(WakewordError::ModelLoad(format!(
                    "unexpected classifier input type: {other:?}"
                )))
            }
        };

        let mut engine = Self {
            melspec_session,
            embedding_session,
            classifier_session,
            classifier_input_name,
            classifier_window,
            raw_data_buffer: VecDeque::with_capacity(RAW_BUFFER_MAX),
            melspectrogram_buffer: Array2::<f32>::ones((EMBED_WINDOW, MEL_BINS)),
            accumulated_samples: 0,
            raw_data_remainder: Vec::new(),
            feature_buffer: Array2::<f32>::zeros((0, EMBED_DIM)),
            last_score: 0.0,
            primed_feature_buffer: None,
        };
        engine.reset()?;
        Ok(engine)
    }

    /// Clears all streaming state and re-primes the feature buffer, as if
    /// freshly loaded.
    ///
    /// Must be called before starting a new "listen for the wake word"
    /// session that follows a gap where [`Self::process`] wasn't called at
    /// all (e.g. the whole ack → listen → transcribe → generate → speak
    /// turn) — [`Self::process`] returns `self.last_score` unchanged for any
    /// call that doesn't land on an 80ms chunk boundary, which is true for
    /// the first few frames of every call. Without a reset, those first few
    /// calls in a new session hand back whatever score was cached from the
    /// *previous* wake (by definition at or above threshold, since that's
    /// what fired it), and the debouncer only needs 2 consecutive
    /// above-threshold frames to fire — so the robot would instantly
    /// "detect" its own stale cached score as a brand new wake, on
    /// completely silent audio, within the first 40ms of listening again.
    /// This was reported as "wake word is always detected" right after
    /// every idle timeout.
    pub fn reset(&mut self) -> Result<(), WakewordError> {
        self.raw_data_buffer.clear();
        self.melspectrogram_buffer = Array2::<f32>::ones((EMBED_WINDOW, MEL_BINS));
        self.accumulated_samples = 0;
        self.raw_data_remainder.clear();
        self.last_score = 0.0;

        // Prime the feature buffer with embeddings of ~4s of noise, matching
        // upstream's init (`AudioFeatures.__init__`). These placeholder rows
        // age out of the classifier's sliding window after `classifier_window`
        // real embeddings have been produced (~classifier_window * 80ms of
        // real audio), so their exact values don't matter — only that the
        // buffer is non-empty from the very first real chunk onward.
        // Computed once per engine, then reused. Priming means running ~4s of
        // synthetic noise (64k samples) through the melspectrogram model and
        // a 41-window embedding batch — and `reset` is called on the hot path,
        // twice per turn: once by `WakeInterrupt::new` immediately before the
        // first LLM token (competing with prefill for the GPU) and once by
        // the next `wait_for_wake`. Since, as noted above, these placeholder
        // rows age out and their exact values are irrelevant, recomputing
        // them is pure waste — an identical buffer serves every reset.
        if let Some(primed) = self.primed_feature_buffer.clone() {
            self.feature_buffer = primed;
            return Ok(());
        }

        let mut rng = rand::thread_rng();
        let noise: Vec<f32> = (0..CHUNK_SAMPLES * 50)
            .map(|_| rng.gen_range(-1000.0..1000.0))
            .collect();
        let primed = self.embed_clip(&noise)?;
        self.primed_feature_buffer = Some(primed.clone());
        self.feature_buffer = primed;
        Ok(())
    }

    /// Feeds `samples` (raw int16-range mono 16kHz PCM, arbitrary length)
    /// into the streaming pipeline. Returns the current wake-word score
    /// (`[0.0, 1.0]`, higher = more likely) — the most recent classifier
    /// output if this call produced a new one, otherwise the last known
    /// score (matching the reference's "return cached prediction" behavior
    /// for sub-chunk-sized inputs).
    pub fn process(&mut self, samples: &[f32]) -> Result<f32, WakewordError> {
        let mut x = samples.to_vec();
        if !self.raw_data_remainder.is_empty() {
            let mut combined = std::mem::take(&mut self.raw_data_remainder);
            combined.extend_from_slice(&x);
            x = combined;
        }

        if self.accumulated_samples + x.len() >= CHUNK_SAMPLES {
            let remainder = (self.accumulated_samples + x.len()) % CHUNK_SAMPLES;
            if remainder != 0 {
                let even_len = x.len() - remainder;
                self.buffer_raw(&x[..even_len]);
                self.accumulated_samples += even_len;
                self.raw_data_remainder = x[even_len..].to_vec();
            } else {
                self.buffer_raw(&x);
                self.accumulated_samples += x.len();
            }
        } else {
            self.accumulated_samples += x.len();
            self.buffer_raw(&x);
        }

        if self.accumulated_samples >= CHUNK_SAMPLES && self.accumulated_samples.is_multiple_of(CHUNK_SAMPLES)
        {
            self.streaming_melspectrogram(self.accumulated_samples)?;

            let n_new_chunks = self.accumulated_samples / CHUNK_SAMPLES;
            let mut appended = 0usize;
            for i in (0..n_new_chunks).rev() {
                let total_rows = self.melspectrogram_buffer.nrows();
                let ndx = total_rows.saturating_sub(EMBED_STEP * i);
                if ndx >= EMBED_WINDOW {
                    let window = self
                        .melspectrogram_buffer
                        .slice(s![ndx - EMBED_WINDOW..ndx, ..])
                        .to_owned();
                    let embedding = self.run_embedding_batch(&window_to_batch(&window))?;
                    self.feature_buffer
                        .append(Axis(0), embedding.view())
                        .map_err(|e| WakewordError::Inference(e.to_string()))?;
                    appended += 1;
                }
            }
            if self.feature_buffer.nrows() > FEATURE_MAX_LEN {
                let start = self.feature_buffer.nrows() - FEATURE_MAX_LEN;
                self.feature_buffer = self
                    .feature_buffer
                    .slice(s![start.., ..])
                    .to_owned();
            }

            let new_rows = appended.min(self.feature_buffer.nrows());
            if new_rows > 0 {
                let total = self.feature_buffer.nrows();
                let mut max_score = f32::MIN;
                for row_end in (total - new_rows + 1)..=total {
                    if row_end >= self.classifier_window {
                        let window = self
                            .feature_buffer
                            .slice(s![row_end - self.classifier_window..row_end, ..])
                            .to_owned();
                        let score = self.run_classifier(&window)?;
                        max_score = max_score.max(score);
                    }
                }
                if max_score > f32::MIN {
                    self.last_score = max_score;
                }
            }

            self.accumulated_samples = 0;
        }

        Ok(self.last_score)
    }

    fn buffer_raw(&mut self, samples: &[f32]) {
        self.raw_data_buffer.extend(samples.iter().copied());
        while self.raw_data_buffer.len() > RAW_BUFFER_MAX {
            self.raw_data_buffer.pop_front();
        }
    }

    fn streaming_melspectrogram(&mut self, n_samples: usize) -> Result<(), WakewordError> {
        let take = (n_samples + MELSPEC_CONTEXT_SAMPLES).min(self.raw_data_buffer.len());
        let slice: Vec<f32> = self
            .raw_data_buffer
            .iter()
            .rev()
            .take(take)
            .copied()
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();

        let new_frames = self.run_melspec(&slice)?;
        self.melspectrogram_buffer
            .append(Axis(0), new_frames.view())
            .map_err(|e| WakewordError::Inference(e.to_string()))?;
        if self.melspectrogram_buffer.nrows() > MELSPEC_MAX_LEN {
            let start = self.melspectrogram_buffer.nrows() - MELSPEC_MAX_LEN;
            self.melspectrogram_buffer = self.melspectrogram_buffer.slice(s![start.., ..]).to_owned();
        }
        Ok(())
    }

    /// Runs the melspectrogram model on a raw-PCM16-range sample buffer,
    /// returning the transformed `(frames, 32)` mel spectrogram.
    fn run_melspec(&mut self, samples: &[f32]) -> Result<Array2<f32>, WakewordError> {
        let input = Array2::from_shape_vec((1, samples.len()), samples.to_vec())
            .map_err(|e| WakewordError::Inference(e.to_string()))?;
        let tensor =
            Tensor::from_array(input).map_err(|e| WakewordError::Inference(e.to_string()))?;
        let outputs = self
            .melspec_session
            .run(ort::inputs! { "input" => tensor })
            .map_err(|e| WakewordError::Inference(e.to_string()))?;
        let (shape, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| WakewordError::Inference(e.to_string()))?;
        // Raw shape is (time, 1, T', 32); squeeze the size-1 dims down to
        // (frames, 32) the same way `np.squeeze` does in the reference.
        let dims: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
        let frames = dims.iter().copied().filter(|&d| d != 1).product::<usize>() / MEL_BINS;
        let spec = Array2::from_shape_vec((frames, MEL_BINS), data.to_vec())
            .map_err(|e| WakewordError::Inference(e.to_string()))?;
        Ok(spec.mapv(|v| v / 10.0 + 2.0))
    }

    /// Runs the embedding model on a batch of `(76, 32)` melspec windows,
    /// returning `(N, 96)` embeddings.
    fn run_embedding_batch(&mut self, batch: &Array4<f32>) -> Result<Array2<f32>, WakewordError> {
        let tensor = Tensor::from_array(batch.clone())
            .map_err(|e| WakewordError::Inference(e.to_string()))?;
        let outputs = self
            .embedding_session
            .run(ort::inputs! { "input_1" => tensor })
            .map_err(|e| WakewordError::Inference(e.to_string()))?;
        let (_, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| WakewordError::Inference(e.to_string()))?;
        let n = batch.len_of(Axis(0));
        Array2::from_shape_vec((n, EMBED_DIM), data.to_vec())
            .map_err(|e| WakewordError::Inference(e.to_string()))
    }

    /// Runs the classifier head on a `(classifier_window, 96)` embedding
    /// window, returning a single wake-word score.
    fn run_classifier(&mut self, window: &Array2<f32>) -> Result<f32, WakewordError> {
        let batched = window
            .clone()
            .insert_axis(Axis(0))
            .into_shape_with_order((1, self.classifier_window, EMBED_DIM))
            .map_err(|e| WakewordError::Inference(e.to_string()))?;
        let tensor =
            Tensor::from_array(batched).map_err(|e| WakewordError::Inference(e.to_string()))?;
        let outputs = self
            .classifier_session
            .run(vec![(
                self.classifier_input_name.clone(),
                SessionInputValue::from(tensor),
            )])
            .map_err(|e| WakewordError::Inference(e.to_string()))?;
        let (_, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| WakewordError::Inference(e.to_string()))?;
        data.first().copied().ok_or_else(|| {
            WakewordError::Inference("classifier produced no output".to_string())
        })
    }

    /// One-shot (non-streaming) embedding of a full audio clip, used only to
    /// prime the feature buffer at startup (see [`Self::load`]).
    fn embed_clip(&mut self, samples: &[f32]) -> Result<Array2<f32>, WakewordError> {
        let spec = self.run_melspec(samples)?;
        let n_frames = spec.nrows();
        let mut windows = Vec::new();
        let mut i = 0;
        while i < n_frames {
            if i + EMBED_WINDOW <= n_frames {
                windows.push(spec.slice(s![i..i + EMBED_WINDOW, ..]).to_owned());
            }
            i += EMBED_STEP;
        }
        if windows.is_empty() {
            return Ok(Array2::<f32>::zeros((0, EMBED_DIM)));
        }
        let batch = stack_windows(&windows);
        self.run_embedding_batch(&batch)
    }
}

fn window_to_batch(window: &Array2<f32>) -> Array4<f32> {
    stack_windows(std::slice::from_ref(window))
}

fn stack_windows(windows: &[Array2<f32>]) -> Array4<f32> {
    let n = windows.len();
    let mut batch = Array4::<f32>::zeros((n, EMBED_WINDOW, MEL_BINS, 1));
    for (i, w) in windows.iter().enumerate() {
        batch.slice_mut(s![i, .., .., 0]).assign(w);
    }
    batch
}

/// Converts normalized `[-1.0, 1.0]` f32 PCM (the `audio` crate's native
/// format) to the raw int16-magnitude f32 range openWakeWord's ONNX models
/// expect (matching the Python reference's `int16` cast — see module docs).
pub fn normalize_to_pcm16(samples: &[f32]) -> Vec<f32> {
    samples
        .iter()
        .map(|s| s.clamp(-1.0, 1.0) * i16::MAX as f32)
        .collect()
}

/// Debounce over consecutive per-chunk scores: requires `threshold` to be
/// cleared for `required_frames` consecutive [`WakewordEngine::process`]
/// calls before emitting a wake event (architecture.md §4: "require
/// threshold for 2 consecutive frames").
pub struct WakeDebouncer {
    threshold: f32,
    required_frames: u32,
    consecutive: u32,
}

impl WakeDebouncer {
    pub fn new(threshold: f32, required_frames: u32) -> Self {
        Self {
            threshold,
            required_frames: required_frames.max(1),
            consecutive: 0,
        }
    }

    /// Feed the latest score; returns `true` exactly once per wake event
    /// (on the frame that completes the required consecutive-above-threshold
    /// run), then resets.
    pub fn push(&mut self, score: f32) -> bool {
        if score >= self.threshold {
            self.consecutive += 1;
            if self.consecutive >= self.required_frames {
                self.consecutive = 0;
                return true;
            }
        } else {
            self.consecutive = 0;
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn debouncer_requires_consecutive_frames() {
        let mut d = WakeDebouncer::new(0.5, 2);
        assert!(!d.push(0.9));
        assert!(d.push(0.9));
    }

    #[test]
    fn debouncer_resets_on_drop_below_threshold() {
        let mut d = WakeDebouncer::new(0.5, 3);
        assert!(!d.push(0.9));
        assert!(!d.push(0.1));
        assert!(!d.push(0.9));
        assert!(!d.push(0.9));
        assert!(d.push(0.9));
    }

    #[test]
    fn debouncer_fires_again_after_reset() {
        let mut d = WakeDebouncer::new(0.5, 1);
        assert!(d.push(0.9));
        assert!(!d.push(0.1));
        assert!(d.push(0.9));
    }
}
