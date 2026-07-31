use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

/// Whisper's expected input format (16kHz mono).
pub const TARGET_SAMPLE_RATE: u32 = 16_000;

#[derive(Debug, thiserror::Error)]
pub enum AudioError {
    #[error("no input device available")]
    NoInputDevice,
    #[error("no output device available")]
    NoOutputDevice,
    #[error("no default input config: {0}")]
    NoInputConfig(String),
    #[error("no default output config: {0}")]
    NoOutputConfig(String),
    #[error("failed to build input stream: {0}")]
    BuildStream(String),
    #[error("failed to build output stream: {0}")]
    BuildOutputStream(String),
    #[error("failed to start input stream: {0}")]
    StartStream(String),
    #[error("audio worker thread is gone")]
    WorkerGone,
}

/// Records mono f32 PCM at [`TARGET_SAMPLE_RATE`] for `duration`, downmixing
/// and resampling from the input device's native format as needed. Blocking;
/// call from a dedicated thread or `spawn_blocking`.
pub fn record_seconds(duration: Duration) -> Result<Vec<f32>, AudioError> {
    let host = cpal::default_host();
    let device = host
        .default_input_device()
        .ok_or(AudioError::NoInputDevice)?;
    let supported_config = device
        .default_input_config()
        .map_err(|e| AudioError::NoInputConfig(e.to_string()))?;

    let sample_format = supported_config.sample_format();
    let stream_config: cpal::StreamConfig = supported_config.into();
    let channels = stream_config.channels;
    let native_rate = stream_config.sample_rate;

    let buffer = Arc::new(Mutex::new(Vec::<f32>::new()));
    let err_fn = |err| tracing::error!("audio input stream error: {err}");

    let stream = match sample_format {
        cpal::SampleFormat::F32 => {
            let buffer = Arc::clone(&buffer);
            device.build_input_stream(
                stream_config.clone(),
                move |data: &[f32], _: &cpal::InputCallbackInfo| {
                    if let Ok(mut buf) = buffer.lock() {
                        buf.extend_from_slice(data);
                    }
                },
                err_fn,
                None,
            )
        }
        cpal::SampleFormat::I16 => {
            let buffer = Arc::clone(&buffer);
            device.build_input_stream(
                stream_config.clone(),
                move |data: &[i16], _: &cpal::InputCallbackInfo| {
                    if let Ok(mut buf) = buffer.lock() {
                        buf.extend(data.iter().map(|s| f32::from(*s) / f32::from(i16::MAX)));
                    }
                },
                err_fn,
                None,
            )
        }
        other => {
            return Err(AudioError::BuildStream(format!(
                "unsupported input sample format: {other:?}"
            )))
        }
    }
    .map_err(|e| AudioError::BuildStream(e.to_string()))?;

    stream
        .play()
        .map_err(|e| AudioError::StartStream(e.to_string()))?;
    std::thread::sleep(duration);
    drop(stream);

    let raw = buffer
        .lock()
        .map_err(|_| AudioError::BuildStream("audio buffer mutex poisoned".to_string()))?
        .clone();
    let mono = downmix_to_mono(&raw, channels);
    Ok(resample_linear(&mono, native_rate, TARGET_SAMPLE_RATE))
}

fn downmix_to_mono(samples: &[f32], channels: u16) -> Vec<f32> {
    if channels <= 1 {
        return samples.to_vec();
    }
    let channels = channels as usize;
    samples
        .chunks(channels)
        .map(|frame| frame.iter().sum::<f32>() / channels as f32)
        .collect()
}

fn resample_linear(samples: &[f32], from_rate: u32, to_rate: u32) -> Vec<f32> {
    if from_rate == to_rate || samples.is_empty() {
        return samples.to_vec();
    }
    let ratio = f64::from(from_rate) / f64::from(to_rate);
    let out_len = (samples.len() as f64 / ratio).floor() as usize;
    (0..out_len)
        .map(|i| {
            let src_pos = i as f64 * ratio;
            let idx = src_pos.floor() as usize;
            let frac = (src_pos - idx as f64) as f32;
            let a = samples.get(idx).copied().unwrap_or(0.0);
            let b = samples.get(idx + 1).copied().unwrap_or(a);
            a + (b - a) * frac
        })
        .collect()
}

/// Continuous linear-interpolation resampler that carries fractional state
/// across `push` calls, for use inside a real-time audio callback where
/// samples arrive in small, irregularly-sized chunks (unlike [`resample_linear`],
/// which resamples one complete buffer in isolation).
struct StreamResampler {
    ratio: f64,
    buf: Vec<f32>,
    next_out_pos: f64,
}

impl StreamResampler {
    fn new(from_rate: u32, to_rate: u32) -> Self {
        Self {
            ratio: f64::from(from_rate) / f64::from(to_rate),
            buf: Vec::new(),
            next_out_pos: 0.0,
        }
    }

    /// Feed new native-rate samples, returns as many target-rate samples as
    /// can now be produced; leftover source samples are retained internally
    /// for the next call.
    fn push(&mut self, samples: &[f32]) -> Vec<f32> {
        self.buf.extend_from_slice(samples);
        let mut out = Vec::new();
        while self.next_out_pos + 1.0 < self.buf.len() as f64 {
            let idx = self.next_out_pos.floor() as usize;
            let frac = (self.next_out_pos - idx as f64) as f32;
            let a = self.buf[idx];
            let b = self.buf[idx + 1];
            out.push(a + (b - a) * frac);
            self.next_out_pos += self.ratio;
        }
        let drop_count = self.next_out_pos.floor() as usize;
        if drop_count > 0 && drop_count <= self.buf.len() {
            self.buf.drain(0..drop_count);
            self.next_out_pos -= drop_count as f64;
        }
        out
    }
}

/// Continuous microphone capture, downmixed and resampled to
/// [`TARGET_SAMPLE_RATE`] mono f32 PCM, delivered as fixed-size frames
/// (`frame_samples` samples each) over an unbounded channel.
///
/// Runs the cpal stream on a dedicated thread: cpal's `Stream` type isn't
/// `Send` on all platforms, so it must be built and kept alive on the same
/// thread that owns it, not moved into the async runtime.
pub struct MicStream {
    rx: tokio::sync::mpsc::UnboundedReceiver<Vec<f32>>,
    stop_tx: Option<std::sync::mpsc::Sender<()>>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl MicStream {
    pub fn start(frame_samples: usize) -> Result<Self, AudioError> {
        let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<(), AudioError>>();
        let (data_tx, data_rx) = tokio::sync::mpsc::unbounded_channel::<Vec<f32>>();
        let (stop_tx, stop_rx) = std::sync::mpsc::channel::<()>();

        let handle = std::thread::spawn(move || {
            mic_thread(frame_samples, data_tx, stop_rx, ready_tx);
        });

        ready_rx.recv().map_err(|_| AudioError::WorkerGone)??;

        Ok(Self {
            rx: data_rx,
            stop_tx: Some(stop_tx),
            handle: Some(handle),
        })
    }

    pub async fn recv(&mut self) -> Option<Vec<f32>> {
        self.rx.recv().await
    }
}

impl Drop for MicStream {
    fn drop(&mut self) {
        if let Some(tx) = self.stop_tx.take() {
            let _ = tx.send(());
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn mic_thread(
    frame_samples: usize,
    tx: tokio::sync::mpsc::UnboundedSender<Vec<f32>>,
    stop_rx: std::sync::mpsc::Receiver<()>,
    ready_tx: std::sync::mpsc::Sender<Result<(), AudioError>>,
) {
    let host = cpal::default_host();
    let device = match host.default_input_device().ok_or(AudioError::NoInputDevice) {
        Ok(d) => d,
        Err(e) => {
            let _ = ready_tx.send(Err(e));
            return;
        }
    };
    let supported_config = match device
        .default_input_config()
        .map_err(|e| AudioError::NoInputConfig(e.to_string()))
    {
        Ok(c) => c,
        Err(e) => {
            let _ = ready_tx.send(Err(e));
            return;
        }
    };

    let sample_format = supported_config.sample_format();
    let stream_config: cpal::StreamConfig = supported_config.into();
    let channels = stream_config.channels;
    let native_rate = stream_config.sample_rate;

    let pending = Arc::new(Mutex::new(FrameAssembler {
        resampler: StreamResampler::new(native_rate, TARGET_SAMPLE_RATE),
        carry: Vec::new(),
    }));

    let err_fn = |err| tracing::error!("mic input stream error: {err}");
    let build_result = match sample_format {
        cpal::SampleFormat::F32 => {
            let pending = Arc::clone(&pending);
            let tx = tx.clone();
            device.build_input_stream(
                stream_config.clone(),
                move |data: &[f32], _: &cpal::InputCallbackInfo| {
                    on_input(&pending, &tx, data, channels, frame_samples);
                },
                err_fn,
                None,
            )
        }
        cpal::SampleFormat::I16 => {
            let pending = Arc::clone(&pending);
            let tx = tx.clone();
            device.build_input_stream(
                stream_config.clone(),
                move |data: &[i16], _: &cpal::InputCallbackInfo| {
                    let converted: Vec<f32> = data
                        .iter()
                        .map(|s| f32::from(*s) / f32::from(i16::MAX))
                        .collect();
                    on_input(&pending, &tx, &converted, channels, frame_samples);
                },
                err_fn,
                None,
            )
        }
        other => {
            let _ = ready_tx.send(Err(AudioError::BuildStream(format!(
                "unsupported input sample format: {other:?}"
            ))));
            return;
        }
    };

    let stream = match build_result.map_err(|e| AudioError::BuildStream(e.to_string())) {
        Ok(s) => s,
        Err(e) => {
            let _ = ready_tx.send(Err(e));
            return;
        }
    };

    if let Err(e) = stream.play().map_err(|e| AudioError::StartStream(e.to_string())) {
        let _ = ready_tx.send(Err(e));
        return;
    }

    let _ = ready_tx.send(Ok(()));
    let _ = stop_rx.recv();
    drop(stream);
}

struct FrameAssembler {
    resampler: StreamResampler,
    carry: Vec<f32>,
}

fn on_input(
    pending: &Arc<Mutex<FrameAssembler>>,
    tx: &tokio::sync::mpsc::UnboundedSender<Vec<f32>>,
    data: &[f32],
    channels: u16,
    frame_samples: usize,
) {
    let mono = downmix_to_mono(data, channels);
    let Ok(mut assembler) = pending.lock() else {
        return;
    };
    let resampled = assembler.resampler.push(&mono);
    assembler.carry.extend_from_slice(&resampled);
    while assembler.carry.len() >= frame_samples {
        let frame: Vec<f32> = assembler.carry.drain(0..frame_samples).collect();
        // Non-blocking by construction (unbounded); if the consumer is gone
        // the stream is being torn down, so dropping frames here is fine.
        let _ = tx.send(frame);
    }
}

/// Sequential playback of synthesized audio chunks with immediate
/// interrupt/flush support (barge-in per `architecture.md` §5). Chunks are
/// enqueued as complete buffers (as produced by `tts::SharedTtsEngine`) and
/// resampled once, on enqueue, to the output device's native rate — no
/// streaming resampler needed here since each chunk arrives whole.
pub struct PlaybackQueue {
    cmd_tx: std::sync::mpsc::Sender<PlaybackCommand>,
    _handle: std::thread::JoinHandle<()>,
}

enum PlaybackCommand {
    Enqueue { samples: Vec<f32>, sample_rate: u32 },
    Interrupt,
}

impl PlaybackQueue {
    pub fn start() -> Result<Self, AudioError> {
        let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<(), AudioError>>();
        let (cmd_tx, cmd_rx) = std::sync::mpsc::channel::<PlaybackCommand>();

        let handle = std::thread::spawn(move || playback_thread(cmd_rx, ready_tx));
        ready_rx.recv().map_err(|_| AudioError::WorkerGone)??;

        Ok(Self {
            cmd_tx,
            _handle: handle,
        })
    }

    /// Queues `samples` (mono, at `sample_rate`) to play after anything
    /// already queued.
    pub fn enqueue(&self, samples: Vec<f32>, sample_rate: u32) -> Result<(), AudioError> {
        self.cmd_tx
            .send(PlaybackCommand::Enqueue { samples, sample_rate })
            .map_err(|_| AudioError::WorkerGone)
    }

    /// Immediately stops playback and drops everything queued (barge-in).
    pub fn interrupt(&self) -> Result<(), AudioError> {
        self.cmd_tx
            .send(PlaybackCommand::Interrupt)
            .map_err(|_| AudioError::WorkerGone)
    }
}

fn playback_thread(
    cmd_rx: std::sync::mpsc::Receiver<PlaybackCommand>,
    ready_tx: std::sync::mpsc::Sender<Result<(), AudioError>>,
) {
    let host = cpal::default_host();
    let device = match host.default_output_device().ok_or(AudioError::NoOutputDevice) {
        Ok(d) => d,
        Err(e) => {
            let _ = ready_tx.send(Err(e));
            return;
        }
    };
    let supported_config = match device
        .default_output_config()
        .map_err(|e| AudioError::NoOutputConfig(e.to_string()))
    {
        Ok(c) => c,
        Err(e) => {
            let _ = ready_tx.send(Err(e));
            return;
        }
    };
    let stream_config: cpal::StreamConfig = supported_config.into();
    let channels = stream_config.channels as usize;
    let native_rate = stream_config.sample_rate;

    let ring: Arc<Mutex<VecDeque<f32>>> = Arc::new(Mutex::new(VecDeque::new()));
    let ring_cb = Arc::clone(&ring);
    let err_fn = |err| tracing::error!("playback output stream error: {err}");

    let stream = match device.build_output_stream(
        stream_config.clone(),
        move |data: &mut [f32], _: &cpal::OutputCallbackInfo| {
            let Ok(mut ring) = ring_cb.lock() else {
                data.fill(0.0);
                return;
            };
            for frame in data.chunks_mut(channels) {
                let s = ring.pop_front().unwrap_or(0.0);
                for out in frame.iter_mut() {
                    *out = s;
                }
            }
        },
        err_fn,
        None,
    ) {
        Ok(s) => s,
        Err(e) => {
            let _ = ready_tx.send(Err(AudioError::BuildOutputStream(e.to_string())));
            return;
        }
    };

    if let Err(e) = stream.play().map_err(|e| AudioError::StartStream(e.to_string())) {
        let _ = ready_tx.send(Err(e));
        return;
    }
    let _ = ready_tx.send(Ok(()));

    while let Ok(cmd) = cmd_rx.recv() {
        match cmd {
            PlaybackCommand::Enqueue { samples, sample_rate } => {
                let resampled = resample_linear(&samples, sample_rate, native_rate);
                if let Ok(mut ring) = ring.lock() {
                    for s in resampled {
                        for _ in 0..channels {
                            ring.push_back(s);
                        }
                    }
                }
            }
            PlaybackCommand::Interrupt => {
                if let Ok(mut ring) = ring.lock() {
                    ring.clear();
                }
            }
        }
    }
    drop(stream);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn downmix_stereo_averages_channels() {
        let stereo = vec![1.0, 0.0, 0.5, 0.5];
        assert_eq!(downmix_to_mono(&stereo, 2), vec![0.5, 0.5]);
    }

    #[test]
    fn downmix_mono_passes_through() {
        let mono = vec![0.1, 0.2, 0.3];
        assert_eq!(downmix_to_mono(&mono, 1), mono);
    }

    #[test]
    fn resample_same_rate_passes_through() {
        let samples = vec![0.1, 0.2, 0.3];
        assert_eq!(resample_linear(&samples, 16_000, 16_000), samples);
    }

    #[test]
    fn resample_downsamples_to_expected_length() {
        let samples: Vec<f32> = (0..48_000).map(|i| i as f32).collect();
        let resampled = resample_linear(&samples, 48_000, 16_000);
        assert_eq!(resampled.len(), 16_000);
    }

    #[test]
    fn stream_resampler_matches_one_shot_for_single_push() {
        let samples: Vec<f32> = (0..48_000).map(|i| i as f32).collect();
        let expected = resample_linear(&samples, 48_000, 16_000);
        let mut r = StreamResampler::new(48_000, 16_000);
        let got = r.push(&samples);
        // one-shot batch resampling doesn't need a trailing lookahead sample,
        // so the streaming version (which always keeps one sample back)
        // trails by at most one output sample.
        assert!((expected.len() as i64 - got.len() as i64).abs() <= 1);
        for (a, b) in expected.iter().zip(got.iter()) {
            assert!((a - b).abs() < 1e-3, "{a} vs {b}");
        }
    }

    #[test]
    fn stream_resampler_chunked_matches_single_push_total_length() {
        let samples: Vec<f32> = (0..48_000).map(|i| (i as f32 * 0.001).sin()).collect();
        let mut whole = StreamResampler::new(48_000, 16_000);
        let expected = whole.push(&samples);

        let mut chunked = StreamResampler::new(48_000, 16_000);
        let mut got = Vec::new();
        for chunk in samples.chunks(480) {
            got.extend(chunked.push(chunk));
        }

        assert!((expected.len() as i64 - got.len() as i64).abs() <= 1);
        for (a, b) in expected.iter().zip(got.iter()) {
            assert!((a - b).abs() < 1e-3, "{a} vs {b}");
        }
    }

    #[test]
    fn stream_resampler_same_rate_is_near_identity() {
        let samples: Vec<f32> = (0..1000).map(|i| i as f32).collect();
        let mut r = StreamResampler::new(16_000, 16_000);
        let got = r.push(&samples);
        assert_eq!(got.len(), samples.len() - 1); // trailing lookahead sample held back
        assert_eq!(got, samples[..got.len()]);
    }
}
