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


/// Logs a recoverable audio-stream error without flooding the terminal.
///
/// ALSA reports buffer under/overruns ("xruns") through this callback
/// whenever the CPU is briefly too busy to service the ring buffer — during
/// a heavy build, for instance. The stream recovers on its own, but logging
/// each one at ERROR produced hundreds of identical lines and buried real
/// problems. The first is surfaced at WARN, then one line per
/// `XRUN_LOG_EVERY` after that so a genuinely broken device still shows up.
fn log_stream_error(label: &str, err: &cpal::Error, seen: &std::sync::atomic::AtomicU64) {
    use std::sync::atomic::Ordering;
    const XRUN_LOG_EVERY: u64 = 500;

    let n = seen.fetch_add(1, Ordering::Relaxed);
    if n == 0 {
        tracing::warn!("{label} stream error: {err} (further occurrences are rate-limited)");
    } else if n.is_multiple_of(XRUN_LOG_EVERY) {
        tracing::warn!("{label} stream error: {err} ({n} total so far)");
    } else {
        tracing::debug!("{label} stream error: {err}");
    }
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
    let errors = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let err_fn = move |err| log_stream_error("audio input", &err, &errors);

    let stream = match sample_format {
        cpal::SampleFormat::F32 => {
            let buffer = Arc::clone(&buffer);
            device.build_input_stream(
                stream_config,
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
                stream_config,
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
    /// When set, captured frames are dropped at the cpal callback instead of
    /// being pushed to `rx` — see [`MicStream::set_muted`].
    muted: Arc<std::sync::atomic::AtomicBool>,
    /// Digital input gain applied at capture time — see [`MicStream::set_gain`].
    gain_bits: Arc<std::sync::atomic::AtomicU32>,
}

/// Input gain is clamped to `[0.0, MAX_INPUT_GAIN]`. The ceiling is generous
/// to leave room for a genuinely quiet mic, but **the useful range for this
/// deployment's hardware is near 1.0** — see `db::AppConfig::mic_gain` for
/// the measured levels and for the two concrete ways over-gaining breaks
/// the pipeline (clipped speech transcribing as `[BLANK_AUDIO]`, and an
/// amplified noise floor defeating VAD end-of-utterance detection).
/// Exposed as a tunable rather than hardcoded via `/config`'s "Microphone
/// gain" field.
const MAX_INPUT_GAIN: f32 = 30.0;

/// Which physical devices to open, by case-insensitive substring of the
/// device name (`None` / empty = whatever the system calls default).
///
/// Needed because the system default is frequently *not* the device you
/// want: on this Jetson the ALSA default input reports 2ch @ 48kHz while the
/// plugged-in USB microphone is a separate 1ch @ 16kHz device, so a
/// hands-free loop on the default input hears nothing useful. Matching by
/// name keeps `config.toml` portable across machines (no fragile card
/// indices, which renumber when USB devices are re-plugged).
#[derive(Clone, Debug, Default)]
pub struct DeviceSelection {
    pub input: Option<String>,
    pub output: Option<String>,
}

impl DeviceSelection {
    fn normalized(field: &Option<String>) -> Option<String> {
        field
            .as_ref()
            .map(|s| s.trim().to_lowercase())
            .filter(|s| !s.is_empty())
    }
    fn input_query(&self) -> Option<String> {
        Self::normalized(&self.input)
    }
    fn output_query(&self) -> Option<String> {
        Self::normalized(&self.output)
    }
}

/// Ranks a candidate device config for *capture*: we want mono at
/// [`TARGET_SAMPLE_RATE`] so no downmix/resample is needed. ALSA exposes the
/// same USB mic several times (raw `hw`, `plughw`, `dsnoop`, …) with
/// different configs, so among equally-named matches this picks the one that
/// natively matches the pipeline's format. Lower score is better.
fn input_config_score(config: &cpal::SupportedStreamConfig) -> u32 {
    let mut score = 0;
    if config.channels() != 1 {
        score += 2;
    }
    if config.sample_rate() != TARGET_SAMPLE_RATE {
        score += 1;
    }
    score
}

fn select_input_device(
    host: &cpal::Host,
    selection: &DeviceSelection,
) -> Result<cpal::Device, AudioError> {
    let Some(query) = selection.input_query() else {
        return host.default_input_device().ok_or(AudioError::NoInputDevice);
    };

    let devices = host
        .input_devices()
        .map_err(|e| AudioError::NoInputConfig(e.to_string()))?;
    let best = devices
        .filter(|d| d.to_string().to_lowercase().contains(&query))
        .filter_map(|d| d.default_input_config().ok().map(|c| (input_config_score(&c), c, d)))
        .min_by_key(|(score, _, _)| *score);

    match best {
        Some((_, config, device)) => {
            tracing::info!(
                device = %device.to_string(),
                channels = config.channels(),
                sample_rate = config.sample_rate(),
                "selected input device by name"
            );
            Ok(device)
        }
        None => {
            tracing::warn!(
                query = %query,
                "no input device matched configured name; falling back to system default"
            );
            host.default_input_device().ok_or(AudioError::NoInputDevice)
        }
    }
}

/// Ranks a candidate device config for *playback*. Mirrors
/// [`input_config_score`]: mono at [`TARGET_SAMPLE_RATE`] needs neither
/// resampling nor channel duplication. Lower is better.
fn output_config_score(config: &cpal::SupportedStreamConfig) -> u32 {
    let mut score = 0;
    if config.channels() != 1 {
        score += 2;
    }
    if config.sample_rate() != TARGET_SAMPLE_RATE {
        score += 1;
    }
    score
}

fn select_output_device(
    host: &cpal::Host,
    selection: &DeviceSelection,
) -> Result<cpal::Device, AudioError> {
    let Some(query) = selection.output_query() else {
        return host
            .default_output_device()
            .ok_or(AudioError::NoOutputDevice);
    };

    let devices = host
        .output_devices()
        .map_err(|e| AudioError::NoOutputConfig(e.to_string()))?;
    // Same scoring as capture: ALSA lists one physical device several times
    // (hw / plughw / dmix / …) with different configs, so prefer the entry
    // whose native format already matches the pipeline and avoid a
    // needless resample/upmix on every chunk we play.
    let best = devices
        .filter(|d| d.to_string().to_lowercase().contains(&query))
        .filter_map(|d| {
            d.default_output_config()
                .ok()
                .map(|c| (output_config_score(&c), c, d))
        })
        .min_by_key(|(score, _, _)| *score);

    match best {
        Some((_, config, device)) => {
            tracing::info!(
                device = %device.to_string(),
                channels = config.channels(),
                sample_rate = config.sample_rate(),
                "selected output device by name"
            );
            Ok(device)
        }
        None => {
            tracing::warn!(
                query = %query,
                "no output device matched configured name; falling back to system default"
            );
            host.default_output_device()
                .ok_or(AudioError::NoOutputDevice)
        }
    }
}

impl MicStream {
    /// Opens the system default input device.
    pub fn start(frame_samples: usize) -> Result<Self, AudioError> {
        Self::start_with(frame_samples, &DeviceSelection::default())
    }

    /// Opens the input device named by `selection` (see [`DeviceSelection`]).
    pub fn start_with(
        frame_samples: usize,
        selection: &DeviceSelection,
    ) -> Result<Self, AudioError> {
        let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<(), AudioError>>();
        let (data_tx, data_rx) = tokio::sync::mpsc::unbounded_channel::<Vec<f32>>();
        let (stop_tx, stop_rx) = std::sync::mpsc::channel::<()>();
        let muted = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let gain_bits = Arc::new(std::sync::atomic::AtomicU32::new(1.0f32.to_bits()));

        let selection = selection.clone();
        let thread_muted = Arc::clone(&muted);
        let thread_gain = Arc::clone(&gain_bits);
        let handle = std::thread::spawn(move || {
            mic_thread(
                frame_samples,
                data_tx,
                stop_rx,
                ready_tx,
                &selection,
                thread_muted,
                thread_gain,
            );
        });

        ready_rx.recv().map_err(|_| AudioError::WorkerGone)??;

        Ok(Self {
            rx: data_rx,
            stop_tx: Some(stop_tx),
            handle: Some(handle),
            muted,
            gain_bits,
        })
    }

    pub async fn recv(&mut self) -> Option<Vec<f32>> {
        self.rx.recv().await
    }

    /// Mutes (drops captured frames at the source) or unmutes the mic.
    ///
    /// Used to make hands-free turn-taking strictly sequential: this board
    /// has no acoustic echo cancellation, so a mic left open while the
    /// speaker plays picks up the robot's own voice (and its room echo/tail) as
    /// if it were the user speaking — which both re-triggers listening on
    /// its own output and, fed through the ASR, produces garbled
    /// nonsense-language transcripts. Muting at the cpal callback (not just
    /// pausing the consumer) means no stale frames build up in the channel
    /// to be wrongly replayed once unmuted.
    pub fn set_muted(&self, muted: bool) {
        self.muted
            .store(muted, std::sync::atomic::Ordering::Relaxed);
    }

    /// Sets digital input gain (1.0 = unchanged), applied at the cpal
    /// callback to every frame captured from then on. See `MAX_INPUT_GAIN`
    /// for why the ceiling is so high.
    pub fn set_gain(&self, gain: f32) {
        let clamped = gain.clamp(0.0, MAX_INPUT_GAIN);
        self.gain_bits
            .store(clamped.to_bits(), std::sync::atomic::Ordering::Relaxed);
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

/// One attempt at opening the input device end-to-end: select device, read
/// its native config, build (not yet play) the stream. Split out of
/// `mic_thread` so that function can retry the whole sequence — see its doc
/// comment for why a single attempt isn't reliable on this board.
fn try_build_input_stream(
    frame_samples: usize,
    tx: &tokio::sync::mpsc::UnboundedSender<Vec<f32>>,
    selection: &DeviceSelection,
    muted: &Arc<std::sync::atomic::AtomicBool>,
    gain_bits: &Arc<std::sync::atomic::AtomicU32>,
) -> Result<cpal::Stream, AudioError> {
    let host = cpal::default_host();
    let device = select_input_device(&host, selection)?;
    let supported_config = device
        .default_input_config()
        .map_err(|e| AudioError::NoInputConfig(e.to_string()))?;

    let sample_format = supported_config.sample_format();
    let stream_config: cpal::StreamConfig = supported_config.into();
    let channels = stream_config.channels;
    let native_rate = stream_config.sample_rate;

    let pending = Arc::new(Mutex::new(FrameAssembler {
        resampler: StreamResampler::new(native_rate, TARGET_SAMPLE_RATE),
        carry: Vec::new(),
    }));

    let errors = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let err_fn = move |err| log_stream_error("mic input", &err, &errors);
    let build_result = match sample_format {
        cpal::SampleFormat::F32 => {
            let pending = Arc::clone(&pending);
            let tx = tx.clone();
            let muted = Arc::clone(muted);
            let gain_bits = Arc::clone(gain_bits);
            device.build_input_stream(
                stream_config,
                move |data: &[f32], _: &cpal::InputCallbackInfo| {
                    if muted.load(std::sync::atomic::Ordering::Relaxed) {
                        return;
                    }
                    let gain = f32::from_bits(gain_bits.load(std::sync::atomic::Ordering::Relaxed));
                    on_input(&pending, &tx, data, channels, frame_samples, gain);
                },
                err_fn,
                None,
            )
        }
        cpal::SampleFormat::I16 => {
            let pending = Arc::clone(&pending);
            let tx = tx.clone();
            let muted = Arc::clone(muted);
            let gain_bits = Arc::clone(gain_bits);
            device.build_input_stream(
                stream_config,
                move |data: &[i16], _: &cpal::InputCallbackInfo| {
                    if muted.load(std::sync::atomic::Ordering::Relaxed) {
                        return;
                    }
                    let converted: Vec<f32> = data
                        .iter()
                        .map(|s| f32::from(*s) / f32::from(i16::MAX))
                        .collect();
                    let gain = f32::from_bits(gain_bits.load(std::sync::atomic::Ordering::Relaxed));
                    on_input(&pending, &tx, &converted, channels, frame_samples, gain);
                },
                err_fn,
                None,
            )
        }
        other => {
            return Err(AudioError::BuildStream(format!(
                "unsupported input sample format: {other:?}"
            )));
        }
    };

    build_result.map_err(|e| AudioError::BuildStream(e.to_string()))
}

fn mic_thread(
    frame_samples: usize,
    tx: tokio::sync::mpsc::UnboundedSender<Vec<f32>>,
    stop_rx: std::sync::mpsc::Receiver<()>,
    ready_tx: std::sync::mpsc::Sender<Result<(), AudioError>>,
    selection: &DeviceSelection,
    muted: Arc<std::sync::atomic::AtomicBool>,
    gain_bits: Arc<std::sync::atomic::AtomicU32>,
) {
    // A USB audio device this board uses isn't always ready for a new
    // capture stream the instant a previous process releases it —
    // `snd_pcm_hw_params` can fail with "No such device or address" for
    // roughly a second, then succeed with nothing else changed (reproduced:
    // a plain `arecord` against the same device right after this failure
    // worked immediately). Without a retry, that transient is
    // indistinguishable from "no mic attached" to the caller (`main.rs`
    // logs exactly that and permanently disables the hands-free loop for
    // the rest of the process's life) — a much worse failure mode than a
    // short, bounded startup delay.
    const MAX_ATTEMPTS: u32 = 5;
    const RETRY_DELAY: std::time::Duration = std::time::Duration::from_millis(500);
    let mut last_err = AudioError::NoInputDevice;
    let mut opened = None;
    for attempt in 1..=MAX_ATTEMPTS {
        match try_build_input_stream(frame_samples, &tx, selection, &muted, &gain_bits) {
            Ok(s) => {
                opened = Some(s);
                break;
            }
            Err(e) => {
                if attempt < MAX_ATTEMPTS {
                    tracing::debug!(attempt, error = %e, "mic stream open failed, retrying");
                    std::thread::sleep(RETRY_DELAY);
                }
                last_err = e;
            }
        }
    }
    let Some(stream) = opened else {
        let _ = ready_tx.send(Err(last_err));
        return;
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
    gain: f32,
) {
    let mut mono = downmix_to_mono(data, channels);
    // Applied post-downmix (mathematically identical to pre-downmix for a
    // linear scalar, cheaper on the smaller mono buffer). Clamped to
    // [-1.0, 1.0] — the format every downstream consumer (VAD, the
    // wake-word ONNX classifier, whisper) expects; without this, gain above
    // ~1x on an already-loud frame would silently wrap on the later i16
    // conversion instead of clipping normally.
    if gain != 1.0 {
        for s in &mut mono {
            *s = (*s * gain).clamp(-1.0, 1.0);
        }
    }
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
    /// Gain applied to every sample as it's popped off the ring buffer,
    /// stored as `f32::to_bits` since `f32` has no atomic type. Shared with
    /// the playback thread so `set_volume` takes effect immediately, mid
    /// playback, without a command round-trip.
    volume_bits: Arc<std::sync::atomic::AtomicU32>,
    /// Native-rate sample-frames enqueued but not yet popped by the output
    /// callback — see [`PlaybackQueue::is_drained`]. Incremented inside the
    /// worker thread (once the resampled length is known exactly) and
    /// decremented in the output callback, both in the same integer unit —
    /// deliberately *not* a duration in seconds computed from the caller's
    /// original (pre-resample) sample rate: that was tried first and always
    /// left a small positive residual from `resample_linear`'s `floor()`
    /// rounding, since `resampled.len() / native_rate` is systematically ≤
    /// `original.len() / original_rate`. With a strict `<= 0.0` check, that
    /// residual — a fraction of a millisecond — never actually reached zero,
    /// so `is_drained` returned `false` forever after the very first
    /// resampled chunk finished playing, hanging the caller (`wait_for_drain`
    /// in the orchestrator) indefinitely. Integer frame counts can't drift
    /// like that: incrementing and decrementing by the same whole numbers
    /// always nets to exactly zero once truly drained.
    pending_frames: Arc<std::sync::atomic::AtomicI64>,
    _handle: std::thread::JoinHandle<()>,
}

/// Playback gain is clamped to `[0.0, MAX_VOLUME]` — a bit of headroom above
/// unity for quiet speakers, capped well short of where clipping distortion
/// becomes unpleasant.
const MAX_VOLUME: f32 = 2.0;

enum PlaybackCommand {
    Enqueue { samples: Vec<f32>, sample_rate: u32 },
    Interrupt,
}

impl PlaybackQueue {
    /// Opens the system default output device.
    pub fn start() -> Result<Self, AudioError> {
        Self::start_with(&DeviceSelection::default())
    }

    /// Opens the output device named by `selection` (see [`DeviceSelection`]).
    pub fn start_with(selection: &DeviceSelection) -> Result<Self, AudioError> {
        let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<(), AudioError>>();
        let (cmd_tx, cmd_rx) = std::sync::mpsc::channel::<PlaybackCommand>();
        let volume_bits = Arc::new(std::sync::atomic::AtomicU32::new(1.0f32.to_bits()));
        let pending_frames = Arc::new(std::sync::atomic::AtomicI64::new(0));

        let selection = selection.clone();
        let thread_volume = Arc::clone(&volume_bits);
        let thread_pending = Arc::clone(&pending_frames);
        let handle = std::thread::spawn(move || {
            playback_thread(cmd_rx, ready_tx, &selection, thread_volume, thread_pending)
        });
        ready_rx.recv().map_err(|_| AudioError::WorkerGone)??;

        Ok(Self {
            cmd_tx,
            volume_bits,
            pending_frames,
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

    /// Sets the playback gain (1.0 = unchanged), applied immediately to
    /// audio already in flight, not just future `enqueue` calls.
    pub fn set_volume(&self, volume: f32) {
        let clamped = volume.clamp(0.0, MAX_VOLUME);
        self.volume_bits
            .store(clamped.to_bits(), std::sync::atomic::Ordering::Relaxed);
    }

    /// True once everything enqueued so far has actually been output by the
    /// device, not merely handed to the software ring buffer.
    ///
    /// The orchestrator previously decided "the robot is done speaking" by
    /// comparing wall-clock time elapsed since generation *started* against
    /// total synthesized-audio duration. That undercounts real playback time
    /// whenever TTS synthesis is slower than realtime (each sentence's
    /// synthesis time competes with the *previous* sentence's playback time
    /// for the same clock) — which on this board is common enough that the
    /// mic was regularly unmuted while audio was still physically coming out
    /// of the speaker, and the mic picked its own output back up. This
    /// tracks actual samples consumed by the output callback instead, so it
    /// can't finish early.
    pub fn is_drained(&self) -> bool {
        self.pending_frames
            .load(std::sync::atomic::Ordering::Relaxed)
            <= 0
    }
}

/// Records that `popped` real (non-silence-filled) samples were just handed
/// to the device, for [`PlaybackQueue::is_drained`].
fn mark_consumed(pending_frames: &Arc<std::sync::atomic::AtomicI64>, popped: usize) {
    if popped == 0 {
        return;
    }
    pending_frames.fetch_sub(popped as i64, std::sync::atomic::Ordering::Relaxed);
}

fn playback_thread(
    cmd_rx: std::sync::mpsc::Receiver<PlaybackCommand>,
    ready_tx: std::sync::mpsc::Sender<Result<(), AudioError>>,
    selection: &DeviceSelection,
    volume_bits: Arc<std::sync::atomic::AtomicU32>,
    pending_frames: Arc<std::sync::atomic::AtomicI64>,
) {
    let host = cpal::default_host();
    let device = match select_output_device(&host, selection) {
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
    let sample_format = supported_config.sample_format();
    let stream_config: cpal::StreamConfig = supported_config.into();
    let channels = stream_config.channels as usize;
    let native_rate = stream_config.sample_rate;

    let ring: Arc<Mutex<VecDeque<f32>>> = Arc::new(Mutex::new(VecDeque::new()));
    let errors = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let err_fn = move |err| log_stream_error("playback output", &err, &errors);

    // Match the device's native sample format instead of assuming `f32`.
    // The capture path already did this; playback didn't, so opening a
    // device that only offers 16-bit PCM failed outright with "Sample
    // format f32 is not supported in any byte order" — which is exactly
    // what a USB speaker exposing only S16_LE does.
    let build_result = match sample_format {
        cpal::SampleFormat::F32 => {
            let ring_cb = Arc::clone(&ring);
            let volume_cb = Arc::clone(&volume_bits);
            let pending_cb = Arc::clone(&pending_frames);
            device.build_output_stream(
                stream_config,
                move |data: &mut [f32], _: &cpal::OutputCallbackInfo| {
                    let Ok(mut ring) = ring_cb.lock() else {
                        data.fill(0.0);
                        return;
                    };
                    let volume = f32::from_bits(volume_cb.load(std::sync::atomic::Ordering::Relaxed));
                    let mut popped = 0usize;
                    for frame in data.chunks_mut(channels) {
                        let s = match ring.pop_front() {
                            Some(v) => {
                                popped += 1;
                                v
                            }
                            None => 0.0,
                        } * volume;
                        for out in frame.iter_mut() {
                            *out = s;
                        }
                    }
                    drop(ring);
                    mark_consumed(&pending_cb, popped);
                },
                err_fn,
                None,
            )
        }
        cpal::SampleFormat::I16 => {
            let ring_cb = Arc::clone(&ring);
            let volume_cb = Arc::clone(&volume_bits);
            let pending_cb = Arc::clone(&pending_frames);
            device.build_output_stream(
                stream_config,
                move |data: &mut [i16], _: &cpal::OutputCallbackInfo| {
                    let Ok(mut ring) = ring_cb.lock() else {
                        data.fill(0);
                        return;
                    };
                    let volume = f32::from_bits(volume_cb.load(std::sync::atomic::Ordering::Relaxed));
                    let mut popped = 0usize;
                    for frame in data.chunks_mut(channels) {
                        let s = match ring.pop_front() {
                            Some(v) => {
                                popped += 1;
                                v
                            }
                            None => 0.0,
                        } * volume;
                        let v = (s.clamp(-1.0, 1.0) * i16::MAX as f32) as i16;
                        for out in frame.iter_mut() {
                            *out = v;
                        }
                    }
                    drop(ring);
                    mark_consumed(&pending_cb, popped);
                },
                err_fn,
                None,
            )
        }
        cpal::SampleFormat::U16 => {
            let ring_cb = Arc::clone(&ring);
            let volume_cb = Arc::clone(&volume_bits);
            let pending_cb = Arc::clone(&pending_frames);
            device.build_output_stream(
                stream_config,
                move |data: &mut [u16], _: &cpal::OutputCallbackInfo| {
                    let Ok(mut ring) = ring_cb.lock() else {
                        data.fill(u16::MAX / 2);
                        return;
                    };
                    let volume = f32::from_bits(volume_cb.load(std::sync::atomic::Ordering::Relaxed));
                    let mut popped = 0usize;
                    for frame in data.chunks_mut(channels) {
                        let s = match ring.pop_front() {
                            Some(v) => {
                                popped += 1;
                                v
                            }
                            None => 0.0,
                        } * volume;
                        // u16 PCM is unsigned: silence sits at mid-scale.
                        let v = ((s.clamp(-1.0, 1.0) * 0.5 + 0.5) * u16::MAX as f32) as u16;
                        for out in frame.iter_mut() {
                            *out = v;
                        }
                    }
                    drop(ring);
                    mark_consumed(&pending_cb, popped);
                },
                err_fn,
                None,
            )
        }
        other => {
            let _ = ready_tx.send(Err(AudioError::BuildOutputStream(format!(
                "unsupported output sample format: {other:?}"
            ))));
            return;
        }
    };

    let stream = match build_result {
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
                // One ring entry per output *frame*, not per channel: the
                // output callback below pops once per frame and copies that
                // value to every channel in it, so pushing `channels` copies
                // here would queue `channels`x too much data — the ring
                // would take `channels`x longer to drain than the audio
                // actually plays for, and `pending_frames` (incremented by
                // `resampled.len()` to match) would go permanently negative
                // and get clamped, silently breaking `is_drained` on any
                // multi-channel device.
                pending_frames.fetch_add(
                    resampled.len() as i64,
                    std::sync::atomic::Ordering::Relaxed,
                );
                if let Ok(mut ring) = ring.lock() {
                    ring.extend(resampled);
                }
            }
            PlaybackCommand::Interrupt => {
                if let Ok(mut ring) = ring.lock() {
                    ring.clear();
                }
                pending_frames.store(0, std::sync::atomic::Ordering::Relaxed);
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
