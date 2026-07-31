//! webrtc-vad wrapper + speech/silence segmentation.
//!
//! Used both standalone (VAD-gating before ASR) and inside the orchestrator's
//! `LISTENING`/`SPEAKING` states (end-of-utterance detection, barge-in) per
//! `architecture.md` §3.

pub use webrtc_vad::VadMode;
use webrtc_vad::{SampleRate, Vad};

/// All frame sizing in this crate assumes 16kHz mono i16 PCM (matches
/// whisper's expected input, and the `audio`/`asr` crates' native format).
pub const SAMPLE_RATE: u32 = 16_000;
pub const FRAME_MS: u32 = 20;
pub const FRAME_SAMPLES: usize = (SAMPLE_RATE as usize * FRAME_MS as usize) / 1000;

#[derive(Debug, thiserror::Error)]
pub enum VadError {
    #[error("frame length {0} does not match required {FRAME_SAMPLES} samples ({FRAME_MS}ms @ {SAMPLE_RATE}Hz)")]
    BadFrameLength(usize),
}

/// Converts f32 PCM in `[-1.0, 1.0]` (the `audio`/`tts` crates' native
/// format) to the i16 PCM webrtc-vad requires.
pub fn f32_to_i16_frame(samples: &[f32]) -> Vec<i16> {
    samples
        .iter()
        .map(|s| (s.clamp(-1.0, 1.0) * i16::MAX as f32) as i16)
        .collect()
}

/// Thin wrapper around a single `webrtc_vad::Vad` instance.
pub struct VadGate {
    inner: Vad,
}

// `webrtc_vad::Vad` wraps a raw `*mut Fvad` from libfvad (a plain heap-
// allocated C struct holding only numeric filter state — no thread-local
// storage or other thread affinity), so it's safe to move between threads.
// It's never accessed from two threads concurrently (all methods take
// `&mut self`), so we deliberately do NOT implement `Sync`. This is needed
// because `orchestrator::run` holds a `VadGate` across `.await` points and
// must be `Send` to run under `tokio::spawn`.
unsafe impl Send for VadGate {}

impl VadGate {
    pub fn new(mode: VadMode) -> Self {
        Self {
            inner: Vad::new_with_rate_and_mode(SampleRate::Rate16kHz, mode),
        }
    }

    /// `frame` must be exactly [`FRAME_SAMPLES`] i16 samples.
    pub fn is_speech(&mut self, frame: &[i16]) -> Result<bool, VadError> {
        if frame.len() != FRAME_SAMPLES {
            return Err(VadError::BadFrameLength(frame.len()));
        }
        Ok(self.inner.is_voice_segment(frame).unwrap_or(false))
    }
}

/// One segmentation event, emitted as frames are pushed through
/// [`UtteranceSegmenter::push_frame`].
#[derive(Debug, Clone, PartialEq)]
pub enum SegmentEvent {
    /// First speech frame observed after a period of silence.
    SpeechStarted,
    /// Enough trailing silence followed enough accumulated speech — here is
    /// the full utterance's i16 PCM buffer (speech portion only, silence
    /// padding excluded).
    UtteranceEnded(Vec<i16>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SegState {
    WaitingForSpeech,
    InSpeech,
}

/// Accumulates frames into a speech buffer, emitting [`SegmentEvent`]s on
/// speech start and end-of-utterance (enough trailing silence after enough
/// accumulated speech). Pure buffering/timing logic lives in [`Self::advance`]
/// so it's testable without depending on the real VAD's audio classification.
pub struct UtteranceSegmenter {
    gate: VadGate,
    state: SegState,
    buffer: Vec<i16>,
    trailing_silence_frames_needed: u32,
    min_speech_frames_needed: u32,
    silence_run: u32,
    speech_run: u32,
}

impl UtteranceSegmenter {
    /// `trailing_silence_ms`: how much continuous silence after speech marks
    /// end-of-utterance. `min_speech_ms`: minimum accumulated speech before
    /// silence is allowed to end the utterance (guards against a single
    /// spurious speech frame immediately followed by silence).
    pub fn new(mode: VadMode, trailing_silence_ms: u32, min_speech_ms: u32) -> Self {
        Self {
            gate: VadGate::new(mode),
            state: SegState::WaitingForSpeech,
            buffer: Vec::new(),
            trailing_silence_frames_needed: trailing_silence_ms.max(FRAME_MS) / FRAME_MS,
            min_speech_frames_needed: min_speech_ms.max(FRAME_MS) / FRAME_MS,
            silence_run: 0,
            speech_run: 0,
        }
    }

    pub fn reset(&mut self) {
        self.state = SegState::WaitingForSpeech;
        self.buffer.clear();
        self.silence_run = 0;
        self.speech_run = 0;
    }

    /// `frame` must be exactly [`FRAME_SAMPLES`] i16 samples.
    pub fn push_frame(&mut self, frame: &[i16]) -> Result<Option<SegmentEvent>, VadError> {
        let is_speech = self.gate.is_speech(frame)?;
        Ok(self.advance(is_speech, frame))
    }

    fn advance(&mut self, is_speech: bool, frame: &[i16]) -> Option<SegmentEvent> {
        match self.state {
            SegState::WaitingForSpeech => {
                if is_speech {
                    self.state = SegState::InSpeech;
                    self.buffer.clear();
                    self.buffer.extend_from_slice(frame);
                    self.speech_run = 1;
                    self.silence_run = 0;
                    Some(SegmentEvent::SpeechStarted)
                } else {
                    None
                }
            }
            SegState::InSpeech => {
                self.buffer.extend_from_slice(frame);
                if is_speech {
                    self.speech_run += 1;
                    self.silence_run = 0;
                    None
                } else {
                    self.silence_run += 1;
                    if self.silence_run >= self.trailing_silence_frames_needed {
                        let enough_speech = self.speech_run >= self.min_speech_frames_needed;
                        let buffer = std::mem::take(&mut self.buffer);
                        self.reset();
                        if enough_speech {
                            Some(SegmentEvent::UtteranceEnded(buffer))
                        } else {
                            // Silence outlasted a too-short speech blip (noise,
                            // not a real utterance) — abandon silently rather
                            // than staying stuck in `InSpeech` forever.
                            None
                        }
                    } else {
                        None
                    }
                }
            }
        }
    }

    pub fn is_in_speech(&self) -> bool {
        self.state == SegState::InSpeech
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn silent_frame() -> Vec<i16> {
        vec![0i16; FRAME_SAMPLES]
    }

    #[test]
    fn real_vad_reports_silence_as_non_speech() {
        let mut gate = VadGate::new(VadMode::Aggressive);
        assert_eq!(gate.is_speech(&silent_frame()).unwrap(), false);
    }

    #[test]
    fn wrong_frame_length_is_an_error() {
        let mut gate = VadGate::new(VadMode::Aggressive);
        assert!(gate.is_speech(&[0i16; 100]).is_err());
    }

    #[test]
    fn f32_conversion_scales_and_clamps() {
        let out = f32_to_i16_frame(&[0.0, 1.0, -1.0, 2.0, -2.0]);
        assert_eq!(out[0], 0);
        assert_eq!(out[1], i16::MAX);
        assert_eq!(out[3], i16::MAX);
        assert_eq!(out[4], -i16::MAX);
    }

    fn seg() -> UtteranceSegmenter {
        // 60ms trailing silence (3 frames), 40ms min speech (2 frames).
        UtteranceSegmenter::new(VadMode::Aggressive, 60, 40)
    }

    #[test]
    fn waiting_for_speech_ignores_silence() {
        let mut s = seg();
        let frame = silent_frame();
        assert_eq!(s.advance(false, &frame), None);
        assert!(!s.is_in_speech());
    }

    #[test]
    fn speech_start_emits_event_and_enters_in_speech() {
        let mut s = seg();
        let frame = silent_frame();
        let ev = s.advance(true, &frame);
        assert_eq!(ev, Some(SegmentEvent::SpeechStarted));
        assert!(s.is_in_speech());
    }

    #[test]
    fn brief_silence_blip_does_not_end_utterance() {
        let mut s = seg();
        let frame = silent_frame();
        s.advance(true, &frame); // speech start
        assert_eq!(s.advance(false, &frame), None); // 1 silence frame < 3 needed
        assert!(s.is_in_speech());
    }

    #[test]
    fn insufficient_speech_before_silence_abandons_without_ending_utterance() {
        let mut s = seg();
        let frame = silent_frame();
        s.advance(true, &frame); // speech_run = 1, min needed = 2
        // trailing_silence_frames_needed = 3
        assert_eq!(s.advance(false, &frame), None);
        assert_eq!(s.advance(false, &frame), None);
        // 3rd silence frame hits the trailing-silence threshold, but speech
        // never reached the minimum — abandoned silently, not UtteranceEnded.
        assert_eq!(s.advance(false, &frame), None);
        assert!(!s.is_in_speech());
    }

    #[test]
    fn enough_speech_then_enough_silence_ends_utterance() {
        let mut s = seg();
        let frame = silent_frame();
        s.advance(true, &frame); // speech_run = 1
        s.advance(true, &frame); // speech_run = 2 >= min_speech_frames_needed
        s.advance(false, &frame); // silence_run = 1
        s.advance(false, &frame); // silence_run = 2
        let ev = s.advance(false, &frame); // silence_run = 3 >= needed
        match ev {
            Some(SegmentEvent::UtteranceEnded(buf)) => {
                // 5 frames total were buffered (2 speech + 3 trailing silence)
                assert_eq!(buf.len(), 5 * FRAME_SAMPLES);
            }
            other => panic!("expected UtteranceEnded, got {other:?}"),
        }
        assert!(!s.is_in_speech());
    }

    #[test]
    fn reset_after_utterance_allows_new_detection() {
        let mut s = seg();
        let frame = silent_frame();
        s.advance(true, &frame);
        s.advance(true, &frame);
        s.advance(false, &frame);
        s.advance(false, &frame);
        s.advance(false, &frame);
        assert!(!s.is_in_speech());
        let ev = s.advance(true, &frame);
        assert_eq!(ev, Some(SegmentEvent::SpeechStarted));
    }
}
