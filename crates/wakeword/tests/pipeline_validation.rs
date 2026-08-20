//! Regression tests validating the ONNX inference pipeline: against the
//! reference Python `openwakeword` implementation (using the shared
//! melspectrogram/embedding assets + the `hey_jarvis` example classifier),
//! and against our own TTS-trained `wakeword_v1.onnx` custom head. Requires the
//! relevant `models/wakeword/*.onnx` files to be present, so these are
//! `#[ignore]`d by default (per this repo's convention for tests needing
//! real model files — see CLAUDE.md's "Testing expectations").
//!
//! At the time this was written, running the hey_jarvis pipeline in Rust vs.
//! Python on the same audio produced per-chunk scores differing by at most
//! ~3e-5 (float rounding only) — see the session that added this file for
//! the comparison script.
//!
//! `wakeword_v1.onnx` was trained entirely from our own Supertonic-TTS-
//! synthesized audio (no real recordings) — see the session history for the
//! training script. On held-out (unseen during training) voices/languages it
//! separates cleanly (positives >0.998, unrelated speech/other-wake-phrase
//! negatives <0.01), but it has at least one known false-positive gap on
//! close phonetic neighbors: "fatty" scored ~0.985. This is a real, expected
//! limitation of a synthetic-only v1 dataset, not a pipeline bug — flagged
//! here for whoever tunes `wake_threshold` or retrains with real recordings.

use std::path::Path;

use wakeword::WakewordEngine;

fn load_engine() -> WakewordEngine {
    load_engine_with_classifier("hey_jarvis_v0.1.onnx")
}

fn load_engine_with_classifier(classifier_filename: &str) -> WakewordEngine {
    let dir = Path::new("../../models/wakeword");
    WakewordEngine::load(
        &dir.join("melspectrogram.onnx"),
        &dir.join("embedding_model.onnx"),
        &dir.join(classifier_filename),
    )
    .expect("failed to load wakeword engine (are the shared ONNX assets present?)")
}

fn run_max_score(engine: &mut WakewordEngine, wav_path: &str) -> f32 {
    let mut reader = hound::WavReader::open(wav_path).expect("failed to open fixture wav");
    let samples: Vec<f32> = reader
        .samples::<i16>()
        .map(|s| s.expect("sample read error") as f32)
        .collect();

    let mut max_score = 0.0f32;
    for chunk in samples.chunks(1280) {
        if chunk.len() < 1280 {
            break;
        }
        let score = engine.process(chunk).expect("inference failed");
        max_score = max_score.max(score);
    }
    max_score
}

#[test]
#[ignore]
fn detects_wake_phrase_in_synthesized_clip() {
    let mut engine = load_engine();
    let score = run_max_score(&mut engine, "tests/fixtures/hey_jarvis_padded.wav");
    assert!(score > 0.9, "expected a strong detection, got {score}");
}

#[test]
#[ignore]
fn does_not_false_positive_on_unrelated_speech() {
    let mut engine = load_engine();
    let score = run_max_score(&mut engine, "tests/fixtures/jfk_negative.wav");
    assert!(score < 0.1, "expected no detection, got {score}");
}

#[test]
#[ignore]
fn wakeword_head_detects_held_out_voice() {
    let mut engine = load_engine_with_classifier("wakeword_v1.onnx");
    let score = run_max_score(&mut engine, "tests/fixtures/fatih_heldout_positive.wav");
    assert!(score > 0.9, "expected a strong detection, got {score}");
}

#[test]
#[ignore]
fn wakeword_head_does_not_false_positive_on_unrelated_speech() {
    let mut engine = load_engine_with_classifier("wakeword_v1.onnx");
    let score = run_max_score(&mut engine, "tests/fixtures/jfk_negative.wav");
    assert!(score < 0.1, "expected no detection, got {score}");
}

#[test]
#[ignore]
fn wakeword_head_does_not_false_positive_on_fatima() {
    let mut engine = load_engine_with_classifier("wakeword_v1.onnx");
    let score = run_max_score(&mut engine, "tests/fixtures/fatih_adversarial_fatima.wav");
    assert!(score < 0.1, "expected no detection, got {score}");
}
