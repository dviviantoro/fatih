use std::path::PathBuf;

use asr::AsrEngine;

/// Requires a real whisper-server binary + model + sample files; not run in
/// CI. See CLAUDE.md testing expectations. Run with:
/// `cargo test -p asr --test transcribe -- --ignored`
#[tokio::test]
#[ignore = "requires a real whisper-server binary and GGML model file"]
async fn transcribes_jfk_sample() {
    let whisper_server_bin = std::env::var("WHISPER_SERVER_BIN")
        .unwrap_or_else(|_| "../../../whisper.cpp/build/bin/whisper-server".to_string());
    let model_path = std::env::var("WHISPER_MODEL_PATH")
        .unwrap_or_else(|_| "../../models/asr/small.bin".to_string());
    let wav_path = std::env::var("WHISPER_SAMPLE_WAV")
        .unwrap_or_else(|_| "../../../whisper.cpp/samples/jfk.wav".to_string());

    let mut reader = hound::WavReader::open(&wav_path).expect("failed to open sample wav");
    let samples: Vec<f32> = reader
        .samples::<i16>()
        .map(|s| f32::from(s.expect("failed to read sample")) / f32::from(i16::MAX))
        .collect();

    let engine = AsrEngine::load(
        &PathBuf::from(&whisper_server_bin),
        &PathBuf::from(&model_path),
        8091,
        true,
    )
    .await
    .expect("failed to start whisper-server");

    let transcript = engine
        .transcribe(samples, "")
        .await
        .expect("transcription failed")
        .filtered
        .expect("expected non-empty transcript");

    assert!(
        transcript.to_lowercase().contains("country"),
        "unexpected transcript: {transcript}"
    );
}
