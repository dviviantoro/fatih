use std::path::PathBuf;
use std::time::Duration;

use asr::AsrEngine;

#[tokio::main]
async fn main() {
    let whisper_server_bin = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "../whisper.cpp/build/bin/whisper-server".to_string());
    let model_path = std::env::args()
        .nth(2)
        .unwrap_or_else(|| "models/asr/small.bin".to_string());
    let seconds: u64 = std::env::args()
        .nth(3)
        .and_then(|s| s.parse().ok())
        .unwrap_or(5);

    println!("starting whisper-server with model: {model_path}");
    let engine = AsrEngine::load(&PathBuf::from(&whisper_server_bin), &PathBuf::from(&model_path), 8090, true)
        .await
        .expect("failed to start whisper-server");

    println!("recording {seconds}s from default mic input...");
    let samples =
        audio::record_seconds(Duration::from_secs(seconds)).expect("failed to record audio");
    println!("captured {} samples, transcribing...", samples.len());

    let result = engine
        .transcribe(samples, "")
        .await
        .expect("transcription failed");

    println!("raw: {}", result.raw);
    match result.filtered {
        Some(text) => println!("transcript: {text}"),
        None => println!("no usable speech detected (silence or noise-tag only)"),
    }
}
