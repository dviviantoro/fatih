use std::path::PathBuf;

use wakeword::WakewordEngine;

/// Dev-time validation tool: runs the wakeword pipeline over a 16kHz mono
/// WAV file, printing one score per 80ms chunk (same cadence as the Python
/// openwakeword reference implementation), so output can be diffed against
/// it directly.
fn main() {
    let models_dir = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "models/wakeword".to_string());
    let classifier_name = std::env::args()
        .nth(2)
        .unwrap_or_else(|| "hey_jarvis_v0.1.onnx".to_string());
    let wav_path = std::env::args()
        .nth(3)
        .expect("usage: wakeword-console-test <models_dir> <classifier.onnx> <wav_path>");

    let mut engine = WakewordEngine::load(
        &PathBuf::from(&models_dir).join("melspectrogram.onnx"),
        &PathBuf::from(&models_dir).join("embedding_model.onnx"),
        &PathBuf::from(&models_dir).join(&classifier_name),
    )
    .expect("failed to load wakeword engine");

    let mut reader = hound::WavReader::open(&wav_path).expect("failed to open wav");
    let spec = reader.spec();
    assert_eq!(spec.sample_rate, 16_000, "expected 16kHz wav");
    assert_eq!(spec.channels, 1, "expected mono wav");

    let samples: Vec<f32> = reader
        .samples::<i16>()
        .map(|s| s.expect("sample read error") as f32)
        .collect();

    let mut max_score = 0.0f32;
    let mut max_chunk = 0usize;
    for (i, chunk) in samples.chunks(1280).enumerate() {
        if chunk.len() < 1280 {
            break;
        }
        let score = engine.process(chunk).expect("inference failed");
        println!("{i}\t{score:.6}");
        if score > max_score {
            max_score = score;
            max_chunk = i;
        }
    }

    eprintln!("max_score={max_score:.4} at chunk {max_chunk}");
}
