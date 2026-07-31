use std::path::PathBuf;

use tts::{load_voice_style, TtsEngine};

fn main() {
    let onnx_dir = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "models/tts/onnx".to_string());
    let voice_style_path = std::env::args()
        .nth(2)
        .unwrap_or_else(|| "models/tts/voice_styles/M1.json".to_string());
    let text = std::env::args()
        .nth(3)
        .unwrap_or_else(|| "Hello, I am Fatih, your offline voice assistant.".to_string());

    println!("loading tts engine from {onnx_dir}");
    let mut engine =
        TtsEngine::load(&PathBuf::from(&onnx_dir)).expect("failed to load tts engine");
    let style = load_voice_style(&PathBuf::from(&voice_style_path))
        .expect("failed to load voice style");

    println!("synthesizing: {text}");
    let samples = engine
        .synthesize(&text, "en", &style, 8, 1.05)
        .expect("synthesis failed");

    println!("got {} samples at {} Hz", samples.len(), engine.sample_rate);

    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: engine.sample_rate as u32,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer =
        hound::WavWriter::create("tts_test_output.wav", spec).expect("failed to create wav writer");
    for &sample in &samples {
        let clamped = sample.clamp(-1.0, 1.0);
        let val = (clamped * 32767.0) as i16;
        writer.write_sample(val).expect("failed to write sample");
    }
    writer.finalize().expect("failed to finalize wav file");

    println!("wrote tts_test_output.wav");
}
