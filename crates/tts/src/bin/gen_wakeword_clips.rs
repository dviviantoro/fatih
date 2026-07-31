use std::path::{Path, PathBuf};

use tts::{load_voice_style, TtsEngine};

/// Dev-time only: batch-synthesizes short clips for wake-word classifier
/// training data (positive utterances of the target phrase, and adversarial
/// negative phrases), using our own Supertonic TTS engine in place of the
/// upstream openWakeWord recipe's Piper-based `generate_samples`. Not part
/// of the runtime app — output feeds an offline training script.
fn main() {
    let onnx_dir = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "models/tts/onnx".to_string());
    let phrases_file = std::env::args()
        .nth(2)
        .expect("usage: gen_wakeword_clips <onnx_dir> <phrases_file> <out_dir> <lang1,lang2,...>");
    let out_dir = std::env::args()
        .nth(3)
        .expect("usage: gen_wakeword_clips <onnx_dir> <phrases_file> <out_dir> <lang1,lang2,...>");
    let langs: Vec<String> = std::env::args()
        .nth(4)
        .unwrap_or_else(|| "en".to_string())
        .split(',')
        .map(|s| s.to_string())
        .collect();
    let voice_filter: Option<Vec<String>> = std::env::args()
        .nth(5)
        .map(|s| s.split(',').map(|v| v.to_string()).collect());

    std::fs::create_dir_all(&out_dir).expect("failed to create output dir");

    let phrases: Vec<String> = std::fs::read_to_string(&phrases_file)
        .expect("failed to read phrases file")
        .lines()
        .map(|l| l.trim().to_string())
        .filter(|l| !l.is_empty())
        .collect();

    let voice_dir = Path::new(&onnx_dir)
        .parent()
        .expect("onnx dir should have a parent")
        .join("voice_styles");
    let mut voices: Vec<String> = std::fs::read_dir(&voice_dir)
        .expect("failed to read voice_styles dir")
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("json"))
        .map(|e| e.path().file_stem().unwrap().to_string_lossy().to_string())
        .collect();
    if let Some(filter) = &voice_filter {
        voices.retain(|v| filter.contains(v));
    }

    println!(
        "loading tts engine, {} phrases x {} voices x {} langs x 3 speeds",
        phrases.len(),
        voices.len(),
        langs.len()
    );
    let mut engine = TtsEngine::load(&PathBuf::from(&onnx_dir)).expect("failed to load tts engine");

    let speeds = [0.9f32, 1.0, 1.15];
    let mut count = 0usize;
    for phrase in &phrases {
        for voice_name in &voices {
            let style_path = voice_dir.join(format!("{voice_name}.json"));
            let style = load_voice_style(&style_path).expect("failed to load voice style");
            for lang in &langs {
                for &speed in &speeds {
                    let samples = match engine.synthesize(phrase, lang, &style, 8, speed) {
                        Ok(s) => s,
                        Err(e) => {
                            eprintln!("skip '{phrase}' voice={voice_name} lang={lang}: {e}");
                            continue;
                        }
                    };
                    if samples.is_empty() {
                        continue;
                    }
                    let fname = format!(
                        "{}_{}_{}_{}_{}.wav",
                        sanitize(phrase),
                        voice_name,
                        lang,
                        (speed * 100.0) as i32,
                        count
                    );
                    write_wav(&PathBuf::from(&out_dir).join(fname), &samples, engine.sample_rate as u32);
                    count += 1;
                }
            }
        }
    }
    println!("wrote {count} clips to {out_dir}");
}

fn sanitize(s: &str) -> String {
    s.chars()
        .map(|c| if c.is_alphanumeric() { c } else { '_' })
        .collect::<String>()
        .chars()
        .take(24)
        .collect()
}

fn write_wav(path: &Path, samples: &[f32], sample_rate: u32) {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec).expect("failed to create wav writer");
    for &sample in samples {
        let clamped = sample.clamp(-1.0, 1.0);
        let val = (clamped * 32767.0) as i16;
        writer.write_sample(val).expect("failed to write sample");
    }
    writer.finalize().expect("failed to finalize wav file");
}
