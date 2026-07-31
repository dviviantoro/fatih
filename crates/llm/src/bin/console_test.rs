use std::io::Write;
use std::num::NonZeroU32;
use std::path::PathBuf;
use std::sync::Arc;

use llm::{GenerationConfig, LlmEngine};

#[tokio::main]
async fn main() {
    let model_path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "models/llm/model.gguf".to_string());
    let prompt = std::env::args()
        .nth(2)
        .unwrap_or_else(|| "Say hello in one short sentence.".to_string());

    println!("loading model: {model_path}");
    let engine = LlmEngine::load(
        &PathBuf::from(&model_path),
        999,
        NonZeroU32::new(2048).expect("2048 is nonzero"),
    )
    .expect("failed to load model");
    let engine = Arc::new(engine);

    println!("prompt: {prompt}\n---");
    let mut rx = engine.generate_stream(prompt, GenerationConfig::default());
    while let Some(chunk) = rx.recv().await {
        match chunk {
            Ok(piece) => {
                print!("{piece}");
                std::io::stdout().flush().expect("stdout flush failed");
            }
            Err(e) => {
                eprintln!("\ngeneration error: {e}");
                break;
            }
        }
    }
    println!("\n---\ndone");
}
