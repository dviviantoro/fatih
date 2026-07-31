use std::path::PathBuf;

use rag::EmbeddingEngine;

/// Dev-time sanity check: embeds a few sentences and prints pairwise cosine
/// similarities, so a human can eyeball that semantically similar sentences
/// score higher than unrelated ones (validates tokenizer + mean-pooling +
/// normalization end to end against the real ONNX model).
fn main() {
    let model_dir = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "models/embedding".to_string());

    let mut engine = EmbeddingEngine::load(
        &PathBuf::from(&model_dir).join("model.onnx"),
        &PathBuf::from(&model_dir).join("tokenizer.json"),
    )
    .expect("failed to load embedding engine");

    let sentences = vec![
        "The cat sat on the mat.".to_string(),
        "A cat was sitting on a mat.".to_string(),
        "The stock market fell sharply today.".to_string(),
        "Kucing itu duduk di atas tikar.".to_string(), // Indonesian: "the cat sat on the mat"
    ];

    let embeddings = engine.embed_batch(&sentences).expect("embedding failed");
    for (i, e) in embeddings.iter().enumerate() {
        println!("[{i}] dim={} norm={:.4} \"{}\"", e.len(), e.iter().map(|v| v*v).sum::<f32>().sqrt(), sentences[i]);
    }

    println!("\npairwise cosine similarities:");
    for i in 0..sentences.len() {
        for j in (i + 1)..sentences.len() {
            let sim = rag::cosine_similarity(&embeddings[i], &embeddings[j]);
            println!("  [{i}] vs [{j}]: {sim:.4}");
        }
    }
}
