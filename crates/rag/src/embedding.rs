use std::path::Path;

use ndarray::Array2;
use ort::session::Session;
use ort::value::Tensor;
use tokenizers::Tokenizer;

use crate::RagError;

/// Sentence embeddings via a HuggingFace `sentence-transformers`-style ONNX
/// export (tested with `Xenova/paraphrase-multilingual-MiniLM-L12-v2`,
/// 384-dim, 50+ languages including en/id/ar). The ONNX graph only outputs
/// raw per-token `last_hidden_state` — attention-mask-weighted mean pooling
/// and L2 normalization (the standard sentence-transformers postprocessing)
/// happen here, not in the graph.
pub struct EmbeddingEngine {
    session: Session,
    tokenizer: Tokenizer,
    pub dim: usize,
}

impl EmbeddingEngine {
    pub fn load(model_path: &Path, tokenizer_path: &Path) -> Result<Self, RagError> {
        let session = Session::builder()
            .map_err(|e| RagError::ModelLoad(e.to_string()))?
            .commit_from_file(model_path)
            .map_err(|e| RagError::ModelLoad(e.to_string()))?;
        let tokenizer = Tokenizer::from_file(tokenizer_path)
            .map_err(|e| RagError::ModelLoad(format!("tokenizer load failed: {e}")))?;
        Ok(Self {
            session,
            tokenizer,
            dim: 384,
        })
    }

    pub fn embed(&mut self, text: &str) -> Result<Vec<f32>, RagError> {
        Ok(self.embed_batch(std::slice::from_ref(&text.to_string()))?.remove(0))
    }

    /// Encodes each text independently (right-padded to the batch's longest
    /// sequence) and returns one L2-normalized, mean-pooled embedding per
    /// input, in order.
    pub fn embed_batch(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>, RagError> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let encodings = self
            .tokenizer
            .encode_batch(texts.to_vec(), true)
            .map_err(|e| RagError::Tokenize(e.to_string()))?;

        let seq_len = encodings.iter().map(|e| e.get_ids().len()).max().unwrap_or(0);
        let batch = encodings.len();

        let mut ids_flat = vec![0i64; batch * seq_len];
        let mut mask_flat = vec![0i64; batch * seq_len];
        let mut type_flat = vec![0i64; batch * seq_len];
        for (row, enc) in encodings.iter().enumerate() {
            for (col, (&id, &m)) in enc.get_ids().iter().zip(enc.get_attention_mask()).enumerate() {
                ids_flat[row * seq_len + col] = id as i64;
                mask_flat[row * seq_len + col] = m as i64;
            }
            for (col, &t) in enc.get_type_ids().iter().enumerate() {
                type_flat[row * seq_len + col] = t as i64;
            }
        }

        let input_ids = Array2::from_shape_vec((batch, seq_len), ids_flat)
            .map_err(|e| RagError::Inference(e.to_string()))?;
        let attention_mask = Array2::from_shape_vec((batch, seq_len), mask_flat)
            .map_err(|e| RagError::Inference(e.to_string()))?;
        let token_type_ids = Array2::from_shape_vec((batch, seq_len), type_flat)
            .map_err(|e| RagError::Inference(e.to_string()))?;

        let input_ids_tensor =
            Tensor::from_array(input_ids).map_err(|e| RagError::Inference(e.to_string()))?;
        let attention_mask_tensor = Tensor::from_array(attention_mask.clone())
            .map_err(|e| RagError::Inference(e.to_string()))?;
        let token_type_ids_tensor =
            Tensor::from_array(token_type_ids).map_err(|e| RagError::Inference(e.to_string()))?;

        let outputs = self
            .session
            .run(ort::inputs! {
                "input_ids" => input_ids_tensor,
                "attention_mask" => attention_mask_tensor,
                "token_type_ids" => token_type_ids_tensor,
            })
            .map_err(|e| RagError::Inference(e.to_string()))?;

        let (shape, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| RagError::Inference(e.to_string()))?;
        let hidden_dim = shape[2] as usize;

        let mut results = Vec::with_capacity(batch);
        for row in 0..batch {
            let mut pooled = vec![0f32; hidden_dim];
            let mut mask_sum = 0f32;
            for t in 0..seq_len {
                let m = attention_mask[[row, t]] as f32;
                mask_sum += m;
                let base = (row * seq_len + t) * hidden_dim;
                for d in 0..hidden_dim {
                    pooled[d] += data[base + d] * m;
                }
            }
            let denom = mask_sum.max(1e-9);
            for v in pooled.iter_mut() {
                *v /= denom;
            }
            let norm = pooled.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
            for v in pooled.iter_mut() {
                *v /= norm;
            }
            results.push(pooled);
        }
        Ok(results)
    }
}
