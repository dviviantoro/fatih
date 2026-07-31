/// One ingested document-level summary/topic record, with its embedding,
/// used for the cheap first-pass router check (architecture.md §6.2 step 2).
#[derive(Debug, Clone)]
pub struct DocumentSummaryRecord {
    pub id: String,
    pub title: String,
    pub summary: String,
    pub embedding: Vec<f32>,
}

/// One ingested chunk record with its embedding, used for chunk-level
/// retrieval within documents the router has already matched.
#[derive(Debug, Clone)]
pub struct ChunkRecord {
    pub id: String,
    pub document_id: String,
    pub text: String,
    pub embedding: Vec<f32>,
}

pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let norm_a = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let norm_b = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm_a < 1e-12 || norm_b < 1e-12 {
        return 0.0;
    }
    dot / (norm_a * norm_b)
}

/// Brute-force cosine-similarity index held entirely in memory, loaded from
/// SQLite at startup and refreshed on ingest/delete — per architecture.md
/// §6.3 ("single-user personal knowledge base, likely hundreds to low
/// thousands of chunks, not millions").
#[derive(Debug, Clone, Default)]
pub struct RetrievalIndex {
    documents: Vec<DocumentSummaryRecord>,
    chunks: Vec<ChunkRecord>,
}

impl RetrievalIndex {
    pub fn new(documents: Vec<DocumentSummaryRecord>, chunks: Vec<ChunkRecord>) -> Self {
        Self { documents, chunks }
    }

    /// Router step 1 (architecture.md §6.2): compares the query embedding
    /// against document-level summary embeddings; returns ids of documents
    /// clearing `threshold`, most similar first. Empty result means "answer
    /// from general knowledge, skip RAG entirely."
    pub fn route(&self, query_embedding: &[f32], threshold: f32) -> Vec<String> {
        let mut scored: Vec<(f32, &str)> = self
            .documents
            .iter()
            .map(|d| (cosine_similarity(query_embedding, &d.embedding), d.id.as_str()))
            .collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        if tracing::enabled!(tracing::Level::DEBUG) {
            for (score, id) in &scored {
                tracing::debug!(document_id = id, score, threshold, "rag document router score");
            }
        }
        scored.retain(|(score, _)| *score >= threshold);
        scored.into_iter().map(|(_, id)| id.to_string()).collect()
    }

    /// Router step 2: top-k chunk-level retrieval restricted to
    /// `document_ids` (the router's matches), most similar first.
    pub fn retrieve(
        &self,
        document_ids: &[String],
        query_embedding: &[f32],
        top_k: usize,
    ) -> Vec<(ChunkRecord, f32)> {
        let mut scored: Vec<(f32, &ChunkRecord)> = self
            .chunks
            .iter()
            .filter(|c| document_ids.iter().any(|id| id == &c.document_id))
            .map(|c| (cosine_similarity(query_embedding, &c.embedding), c))
            .collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        scored
            .into_iter()
            .take(top_k)
            .map(|(score, c)| (c.clone(), score))
            .collect()
    }

    pub fn document_title(&self, document_id: &str) -> Option<&str> {
        self.documents
            .iter()
            .find(|d| d.id == document_id)
            .map(|d| d.title.as_str())
    }

    pub fn document_count(&self) -> usize {
        self.documents.len()
    }

    pub fn chunk_count(&self) -> usize {
        self.chunks.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn doc(id: &str, embedding: Vec<f32>) -> DocumentSummaryRecord {
        DocumentSummaryRecord {
            id: id.to_string(),
            title: id.to_string(),
            summary: String::new(),
            embedding,
        }
    }

    fn chunk(id: &str, document_id: &str, embedding: Vec<f32>) -> ChunkRecord {
        ChunkRecord {
            id: id.to_string(),
            document_id: document_id.to_string(),
            text: String::new(),
            embedding,
        }
    }

    #[test]
    fn cosine_similarity_identical_vectors_is_one() {
        let v = vec![1.0, 2.0, 3.0];
        assert!((cosine_similarity(&v, &v) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn cosine_similarity_orthogonal_vectors_is_zero() {
        assert!((cosine_similarity(&[1.0, 0.0], &[0.0, 1.0])).abs() < 1e-6);
    }

    #[test]
    fn cosine_similarity_opposite_vectors_is_negative_one() {
        assert!((cosine_similarity(&[1.0, 0.0], &[-1.0, 0.0]) + 1.0).abs() < 1e-6);
    }

    #[test]
    fn route_filters_by_threshold_and_sorts_descending() {
        let index = RetrievalIndex::new(
            vec![
                doc("a", vec![1.0, 0.0]),
                doc("b", vec![0.9, 0.1]),
                doc("c", vec![0.0, 1.0]),
            ],
            vec![],
        );
        let matches = index.route(&[1.0, 0.0], 0.5);
        assert_eq!(matches, vec!["a".to_string(), "b".to_string()]);
    }

    #[test]
    fn route_returns_empty_when_nothing_clears_threshold() {
        let index = RetrievalIndex::new(vec![doc("a", vec![0.0, 1.0])], vec![]);
        assert!(index.route(&[1.0, 0.0], 0.5).is_empty());
    }

    #[test]
    fn retrieve_restricts_to_matched_documents_and_respects_top_k() {
        let index = RetrievalIndex::new(
            vec![],
            vec![
                chunk("c1", "doc-a", vec![1.0, 0.0]),
                chunk("c2", "doc-a", vec![0.9, 0.1]),
                chunk("c3", "doc-b", vec![1.0, 0.0]), // different document, excluded
            ],
        );
        let results = index.retrieve(&["doc-a".to_string()], &[1.0, 0.0], 1);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].0.id, "c1");
    }
}
