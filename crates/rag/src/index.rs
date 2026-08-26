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
    /// LLM-written summary, for the `summary`/`both` prompt context modes.
    pub summary: String,
    /// Normalized topic/entity strings this chunk holds.
    pub terms: Vec<String>,
    /// Vector over summary+topics+entities; `None` until extracted.
    pub metadata_embedding: Option<Vec<f32>>,
}

/// One distinct topic/entity string in the corpus, with its embedding.
#[derive(Debug, Clone)]
pub struct TermRecord {
    pub term: String,
    pub embedding: Vec<f32>,
    /// How many chunks hold this term — the input to its IDF weight.
    pub chunk_frequency: usize,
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
    terms: Vec<TermRecord>,
}

impl RetrievalIndex {
    pub fn new(documents: Vec<DocumentSummaryRecord>, chunks: Vec<ChunkRecord>) -> Self {
        Self::with_terms(documents, chunks, Vec::new())
    }

    /// Builds the index and computes each term's chunk frequency from the
    /// chunks themselves.
    ///
    /// Frequency is derived rather than stored so it cannot drift out of step
    /// with the corpus: re-extracting a document changes which chunks hold a
    /// term, and a persisted count would silently keep the old weighting.
    pub fn with_terms(
        documents: Vec<DocumentSummaryRecord>,
        chunks: Vec<ChunkRecord>,
        term_vectors: Vec<(String, Vec<f32>)>,
    ) -> Self {
        let mut freq: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
        for chunk in &chunks {
            for term in &chunk.terms {
                *freq.entry(term.as_str()).or_insert(0) += 1;
            }
        }
        let terms = term_vectors
            .into_iter()
            // A term vector with no chunks left behind it is an orphan from a
            // deleted document. Dropping it here means retrieval stays correct
            // even if pruning has not run yet.
            .filter_map(|(term, embedding)| {
                let chunk_frequency = *freq.get(term.as_str())?;
                Some(TermRecord {
                    term,
                    embedding,
                    chunk_frequency,
                })
            })
            .collect();
        Self {
            documents,
            chunks,
            terms,
        }
    }

    pub fn term_count(&self) -> usize {
        self.terms.len()
    }

    /// Router step 1 (architecture.md §6.2): compares the query embedding
    /// against document-level summary embeddings; returns ids of documents
    /// clearing `threshold`, most similar first. Empty result means "answer
    /// from general knowledge, skip RAG entirely."
    pub fn route(&self, query_embedding: &[f32], threshold: f32) -> Vec<String> {
        // Best chunk score per document, used alongside the summary score.
        //
        // A single ~200-character summary is a lossy stand-in for a document
        // covering twenty topics, and the LLM that writes it can be narrow or
        // simply wrong. Measured on a real corpus: the summary named three
        // subjects out of twenty, so questions about location, alumni, awards
        // and the rest scored below threshold and were answered "I don't
        // know" despite the document containing them outright — 7 of 10
        // labelled questions rejected.
        //
        // The strongest evidence that a question concerns a document is that
        // some passage *in* it matches. Taking the max keeps the summary path
        // (a good summary still routes on its own) and adds a route for
        // everything the summary happened to omit.
        let mut best_chunk: std::collections::HashMap<&str, f32> =
            std::collections::HashMap::new();
        for chunk in &self.chunks {
            let score = cosine_similarity(query_embedding, &chunk.embedding);
            let slot = best_chunk
                .entry(chunk.document_id.as_str())
                .or_insert(f32::MIN);
            if score > *slot {
                *slot = score;
            }
        }

        let mut scored: Vec<(f32, &str)> = self
            .documents
            .iter()
            .map(|d| {
                let summary = cosine_similarity(query_embedding, &d.embedding);
                let chunk = best_chunk.get(d.id.as_str()).copied().unwrap_or(f32::MIN);
                (summary.max(chunk), d.id.as_str())
            })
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

    /// Stage 1: the corpus vocabulary this question is about.
    ///
    /// Ranks the question against every stored topic/entity vector and keeps
    /// those clearing `threshold`, capped at `top_n`. This replaces asking an
    /// LLM to extract entities from the question: it costs one cosine per
    /// distinct term (measured 0.08-0.38ms at 100-500 terms, against ~750ms
    /// for even a terse LLM call), and it cannot return a term the corpus does
    /// not contain — an LLM can propose "pesantren" when the index only holds
    /// "pondok modern tazakka", and the filter then matches nothing.
    pub fn match_terms(
        &self,
        query_embedding: &[f32],
        threshold: f32,
        top_n: usize,
    ) -> Vec<(String, f32)> {
        let mut scored: Vec<(f32, &TermRecord)> = self
            .terms
            .iter()
            .map(|t| (cosine_similarity(query_embedding, &t.embedding), t))
            .filter(|(score, _)| *score >= threshold)
            .collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        scored
            .into_iter()
            .take(top_n)
            .map(|(score, t)| (t.term.clone(), score))
            .collect()
    }

    /// Stage 2: chunks holding any matched term, ranked by summed IDF.
    ///
    /// IDF, not a plain count: a term in one chunk identifies it, while a term
    /// in every chunk identifies nothing. Without the weighting a broad topic
    /// like "education" would select the whole corpus and the filter would do
    /// no work at all.
    pub fn candidates_for_terms(
        &self,
        document_ids: &[String],
        matched: &[(String, f32)],
    ) -> Vec<(String, f32)> {
        if matched.is_empty() {
            return Vec::new();
        }
        let n = self.chunks.len().max(1) as f32;
        let mut out: Vec<(String, f32)> = Vec::new();
        for chunk in &self.chunks {
            if !document_ids.iter().any(|id| id == &chunk.document_id) {
                continue;
            }
            let mut score = 0.0f32;
            for (term, term_score) in matched {
                if !chunk.terms.iter().any(|t| t == term) {
                    continue;
                }
                let df = self
                    .terms
                    .iter()
                    .find(|t| &t.term == term)
                    .map(|t| t.chunk_frequency)
                    .unwrap_or(1)
                    .max(1) as f32;
                // +1 inside the log keeps a term present in every chunk at
                // weight 0 rather than negative.
                score += term_score * (n / df).ln().max(0.0);
            }
            if score > 0.0 {
                out.push((chunk.id.clone(), score));
            }
        }
        out.sort_by(|a, b| b.1.total_cmp(&a.1));
        out
    }

    /// Stage 3: top-k chunk retrieval, optionally restricted to a candidate
    /// set and optionally blending the chunk's metadata vector in.
    ///
    /// `restrict_to = None` is the pre-0027 behaviour: every chunk in the
    /// routed documents. `metadata_weight = 0.0` likewise scores on text
    /// alone, so both features can be switched off independently and the
    /// result compared honestly against today.
    pub fn retrieve_filtered(
        &self,
        document_ids: &[String],
        query_embedding: &[f32],
        top_k: usize,
        restrict_to: Option<&[String]>,
        metadata_weight: f32,
    ) -> Vec<(ChunkRecord, f32)> {
        let w = metadata_weight.clamp(0.0, 1.0);
        let mut scored: Vec<(f32, &ChunkRecord)> = self
            .chunks
            .iter()
            .filter(|c| document_ids.iter().any(|id| id == &c.document_id))
            .filter(|c| restrict_to.is_none_or(|ids| ids.iter().any(|id| id == &c.id)))
            .map(|c| {
                let text_score = cosine_similarity(query_embedding, &c.embedding);
                // A chunk with no metadata vector scores on text alone rather
                // than being blended against a zero vector, which would drag
                // every un-extracted chunk toward the bottom and make a
                // partially-extracted corpus behave worse than no metadata.
                let score = match (&c.metadata_embedding, w) {
                    (Some(m), w) if w > 0.0 => {
                        (1.0 - w) * text_score + w * cosine_similarity(query_embedding, m)
                    }
                    _ => text_score,
                };
                (score, c)
            })
            .collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        scored
            .into_iter()
            .take(top_k)
            .map(|(score, c)| (c.clone(), score))
            .collect()
    }

    /// Router step 2: top-k chunk-level retrieval restricted to
    /// `document_ids` (the router's matches), most similar first.
    pub fn retrieve(
        &self,
        document_ids: &[String],
        query_embedding: &[f32],
        top_k: usize,
    ) -> Vec<(ChunkRecord, f32)> {
        self.retrieve_filtered(document_ids, query_embedding, top_k, None, 0.0)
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
            summary: String::new(),
            terms: Vec::new(),
            metadata_embedding: None,
        }
    }

    fn chunk_with(
        id: &str,
        embedding: Vec<f32>,
        terms: &[&str],
        metadata_embedding: Option<Vec<f32>>,
    ) -> ChunkRecord {
        ChunkRecord {
            id: id.to_string(),
            document_id: "doc-a".to_string(),
            text: String::new(),
            embedding,
            summary: String::new(),
            terms: terms.iter().map(|t| t.to_string()).collect(),
            metadata_embedding,
        }
    }

    const DOC_A: &str = "doc-a";

    #[test]
    fn match_terms_keeps_only_terms_over_threshold_and_caps_at_top_n() {
        let index = RetrievalIndex::with_terms(
            vec![],
            vec![chunk_with("c1", vec![1.0, 0.0], &["near", "far", "mid"], None)],
            vec![
                ("near".into(), vec![1.0, 0.0]),
                ("mid".into(), vec![0.8, 0.6]),
                ("far".into(), vec![0.0, 1.0]),
            ],
        );
        let matched = index.match_terms(&[1.0, 0.0], 0.5, 8);
        assert_eq!(matched.iter().map(|(t, _)| t.as_str()).collect::<Vec<_>>(), ["near", "mid"]);
        // top_n truncates after ranking, so the strongest survives.
        let capped = index.match_terms(&[1.0, 0.0], 0.5, 1);
        assert_eq!(capped.len(), 1);
        assert_eq!(capped[0].0, "near");
    }

    /// A term in every chunk identifies nothing; one in a single chunk
    /// identifies it. Without IDF a broad topic would select the whole corpus
    /// and the filter would do no work.
    #[test]
    fn candidates_rank_rare_terms_above_ubiquitous_ones() {
        let chunks = vec![
            chunk_with("c1", vec![1.0, 0.0], &["common", "rare"], None),
            chunk_with("c2", vec![1.0, 0.0], &["common"], None),
            chunk_with("c3", vec![1.0, 0.0], &["common"], None),
        ];
        let index = RetrievalIndex::with_terms(
            vec![],
            chunks,
            vec![("common".into(), vec![1.0, 0.0]), ("rare".into(), vec![1.0, 0.0])],
        );
        let matched = vec![("common".to_string(), 1.0), ("rare".to_string(), 1.0)];
        let ranked = index.candidates_for_terms(&[DOC_A.to_string()], &matched);

        // "common" sits in all 3 of 3 chunks, so its IDF is ln(3/3) = 0 and it
        // contributes nothing at all. Only the chunk carrying "rare" becomes a
        // candidate — which is the entire point of weighting: a term shared by
        // everything must not nominate everything.
        assert_eq!(ranked.len(), 1, "a ubiquitous term must not nominate chunks");
        assert_eq!(ranked[0].0, "c1");
        assert!(ranked[0].1 > 0.0);
    }

    /// The corollary: if the *only* matched term is ubiquitous, nothing is
    /// nominated, the candidate set is empty, and `build_context_tuned` falls
    /// back to searching every chunk — never worse than before the filter.
    #[test]
    fn a_ubiquitous_term_alone_nominates_nothing() {
        let chunks = vec![
            chunk_with("c1", vec![1.0, 0.0], &["common"], None),
            chunk_with("c2", vec![1.0, 0.0], &["common"], None),
        ];
        let index =
            RetrievalIndex::with_terms(vec![], chunks, vec![("common".into(), vec![1.0, 0.0])]);
        let matched = vec![("common".to_string(), 1.0)];
        assert!(index
            .candidates_for_terms(&[DOC_A.to_string()], &matched)
            .is_empty());
    }

    #[test]
    fn candidates_are_empty_when_no_term_matched() {
        let index = RetrievalIndex::with_terms(
            vec![],
            vec![chunk_with("c1", vec![1.0, 0.0], &["x"], None)],
            vec![("x".into(), vec![1.0, 0.0])],
        );
        assert!(index.candidates_for_terms(&[DOC_A.to_string()], &[]).is_empty());
    }

    /// Orphaned term vectors (document deleted, pruning not yet run) must not
    /// participate, or retrieval keeps steering toward content that is gone.
    #[test]
    fn term_vectors_without_any_chunk_are_dropped() {
        let index = RetrievalIndex::with_terms(
            vec![],
            vec![chunk_with("c1", vec![1.0, 0.0], &["live"], None)],
            vec![("live".into(), vec![1.0, 0.0]), ("orphan".into(), vec![1.0, 0.0])],
        );
        assert_eq!(index.term_count(), 1);
        let matched = index.match_terms(&[1.0, 0.0], 0.5, 8);
        assert_eq!(matched.len(), 1);
        assert_eq!(matched[0].0, "live");
    }

    #[test]
    fn restricting_limits_retrieval_to_the_candidate_set() {
        let index = RetrievalIndex::with_terms(
            vec![],
            vec![
                chunk_with("c1", vec![1.0, 0.0], &[], None),
                chunk_with("c2", vec![0.99, 0.1], &[], None),
            ],
            vec![],
        );
        let only_c2 = vec!["c2".to_string()];
        let got =
            index.retrieve_filtered(&[DOC_A.to_string()], &[1.0, 0.0], 5, Some(&only_c2), 0.0);
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].0.id, "c2");
    }

    /// The blend must be able to overturn the text ranking — otherwise the
    /// metadata vector is decorative.
    #[test]
    fn metadata_weight_can_reorder_results() {
        let index = RetrievalIndex::with_terms(
            vec![],
            vec![
                // Better text match, useless metadata.
                chunk_with("text-wins", vec![1.0, 0.0], &[], Some(vec![0.0, 1.0])),
                // Worse text match, perfect metadata.
                chunk_with("meta-wins", vec![0.7, 0.7], &[], Some(vec![1.0, 0.0])),
            ],
            vec![],
        );
        let q = [1.0, 0.0];
        let at_zero = index.retrieve_filtered(&[DOC_A.to_string()], &q, 1, None, 0.0);
        assert_eq!(at_zero[0].0.id, "text-wins", "w=0 must be the old behaviour");
        let at_one = index.retrieve_filtered(&[DOC_A.to_string()], &q, 1, None, 1.0);
        assert_eq!(at_one[0].0.id, "meta-wins");
    }

    /// A chunk that has never been through extraction has no metadata vector.
    /// It must score on text alone rather than being blended against nothing,
    /// or a partially-extracted corpus ranks worse than one with no metadata
    /// at all.
    #[test]
    fn chunk_without_metadata_scores_on_text_alone() {
        let index = RetrievalIndex::with_terms(
            vec![],
            vec![chunk_with("bare", vec![1.0, 0.0], &[], None)],
            vec![],
        );
        let blended = index.retrieve_filtered(&[DOC_A.to_string()], &[1.0, 0.0], 1, None, 1.0);
        assert_eq!(blended.len(), 1);
        assert!(
            (blended[0].1 - 1.0).abs() < 1e-6,
            "expected the raw text cosine, got {}",
            blended[0].1
        );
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

    /// A document whose *summary* misses the topic must still route when one
    /// of its chunks matches. This is the regression that made the robot
    /// answer "I don't know" about content it demonstrably held.
    #[test]
    fn route_matches_on_chunk_evidence_when_the_summary_misses() {
        let index = RetrievalIndex::new(
            // Summary points the wrong way entirely.
            vec![doc("a", vec![0.0, 1.0])],
            vec![chunk("c1", "a", vec![1.0, 0.0])],
        );
        assert_eq!(index.route(&[1.0, 0.0], 0.5), vec!["a".to_string()]);
    }

    /// Chunk evidence must not become a back door: a query matching neither
    /// the summary nor any passage still routes nowhere, which is what keeps
    /// small talk out of the knowledge base.
    #[test]
    fn route_still_rejects_when_neither_summary_nor_chunks_match() {
        let index = RetrievalIndex::new(
            vec![doc("a", vec![0.0, 1.0])],
            vec![chunk("c1", "a", vec![0.0, 1.0])],
        );
        assert!(index.route(&[1.0, 0.0], 0.5).is_empty());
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
