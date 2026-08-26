//! Offline A/B harness for the metadata-enriched retrieval path.
//!
//! Answers the only question that matters about this feature — *is retrieval
//! actually better?* — without involving TTS, ASR, or the LLM. It loads the
//! real index from SQLite, embeds a file of questions, and reports which
//! chunks each configuration retrieves, so the old and new paths can be
//! compared on identical inputs.
//!
//! Usage:
//!   rag-retrieval-eval <questions.txt> [expected.tsv]
//!
//! `questions.txt` is one question per line, `#` for comments.
//! `expected.tsv` is optional ground truth, `question<TAB>chunk_id_substring`,
//! which turns the output from "what did it pick" into precision@k and mean
//! rank — the difference between an impression and a measurement.
//!
//! Dev-time only; not part of the runtime app.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use rag::{RetrievalTuning, SharedEmbeddingEngine};

/// One configuration under test.
struct Variant {
    name: &'static str,
    tuning: RetrievalTuning,
}

fn variants(base: &RetrievalTuning) -> Vec<Variant> {
    let off = RetrievalTuning::default();
    vec![
        // The baseline is the point of comparison: whatever the new stages
        // do, they have to beat this.
        Variant {
            name: "baseline (text only)",
            tuning: off.clone(),
        },
        Variant {
            name: "filter only",
            tuning: RetrievalTuning {
                metadata_weight: 0.0,
                ..base.clone()
            },
        },
        Variant {
            name: "hybrid only",
            tuning: RetrievalTuning {
                metadata_weight: base.metadata_weight,
                ..off.clone()
            },
        },
        Variant {
            name: "filter + hybrid",
            tuning: base.clone(),
        },
    ]
}

#[tokio::main]
async fn main() {
    let mut args = std::env::args().skip(1);
    let questions_path = args.next().unwrap_or_else(|| {
        eprintln!("usage: rag-retrieval-eval <questions.txt> [expected.tsv]");
        std::process::exit(2);
    });
    let expected_path = args.next();

    let db_path = std::env::var("ROBOT_DB").unwrap_or_else(|_| "data/robot.db".to_string());
    let db = db::Db::open(&db_path).expect("open db");
    let config = db.get_config().await.expect("read config");

    let index = rag::load_index(&db).await.expect("load index");
    println!(
        "index: {} documents, {} chunks, {} terms   (db: {db_path})",
        index.document_count(),
        index.chunk_count(),
        index.term_count()
    );
    if index.term_count() == 0 {
        println!(
            "\n!! No term vectors. The metadata filter cannot do anything until documents are\n\
             !! (re-)ingested with extraction enabled — every 'filter' variant below will be\n\
             !! identical to the baseline."
        );
    }

    let embedder = Arc::new(SharedEmbeddingEngine::new_lazy(
        PathBuf::from(
            std::env::var("ROBOT_EMBED_MODEL")
                .unwrap_or_else(|_| "models/embedding/model.onnx".to_string()),
        ),
        PathBuf::from(
            std::env::var("ROBOT_EMBED_TOKENIZER")
                .unwrap_or_else(|_| "models/embedding/tokenizer.json".to_string()),
        ),
        // CPU: this is an offline tool and must not compete with a running
        // robot-server for the GPU.
        false,
    ));

    let questions: Vec<String> = std::fs::read_to_string(&questions_path)
        .unwrap_or_else(|e| panic!("read {questions_path}: {e}"))
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(str::to_string)
        .collect();

    let expected: HashMap<String, String> = expected_path
        .as_ref()
        .map(|p| {
            std::fs::read_to_string(p)
                .unwrap_or_else(|e| panic!("read {p}: {e}"))
                .lines()
                .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
                .filter_map(|l| l.split_once('\t'))
                // A third tab-separated column (the substring the *answer*
                // must contain) is used by `scripts/answer_eval.py`; ignore it
                // here so one ground-truth file drives both harnesses.
                .map(|(q, rest)| {
                    let chunk = rest.split('\t').next().unwrap_or(rest);
                    (q.trim().to_string(), chunk.trim().to_string())
                })
                .collect()
        })
        .unwrap_or_default();

    let base = RetrievalTuning::from_config(&config);
    let top_k = config.rag_chunk_top_k.max(1) as usize;
    let threshold = config.rag_document_similarity_threshold as f32;
    println!(
        "tuning: weight={:.2} min_candidates={} term_threshold={:.2} top_n={} top_k={top_k}\n",
        base.metadata_weight, base.min_candidates, base.term_match_threshold, base.term_match_top_n
    );

    // hits[variant] = (correct@top_k, rank_sum, scored)
    let mut hits: Vec<(usize, usize, usize)> = vec![(0, 0, 0); variants(&base).len()];

    for question in &questions {
        let started = std::time::Instant::now();
        let Some(q) = rag::embed_query(&embedder, question).await else {
            println!("{question}\n  (embedding failed)\n");
            continue;
        };
        let embed_ms = started.elapsed().as_secs_f64() * 1000.0;

        println!("Q: {question}   [embed {embed_ms:.1} ms]");

        // Stage 0 gate, reported explicitly: small talk should stop here.
        let routed = index.route(&q, threshold);
        if routed.is_empty() {
            println!("  routed: none -> NO RAG (answers from general knowledge)\n");
            continue;
        }

        let t0 = std::time::Instant::now();
        let matched = index.match_terms(&q, base.term_match_threshold, base.term_match_top_n);
        let term_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let candidates = index.candidates_for_terms(&routed, &matched);
        println!(
            "  terms matched ({term_ms:.2} ms): {}",
            if matched.is_empty() {
                "(none)".to_string()
            } else {
                matched
                    .iter()
                    .map(|(t, s)| format!("{t}({s:.2})"))
                    .collect::<Vec<_>>()
                    .join(", ")
            }
        );
        println!(
            "  candidates: {} {}",
            candidates.len(),
            if candidates.len() >= base.min_candidates {
                "-> filter applied"
            } else {
                "-> too thin, falling back to all chunks"
            }
        );

        let want = expected.get(question);
        for (i, v) in variants(&base).iter().enumerate() {
            let got = rag::build_context_tuned(&index, threshold, top_k, &q, &v.tuning);
            let ids: Vec<String> = got
                .sources
                .iter()
                .map(|s| format!("{}…({:.3})", &s.chunk_id[..8.min(s.chunk_id.len())], s.similarity_score))
                .collect();
            let mark = match want {
                Some(w) => {
                    hits[i].2 += 1;
                    match got.sources.iter().position(|s| s.chunk_id.contains(w.as_str())) {
                        Some(pos) => {
                            hits[i].0 += 1;
                            hits[i].1 += pos + 1;
                            format!("  HIT@{}", pos + 1)
                        }
                        None => "  MISS".to_string(),
                    }
                }
                None => String::new(),
            };
            println!("    {:<22} {}{}", v.name, ids.join(" "), mark);
        }
        println!();
    }

    if !expected.is_empty() {
        println!("== summary over {} question(s) with ground truth ==", hits[0].2);
        for (i, v) in variants(&base).iter().enumerate() {
            let (correct, rank_sum, scored) = hits[i];
            let p = if scored > 0 { correct as f64 / scored as f64 * 100.0 } else { 0.0 };
            let mean_rank = if correct > 0 {
                format!("{:.2}", rank_sum as f64 / correct as f64)
            } else {
                "-".to_string()
            };
            println!(
                "  {:<22} precision@{top_k} {p:5.1}%   mean rank of correct chunk {mean_rank}",
                v.name
            );
        }
    } else {
        println!("(no ground-truth file given — pass expected.tsv for precision@k)");
    }
}
