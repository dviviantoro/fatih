use axum::extract::State;
use axum::Json;
use db::MessageRole;
use llm::{ChatMessage, GenerationConfig};
use serde::{Deserialize, Serialize};
use utoipa::ToSchema;

use crate::error::ApiError;
use crate::state::AppState;

#[derive(Debug, Deserialize, ToSchema)]
pub struct ChatRequest {
    pub conversation_id: Option<String>,
    pub message: String,
}

#[derive(Debug, Serialize, ToSchema)]
pub struct Source {
    pub chunk_id: String,
    pub document_id: String,
    pub similarity_score: f32,
}

#[derive(Debug, Serialize, ToSchema)]
pub struct ChatResponse {
    pub conversation_id: String,
    pub message: String,
    pub used_rag: bool,
    pub sources: Vec<Source>,
}

/// Builds the chat-template message list (system prompt + prior turns +
/// optional RAG context + new user message), trimmed to fit the model's
/// context window. Shared by the REST and WebSocket chat handlers.
///
/// Long-running conversations plus RAG context can exceed `n_ctx`, which
/// `llm::LlmEngine::run_generation` used to surface as a hard
/// `LlmError::PromptTooLong` all the way to the user. Instead, turn around:
/// drop the oldest history turns first, then RAG chunks one at a time
/// starting with the least relevant (not the whole block at once — a single
/// highly-relevant chunk surviving is far better than none), then (as a
/// last resort) truncate the new user message itself, re-measuring token
/// count after each step, so a chat that's grown too long for the window
/// still gets an answer rather than an error.
pub(crate) async fn build_chat_messages(
    state: &AppState,
    config: &db::AppConfig,
    conversation_id: &str,
    user_message: &str,
    rag_context: &rag::RagContext,
    max_tokens: i32,
) -> Result<Vec<ChatMessage>, ApiError> {
    let history = state.db.list_conversation_messages(conversation_id).await?;

    let system = ChatMessage {
        role: "system".to_string(),
        content: format!(
            "{}{}",
            config.system_prompt,
            db::language_directive(&config.default_language)
        ),
    };
    let mut history_messages: Vec<ChatMessage> =
        db::history_window(&history, config.conversation_memory_turns)
            .iter()
            .map(|m| ChatMessage {
                role: m.role.as_str().to_string(),
                content: m.text.clone(),
            })
            .collect();
    let mut rag_chunk_budget = rag_context.sources.len();
    let mut user_content = user_message.to_string();

    // Which engine answers this turn also decides how the prompt is
    // measured: the local model counts exactly with its own tokenizer, a
    // cloud model is estimated (see `llm::ChatEngine::count_prompt_tokens`).
    let backend = llm::Backend::from_config(
        &config.llm_backend,
        &config.openrouter_api_key,
        &config.openrouter_model,
    );
    let budget = state.llm.prompt_budget(&backend, max_tokens);

    loop {
        let mut candidate = Vec::with_capacity(history_messages.len() + 3);
        candidate.push(system.clone());
        candidate.extend(history_messages.iter().cloned());
        if let Some(block) =
            rag_context.render_context_block_mode(rag_chunk_budget, &config.rag_context_mode)
        {
            candidate.push(ChatMessage {
                role: "system".to_string(),
                content: block,
            });
        }
        candidate.push(ChatMessage {
            role: "user".to_string(),
            content: user_content.clone(),
        });

        let n_tokens = state.llm.count_prompt_tokens(&backend, &candidate)?;
        tracing::debug!(
            n_tokens,
            budget,
            history_len = history_messages.len(),
            rag_chunk_budget,
            backend = %backend.label(),
            "build_chat_messages fit check"
        );
        if n_tokens <= budget {
            return Ok(candidate);
        }

        // Retrieved chunks go before conversation history, not after.
        //
        // The original order dropped history first, so a single large RAG
        // block (4 chunks x ~3500 chars, against a ~1500-token budget) would
        // silently consume the entire conversation — the assistant forgot the
        // thread mid-conversation and nothing said so. Retrieved text is
        // re-fetched every turn from the same documents; history is the only
        // thing that cannot be recovered once dropped, so it is worth more.
        if rag_chunk_budget > 1 {
            rag_chunk_budget -= 1;
        } else if !history_messages.is_empty() {
            if history_messages.len() == 1 {
                tracing::warn!(
                    budget,
                    n_tokens,
                    "prompt does not fit: dropping the last conversation history turn. \
                     Lower rag_chunk_top_k or raise llm_n_ctx if this recurs."
                );
            }
            history_messages.remove(0);
        } else if rag_chunk_budget > 0 {
            // Only now give up the final chunk — below this there is no
            // retrieved evidence left and the answer stops being grounded.
            rag_chunk_budget -= 1;
        } else if user_content.chars().count() > 200 {
            // Last resort: the system prompt + bare user message alone don't
            // fit. Shrink the user message by a quarter at a time (roughly
            // proportional to tokens) rather than failing outright.
            let keep = (user_content.chars().count() * 3) / 4;
            user_content = user_content.chars().take(keep).collect();
        } else {
            // Nothing left to trim (n_ctx is smaller than the system prompt
            // alone) — fall through and let the model's own error surface.
            return Ok(candidate);
        }
    }
}

/// The engine that should answer right now, per `/config`'s "LLM backend"
/// setting. Resolved per turn rather than cached so switching between the
/// local model and OpenRouter takes effect immediately, with no restart.
pub(crate) fn current_backend(config: &db::AppConfig) -> llm::Backend {
    llm::Backend::from_config(
        &config.llm_backend,
        &config.openrouter_api_key,
        &config.openrouter_model,
    )
}

/// Runs the RAG router + retrieval (architecture.md §6.2) for `query`,
/// using the current `rag_document_similarity_threshold`/`rag_chunk_top_k`
/// config. Shared by the REST and WebSocket chat/voice handlers.
pub(crate) async fn route_and_retrieve(
    state: &AppState,
    config: &db::AppConfig,
    query: &str,
) -> rag::RagContext {
    // Embed BEFORE taking the index lock — see `rag::embed_query`.
    let Some(query_embedding) = rag::embed_query(&state.embedder, query).await else {
        return rag::RagContext::default();
    };
    let index = state.rag_index.read().await;
    rag::build_context_tuned(
        &index,
        config.rag_document_similarity_threshold as f32,
        config.rag_chunk_top_k as usize,
        &query_embedding,
        &rag::RetrievalTuning::from_config(config),
    )
}

/// Persists `message_sources` rows for a message that used RAG context.
pub(crate) async fn persist_sources(
    state: &AppState,
    message_id: &str,
    sources: &[rag::RagSource],
) -> Result<(), ApiError> {
    for s in sources {
        state
            .db
            .create_message_source(message_id, &s.chunk_id, s.similarity_score)
            .await?;
    }
    Ok(())
}

#[utoipa::path(
    post,
    path = "/api/chat",
    tag = "chat",
    request_body = ChatRequest,
    responses((status = 200, description = "OK", body = ChatResponse))
)]
pub async fn send_message(
    State(state): State<AppState>,
    Json(req): Json<ChatRequest>,
) -> Result<Json<ChatResponse>, ApiError> {
    let conversation_id = match req.conversation_id {
        Some(id) => {
            if !state.db.conversation_exists(&id).await? {
                return Err(ApiError::NotFound {
                    message: format!("conversation {id} not found"),
                    code: "CONVERSATION_NOT_FOUND",
                });
            }
            id
        }
        None => state.db.create_conversation("text").await?,
    };

    let cfg = state.db.get_config().await?;
    let rag_context = route_and_retrieve(&state, &cfg, &req.message).await;
    let gen_config = GenerationConfig::tuned(
        cfg.llm_max_tokens as i32,
        cfg.llm_temperature as f32,
        cfg.llm_top_p as f32,
    );

    let chat_messages = build_chat_messages(
        &state,
        &cfg,
        &conversation_id,
        &req.message,
        &rag_context,
        gen_config.max_tokens,
    )
    .await?;

    state
        .db
        .create_message(
            &conversation_id,
            MessageRole::User,
            req.message,
            None,
            rag_context.used_rag(),
        )
        .await?;

    let backend = current_backend(&cfg);
    let mut rx = state
        .llm
        .generate_chat_stream(&backend, &chat_messages, gen_config)?;

    let mut full_text = String::new();
    while let Some(chunk) = rx.recv().await {
        full_text.push_str(&chunk?);
    }

    let assistant_message = state
        .db
        .create_message(
            &conversation_id,
            MessageRole::Assistant,
            full_text.clone(),
            None,
            rag_context.used_rag(),
        )
        .await?;
    persist_sources(&state, &assistant_message.id, &rag_context.sources).await?;

    Ok(Json(ChatResponse {
        conversation_id,
        message: full_text,
        used_rag: rag_context.used_rag(),
        sources: rag_context
            .sources
            .into_iter()
            .map(|s| Source {
                chunk_id: s.chunk_id,
                document_id: s.document_id,
                similarity_score: s.similarity_score,
            })
            .collect(),
    }))
}
