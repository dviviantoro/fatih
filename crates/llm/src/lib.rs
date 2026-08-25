use std::num::NonZeroU32;
use std::path::Path;
use std::sync::{Arc, Mutex};

use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::{AddBos, LlamaChatMessage, LlamaModel};
use llama_cpp_2::token::LlamaToken;
use llama_cpp_2::sampling::LlamaSampler;
use tokio::sync::mpsc;

#[derive(Debug, Clone)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

/// Routes llama.cpp's and ggml's internal logging through `tracing` instead
/// of their default "write straight to stderr" callback, so the process-wide
/// log filter applies to them.
///
/// Call once, before loading any model. Until this runs, llama.cpp bypasses
/// `tracing` completely and floods the terminal with `CUDA Graph id N reused`
/// and friends regardless of `RUST_LOG`.
pub fn route_llama_logs_to_tracing() {
    llama_cpp_2::send_logs_to_tracing(llama_cpp_2::LogOptions::default().with_logs_enabled(true));
}

#[derive(Debug, thiserror::Error)]
pub enum LlmError {
    #[error("llama.cpp backend error: {0}")]
    Backend(String),
    /// A failure from the cloud backend. Kept distinct from [`Self::Backend`]
    /// so an OpenRouter problem isn't reported to the user as a llama.cpp one
    /// — this string is shown verbatim by `/config`'s "Test connection".
    #[error("{0}")]
    Cloud(String),
    #[error("failed to load model: {0}")]
    ModelLoad(String),
    #[error("failed to create context: {0}")]
    ContextCreate(String),
    #[error("tokenization failed: {0}")]
    Tokenize(String),
    #[error("decode failed: {0}")]
    Decode(String),
    #[error("prompt too long for context window")]
    PromptTooLong,
    #[error("chat template error: {0}")]
    ChatTemplate(String),
}

#[derive(Debug, Clone)]
pub struct GenerationConfig {
    pub max_tokens: i32,
    pub seed: u32,
    pub temperature: f32,
    pub top_p: f32,
    /// Penalty applied to tokens seen in the last [`Self::repeat_last_n`]
    /// tokens. `1.0` disables it.
    ///
    /// **Not optional in practice.** Without a penalty this model reliably
    /// falls into a degenerate loop on rigidly-schema'd output — document
    /// ingestion was observed emitting
    /// `{"text": "INT8", "label": "MONEY"}` over and over until it hit the
    /// token cap, producing JSON that never closed, so *every* chunk's
    /// metadata was discarded after paying full generation cost for it.
    pub repeat_penalty: f32,
    /// How many recent tokens the penalty considers.
    pub repeat_last_n: i32,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            max_tokens: 512,
            seed: 1234,
            temperature: 0.7,
            top_p: 0.9,
            repeat_penalty: 1.1,
            repeat_last_n: 64,
        }
    }
}

/// Removes interior NUL bytes from prompt content.
///
/// `LlamaChatMessage` stores its content as a `CString`, so a single NUL
/// anywhere in a message aborts the whole call with
/// `nul byte found in provided data`. Prompt text is assembled from places
/// this crate does not control — most dangerously the RAG retrieval context,
/// which comes from PDF extraction where unmapped glyphs routinely become
/// NULs. `rag::extract_text` now strips them at ingestion, but this is the
/// last line before the C boundary and it guards *every* source, including
/// documents already stored before that fix and text typed straight into the
/// chat box. Losing a NUL costs nothing; letting one through costs the turn.
fn strip_interior_nuls(content: &str) -> String {
    if !content.contains('\0') {
        // Overwhelmingly the common case — don't copy for nothing.
        return content.to_string();
    }
    tracing::warn!(
        count = content.matches('\0').count(),
        "stripped NUL bytes from prompt content before the chat template"
    );
    content.replace('\0', "")
}

impl GenerationConfig {
    /// Applies the user-tunable sampling settings from `/config`'s LLM tab.
    ///
    /// Takes primitives rather than `db::AppConfig` to keep this crate free
    /// of a `db` dependency, matching [`Backend::from_config`]. The knobs
    /// left out are deliberate: `repeat_penalty`/`repeat_last_n` guard
    /// against a degenerate-loop failure mode (see the field docs) and
    /// `seed` only affects reproducibility — none are things to hand to a
    /// slider.
    pub fn tuned(max_tokens: i32, temperature: f32, top_p: f32) -> Self {
        Self {
            max_tokens,
            temperature,
            top_p,
            ..Self::default()
        }
    }

    /// Tuned for structured JSON extraction (document ingestion): a stronger
    /// repetition penalty over a longer window, and a much lower token cap.
    ///
    /// The cap matters because it bounds the damage of a runaway generation:
    /// the extraction schema needs ~150-200 tokens, so 512 only ever bought
    /// more garbage. Lower temperature because this is a parsing task, not a
    /// creative one.
    pub fn for_json_extraction() -> Self {
        Self {
            max_tokens: 320,
            temperature: 0.2,
            top_p: 0.9,
            repeat_penalty: 1.25,
            repeat_last_n: 256,
            ..Self::default()
        }
    }
}

/// How many prompt tokens llama.cpp processes per `decode` call.
///
/// Trades a negligible amount of prefill throughput for a large reduction in
/// CUDA compute-buffer size — see the comment in [`LlmEngine::load`]. Prompts
/// longer than this are fed in successive chunks by
/// [`LlmEngine::run_generation`], so this does not cap prompt length.
const PROMPT_BATCH_TOKENS: u32 = 512;

/// Physical micro-batch: how many tokens llama.cpp materializes activations
/// (and, critically, output logits) for at once.
///
/// This is what actually sizes the CUDA "compute pp" buffer, and it scales
/// with the model's vocabulary: at llama.cpp's default of 512, a
/// 128k-vocab model like Llama-3.2 wants `128256 × 4 bytes × 512` ≈ 262 MiB
/// for logits alone (~278 MiB with overhead), which `cudaMalloc` refused on
/// this board on top of the weights and KV cache. 128 brings that to ~65 MiB.
///
/// The cost is more kernel launches during prefill, and prefill is most of
/// the gap between the user finishing their question and the robot starting
/// to speak: a knowledge turn prefills ~1900 tokens, measured at ~1275 tok/s
/// (~1.5s) with `first_token_ms` instrumentation, against just 8ms for the
/// retrieval everyone assumes is the culprit.
///
/// **Measured: raising this to 256 is not worth it.** It was tried on this
/// board once TTS-first loading freed headroom, and moved time-to-first-token
/// by ~20ms (1500 -> 1482) on a ~1900-token prompt. Prefill here is bound by
/// memory bandwidth, not by kernel-launch count, so the extra ~65 MiB of
/// logits buys nothing and spends headroom TTS needs to stay on the GPU.
/// Left at 128; do not re-raise it without new evidence.
const PROMPT_UBATCH_TOKENS: u32 = 128;

pub struct LlmEngine {
    _backend: LlamaBackend,
    model: &'static LlamaModel,
    // A single persistent context, created once at load time and reused
    // (KV cache cleared) for every generation — NOT one context per
    // request. `llama_new_context_with_model` allocates a KV cache sized
    // for the full `n_ctx` window plus compute buffers; doing that on every
    // chat message was exhausting this device's tight, unified CPU/GPU
    // memory (shared with whisper.cpp's own GPU buffers) after only a
    // handful of requests, surfacing as `LlamaContextLoadError::NullReturn`
    // ("null reference from llama.cpp") when the allocation failed.
    context: Mutex<LlamaContext<'static>>,
    n_ctx: u32,
    /// Exact tokens currently resident in the KV cache, so the next turn can
    /// skip re-prefilling whatever prefix it shares. Guarded by the same mutex
    /// as `context` — the two must never disagree about what is cached.
    cached_tokens: Mutex<Vec<LlamaToken>>,
}

// SAFETY: `llama_cpp_2::context::LlamaContext` isn't marked `Send`/`Sync`
// (unlike `LlamaModel`, which the crate explicitly marks both) — the crate's
// own doc comments and typical usage pattern (create, use, drop within one
// function) suggest this is just a conservative default rather than a real
// thread-affinity requirement in the underlying C struct, which is plain
// heap-allocated state. All access here is serialized through `context`'s
// `Mutex`, so `LlmEngine` can never be used from two threads concurrently
// even though it can now be moved between them (needed for `Arc<LlmEngine>`
// to cross into `tokio::task::spawn_blocking`).
unsafe impl Send for LlmEngine {}
unsafe impl Sync for LlmEngine {}

impl LlmEngine {
    pub fn load(model_path: &Path, n_gpu_layers: u32, n_ctx: NonZeroU32) -> Result<Self, LlmError> {
        let backend = LlamaBackend::init().map_err(|e| LlmError::Backend(e.to_string()))?;
        let model_params = LlamaModelParams::default().with_n_gpu_layers(n_gpu_layers);
        let model = LlamaModel::load_from_file(&backend, model_path, &model_params)
            .map_err(|e| LlmError::ModelLoad(e.to_string()))?;
        // Leaked deliberately: the context borrows `&'static LlamaModel`, and
        // both live for the process's entire lifetime anyway (there is no
        // "unload the model" path), so this just makes that existing
        // invariant explicit instead of fighting the borrow checker over a
        // self-referential struct.
        let model: &'static LlamaModel = Box::leak(Box::new(model));

        // Prompt-processing batch size. This directly sizes llama.cpp's CUDA
        // compute buffers, and on this board's shared 7.4 GB pool that is the
        // difference between starting and not: at `n_batch = n_ctx = 4096` the
        // reserve wanted a ~278 MiB buffer on top of ~1.9 GiB of weights and
        // the KV cache, and `cudaMalloc` refused it.
        //
        // This used to be pinned to `n_ctx` so a full-context prompt could go
        // into a single `decode` call. `run_generation` now feeds the prompt in
        // `n_batch`-sized chunks instead, so that constraint is gone and this
        // can be sized for memory rather than for the caller's convenience.
        let ctx_params = LlamaContextParams::default()
            .with_n_ctx(Some(n_ctx))
            .with_n_batch(PROMPT_BATCH_TOKENS)
            .with_n_ubatch(PROMPT_UBATCH_TOKENS)
            // Quantized KV cache — the difference between "starts" and
            // "cudaMalloc failed" on this board.
            //
            // At f16 the cache is `2 × layers × kv_heads × head_dim × n_ctx ×
            // 2 bytes`, which for this model at 4096 context is ~470 MiB on
            // top of ~1.9 GiB of weights. The GPU here draws from the same
            // 7.4 GB the OS is using and cannot reclaim page cache, so that
            // total lands right at the ceiling: startup succeeded or failed
            // depending on how much cache a recent build had left behind.
            //
            // Q8_0 halves it to ~235 MiB. Eight bits per KV element is well
            // within the noise for chat — far less lossy than the Q4_K_M
            // weights already in use — and it buys back enough headroom to
            // start reliably without giving up context length, which is the
            // alternative and a much more visible loss.
            //
            // Flash attention is required, not optional: llama.cpp's CUDA
            // backend only has quantized-KV kernels on the flash-attention
            // path and silently falls back to f16 otherwise, which would undo
            // the saving. It is also faster in its own right.
            .with_flash_attention_policy(llama_cpp_sys_2::LLAMA_FLASH_ATTN_TYPE_ENABLED)
            .with_type_k(llama_cpp_2::context::params::KvCacheType::Q8_0)
            .with_type_v(llama_cpp_2::context::params::KvCacheType::Q8_0);
        let context = model
            .new_context(&backend, ctx_params)
            .map_err(|e| LlmError::ContextCreate(e.to_string()))?;

        Ok(Self {
            _backend: backend,
            model,
            context: Mutex::new(context),
            n_ctx: n_ctx.get(),
            cached_tokens: Mutex::new(Vec::new()),
        })
    }

    /// The context window size, in tokens, this engine was loaded with.
    pub fn n_ctx(&self) -> u32 {
        self.n_ctx
    }

    /// Token count of `text` under the model's tokenizer (adds BOS, matching
    /// `run_generation`'s own tokenization) — lets callers fit a prompt to
    /// `n_ctx` before generation instead of hitting [`LlmError::PromptTooLong`].
    pub fn count_tokens(&self, text: &str) -> Result<usize, LlmError> {
        self.model
            .str_to_token(text, AddBos::Always)
            .map(|t| t.len())
            .map_err(|e| LlmError::Tokenize(e.to_string()))
    }

    /// Formats a message list using the chat template baked into the GGUF
    /// (falls back to ChatML if the model has none), ending with an open
    /// assistant turn ready for generation.
    ///
    /// Message content is NUL-stripped first — see [`strip_interior_nuls`].
    pub fn format_chat_prompt(&self, messages: &[ChatMessage]) -> Result<String, LlmError> {
        let tmpl = match self.model.chat_template(None) {
            Ok(t) => t,
            Err(_) => llama_cpp_2::model::LlamaChatTemplate::new("chatml")
                .map_err(|e| LlmError::ChatTemplate(e.to_string()))?,
        };
        let chat_messages: Vec<LlamaChatMessage> = messages
            .iter()
            .map(|m| LlamaChatMessage::new(m.role.clone(), strip_interior_nuls(&m.content)))
            .collect::<Result<_, _>>()
            .map_err(|e| LlmError::ChatTemplate(e.to_string()))?;
        let rendered = self
            .model
            .apply_chat_template(&tmpl, &chat_messages, true)
            .map_err(|e| LlmError::ChatTemplate(e.to_string()))?;
        tracing::debug!(prompt = %rendered, "formatted chat prompt");
        Ok(rendered)
    }

    /// Formats `messages` via the model's chat template and streams the
    /// generated reply. See [`Self::generate_stream`] for chunk semantics.
    pub fn generate_chat_stream(
        self: &Arc<Self>,
        messages: &[ChatMessage],
        config: GenerationConfig,
    ) -> Result<mpsc::Receiver<Result<String, LlmError>>, LlmError> {
        let prompt = self.format_chat_prompt(messages)?;
        Ok(self.generate_stream(prompt, config))
    }

    /// Streams raw decoded text pieces as they're generated. Sentence-boundary
    /// chunking for TTS handoff happens in the `tts` crate per architecture.md §5.
    pub fn generate_stream(
        self: &Arc<Self>,
        prompt: String,
        config: GenerationConfig,
    ) -> mpsc::Receiver<Result<String, LlmError>> {
        let (tx, rx) = mpsc::channel(32);
        let engine = Arc::clone(self);
        tokio::task::spawn_blocking(move || {
            if let Err(e) = engine.run_generation(&prompt, &config, &tx) {
                let _ = tx.blocking_send(Err(e));
            }
        });
        rx
    }

    fn run_generation(
        &self,
        prompt: &str,
        config: &GenerationConfig,
        tx: &mpsc::Sender<Result<String, LlmError>>,
    ) -> Result<(), LlmError> {
        let mut ctx = self
            .context
            .lock()
            .map_err(|_| LlmError::Backend("llm context mutex poisoned".to_string()))?;
        let tokens_list = self
            .model
            .str_to_token(prompt, AddBos::Always)
            .map_err(|e| LlmError::Tokenize(e.to_string()))?;

        let n_ctx = ctx.n_ctx() as i32;
        if tokens_list.len() as i32 + config.max_tokens > n_ctx {
            return Err(LlmError::PromptTooLong);
        }

        // Reuse whatever leading tokens are already in the KV cache instead of
        // re-prefilling them.
        //
        // Prefill dominates time-to-first-token here: a knowledge turn prefills
        // ~1900 tokens at ~1275 tok/s (~1.5s), of which the ~482-token system
        // prompt is byte-identical on *every* turn. Re-decoding it each time
        // costs ~380ms for nothing.
        //
        // The reuse length is an **exact token-by-token comparison**, not a
        // hash and not an assumption about prompt structure. That matters: the
        // failure mode of getting this wrong is not an error but silently
        // wrong attention over a mismatched cache. Comparing the actual tokens
        // makes divergence impossible to miss — `build_chat_messages` drops
        // history turns and RAG chunks between turns, so the prefix genuinely
        // does shift.
        //
        // At least one token must always be re-decoded: sampling reads logits
        // from the last decoded position, so a fully-reused prompt would leave
        // nothing to sample from.
        //
        // **Known, accepted behaviour change:** an identical prompt can now
        // produce a slightly different reply depending on whether the cache
        // was warm. Verified with greedy decoding: cold and warm agree
        // byte-for-byte for ~68% of the reply, then diverge at a near-tied
        // token, with both continuations coherent and correctly grounded.
        // That is float non-associativity, not bad attention — the reused tail
        // decodes in a 1-token batch where a cold run uses batches of up to
        // 512, so the matmul reduction order differs and logits move in the
        // last bits. Multi-turn coreference ("di mana lokasinya?") still
        // resolves correctly, which is what a genuinely corrupt cache would
        // break first.
        let mut cached = self
            .cached_tokens
            .lock()
            .map_err(|_| LlmError::Backend("llm cache mutex poisoned".to_string()))?;
        let max_reuse = tokens_list.len().saturating_sub(1);
        let reuse = tokens_list
            .iter()
            .zip(cached.iter())
            .take(max_reuse)
            .take_while(|(a, b)| a == b)
            .count();

        if reuse == 0 {
            ctx.clear_kv_cache();
        } else {
            // Drop everything from `reuse` onward, keeping [0, reuse).
            ctx.clear_kv_cache_seq(Some(0), Some(reuse as u32), None)
                .map_err(|e| LlmError::Backend(e.to_string()))?;
        }
        tracing::debug!(
            prompt_tokens = tokens_list.len(),
            reused_tokens = reuse,
            "kv cache prefix reuse"
        );
        // Record what the cache will hold once this prompt is decoded. Set
        // before generation because the generated tokens are appended to the
        // same sequence, and the next turn's prompt will not match them — the
        // comparison above stops at the first difference either way.
        *cached = tokens_list.clone();
        drop(cached);

        // Fed to llama.cpp in `PROMPT_BATCH_TOKENS`-sized chunks rather than as
        // one giant batch. The batch only needs to hold one chunk, and the KV
        // cache carries state across the chunks, so this is equivalent to the
        // single-decode version while keeping the compute buffers small enough
        // to actually allocate on this board (see `load`). Positions stay
        // absolute across chunks, and only the very last token requests logits.
        let batch_capacity = PROMPT_BATCH_TOKENS as usize;
        let mut batch = LlamaBatch::new(batch_capacity, 1);
        let n_prompt = tokens_list.len();
        let last_index = n_prompt - 1;
        // Positions stay absolute: the reused prefix already occupies [0,
        // reuse), so the tail continues from there rather than restarting.
        for (chunk_index, chunk) in tokens_list[reuse..].chunks(batch_capacity).enumerate() {
            batch.clear();
            let base = reuse + chunk_index * batch_capacity;
            for (offset, &token) in chunk.iter().enumerate() {
                let pos = base + offset;
                batch
                    .add(token, pos as i32, &[0], pos == last_index)
                    .map_err(|e| LlmError::Decode(e.to_string()))?;
            }
            ctx.decode(&mut batch)
                .map_err(|e| LlmError::Decode(e.to_string()))?;
        }

        // Absolute position of the next token to generate. Taken from the
        // prompt length, not `batch.n_tokens()`, which after chunking only
        // reflects the final chunk.
        let mut n_cur = n_prompt as i32;
        let n_len = n_cur + config.max_tokens;
        let mut decoder = encoding_rs::UTF_8.new_decoder();
        // Penalties run first, on raw logits, before temperature/top-p
        // reshape the distribution — matching llama.cpp's own default chain
        // order. See `GenerationConfig::repeat_penalty` for why this is not
        // optional.
        let mut sampler = LlamaSampler::chain_simple([
            LlamaSampler::penalties(config.repeat_last_n, config.repeat_penalty, 0.0, 0.0),
            LlamaSampler::temp(config.temperature),
            LlamaSampler::top_p(config.top_p, 1),
            LlamaSampler::dist(config.seed),
        ]);

        while n_cur < n_len {
            let token = sampler.sample(&ctx, batch.n_tokens() - 1);
            sampler.accept(token);

            if self.model.is_eog_token(token) {
                break;
            }

            let piece = self
                .model
                .token_to_piece(token, &mut decoder, true, None)
                .map_err(|e| LlmError::Decode(e.to_string()))?;

            if tx.blocking_send(Ok(piece)).is_err() {
                return Ok(());
            }

            batch.clear();
            batch
                .add(token, n_cur, &[0], true)
                .map_err(|e| LlmError::Decode(e.to_string()))?;

            n_cur += 1;
            ctx.decode(&mut batch)
                .map_err(|e| LlmError::Decode(e.to_string()))?;
        }

        Ok(())
    }
}

pub mod openrouter;

pub use openrouter::{CloudProvider, OpenRouterClient, OpenRouterModel};

/// Conservative prompt budget assumed for cloud models, in tokens.
///
/// Local models report an exact `n_ctx`; OpenRouter serves hundreds of models
/// whose windows range from a few thousand to a few hundred thousand tokens,
/// and the one in use can change between turns. Rather than track each
/// model's limit, budget for a window every serious model exceeds — history
/// is already bounded by `conversation_memory_turns` and retrieval by
/// `rag_chunk_top_k`, so this ceiling is rarely the binding constraint.
const CLOUD_PROMPT_BUDGET: i32 = 8192;

/// Characters per token used to estimate cloud prompt size. Deliberately
/// pessimistic (real English averages nearer 4) so the estimate errs toward
/// trimming a turn early rather than having the provider reject it.
const CLOUD_CHARS_PER_TOKEN: i32 = 3;

/// Which engine answers a given turn.
///
/// `Local` is the default and the only one that needs no network. See
/// [`openrouter`] for what selecting the cloud backend implies.
#[derive(Debug, Clone)]
pub enum Backend {
    Local,
    /// An OpenAI-compatible cloud service — OpenRouter or Groq. They differ
    /// only by base URL and credentials, so one variant covers both; see
    /// [`openrouter::CloudProvider`].
    Cloud {
        provider: CloudProvider,
        api_key: String,
        model: String,
    },
}

impl Backend {
    /// Resolves the stored `/config` values into a backend.
    ///
    /// Selecting "online" without both an API key and a model resolves back
    /// to [`Backend::Local`] with a warning rather than failing: a
    /// half-configured cloud backend should leave a working robot, not a mute
    /// one. `/config`'s "Test connection" button is where a bad setup is
    /// meant to surface.
    pub fn from_config(kind: &str, api_key: &str, model: &str) -> Self {
        let Some(provider) = CloudProvider::from_kind(kind) else {
            return Backend::Local;
        };
        if api_key.trim().is_empty() || model.trim().is_empty() {
            tracing::warn!(
                provider = provider.name(),
                has_key = !api_key.trim().is_empty(),
                has_model = !model.trim().is_empty(),
                "llm_backend is set to a cloud provider but the API key or model is missing — \
                 falling back to the local model. Fix this in /config."
            );
            return Backend::Local;
        }
        Backend::Cloud {
            provider,
            api_key: api_key.to_string(),
            model: model.to_string(),
        }
    }

    pub fn is_cloud(&self) -> bool {
        matches!(self, Backend::Cloud { .. })
    }

    /// Short label for logs and `/monitor`-style status, never including the key.
    pub fn label(&self) -> String {
        match self {
            Backend::Local => "local".to_string(),
            Backend::Cloud { provider, model, .. } => {
                format!("{}:{model}", provider.name().to_lowercase())
            }
        }
    }
}

/// Dispatches chat generation to whichever backend a turn selected, so
/// callers (`api::routes::chat`, `orchestrator`, `rag::ingest`) don't each
/// need to branch on it.
///
/// The local engine is always loaded — switching to the cloud backend does
/// not unload it, both so switching back is instant and because model loading
/// is not hot-reloadable anyway (CLAUDE.md).
pub struct ChatEngine {
    local: Arc<LlmEngine>,
    cloud: OpenRouterClient,
}

impl ChatEngine {
    pub fn new(local: Arc<LlmEngine>) -> Self {
        Self {
            local,
            cloud: OpenRouterClient::new(),
        }
    }

    /// The local engine, for the few places that are inherently local-only
    /// (token counting against the real tokenizer, `n_ctx` reporting).
    pub fn local(&self) -> &Arc<LlmEngine> {
        &self.local
    }

    pub fn openrouter(&self) -> &OpenRouterClient {
        &self.cloud
    }

    /// Streams assistant text pieces. Identical channel shape for both
    /// backends, so sentence chunking and TTS handoff are unchanged.
    pub fn generate_chat_stream(
        &self,
        backend: &Backend,
        messages: &[ChatMessage],
        config: GenerationConfig,
    ) -> Result<mpsc::Receiver<Result<String, LlmError>>, LlmError> {
        match backend {
            Backend::Local => self.local.generate_chat_stream(messages, config),
            Backend::Cloud { provider, api_key, model } => {
                Ok(self.cloud.chat_stream(*provider, api_key, model, messages, config))
            }
        }
    }

    /// Tokens available for the prompt once `max_tokens` of reply are
    /// reserved — the trimming loops' budget.
    pub fn prompt_budget(&self, backend: &Backend, max_tokens: i32) -> i32 {
        match backend {
            Backend::Local => self.local.n_ctx() as i32 - max_tokens,
            Backend::Cloud { .. } => CLOUD_PROMPT_BUDGET - max_tokens,
        }
    }

    /// Size of `messages` in tokens: exact for the local model (its own
    /// tokenizer over its own chat template), estimated for cloud models,
    /// whose tokenizer we neither have nor can assume.
    pub fn count_prompt_tokens(
        &self,
        backend: &Backend,
        messages: &[ChatMessage],
    ) -> Result<i32, LlmError> {
        match backend {
            Backend::Local => {
                let prompt = self.local.format_chat_prompt(messages)?;
                Ok(self.local.count_tokens(&prompt)? as i32)
            }
            Backend::Cloud { .. } => {
                let chars: usize = messages
                    .iter()
                    .map(|m| m.content.len() + m.role.len() + 4)
                    .sum();
                Ok(chars as i32 / CLOUD_CHARS_PER_TOKEN)
            }
        }
    }
}

#[cfg(test)]
mod backend_tests {
    use super::*;

    #[test]
    fn local_is_the_default_for_anything_but_openrouter() {
        assert!(!Backend::from_config("local", "k", "m").is_cloud());
        assert!(!Backend::from_config("", "k", "m").is_cloud());
        assert!(!Backend::from_config("something-else", "k", "m").is_cloud());
    }

    #[test]
    fn openrouter_selected_with_key_and_model_is_cloud() {
        let b = Backend::from_config("openrouter", "sk-or-123", "anthropic/claude-3.5-sonnet");
        assert!(b.is_cloud());
        assert_eq!(b.label(), "openrouter:anthropic/claude-3.5-sonnet");
    }

    #[test]
    fn kind_match_is_case_insensitive() {
        assert!(Backend::from_config("OpenRouter", "k", "m").is_cloud());
    }

    #[test]
    fn half_configured_cloud_falls_back_to_local() {
        assert!(!Backend::from_config("openrouter", "", "m").is_cloud());
        assert!(!Backend::from_config("openrouter", "k", "").is_cloud());
        assert!(!Backend::from_config("openrouter", "   ", "m").is_cloud());
    }

    #[test]
    fn label_never_contains_the_api_key() {
        let b = Backend::from_config("openrouter", "sk-or-supersecret", "a/b");
        assert!(!b.label().contains("supersecret"));
    }
}
