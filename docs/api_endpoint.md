# api_endpoint.md — API Reference

## 1. Swagger / OpenAPI setup

Use `utoipa` for compile-time-checked OpenAPI generation from Rust types
and route handlers, and `utoipa-swagger-ui` to serve interactive docs.

```toml
# crates/api/Cargo.toml additions
utoipa = { version = "5", features = ["axum_extras", "chrono"] }
utoipa-swagger-ui = { version = "8", features = ["axum"] }
```

Every handler gets a `#[utoipa::path(...)]` annotation; request/response
structs derive `utoipa::ToSchema`. The aggregated `ApiDoc` struct (deriving
`utoipa::OpenApi`) lists all paths and schemas, and is mounted alongside
the router:

```rust
use utoipa::OpenApi;
use utoipa_swagger_ui::SwaggerUi;

#[derive(OpenApi)]
#[openapi(
    paths(
        documents::list_documents,
        documents::upload_document,
        documents::get_document,
        documents::delete_document,
        chat::send_message,
        config::get_config,
        config::update_config,
        voices::list_voices,
    ),
    components(schemas(
        Document, DocumentStatus, ChatMessage, AppConfig, Voice
    )),
    tags((name = "fatih", description = "Fatih voice assistant API"))
)]
struct ApiDoc;

let app = Router::new()
    .merge(SwaggerUi::new("/swagger-ui").url("/api-docs/openapi.json", ApiDoc::openapi()))
    // ...other routes
    ;
```

Swagger UI is reachable at **`http://<jetson-ip>:PORT/swagger-ui`** once
running; raw OpenAPI JSON at `/api-docs/openapi.json`. A baseline spec
(`openapi.yaml`, hand-written to match this doc) is provided alongside
these planning docs — treat it as the target shape for the generated spec
to converge on, not as something to serve directly.

## 2. Base URL & versioning

All REST routes are prefixed `/api`. No versioning scheme for v1
(single-user, single-deployment tool) — revisit if this ever needs to
support multiple clients with different API expectations.

## 3. REST endpoints

### 3.1 Documents (`rag`/`db`)

**`GET /api/documents`**
List all documents, most recent first.
```json
// 200 OK
[
  {
    "id": "uuid",
    "title": "string",
    "status": "pending|processing|ready|failed",
    "summary": "string|null",
    "topics": ["string"],
    "chunk_count": 12,
    "created_at": "2026-07-28T12:00:00Z"
  }
]
```

**`POST /api/documents`**
Multipart upload. Field `file` (PDF/TXT/MD). Creates a `documents` row
with `status = 'pending'`, kicks off async ingestion job, returns
immediately.
```json
// 202 Accepted
{ "id": "uuid", "status": "pending" }
```

**`GET /api/documents/{id}`**
Full detail including chunk list (paginated if large).
```json
// 200 OK
{
  "id": "uuid", "title": "string", "status": "ready",
  "summary": "string", "topics": ["string"],
  "chunks": [
    { "id": "uuid", "chunk_index": 0, "text": "...", "summary": "...",
      "topics": ["..."], "entities": [{"text":"...", "label":"..."}] }
  ]
}
// 404 Not Found if id doesn't exist
```

**`DELETE /api/documents/{id}`**
Cascades to chunks (see `database_schema.md`).
```json
// 204 No Content
```

### 3.2 Chat (`orchestrator`/`llm`)

**`POST /api/chat`**
Non-streaming convenience endpoint (full response after generation
completes) — primarily for API testing via Swagger UI; the actual UI uses
`/ws/chat` for streaming (see `ui_architecture.md` §3.1).
```json
// request
{ "conversation_id": "uuid|null", "message": "string" }

// 200 OK
{
  "conversation_id": "uuid",
  "message": "string",
  "used_rag": true,
  "sources": [{ "chunk_id": "uuid", "document_id": "uuid", "similarity_score": 0.71 }]
}
```

### 3.3 Conversations

**`GET /api/conversations/{id}/messages`**
```json
// 200 OK
[
  { "id": "uuid", "role": "user|assistant|system", "text": "string",
    "used_rag": false, "created_at": "2026-07-28T12:00:00Z" }
]
```

### 3.4 Config

**`GET /api/config`**
```json
// 200 OK
{
  "system_prompt": "string",
  "tts_voice": "string",
  "idle_timeout_seconds": 9,
  "wake_threshold": 0.6,
  "rag_document_similarity_threshold": 0.55,
  "rag_chunk_top_k": 4
}
```

**`PUT /api/config`**
Partial update accepted (only include changed fields); applies
immediately without restart per `architecture.md` §8.
```json
// request (any subset of fields from GET response)
{ "system_prompt": "string", "idle_timeout_seconds": 10 }

// 200 OK — returns full updated config, same shape as GET
```

### 3.5 Voices (`tts`)

**`GET /api/voices`**
```json
// 200 OK
[ { "id": "string", "display_name": "string", "language": "string" } ]
```

**`POST /api/voices/{id}/preview`**
Synthesizes a short fixed sample phrase in the given voice, returns audio.
```
// 200 OK, Content-Type: audio/wav
<binary WAV bytes>
```

### 3.6 System / health

**`GET /api/health`**
```json
// 200 OK
{ "status": "ok", "state": "idle_listening", "models_loaded": true }
```

## 4. WebSocket endpoints

See `ui_architecture.md` §3 for full message-shape detail:

- **`/ws/chat`** — streamed text chat (token-by-token).
- **`/ws/voice`** — hands-free voice loop from a browser client (binary
  PCM in, JSON state/transcript + binary PCM out).
- **`/ws/status`** — one-way orchestrator state push for dashboard.

## 5. Error shape

Consistent JSON error body across all REST endpoints:
```json
// 4xx/5xx
{ "error": "string (human-readable)", "code": "string (machine-readable, e.g. DOCUMENT_NOT_FOUND)" }
```

Map internal errors to these HTTP statuses:

| Situation | Status |
|---|---|
| Malformed request body | 400 |
| Resource not found (document, conversation) | 404 |
| Unsupported file type on upload | 415 |
| Ingestion or generation failure (model error, etc.) | 500 |
| Model not yet loaded / server still starting | 503 |
