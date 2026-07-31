# database_schema.md — SQLite Schema

Single SQLite file at `data/fatih.db`, accessed via `rusqlite` (or `sqlx`
with the `sqlite` feature — pick one in `db` crate and stay consistent).
Embeddings are stored as raw `BLOB` (little-endian `f32` array) and loaded
into memory at startup for brute-force cosine search per
`architecture.md` §6.3; SQLite is the source of truth, not the query path
for vector search itself.

## Entity-relationship overview

```
documents 1───* document_chunks
conversations 1───* messages
messages *───* document_chunks   (via message_sources, RAG provenance)
```

## Tables

### `documents`

| Column | Type | Notes |
|---|---|---|
| `id` | TEXT PK | UUID |
| `title` | TEXT | filename or user-provided title |
| `source_filename` | TEXT | original upload filename |
| `mime_type` | TEXT | |
| `status` | TEXT | `pending` \| `processing` \| `ready` \| `failed` |
| `error_message` | TEXT NULL | populated if `status = 'failed'` |
| `summary` | TEXT NULL | document-level LLM-generated summary |
| `topics` | TEXT NULL | JSON array of strings, document-level |
| `summary_embedding` | BLOB NULL | f32 vector of the document-level summary |
| `chunk_count` | INTEGER | denormalized count, updated on ingest |
| `created_at` | TEXT | ISO 8601 |
| `updated_at` | TEXT | ISO 8601 |

```sql
CREATE TABLE documents (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    source_filename TEXT NOT NULL,
    mime_type TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending','processing','ready','failed')),
    error_message TEXT,
    summary TEXT,
    topics TEXT,              -- JSON array
    summary_embedding BLOB,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);
```

### `document_chunks`

| Column | Type | Notes |
|---|---|---|
| `id` | TEXT PK | UUID |
| `document_id` | TEXT FK → documents.id | `ON DELETE CASCADE` |
| `chunk_index` | INTEGER | ordering within document |
| `text` | TEXT | raw chunk text |
| `summary` | TEXT | 1–2 sentence LLM summary of this chunk |
| `topics` | TEXT | JSON array of strings |
| `entities` | TEXT | JSON array of `{text, label}` NER results |
| `embedding` | BLOB | f32 vector |
| `created_at` | TEXT | ISO 8601 |

```sql
CREATE TABLE document_chunks (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    text TEXT NOT NULL,
    summary TEXT NOT NULL,
    topics TEXT NOT NULL,       -- JSON array
    entities TEXT NOT NULL,     -- JSON array of {text, label}
    embedding BLOB NOT NULL,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);
CREATE INDEX idx_chunks_document_id ON document_chunks(document_id);
```

### `conversations`

| Column | Type | Notes |
|---|---|---|
| `id` | TEXT PK | UUID |
| `channel` | TEXT | `text` \| `voice` |
| `started_at` | TEXT | ISO 8601 |
| `ended_at` | TEXT NULL | |

```sql
CREATE TABLE conversations (
    id TEXT PRIMARY KEY,
    channel TEXT NOT NULL CHECK (channel IN ('text','voice')),
    started_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
    ended_at TEXT
);
```

### `messages`

| Column | Type | Notes |
|---|---|---|
| `id` | TEXT PK | UUID |
| `conversation_id` | TEXT FK → conversations.id | `ON DELETE CASCADE` |
| `role` | TEXT | `user` \| `assistant` \| `system` |
| `text` | TEXT | for user/voice turns, this is the post-noise-filter transcript |
| `raw_asr_text` | TEXT NULL | pre-filter transcript, voice turns only, for debugging |
| `used_rag` | INTEGER | 0/1, whether router decided to inject document context |
| `created_at` | TEXT | ISO 8601 |

```sql
CREATE TABLE messages (
    id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('user','assistant','system')),
    text TEXT NOT NULL,
    raw_asr_text TEXT,
    used_rag INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);
CREATE INDEX idx_messages_conversation_id ON messages(conversation_id);
```

### `message_sources`

Join table recording which document chunks were actually injected as RAG
context for a given assistant message (drives the "sources" UI in
`ui_architecture.md` §2.2).

```sql
CREATE TABLE message_sources (
    message_id TEXT NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
    chunk_id TEXT NOT NULL REFERENCES document_chunks(id) ON DELETE CASCADE,
    similarity_score REAL NOT NULL,
    PRIMARY KEY (message_id, chunk_id)
);
```

### `app_config`

Simple key-value table for all runtime-editable settings from
`ui_architecture.md` §2.5. One row per setting, not one giant JSON blob,
so individual settings can be read/updated independently.

```sql
CREATE TABLE app_config (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);
```

Seed rows (inserted on first run if missing):

| key | default value |
|---|---|
| `system_prompt` | `"You are Fatih, a helpful voice assistant..."` |
| `tts_voice` | `"default"` |
| `idle_timeout_seconds` | `"9"` |
| `wake_threshold` | `"0.6"` |
| `rag_document_similarity_threshold` | `"0.45"` (empirically tuned down from an initial 0.55 during Phase 3 build/testing — question-vs-passage cosine similarity with the paraphrase-multilingual-MiniLM embedding model runs lower than paraphrase-vs-paraphrase similarity, so 0.55 silently rejected genuinely relevant queries in testing) |
| `rag_chunk_top_k` | `"4"` |

### `voices`

Static-ish reference table listing available Supertonic voices (populated
at startup by scanning the Supertonic voice assets directory, or hardcoded
from Supertonic's shipped voice list — whichever the `tts` crate exposes).

```sql
CREATE TABLE voices (
    id TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    language TEXT NOT NULL,
    sample_asset_path TEXT
);
```

## Migrations

Use `rusqlite_migration` (or hand-rolled numbered `.sql` files in
`crates/db/migrations/`) — do not hand-edit the schema in place once v1
ships. Each schema change here should correspond to a new migration file,
not an edit to an old one.
