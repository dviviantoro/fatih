-- Let a saved copy of the old default extraction prompt follow the default
-- again, so the language fix in 0027's companion change actually applies.
--
-- `extraction_prompt` is user-editable, and `/config` round-trips every field
-- on save — so simply opening the page and pressing Save once stored a
-- verbatim copy of the then-current default. `get_config` prefers the stored
-- value, which means improving `DEFAULT_EXTRACTION_PROMPT` in code silently
-- does nothing on any deployment that had ever hit Save. That is exactly what
-- happened: the prompt now asks for summaries in the source language, but
-- extraction kept emitting English.
--
-- Clearing it (rather than replacing it with the new text) is deliberate:
-- empty means "use the built-in default", so this deployment picks up this
-- improvement *and* every later one, instead of freezing another copy.
--
-- Guarded on an exact match, so a genuinely customized prompt is untouched.
UPDATE app_config
SET value = ''
WHERE key = 'extraction_prompt' AND value = 'You are a document analysis assistant. Given a chunk of text, respond with ONLY a single JSON object (no markdown fences, no commentary) matching exactly this schema: {"entities": [{"text": string, "label": string}], "topics": [string, string], "keywords": [string, string, string], "summary": string}. "entities" are named entities mentioned in the text; "label" MUST be exactly one of: PERSON (named individuals), ORG (organizations/institutions/companies), GPE (countries/cities/geopolitical locations), DATE (date/time references), MONEY (currency amounts) — omit any entity that doesn''t clearly fit one of these five categories. "topics" is 2-3 short high-level theme tags. "keywords" is 3-6 specific key terms or short phrases from the text (more granular than topics). "summary" is 1-2 sentences. If the text contains none of something, use an empty list.';
