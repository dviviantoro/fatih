-- Conversation memory ("context window mode").
--
-- Two independent knobs, because "the robot forgot what we were talking
-- about" has two different causes:
--
-- 1. `conversation_memory_turns` — how many recent user+assistant exchanges
--    are replayed into the prompt. History was already threaded through
--    every path (text chat, /ws/voice, /ptt, the physical hands-free loop),
--    but it was unbounded: kept in full until it overflowed `n_ctx`, at
--    which point the oldest turns were silently dropped. That makes the
--    remembered window depend on how long the answers happened to be.
--    Bounding it explicitly makes it predictable, keeps the prompt short
--    (which matters for latency on this board), and gives a way to turn
--    memory off entirely. 0 = one-shot, no history at all.
--
-- 2. `conversation_resume_minutes` — a *new* conversation row used to be
--    created for every session: every WebSocket connect, and every
--    robot-server restart. A phone backgrounding the /ptt tab, or the
--    screen locking, drops the socket — so reconnecting lost the topic even
--    though nothing was wrong with the history itself. When set, a new
--    voice session instead resumes the most recent voice conversation whose
--    last message is within this many minutes. 0 = always start fresh
--    (the old behavior).
INSERT OR IGNORE INTO app_config (key, value) VALUES
    ('conversation_memory_turns', '8'),
    ('conversation_resume_minutes', '30');
