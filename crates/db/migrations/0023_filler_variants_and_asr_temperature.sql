-- Two unrelated additions that both reduce "the robot sounds like a machine".
--
-- 1. Backchannel variety. 0022 added a single filler phrase, and a single
--    phrase repeated on every knowledge turn is exactly the tic that migration
--    warned about — it just takes a few turns longer to become one. Store a
--    newline-separated *list* and pick one at random per turn.
--
--    The defaults below were synthesized with this project's own TTS (voice F4,
--    lang id, speed 1.00) and measured, because a filler only works if it is
--    over before the answer arrives, and a set with wildly different lengths
--    feels erratic rather than natural. Measured spoken durations:
--
--        Baiklah         0.53s      Saya lihat dulu   0.73s
--        Sebentar        0.57s      Coba saya cek     0.75s
--        Bentar ya       0.61s      Oke sebentar      0.75s
--        Sebentar ya     0.63s      Tunggu sebentar   0.80s
--        Mmm sebentar    0.72s      Saya cari dulu    0.81s
--
--    That is a 0.53-0.81s band (mean 0.69s, +/-20%). Two obvious candidates
--    were measured and *rejected* for falling outside it: "Hmm" (0.38s) and
--    "Oke" (0.41s) are roughly half the length of the rest, so mixing them in
--    makes the robot sound like it is stumbling rather than thinking.
--
--    `backchannel_phrase` (singular) is deliberately left in place: it is still
--    read as a fallback for a config row written before this migration, so an
--    existing deployment keeps its customized phrase instead of silently
--    reverting to these defaults.
--
-- 2. `asr_temperature`. whisper's sampling temperature, previously pinned to
--    its 0.0 default and unreachable from /config. 0.0 is greedy and the right
--    default; raising it makes whisper less likely to lock into a repetition
--    loop on hard audio, at the cost of transcribing more loosely. Paired with
--    the LLM's existing `llm_temperature` under a shared "how much do I let it
--    guess" framing in the UI.
--
--    Note this is the *initial* temperature, not `temperature_inc` — the
--    fallback ladder stays disabled (see `asr::transcribe_raw`), because that
--    retries up to six full decodes and is an unbounded latency spike.
INSERT OR IGNORE INTO app_config (key, value) VALUES
    ('asr_temperature', '0.0'),
    ('backchannel_phrases', 'Baiklah
Sebentar
Bentar ya
Sebentar ya
Mmm sebentar
Saya lihat dulu
Coba saya cek
Oke sebentar
Tunggu sebentar
Saya cari dulu');
